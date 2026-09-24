//! High-level ZMQ publication and replay transport.
//!
//! [`EventSubscriber`] receives the three-frame vLLM publication contract. [`ReplayClient`]
//! requests retained frames after a sequence gap. [`EventServer`] implements both socket roles for
//! mock replicas while keeping all raw multipart handling inside this module.
//!
//! The subscriber and replay client are production router APIs. The event server APIs are
//! development and test support for mock replicas and corpus replay.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use thiserror::Error;
use tokio::sync::{Mutex, RwLock, mpsc};
use tokio::task::JoinHandle;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;
use zeromq::{
    DealerSocket, PubSocket, RouterSocket, Socket, SocketRecv, SocketSend, SubSocket, ZmqMessage,
};

use crate::{EncodeError, EventBatch, encode_event_batch};

const REPLAY_END_SEQUENCE: [u8; 8] = (-1_i64).to_be_bytes();

/// A ZMQ transport or frame error.
#[derive(Debug, Error)]
pub enum TransportError {
    /// The ZMQ operation failed.
    #[error("ZMQ operation failed: {0}")]
    Zmq(
        /// The underlying socket failure.
        #[from]
        zeromq::ZmqError,
    ),
    /// Development or test event encoding failed.
    #[error(transparent)]
    Encode(
        /// The domain-event encoding failure.
        #[from]
        EncodeError,
    ),
    /// A multipart message did not match the vLLM contract.
    #[error("invalid {kind} frame count: expected {expected}, got {actual}")]
    FrameCount {
        /// The operation that received the message.
        kind: &'static str,
        /// The required number of frames.
        expected: usize,
        /// The received number of frames.
        actual: usize,
    },
    /// A sequence frame did not contain eight bytes.
    #[error("sequence frame must contain eight bytes")]
    SequenceSize,
    /// A replay request did not contain its empty delimiter.
    #[error("replay delimiter frame is not empty")]
    ReplayDelimiter,
    /// A development or test event-server task failed.
    #[error("event server task failed: {0}")]
    Task(
        /// The failed task's error text.
        String,
    ),
    /// The development or test event server stopped accepting publications.
    #[error("event server is stopped")]
    ServerStopped,
}

/// One exact ZMQ event publication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedEventFrame {
    /// The subscription topic.
    pub topic: Box<[u8]>,
    /// The decoded monotonic sequence value.
    pub sequence: u64,
    /// The raw `MessagePack` event batch.
    pub payload: Box<[u8]>,
}

/// A high-level subscriber for the vLLM three-frame publication contract.
pub struct EventSubscriber {
    /// The connected SUB socket with its topic subscription.
    socket: SubSocket,
}

impl EventSubscriber {
    /// Connects and subscribes to one UTF-8 topic prefix.
    /// # Errors
    ///
    /// Returns [`TransportError`] if the ZMQ connection or subscription fails.
    pub async fn connect(endpoint: &str, topic: &str) -> Result<Self, TransportError> {
        let mut socket = SubSocket::new();
        socket.connect(endpoint).await?;
        socket.subscribe(topic).await?;
        Ok(Self { socket })
    }

    /// Receives one event publication.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if the ZMQ operation or frame shape is invalid.
    pub async fn receive(&mut self) -> Result<PublishedEventFrame, TransportError> {
        parse_publication(self.socket.recv().await?)
    }
}

/// One reply from the replay stream.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplayItem {
    /// A buffered event publication.
    Event(
        /// The replayed publication.
        PublishedEventFrame,
    ),
    /// The signed `-1` end marker.
    End,
}

/// A high-level client for the vLLM replay contract.
pub struct ReplayClient {
    /// The DEALER socket connected to the replay service.
    socket: DealerSocket,
}

impl ReplayClient {
    /// Connects to a replay endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if the ZMQ connection fails.
    pub async fn connect(endpoint: &str) -> Result<Self, TransportError> {
        let mut socket = DealerSocket::new();
        socket.connect(endpoint).await?;
        Ok(Self { socket })
    }

    /// Requests all buffered events from `start_sequence`.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if the request cannot be sent.
    pub async fn request(&mut self, start_sequence: u64) -> Result<(), TransportError> {
        let message = multipart(vec![
            Bytes::new(),
            Bytes::copy_from_slice(&start_sequence.to_be_bytes()),
        ]);
        self.socket.send(message).await?;
        Ok(())
    }

    /// Receives the next buffered event or the end marker.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if the reply does not match the replay contract.
    pub async fn receive(&mut self) -> Result<ReplayItem, TransportError> {
        let frames = self.socket.recv().await?.into_vec();
        if frames.len() != 4 {
            return Err(TransportError::FrameCount {
                kind: "replay reply",
                expected: 4,
                actual: frames.len(),
            });
        }
        if !frames[0].is_empty() {
            return Err(TransportError::ReplayDelimiter);
        }
        if frames[2].as_ref() == REPLAY_END_SEQUENCE {
            return Ok(ReplayItem::End);
        }
        Ok(ReplayItem::Event(parse_publication(multipart(
            frames[1..].to_vec(),
        ))?))
    }
}

/// Development and test settings for the event publisher and replay server.
#[derive(Clone, Debug)]
pub struct EventServerConfig {
    /// The PUB bind endpoint.
    pub publish_endpoint: String,
    /// The ROUTER replay bind endpoint.
    pub replay_endpoint: String,
    /// The publication topic.
    pub topic: String,
    /// The maximum replay history.
    pub buffer_steps: usize,
    /// The bounded publication queue size.
    pub high_water_mark: usize,
}

/// Shared publication history, sequence, and fault-control state.
struct EventServerState {
    /// Recent publications retained in sequence order.
    buffer: RwLock<VecDeque<PublishedEventFrame>>,
    /// Sequence assigned to the next publication.
    next_sequence: AtomicU64,
    /// Number of queued publications to discard for fault tests.
    drop_next: AtomicUsize,
    /// Delay applied before each publication.
    delay_millis: AtomicU64,
    /// Whether the replay task responds to requests.
    replay_available: AtomicBool,
}

/// A cloneable development and test interface to the event server.
///
/// Cache owners use this handle to publish batches without access to ZMQ sockets. Scenario
/// controls use the same handle to change event faults and publisher epochs.
#[derive(Clone)]
pub struct EventServerHandle {
    /// Bounded input queue for payloads awaiting publication.
    sender: mpsc::Sender<Vec<u8>>,
    /// Shared publication history and fault controls.
    state: Arc<EventServerState>,
}

impl EventServerHandle {
    /// Encodes and queues one validated event batch.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if encoding fails or the server stopped.
    pub async fn publish(&self, batch: &EventBatch) -> Result<(), TransportError> {
        self.publish_payload(encode_event_batch(batch)?).await
    }

    /// Queues one raw `MessagePack` payload.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if the server stopped.
    pub async fn publish_payload(&self, payload: Vec<u8>) -> Result<(), TransportError> {
        self.sender
            .send(payload)
            .await
            .map_err(|_| TransportError::ServerStopped)
    }

    /// Drops the next `count` publications before sequence assignment.
    pub fn drop_next(&self, count: usize) {
        self.state.drop_next.store(count, Ordering::Release);
    }

    /// Applies a publication delay. A zero duration disables it.
    pub fn set_delay(&self, delay: Duration) {
        let millis = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
        self.state.delay_millis.store(millis, Ordering::Release);
    }

    /// Enables or disables replay replies.
    pub fn set_replay_available(&self, available: bool) {
        self.state
            .replay_available
            .store(available, Ordering::Release);
    }

    /// Starts a new publisher epoch at sequence zero and clears replay history.
    pub async fn restart_epoch(&self) {
        self.state.next_sequence.store(0, Ordering::Release);
        self.state.buffer.write().await.clear();
    }
}

/// A development and test ZMQ PUB and replay service.
///
/// The service owns the socket tasks. It gives cache engines an [`EventServerHandle`] and keeps a
/// bounded history for replay clients.
pub struct EventServer {
    /// Client-facing publication and control interface.
    handle: EventServerHandle,
    /// Cancellation signal shared by both socket tasks.
    cancellation: CancellationToken,
    /// Publisher and replay task handles.
    tasks: Mutex<Vec<JoinHandle<Result<(), TransportError>>>>,
}

impl EventServer {
    /// Binds the publication and replay sockets and starts their tasks.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if either endpoint cannot be bound.
    pub async fn start(config: EventServerConfig) -> Result<Self, TransportError> {
        let mut publisher = PubSocket::new();
        publisher.bind(&config.publish_endpoint).await?;
        let mut replay = RouterSocket::new();
        replay.bind(&config.replay_endpoint).await?;

        let capacity = config.high_water_mark.max(1);
        let (sender, receiver) = mpsc::channel(capacity);
        let state = Arc::new(EventServerState {
            buffer: RwLock::new(VecDeque::with_capacity(config.buffer_steps)),
            next_sequence: AtomicU64::new(0),
            drop_next: AtomicUsize::new(0),
            delay_millis: AtomicU64::new(0),
            replay_available: AtomicBool::new(true),
        });
        let cancellation = CancellationToken::new();
        let publisher_task = tokio::spawn(run_publisher(
            publisher,
            receiver,
            config.topic.into_bytes(),
            config.buffer_steps,
            Arc::clone(&state),
            cancellation.child_token(),
        ));
        let replay_task = tokio::spawn(run_replay(
            replay,
            Arc::clone(&state),
            cancellation.child_token(),
        ));

        Ok(Self {
            handle: EventServerHandle { sender, state },
            cancellation,
            tasks: Mutex::new(vec![publisher_task, replay_task]),
        })
    }

    /// Returns a cloneable publication and fault-control handle.
    #[must_use]
    pub fn handle(&self) -> EventServerHandle {
        self.handle.clone()
    }

    /// Stops both sockets and waits for their tasks.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if a server task failed.
    pub async fn shutdown(self) -> Result<(), TransportError> {
        self.cancellation.cancel();
        for task in self.tasks.into_inner() {
            task.await
                .map_err(|error| TransportError::Task(error.to_string()))??;
        }
        Ok(())
    }
}

/// Assigns sequences, publishes payloads, and maintains bounded replay history.
async fn run_publisher(
    mut socket: PubSocket,
    mut receiver: mpsc::Receiver<Vec<u8>>,
    topic: Vec<u8>,
    buffer_steps: usize,
    state: Arc<EventServerState>,
    cancellation: CancellationToken,
) -> Result<(), TransportError> {
    loop {
        tokio::select! {
            () = cancellation.cancelled() => return Ok(()),
            payload = receiver.recv() => {
                let Some(payload) = payload else {
                    return Ok(());
                };
                if consume_drop(&state.drop_next) {
                    continue;
                }
                let delay = state.delay_millis.load(Ordering::Acquire);
                if delay > 0 {
                    sleep(Duration::from_millis(delay)).await;
                }
                let sequence = state.next_sequence.fetch_add(1, Ordering::AcqRel);
                let frame = PublishedEventFrame {
                    topic: topic.clone().into_boxed_slice(),
                    sequence,
                    payload: payload.into_boxed_slice(),
                };
                socket.send(publication_message(&frame)).await?;
                let mut buffer = state.buffer.write().await;
                if buffer_steps > 0 && buffer.len() == buffer_steps {
                    buffer.pop_front();
                }
                if buffer_steps > 0 {
                    buffer.push_back(frame);
                }
            }
        }
    }
}

/// Serves buffered publications at or after each requested sequence.
async fn run_replay(
    mut socket: RouterSocket,
    state: Arc<EventServerState>,
    cancellation: CancellationToken,
) -> Result<(), TransportError> {
    loop {
        let request = tokio::select! {
            () = cancellation.cancelled() => return Ok(()),
            request = socket.recv() => request?,
        };
        if !state.replay_available.load(Ordering::Acquire) {
            continue;
        }
        let frames = request.into_vec();
        if frames.len() != 3 {
            continue;
        }
        if !frames[1].is_empty() {
            continue;
        }
        let Ok(start_bytes) = <[u8; 8]>::try_from(frames[2].as_ref()) else {
            continue;
        };
        let start = u64::from_be_bytes(start_bytes);
        let client = frames[0].clone();
        let events = state.buffer.read().await.clone();
        for event in events.iter().filter(|event| event.sequence >= start) {
            socket
                .send(multipart(vec![
                    client.clone(),
                    Bytes::new(),
                    Bytes::copy_from_slice(&event.topic),
                    Bytes::copy_from_slice(&event.sequence.to_be_bytes()),
                    Bytes::copy_from_slice(&event.payload),
                ]))
                .await?;
        }
        socket
            .send(multipart(vec![
                client,
                Bytes::new(),
                Bytes::new(),
                Bytes::copy_from_slice(&REPLAY_END_SEQUENCE),
                Bytes::new(),
            ]))
            .await?;
    }
}

/// Atomically consumes one pending publication-drop instruction.
fn consume_drop(counter: &AtomicUsize) -> bool {
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
            value.checked_sub(1)
        })
        .is_ok()
}

/// Validates and decodes the topic, sequence, and payload frames of one publication.
fn parse_publication(message: ZmqMessage) -> Result<PublishedEventFrame, TransportError> {
    let frames = message.into_vec();
    if frames.len() != 3 {
        return Err(TransportError::FrameCount {
            kind: "publication",
            expected: 3,
            actual: frames.len(),
        });
    }
    let sequence_bytes =
        <[u8; 8]>::try_from(frames[1].as_ref()).map_err(|_| TransportError::SequenceSize)?;
    Ok(PublishedEventFrame {
        topic: frames[0].to_vec().into_boxed_slice(),
        sequence: u64::from_be_bytes(sequence_bytes),
        payload: frames[2].to_vec().into_boxed_slice(),
    })
}

fn publication_message(frame: &PublishedEventFrame) -> ZmqMessage {
    multipart(vec![
        Bytes::copy_from_slice(&frame.topic),
        Bytes::copy_from_slice(&frame.sequence.to_be_bytes()),
        Bytes::copy_from_slice(&frame.payload),
    ])
}

fn multipart(frames: Vec<Bytes>) -> ZmqMessage {
    ZmqMessage::try_from(frames).expect("multipart message must contain at least one frame")
}
