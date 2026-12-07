//! Streaming body ownership, deadlines, and exactly-once request/load release.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::{Instant, Sleep, sleep_until};

use crate::metrics::RouterMetrics;
use crate::routing::Reservation;

/// Keeps the admission slot alive for one client request. An unfinished guard counts as a
/// cancellation when dropped. Explicit completion records the outcome before drop runs.
pub(crate) struct RequestGuard {
    _permit: Arc<OwnedSemaphorePermit>,
    metrics: Arc<RouterMetrics>,
    finished: bool,
}
impl RequestGuard {
    pub(crate) fn new(permit: Arc<OwnedSemaphorePermit>, metrics: Arc<RouterMetrics>) -> Self {
        Self {
            _permit: permit,
            metrics,
            finished: false,
        }
    }
    /// Admission rejected this request before the gateway could reserve a worker for this attempt.
    pub(crate) fn reject(mut self) {
        self.finished = true;
        self.metrics.rejected.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn finish(&mut self, success: bool) {
        if !self.finished {
            self.finished = true;
            let counter = if success {
                &self.metrics.completed
            } else {
                &self.metrics.failures
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
}
impl Drop for RequestGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Forwards the frame already read by the proxy, then polls the upstream body on downstream demand.
/// Dropping the body also drops the upstream stream, its worker reservation, and the request guard.
pub(crate) struct CommittedBody<B> {
    first: Option<Frame<Bytes>>,
    observer: Option<super::generation::Observer>,
    remaining: B,
    reservation: Option<Reservation>,
    request: Option<RequestGuard>,
    idle: Duration,
    deadline: Instant,
    timer: Pin<Box<Sleep>>,
    failed_status: bool,
    done: bool,
    metrics: Arc<RouterMetrics>,
}
impl<B> CommittedBody<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        first: Frame<Bytes>,
        remaining: B,
        reservation: Reservation,
        request: RequestGuard,
        idle: Duration,
        deadline: Instant,
        failed_status: bool,
        observe_generation: bool,
        metrics: Arc<RouterMetrics>,
    ) -> Self {
        let mut body = Self {
            first: None,
            observer: observe_generation.then(super::generation::Observer::default),
            remaining,
            reservation: Some(reservation),
            request: Some(request),
            idle,
            deadline,
            timer: Box::pin(sleep_until(deadline.min(Instant::now() + idle))),
            failed_status,
            done: false,
            metrics,
        };
        body.observe(&first);
        body.first = Some(first);
        body
    }

    fn observe(&mut self, frame: &Frame<Bytes>) {
        if let (Some(observer), Some(bytes)) = (&mut self.observer, frame.data_ref())
            && let Some(generated) = observer.feed(bytes)
        {
            self.observer = None;
            if generated && let Some(reservation) = &mut self.reservation {
                reservation.mark_decode_started();
            }
        }
    }
    // Release the worker charge and the request guard as soon as the terminal outcome is known.
    // The HTTP server may keep the body object alive after its last poll.
    fn finish(&mut self, success: bool) {
        self.done = true;
        self.reservation.take();
        if let Some(mut request) = self.request.take() {
            request.finish(success);
        }
    }
}
impl<B> Body for CommittedBody<B>
where
    B: Body<Data = Bytes> + Unpin,
    B::Error: std::error::Error + Send + Sync + 'static,
{
    type Data = Bytes;
    type Error = std::io::Error;
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        if this.timer.as_mut().poll(cx).is_ready() {
            this.metrics.timeouts.fetch_add(1, Ordering::Relaxed);
            this.metrics.stream_errors.fetch_add(1, Ordering::Relaxed);
            this.finish(false);
            return Poll::Ready(Some(Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "upstream stream deadline",
            ))));
        }
        let result = if let Some(first) = this.first.take() {
            Poll::Ready(Some(Ok(first)))
        } else {
            let polled = Pin::new(&mut this.remaining).poll_frame(cx);
            if let Poll::Ready(Some(Ok(frame))) = &polled {
                this.observe(frame);
            }
            polled
        };
        match result {
            Poll::Ready(None) => {
                this.finish(!this.failed_status);
                Poll::Ready(None)
            }
            Poll::Ready(Some(Err(error))) => {
                this.metrics.stream_errors.fetch_add(1, Ordering::Relaxed);
                this.finish(false);
                Poll::Ready(Some(Err(std::io::Error::other(error))))
            }
            Poll::Ready(Some(Ok(frame))) => {
                // Each forwarded frame renews the idle window within the original request deadline.
                this.timer
                    .as_mut()
                    .reset(this.deadline.min(Instant::now() + this.idle));
                // A known final frame need not be followed by another body poll.
                if this.remaining.is_end_stream() {
                    this.finish(!this.failed_status);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Pending => Poll::Pending,
        }
    }
    fn is_end_stream(&self) -> bool {
        self.done
    }
    fn size_hint(&self) -> SizeHint {
        if self.done {
            return SizeHint::with_exact(0);
        }
        let first = self
            .first
            .as_ref()
            .and_then(Frame::data_ref)
            .map_or(0, |d| u64::try_from(d.len()).unwrap_or(u64::MAX));
        let remaining = self.remaining.size_hint();
        let upper = remaining.upper();
        let mut hint = SizeHint::new();
        hint.set_lower(remaining.lower().saturating_add(first));
        if let Some(upper) = upper {
            hint.set_upper(upper.saturating_add(first));
        }
        hint
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CacheNamespaceConfig, RoutingConfig};
    use crate::endpoint::{Endpoint, EndpointSnapshot, EndpointView, EventState};
    use crate::routing::Scheduler;
    use crate::state::ConfirmedResidencyIndex;
    use http_body_util::{BodyExt, Full, StreamBody};

    fn ownership(
        metrics: &Arc<RouterMetrics>,
    ) -> (
        Reservation,
        RequestGuard,
        Scheduler,
        Arc<tokio::sync::Semaphore>,
        crate::EndpointId,
    ) {
        let config = CacheNamespaceConfig {
            model_revision: "test".into(),
            tokenizer_revision: "test".into(),
            tokenizer_path: "unused".into(),
            block_size: 16,
        };
        let endpoint = Arc::new(Endpoint::new(
            "a".into(),
            "http://localhost:8000".parse().unwrap(),
            "/health".into(),
            "unused".into(),
            "unused".into(),
            "test".into(),
        ));
        let id = endpoint.id().clone();
        let scheduler = Scheduler::new(
            RoutingConfig::default(),
            Arc::new(ConfirmedResidencyIndex::new(&config)),
            Arc::clone(metrics),
        );
        let snapshot = EndpointSnapshot::new(vec![EndpointView::new(
            endpoint,
            1,
            EventState::Synchronized,
        )]);
        let reservation = scheduler
            .select(
                &snapshot,
                &crate::routing::work::RequestWork {
                    prompt: Some(crate::routing::work::Prompt {
                        tokens: 9,
                        keys: Vec::new(),
                    }),
                    output_budget: Some(12),
                },
                &std::collections::HashMap::new(),
                &[],
            )
            .unwrap()
            .reservation;
        let semaphore = Arc::new(tokio::sync::Semaphore::new(1));
        let permit = Arc::new(Arc::clone(&semaphore).try_acquire_owned().unwrap());
        let request = RequestGuard::new(permit, Arc::clone(metrics));
        (reservation, request, scheduler, semaphore, id)
    }
    #[tokio::test]
    async fn forwards_exact_bytes_and_releases_on_eof() {
        let metrics = Arc::new(RouterMetrics::default());
        let (reservation, request, scheduler, admission, id) = ownership(&metrics);
        let body = CommittedBody::new(
            Frame::data(Bytes::from_static(b"head")),
            Full::new(Bytes::from_static(b"tail")),
            reservation,
            request,
            Duration::from_secs(1),
            Instant::now() + Duration::from_secs(10),
            false,
            false,
            Arc::clone(&metrics),
        );
        assert_eq!(body.size_hint().exact(), Some(8));
        assert_eq!(body.collect().await.unwrap().to_bytes(), "headtail");
        assert_eq!(scheduler.status(&id)["outstanding"], 0);
        assert_eq!(scheduler.status(&id)["reserved_prefill_tokens"], 0);
        assert_eq!(scheduler.status(&id)["reserved_output_tokens"], 0);
        assert_eq!(admission.available_permits(), 1);
        assert_eq!(metrics.completed.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
    }
    #[tokio::test]
    async fn generated_output_releases_only_prefill_before_drop() {
        let metrics = Arc::new(RouterMetrics::default());
        let (reservation, request, scheduler, admission, id) = ownership(&metrics);
        let prefix = Bytes::from_static(b"data: {\"choices\":[{\"text\":");
        let suffix = Bytes::from_static(b"\"hello\"}]}\n\n");
        let stream =
            futures_util::stream::iter([Ok::<_, std::io::Error>(Frame::data(suffix.clone()))]);
        let mut body = CommittedBody::new(
            Frame::data(prefix.clone()),
            StreamBody::new(stream),
            reservation,
            request,
            Duration::from_secs(10),
            Instant::now() + Duration::from_secs(20),
            false,
            true,
            metrics,
        );
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            prefix
        );
        assert_eq!(scheduler.status(&id)["reserved_prefill_tokens"], 9);
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            suffix
        );
        let load = scheduler.status(&id);
        assert_eq!(load["reserved_prefill_tokens"], 0);
        assert_eq!(load["reserved_output_tokens"], 12);
        assert_eq!(load["decoding_requests"], 1);
        assert_eq!(load["outstanding"], 1);
        assert_eq!(admission.available_permits(), 0);
        drop(body);
        assert_eq!(scheduler.status(&id)["decoding_requests"], 0);
        assert_eq!(scheduler.status(&id)["reserved_output_tokens"], 0);
    }

    #[tokio::test]
    async fn dropping_a_stream_releases_load_and_admission() {
        let metrics = Arc::new(RouterMetrics::default());
        let (reservation, request, scheduler, admission, id) = ownership(&metrics);
        let body = CommittedBody::new(
            Frame::data(Bytes::from_static(b"first")),
            Full::new(Bytes::from_static(b"tail")),
            reservation,
            request,
            Duration::from_secs(1),
            Instant::now() + Duration::from_secs(10),
            false,
            false,
            Arc::clone(&metrics),
        );
        drop(body);
        assert_eq!(scheduler.status(&id)["outstanding"], 0);
        assert_eq!(scheduler.status(&id)["reserved_prefill_tokens"], 0);
        assert_eq!(scheduler.status(&id)["reserved_output_tokens"], 0);
        assert_eq!(admission.available_permits(), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
    }
    #[tokio::test(start_paused = true)]
    async fn idle_and_total_deadlines_fail_the_stream_and_release_load() {
        for (idle, total) in [(1, 10), (10, 1)] {
            let metrics = Arc::new(RouterMetrics::default());
            let (reservation, request, scheduler, admission, id) = ownership(&metrics);
            let pending = futures_util::stream::pending::<Result<Frame<Bytes>, std::io::Error>>();
            let mut body = CommittedBody::new(
                Frame::data(Bytes::from_static(b"first")),
                StreamBody::new(pending),
                reservation,
                request,
                Duration::from_secs(idle),
                Instant::now() + Duration::from_secs(total),
                false,
                false,
                Arc::clone(&metrics),
            );
            assert!(body.frame().await.unwrap().is_ok());
            tokio::time::advance(Duration::from_secs(2)).await;
            assert_eq!(
                body.frame().await.unwrap().unwrap_err().kind(),
                std::io::ErrorKind::TimedOut
            );
            assert!(body.frame().await.is_none());
            assert_eq!(scheduler.status(&id)["outstanding"], 0);
            assert_eq!(scheduler.status(&id)["reserved_prefill_tokens"], 0);
            assert_eq!(scheduler.status(&id)["reserved_output_tokens"], 0);
            assert_eq!(admission.available_permits(), 1);
            assert_eq!(metrics.failures.load(Ordering::Relaxed), 1);
        }
    }
    #[tokio::test]
    async fn an_upstream_error_after_first_bytes_is_propagated() {
        let metrics = Arc::new(RouterMetrics::default());
        let (reservation, request, scheduler, admission, id) = ownership(&metrics);
        let stream = futures_util::stream::iter([Err::<Frame<Bytes>, _>(std::io::Error::other(
            "broken body",
        ))]);
        let mut body = CommittedBody::new(
            Frame::data(Bytes::from_static(b"first")),
            StreamBody::new(stream),
            reservation,
            request,
            Duration::from_secs(1),
            Instant::now() + Duration::from_secs(10),
            false,
            false,
            Arc::clone(&metrics),
        );
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            "first"
        );
        assert!(body.frame().await.unwrap().is_err());
        assert_eq!(scheduler.status(&id)["outstanding"], 0);
        assert_eq!(scheduler.status(&id)["reserved_prefill_tokens"], 0);
        assert_eq!(scheduler.status(&id)["reserved_output_tokens"], 0);
        assert_eq!(admission.available_permits(), 1);
        assert_eq!(metrics.stream_errors.load(Ordering::Relaxed), 1);
    }
}
