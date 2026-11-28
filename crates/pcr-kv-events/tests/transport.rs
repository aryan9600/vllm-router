//! Socket-level tests for retained history and bounded live-publication loss.

use std::time::Duration;

use pcr_kv_events::{EventServer, EventServerConfig, ReplayClient, ReplayItem};
use tokio::time::timeout;

async fn server(buffer_steps: usize, high_water_mark: usize) -> EventServer {
    EventServer::start(EventServerConfig {
        publish_endpoint: "tcp://127.0.0.1:0".into(),
        replay_endpoint: "tcp://127.0.0.1:0".into(),
        topic: "test".into(),
        buffer_steps,
        high_water_mark,
    })
    .await
    .unwrap()
}

async fn replay(client: &mut ReplayClient, start: u64) -> Vec<(u64, Vec<u8>)> {
    timeout(Duration::from_secs(5), async {
        client.request(start).await.unwrap();
        let mut result = Vec::new();
        while let ReplayItem::Event(frame) = client.receive().await.unwrap() {
            assert_eq!(frame.topic.as_ref(), b"test");
            result.push((frame.sequence, frame.payload.into_vec()));
        }
        result
    })
    .await
    .expect("replay deadline")
}

#[tokio::test]
async fn dropped_live_frames_remain_byte_identical_in_bounded_replay_history() {
    let server = server(2, 8).await;
    let handle = server.handle();
    let mut client = ReplayClient::connect(server.replay_endpoint())
        .await
        .unwrap();
    handle.drop_next(3);
    for payload in [vec![0x91, 0], vec![0x91, 1], vec![0x91, 2]] {
        handle.publish_payload(payload).await.unwrap();
    }
    assert_eq!(handle.dropped_publications(), 3);
    assert_eq!(handle.next_sequence(), 3);
    assert_eq!(
        replay(&mut client, 0).await,
        [(1, vec![0x91, 1]), (2, vec![0x91, 2])]
    );
    handle.clear_replay_history().await;
    assert!(replay(&mut client, 0).await.is_empty());
    assert_eq!(handle.next_sequence(), 3);
    handle.restart_epoch().await;
    handle.publish_payload(vec![0x90]).await.unwrap();
    assert_eq!(replay(&mut client, 0).await, [(0, vec![0x90])]);
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn a_full_live_queue_drops_without_blocking_and_preserves_replay() {
    let server = server(8, 1).await;
    let handle = server.handle();
    // These uncontended operations complete without yielding on the single-thread runtime, so
    // the publisher cannot drain the one-slot queue before the second and third submissions.
    for byte in 0..3 {
        handle.publish_payload(vec![byte]).await.unwrap();
    }
    assert_eq!(handle.dropped_publications(), 2);
    assert_eq!(handle.next_sequence(), 3);
    let mut client = ReplayClient::connect(server.replay_endpoint())
        .await
        .unwrap();
    assert_eq!(
        replay(&mut client, 0).await,
        [(0, vec![0]), (1, vec![1]), (2, vec![2])]
    );
    server.shutdown().await.unwrap();
}
