//! Cache-aware endpoint ordering with a round-robin cold path.
//!
//! [`CacheAwareSelector`] starts with round-robin order, then moves endpoints with longer confirmed
//! prefixes ahead while preserving that order for ties and requests without reusable blocks.

use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::endpoint::{EndpointSnapshot, EndpointView};
use crate::state::{BlockKey, ConfirmedResidencyIndex};

/// Ordered candidates and the best confirmed prefix found for the request.
pub(crate) struct CandidateOrder {
    /// Healthy endpoints in request-attempt order.
    candidates: Vec<EndpointView>,
    /// Complete blocks confirmed on the first candidate.
    matched_blocks: usize,
}

impl CandidateOrder {
    /// Returns the ordered candidates.
    pub(crate) fn into_candidates(self) -> Vec<EndpointView> {
        self.candidates
    }

    /// Returns the best confirmed prefix length in complete blocks.
    pub(crate) const fn matched_blocks(&self) -> usize {
        self.matched_blocks
    }
}

/// Prefix-affinity selection backed by event-confirmed residency.
pub(crate) struct CacheAwareSelector {
    /// Cold-path and equal-prefix endpoint order.
    fallback: RoundRobin,
    /// Shared confirmed-residency reader.
    residency: Arc<ConfirmedResidencyIndex>,
}

impl CacheAwareSelector {
    /// Creates a selector over the shared event-consumer state.
    pub(crate) fn new(residency: Arc<ConfirmedResidencyIndex>) -> Self {
        Self {
            fallback: RoundRobin::default(),
            residency,
        }
    }

    /// Orders healthy endpoints by confirmed prefix length and round-robin ties.
    pub(crate) fn candidates(
        &self,
        snapshot: &EndpointSnapshot,
        keys: Option<&[BlockKey]>,
    ) -> CandidateOrder {
        let mut candidates = self.fallback.candidates(snapshot);
        let Some(keys) = keys.filter(|keys| !keys.is_empty()) else {
            return CandidateOrder {
                candidates,
                matched_blocks: 0,
            };
        };
        let matches = self.residency.confirmed_prefix_lengths(keys, &candidates);
        let matched_blocks = matches.iter().copied().max().unwrap_or(0);
        if matched_blocks == 0 {
            return CandidateOrder {
                candidates,
                matched_blocks,
            };
        }
        let mut scored = candidates.drain(..).zip(matches).collect::<Vec<_>>();
        scored.sort_by_key(|(_, blocks)| Reverse(*blocks));
        CandidateOrder {
            candidates: scored.into_iter().map(|(candidate, _)| candidate).collect(),
            matched_blocks,
        }
    }
}

/// Lock-free fallback selection with rotated retry order.
#[derive(Debug, Default)]
pub(crate) struct RoundRobin {
    /// Monotonic request position used to rotate endpoint order.
    next: AtomicUsize,
}

impl RoundRobin {
    /// Returns cold-path candidates in attempt order.
    pub(crate) fn candidates(&self, snapshot: &EndpointSnapshot) -> Vec<EndpointView> {
        let endpoints = snapshot.healthy();
        if endpoints.is_empty() {
            return Vec::new();
        }
        let start = self.next.fetch_add(1, Ordering::Relaxed) % endpoints.len();
        (0..endpoints.len())
            .map(|offset| endpoints[(start + offset) % endpoints.len()].clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use pcr_kv_events::{
        CacheEvent, CacheMedium, EngineBlockHash, EventBatch, GroupId, StoredBlock,
        StoredBlockBatch, TokenId,
    };

    use super::*;
    use crate::config::RouterConfig;
    use crate::state::{EventConsumer, EventEnvelope, RouterKeyDeriver};

    #[test]
    fn rotates_cold_path_candidates() {
        let config = RouterConfig::parse(
            r"
listen: 127.0.0.1:3000
health: { interval: 1s, timeout: 1s, failure_threshold: 1 }
retry: { max_attempts: 2 }
state: { replay_timeout: 2s, replay_max_events: 8, reconnect_delay: 10ms,
         metrics_interval: 1s, metrics_timeout: 100ms, reservation_ttl: 30s }
cache_namespace: { model_revision: test-model, tokenizer_revision: test-tokenizer,
                   tokenizer_path: /tmp/test-tokenizer.json, block_size: 16 }
endpoints:
  - { id: a, base_url: http://127.0.0.1:8001, kv_events: inproc://a,
      kv_replay: inproc://ar, kv_topic: test }
  - { id: b, base_url: http://127.0.0.1:8002, kv_events: inproc://b,
      kv_replay: inproc://br, kv_topic: test }
",
        )
        .expect("configuration must be valid");
        let snapshot = EndpointSnapshot::new(
            config
                .endpoints
                .into_iter()
                .map(Arc::new)
                .map(|endpoint| {
                    EndpointView::new(endpoint, 1, crate::endpoint::EventState::Synchronized)
                })
                .collect(),
        );
        let fallback = RoundRobin::default();

        assert_eq!(
            fallback.candidates(&snapshot)[0].endpoint().id().as_str(),
            "a"
        );
        assert_eq!(
            fallback.candidates(&snapshot)[0].endpoint().id().as_str(),
            "b"
        );
    }

    #[test]
    fn prefers_the_endpoint_with_the_longest_confirmed_prefix() {
        let config = RouterConfig::parse(
            r"
listen: 127.0.0.1:3000
health: { interval: 1s, timeout: 1s, failure_threshold: 1 }
retry: { max_attempts: 2 }
state: { replay_timeout: 2s, replay_max_events: 8, reconnect_delay: 10ms,
         metrics_interval: 1s, metrics_timeout: 100ms, reservation_ttl: 30s }
cache_namespace: { model_revision: test-model, tokenizer_revision: test-tokenizer,
                   tokenizer_path: /tmp/test-tokenizer.json, block_size: 2 }
endpoints:
  - { id: a, base_url: http://127.0.0.1:8001, kv_events: inproc://a,
      kv_replay: inproc://ar, kv_topic: test }
  - { id: b, base_url: http://127.0.0.1:8002, kv_events: inproc://b,
      kv_replay: inproc://br, kv_topic: test }
",
        )
        .expect("configuration must be valid");
        let endpoints = config
            .endpoints
            .iter()
            .cloned()
            .map(Arc::new)
            .collect::<Vec<_>>();
        let snapshot = EndpointSnapshot::new(
            endpoints
                .iter()
                .cloned()
                .map(|endpoint| {
                    EndpointView::new(endpoint, 1, crate::endpoint::EventState::Synchronized)
                })
                .collect(),
        );
        let residency = Arc::new(ConfirmedResidencyIndex::new(&config.cache_namespace));
        let warm = endpoints[1].id().clone();
        residency.begin_epoch(&warm, 1);
        residency.apply(EventEnvelope {
            endpoint: warm,
            epoch: 1,
            sequence: 0,
            received_at: Instant::now(),
            batch: EventBatch {
                timestamp: 1.0,
                events: vec![CacheEvent::BlockStored(StoredBlockBatch {
                    parent_hash: None,
                    blocks: vec![StoredBlock {
                        engine_hash: EngineBlockHash::Integer(10),
                        token_ids: vec![TokenId::new(1), TokenId::new(2)].into_boxed_slice(),
                        extra_key: None,
                    }]
                    .into_boxed_slice(),
                    block_size: 2,
                    lora_id: None,
                    lora_name: None,
                    medium: CacheMedium::Gpu,
                    group_id: GroupId::default(),
                    cache_spec: None,
                    locality: None,
                })]
                .into_boxed_slice(),
                data_parallel_rank: Some(0),
            },
        });
        let keys = RouterKeyDeriver::new(&config.cache_namespace).request_keys(&[1, 2], 2);
        let selector = CacheAwareSelector::new(residency);

        let order = selector.candidates(&snapshot, Some(&keys));

        assert_eq!(order.matched_blocks(), 1);
        assert_eq!(order.into_candidates()[0].endpoint().id().as_str(), "b");
    }
}
