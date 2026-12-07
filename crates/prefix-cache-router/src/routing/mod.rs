//! Policy selection and immediate router-local outstanding-request accounting.

pub(crate) mod work;

use self::work::{AttemptWork, RequestWork};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{Value, json};

use crate::config::{RoutingConfig, RoutingPolicy};
use crate::endpoint::{EndpointId, EndpointSnapshot, EndpointView};
use crate::metrics::RouterMetrics;
use crate::state::ConfirmedResidencyIndex;

/// Local attempts charged to one worker. Token totals include only known estimates.
/// The unknown counters track how many active attempts are missing each estimate.
#[derive(Default)]
struct Load {
    outstanding: usize,
    decoding: usize,
    selected: u64,
    reserved_prefill: usize,
    reserved_output: u64,
    unknown_prefill: usize,
    unknown_output: usize,
}

#[derive(Default)]
struct SchedulingState {
    cursor: usize,
    loads: HashMap<EndpointId, Load>,
}

/// A reservation is owned by the attempt, then by the response body until EOF or drop.
pub(crate) struct Reservation {
    state: Arc<Mutex<SchedulingState>>,
    endpoint: EndpointId,
    pub(crate) work: AttemptWork,
    decode_started: bool,
}

impl Load {
    fn release_prefill(&mut self, work: AttemptWork) {
        self.reserved_prefill -= work.prefill.unwrap_or(0);
        self.unknown_prefill -= usize::from(work.prefill.is_none());
    }
}

impl Reservation {
    /// Keep the outstanding request and its output budget charged throughout decode.
    pub(crate) fn mark_decode_started(&mut self) {
        if !self.decode_started {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let load = state
                .loads
                .get_mut(&self.endpoint)
                .expect("reserved endpoint");
            load.release_prefill(self.work);
            load.decoding += 1;
            self.decode_started = true;
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let load = state
            .loads
            .get_mut(&self.endpoint)
            .expect("reserved endpoint");
        load.outstanding -= 1;
        if self.decode_started {
            load.decoding -= 1;
        } else {
            load.release_prefill(self.work);
        }
        load.reserved_output -= u64::from(self.work.output.unwrap_or(0));
        load.unknown_output -= usize::from(self.work.output.is_none());
    }
}

/// The worker chosen for one attempt and the reservation charged before returning to the proxy.
pub(crate) struct Selection {
    pub(crate) endpoint: EndpointView,
    pub(crate) reservation: Reservation,
    pub(crate) matched_tokens: usize,
    pub(crate) reason: &'static str,
}

/// Chooses a worker for each upstream attempt and accounts for its outstanding work.
pub(crate) struct Scheduler {
    config: RoutingConfig,
    residency: Arc<ConfirmedResidencyIndex>,
    state: Arc<Mutex<SchedulingState>>,
    metrics: Arc<RouterMetrics>,
}

impl Scheduler {
    pub(crate) fn new(
        config: RoutingConfig,
        residency: Arc<ConfirmedResidencyIndex>,
        metrics: Arc<RouterMetrics>,
    ) -> Self {
        Self {
            config,
            residency,
            state: Arc::new(Mutex::new(SchedulingState::default())),
            metrics,
        }
    }

    /// Returns a reserved worker from the healthy snapshot, or `None` when none are eligible.
    /// Retries supply the IDs already tried. Holding the scheduling lock through the increment
    /// lets the next selector see this attempt even before the worker receives the request.
    pub(crate) fn select(
        &self,
        snapshot: &EndpointSnapshot,
        request: &RequestWork,
        request_counts: &HashMap<EndpointId, usize>,
        excluded: &[EndpointId],
    ) -> Option<Selection> {
        let mut candidates: Vec<_> = snapshot
            .healthy()
            .iter()
            .filter(|e| {
                !excluded.contains(e.endpoint().id())
                    && self.residency.compatible(e.endpoint().id())
            })
            .cloned()
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = candidates.len();
        // The filters retain candidate order. Rotation decides ties that survive every comparison.
        candidates.rotate_left(state.cursor % count);
        state.cursor = state.cursor.wrapping_add(1);
        let pressure = |e: &EndpointView| {
            let id = e.endpoint().id();
            let local = state.loads.get(id).map_or(0, |load| load.outstanding);
            if self.config.policy == RoutingPolicy::LoadAware {
                // A dispatched request can appear in both counts by the time the scrape arrives.
                local.max(request_counts.get(id).copied().unwrap_or(0))
            } else {
                local
            }
        };
        let mut matched_blocks = 0;
        if self.config.policy == RoutingPolicy::LoadAware {
            let minimum = candidates.iter().map(&pressure).min()?;
            candidates.retain(|e| pressure(e) <= minimum.saturating_add(self.config.load_slack));
            if candidates.len() < count {
                self.metrics
                    .load_filtered_routes
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Some(prompt) = &request.prompt {
                let start = Instant::now();
                let matches = self
                    .residency
                    .confirmed_prefix_lengths(&prompt.keys, &candidates);
                self.metrics.index_walk.observe(start.elapsed());
                matched_blocks = matches.iter().copied().max().unwrap_or_default();
                candidates = candidates
                    .into_iter()
                    .zip(matches)
                    .filter_map(|(e, blocks)| (blocks == matched_blocks).then_some(e))
                    .collect();
            }
        }
        let minimum = candidates.iter().map(&pressure).min()?;
        candidates.retain(|e| pressure(e) == minimum);
        // An unknown prompt or an engine count above the local count leaves some prefill
        // unaccounted for. Comparing those totals could favor the least understood worker.
        let compare_prefill = self.config.policy == RoutingPolicy::LoadAware
            && candidates.iter().all(|e| {
                let load = state.loads.get(e.endpoint().id());
                load.is_none_or(|l| l.unknown_prefill == 0)
                    && pressure(e) == load.map_or(0, |l| l.outstanding)
            });
        if compare_prefill {
            candidates.sort_by_key(|e| {
                state
                    .loads
                    .get(e.endpoint().id())
                    .map_or(0, |l| l.reserved_prefill)
            });
        }
        let reason = if matched_blocks > 0 {
            self.metrics
                .cache_affinity_routes
                .fetch_add(1, Ordering::Relaxed);
            "cache_affinity"
        } else {
            self.metrics.fallback_routes.fetch_add(1, Ordering::Relaxed);
            "least_outstanding"
        };
        let endpoint = candidates.remove(0);
        let id = endpoint.endpoint().id().clone();
        let load = state.loads.entry(id.clone()).or_default();
        let matched_tokens = matched_blocks * self.residency.block_size();
        let work = request.estimate(matched_tokens);
        load.reserved_prefill += work.prefill.unwrap_or(0);
        load.reserved_output += u64::from(work.output.unwrap_or(0));
        load.unknown_prefill += usize::from(work.prefill.is_none());
        load.unknown_output += usize::from(work.output.is_none());
        load.outstanding += 1;
        load.selected += 1;
        Some(Selection {
            endpoint,
            reservation: Reservation {
                state: Arc::clone(&self.state),
                endpoint: id,
                decode_started: false,
                work,
            },
            matched_tokens,
            reason,
        })
    }

    pub(crate) fn status(&self, id: &EndpointId) -> Value {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let empty = Load::default();
        let load = state.loads.get(id).unwrap_or(&empty);
        json!({"outstanding":load.outstanding,"decoding_requests":load.decoding,"selected":load.selected,
            "reserved_prefill_tokens":load.reserved_prefill,"reserved_output_tokens":load.reserved_output,
            "unknown_prefill_requests":load.unknown_prefill,"unknown_output_requests":load.unknown_output})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CacheNamespaceConfig;
    use crate::endpoint::{Endpoint, EventState};

    fn scheduler(policy: RoutingPolicy, slack: usize) -> (Scheduler, EndpointSnapshot) {
        let namespace = CacheNamespaceConfig {
            model_revision: "test".into(),
            tokenizer_revision: "test".into(),
            tokenizer_path: "unused".into(),
            block_size: 2,
        };
        let snapshot = EndpointSnapshot::new(
            ["a", "b"]
                .iter()
                .map(|id| {
                    EndpointView::new(
                        Arc::new(Endpoint::new(
                            (*id).into(),
                            "http://localhost:8000".parse().unwrap(),
                            "/health".into(),
                            "unused".into(),
                            "unused".into(),
                            "test".into(),
                        )),
                        1,
                        EventState::Synchronized,
                    )
                })
                .collect(),
        );
        (
            Scheduler::new(
                RoutingConfig {
                    policy,
                    load_slack: slack,
                },
                Arc::new(ConfirmedResidencyIndex::new(&namespace)),
                Arc::new(RouterMetrics::default()),
            ),
            snapshot,
        )
    }
    #[test]
    fn real_corpus_affinity_yields_to_load_guard() {
        use crate::state::{EventConsumer, EventEnvelope, RouterKeyDeriver};
        let corpus = pcr_kv_events::EventCorpus::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../corpus/vllm-metal-qwen2.5-0.5b-instruct/wire-corpus.yaml"),
        )
        .unwrap();
        for slack in [0, 1] {
            let (mut scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, slack);
            let config = CacheNamespaceConfig {
                model_revision: "test".into(),
                tokenizer_revision: "test".into(),
                tokenizer_path: "unused".into(),
                block_size: 16,
            };
            scheduler.residency = Arc::new(ConfirmedResidencyIndex::new(&config));
            let warm = snapshot.healthy()[1].endpoint().id().clone();
            scheduler.residency.begin_epoch(&warm, 1);
            let frame = corpus.frames[0].decode().unwrap();
            let batch = pcr_kv_events::decode_event_batch(&frame.payload).unwrap();
            let tokens: Vec<_> = batch
                .events
                .iter()
                .filter_map(|event| match event {
                    pcr_kv_events::CacheEvent::BlockStored(stored) => Some(
                        stored
                            .blocks
                            .iter()
                            .flat_map(|b| b.token_ids.iter().map(|t| t.get())),
                    ),
                    _ => None,
                })
                .flatten()
                .collect();
            scheduler.residency.apply(EventEnvelope {
                endpoint: warm.clone(),
                epoch: 1,
                sequence: frame.sequence,
                received_at: Instant::now(),
                batch,
            });
            let keys = RouterKeyDeriver::new(&config).request_keys(&tokens, 16);
            let request = RequestWork {
                prompt: Some(work::Prompt {
                    tokens: tokens.len() + 3,
                    keys,
                }),
                output_budget: Some(64),
            };
            let first = scheduler
                .select(&snapshot, &request, &HashMap::new(), &[])
                .unwrap();
            assert_eq!(first.reservation.work.prefill, Some(3));
            assert_eq!(scheduler.status(&warm)["reserved_output_tokens"], 64);
            assert_eq!(first.endpoint.endpoint().id(), &warm);
            assert_eq!(first.matched_tokens, 48);
            let second = scheduler
                .select(&snapshot, &request, &HashMap::new(), &[])
                .unwrap();
            assert_eq!(
                second.reservation.work.prefill,
                Some(if slack == 0 { 51 } else { 3 })
            );
            drop(first);
            assert_eq!(
                scheduler.status(&warm)["reserved_output_tokens"],
                if slack == 0 { 0 } else { 64 }
            );
            assert_eq!(
                second.endpoint.endpoint().id().as_str(),
                if slack == 0 { "a" } else { "b" }
            );
        }
    }

    #[test]
    fn reservations_change_selection_and_drop_releases_load() {
        let (scheduler, snapshot) = scheduler(RoutingPolicy::LeastOutstanding, 0);
        let first = scheduler
            .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
            .unwrap();
        assert_eq!(first.endpoint.endpoint().id().as_str(), "a");
        let second = scheduler
            .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
            .unwrap();
        assert_eq!(second.endpoint.endpoint().id().as_str(), "b");
        drop(first);
        assert_eq!(
            scheduler.status(snapshot.healthy()[0].endpoint().id())["outstanding"],
            0
        );
        let third = scheduler
            .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
            .unwrap();
        assert_eq!(third.endpoint.endpoint().id().as_str(), "a");
        drop((second, third));
    }
    #[test]
    fn load_filter_keeps_at_least_one_candidate_and_retries_exclude_previous() {
        let (scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, 0);
        let first = scheduler
            .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
            .unwrap();
        for _ in 0..10 {
            let next = scheduler
                .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
                .unwrap();
            assert_eq!(next.endpoint.endpoint().id().as_str(), "b");
        }
        let ids: Vec<_> = snapshot
            .healthy()
            .iter()
            .map(|e| e.endpoint().id().clone())
            .collect();
        assert!(
            scheduler
                .select(&snapshot, &RequestWork::default(), &HashMap::new(), &ids)
                .is_none()
        );
        assert_eq!(
            scheduler
                .select(
                    &snapshot,
                    &RequestWork::default(),
                    &HashMap::new(),
                    &ids[..1]
                )
                .unwrap()
                .endpoint
                .endpoint()
                .id()
                .as_str(),
            "b"
        );
        drop(first);
    }
    #[test]
    fn reconciles_overlapping_counts_and_breaks_pressure_ties_using_prefill() {
        let (scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, 0);
        let a = snapshot.healthy()[0].endpoint().id().clone();
        let b = snapshot.healthy()[1].endpoint().id().clone();
        let request = |tokens| RequestWork {
            prompt: Some(work::Prompt {
                tokens,
                keys: vec![],
            }),
            output_budget: None,
        };
        let local = HashMap::new();
        let long = scheduler
            .select(&snapshot, &request(900), &local, &[])
            .unwrap();
        let short = scheduler
            .select(&snapshot, &request(9), &local, &[])
            .unwrap();
        assert_eq!(long.endpoint.endpoint().id(), &a);
        assert_eq!(short.endpoint.endpoint().id(), &b);
        // Both have one local request. The engine also sees B's request.
        // Adding the counts would incorrectly send the next attempt to A.
        let overlapping = HashMap::from([(b.clone(), 1)]);
        let next = scheduler
            .select(&snapshot, &request(15), &overlapping, &[])
            .unwrap();
        assert_eq!(next.endpoint.endpoint().id(), &b);
        assert_eq!(scheduler.status(&b)["unknown_output_requests"], 2);
        drop(next);
        let external = HashMap::from([(b, 3)]);
        let next = scheduler
            .select(&snapshot, &request(15), &external, &[])
            .unwrap();
        assert_eq!(next.endpoint.endpoint().id(), &a);
    }

    #[test]
    fn cold_fallback_uses_load_even_within_slack() {
        let (scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, 10);
        let first = scheduler
            .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
            .unwrap();
        assert_eq!(first.endpoint.endpoint().id().as_str(), "a");
        for _ in 0..8 {
            let next = scheduler
                .select(&snapshot, &RequestWork::default(), &HashMap::new(), &[])
                .unwrap();
            assert_eq!(next.endpoint.endpoint().id().as_str(), "b");
            assert_eq!(next.reason, "least_outstanding");
            assert_eq!(next.matched_tokens, 0);
        }
    }
}
