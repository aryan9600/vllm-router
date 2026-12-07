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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlacementError {
    NoEligibleWorker,
    PrefillBudgetExhausted,
    UnknownPrefill,
}

struct Candidate {
    endpoint: EndpointView,
    matched_tokens: usize,
    pressure: usize,
    local_prefill: Option<usize>,
    work: AttemptWork,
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

    /// Calculate the per-worker charge using the same snapshot and match that will be reserved.
    /// With an explicit budget, unknown prompt lengths cannot safely spend a reservation.
    fn candidates(
        &self,
        endpoints: Vec<EndpointView>,
        loads: &HashMap<EndpointId, Load>,
        request: &RequestWork,
        engine: &HashMap<EndpointId, usize>,
    ) -> Result<Vec<Candidate>, PlacementError> {
        let limit = self.config.max_prefill_tokens_per_worker;
        let load_aware = self.config.policy == RoutingPolicy::LoadAware;
        let matches = if load_aware && let Some(prompt) = &request.prompt {
            let start = Instant::now();
            let lengths = self
                .residency
                .confirmed_prefix_lengths(&prompt.keys, &endpoints);
            self.metrics.index_walk.observe(start.elapsed());
            lengths
        } else {
            vec![0; endpoints.len()]
        };
        let mut candidates = Vec::with_capacity(endpoints.len());
        for (endpoint, blocks) in endpoints.into_iter().zip(matches) {
            let id = endpoint.endpoint().id();
            let load = loads.get(id);
            let prefill = load.map_or(0, |l| l.reserved_prefill);
            let matched_tokens = blocks * self.residency.block_size();
            let work = request.estimate(matched_tokens);
            if let Some(limit) = limit {
                let charge = work.prefill.ok_or(PlacementError::UnknownPrefill)?;
                if charge > limit.get().saturating_sub(prefill) {
                    continue;
                }
            }
            let outstanding = load.map_or(0, |l| l.outstanding);
            let pressure = if load_aware {
                outstanding.max(engine.get(id).copied().unwrap_or(0))
            } else {
                outstanding
            };
            let complete = pressure == outstanding && load.is_none_or(|l| l.unknown_prefill == 0);
            candidates.push(Candidate {
                endpoint,
                work,
                pressure,
                matched_tokens,
                local_prefill: complete.then_some(prefill),
            });
        }
        if candidates.is_empty() {
            return Err(PlacementError::PrefillBudgetExhausted);
        }
        Ok(candidates)
    }

    /// Capacity filtering, ranking and charging share a lock. A retry excludes earlier endpoints
    /// and evaluates fresh worker reservations before charging its next attempt.
    pub(crate) fn select(
        &self,
        snapshot: &EndpointSnapshot,
        request: &RequestWork,
        request_counts: &HashMap<EndpointId, usize>,
        excluded: &[EndpointId],
    ) -> Result<Selection, PlacementError> {
        let mut endpoints: Vec<_> = snapshot
            .healthy()
            .iter()
            .filter(|e| {
                !excluded.contains(e.endpoint().id())
                    && self.residency.compatible(e.endpoint().id())
            })
            .cloned()
            .collect();
        let count = endpoints.len();
        if count == 0 {
            return Err(PlacementError::NoEligibleWorker);
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        endpoints.rotate_left(state.cursor % count);
        let mut candidates = self.candidates(endpoints, &state.loads, request, request_counts)?;
        state.cursor = state.cursor.wrapping_add(1);
        if self.config.policy == RoutingPolicy::LoadAware {
            let count = candidates.len();
            let minimum = candidates
                .iter()
                .map(|c| c.pressure)
                .min()
                .expect("eligible worker");
            candidates.retain(|c| c.pressure <= minimum.saturating_add(self.config.load_slack));
            if candidates.len() < count {
                self.metrics
                    .load_filtered_routes
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        // Compare locality first, then pressure. Only break remaining ties by prefill when
        // every tied worker's known reservations account for its reconciled request count.
        let best = candidates
            .iter()
            .map(|c| (std::cmp::Reverse(c.matched_tokens), c.pressure))
            .min()
            .expect("eligible worker");
        candidates.retain(|c| (std::cmp::Reverse(c.matched_tokens), c.pressure) == best);
        if self.config.policy == RoutingPolicy::LoadAware
            && candidates.iter().all(|c| c.local_prefill.is_some())
        {
            candidates.sort_by_key(|c| c.local_prefill);
        }
        let Candidate {
            endpoint,
            work,
            matched_tokens,
            ..
        } = candidates.remove(0);
        let reason = if matched_tokens > 0 {
            self.metrics
                .cache_affinity_routes
                .fetch_add(1, Ordering::Relaxed);
            "cache_affinity"
        } else {
            self.metrics.fallback_routes.fetch_add(1, Ordering::Relaxed);
            "least_outstanding"
        };
        let id = endpoint.endpoint().id().clone();
        let load = state.loads.entry(id.clone()).or_default();
        load.reserved_prefill += work.prefill.unwrap_or(0);
        load.reserved_output += u64::from(work.output.unwrap_or(0));
        load.unknown_prefill += usize::from(work.prefill.is_none());
        load.unknown_output += usize::from(work.output.is_none());
        load.outstanding += 1;
        load.selected += 1;
        Ok(Selection {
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
                    ..RoutingConfig::default()
                },
                Arc::new(ConfirmedResidencyIndex::new(&namespace)),
                Arc::new(RouterMetrics::default()),
            ),
            snapshot,
        )
    }
    /// Replay the captured three-block store on B and derive keys from the same token IDs.
    fn warm_prefix(scheduler: &mut Scheduler, snapshot: &EndpointSnapshot) -> work::Prompt {
        use crate::state::{EventConsumer, EventEnvelope, RouterKeyDeriver};
        let corpus = pcr_kv_events::EventCorpus::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../corpus/vllm-metal-qwen2.5-0.5b-instruct/wire-corpus.yaml"),
        )
        .unwrap();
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
        work::Prompt {
            tokens: tokens.len(),
            keys,
        }
    }

    #[test]
    fn real_corpus_affinity_yields_to_load_guard() {
        for slack in [0, 1] {
            let (mut scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, slack);
            let warm = snapshot.healthy()[1].endpoint().id().clone();
            let mut prompt = warm_prefix(&mut scheduler, &snapshot);
            prompt.tokens += 3;
            let request = RequestWork {
                prompt: Some(prompt),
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
                .is_err()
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

    fn cold_request(tokens: usize) -> RequestWork {
        RequestWork {
            prompt: Some(work::Prompt {
                tokens,
                keys: Vec::new(),
            }),
            output_budget: None,
        }
    }

    #[test]
    fn budget_spills_from_warm_worker_and_decode_reopens_it() {
        let (mut scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, 2);
        scheduler.config.max_prefill_tokens_per_worker = std::num::NonZeroUsize::new(192);
        let mut prompt = warm_prefix(&mut scheduler, &snapshot);
        assert_eq!(prompt.tokens, 48);
        prompt.tokens += 48;
        let request = RequestWork {
            prompt: Some(prompt),
            output_budget: Some(32),
        };
        let a = snapshot.healthy()[0].endpoint().id();
        let b = snapshot.healthy()[1].endpoint().id();
        let counts = HashMap::new();
        let on = |request: &RequestWork, exclude: &EndpointId| {
            scheduler.select(&snapshot, request, &counts, std::slice::from_ref(exclude))
        };

        let _a1 = on(&cold_request(48), b).unwrap();
        let mut b1 = on(&cold_request(96), a).unwrap();
        let _b2 = on(&cold_request(72), a).unwrap();
        // A needs 96 and has 144 free. Warm B needs 48 but has only 24 free.
        let spill = scheduler.select(&snapshot, &request, &counts, &[]).unwrap();
        assert_eq!(spill.endpoint.endpoint().id(), a);
        assert_eq!(spill.reservation.work.prefill, Some(96));
        assert_eq!(scheduler.status(b)["reserved_prefill_tokens"], 168);
        assert!(matches!(
            on(&request, a),
            Err(PlacementError::PrefillBudgetExhausted)
        ));

        b1.reservation.mark_decode_started();
        let warm = scheduler.select(&snapshot, &request, &counts, &[]).unwrap();
        assert_eq!(warm.endpoint.endpoint().id(), b);
        assert_eq!(warm.matched_tokens, 48);
        assert_eq!(scheduler.status(b)["reserved_prefill_tokens"], 120);
        assert_eq!(scheduler.status(b)["outstanding"], 3);
    }

    #[test]
    fn full_match_can_fit_at_capacity_only_under_cache_aware_policy() {
        for policy in [RoutingPolicy::LoadAware, RoutingPolicy::LeastOutstanding] {
            let (mut scheduler, snapshot) = scheduler(policy, 0);
            scheduler.config.max_prefill_tokens_per_worker = std::num::NonZeroUsize::new(48);
            let prompt = warm_prefix(&mut scheduler, &snapshot);
            let request = RequestWork {
                prompt: Some(prompt),
                output_budget: None,
            };
            let exclude = std::slice::from_ref(snapshot.healthy()[0].endpoint().id());
            let counts = HashMap::new();
            let _active = scheduler
                .select(&snapshot, &cold_request(48), &counts, exclude)
                .unwrap();
            let next = scheduler.select(&snapshot, &request, &counts, exclude);
            match policy {
                RoutingPolicy::LoadAware => {
                    assert_eq!(next.unwrap().reservation.work.prefill, Some(0));
                }
                RoutingPolicy::LeastOutstanding => {
                    assert!(matches!(next, Err(PlacementError::PrefillBudgetExhausted)));
                }
            }
        }
    }

    #[test]
    fn concurrent_attempts_cannot_claim_the_same_capacity() {
        let (mut scheduler, snapshot) = scheduler(RoutingPolicy::LoadAware, 0);
        scheduler.config.max_prefill_tokens_per_worker = std::num::NonZeroUsize::new(4096);
        let b = std::slice::from_ref(snapshot.healthy()[1].endpoint().id());
        let counts = HashMap::new();
        let start = std::sync::Barrier::new(8);
        let select = || {
            start.wait();
            scheduler.select(&snapshot, &cold_request(1024), &counts, b)
        };
        // Hold every successful reservation until all eight placements have returned.
        let results = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8).map(|_| scope.spawn(select)).collect();
            threads
                .into_iter()
                .map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        let a = snapshot.healthy()[0].endpoint().id();
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 4);
        assert!(
            results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| *e == PlacementError::PrefillBudgetExhausted)
        );
        assert_eq!(scheduler.status(a)["reserved_prefill_tokens"], 4096);

        // Even though A is the engine's least-loaded worker, only B fits the next attempt.
        drop(results);
        let busy = scheduler
            .select(&snapshot, &cold_request(4096), &counts, b)
            .unwrap();
        let engine = HashMap::from([(b[0].clone(), 10)]);
        let spill = scheduler
            .select(&snapshot, &cold_request(1), &engine, &[])
            .unwrap();
        assert_eq!(spill.endpoint.endpoint().id(), &b[0]);
        drop((busy, spill));
        assert_eq!(scheduler.status(a)["reserved_prefill_tokens"], 0);
        assert!(matches!(
            scheduler.select(&snapshot, &RequestWork::default(), &counts, b),
            Err(PlacementError::UnknownPrefill)
        ));
        assert!(matches!(
            scheduler.select(&snapshot, &cold_request(4097), &counts, b),
            Err(PlacementError::PrefillBudgetExhausted)
        ));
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
