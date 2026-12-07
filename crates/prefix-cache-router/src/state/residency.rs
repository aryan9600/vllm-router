//! Event-confirmed cache residency and engine-block lookup.
//!
//! [`ConfirmedResidencyIndex`] consumes validated event batches atomically. It translates opaque
//! engine hashes into stable router keys, maintains confirmed copy counts, and removes endpoint
//! state on cache clears or event-connection epoch changes.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use pcr_kv_events::{CacheEvent, EngineBlockHash, GroupId, RemovedBlockBatch, StoredBlockBatch};
use tracing::warn;

use super::key::{BlockKey, RouterKeyDeriver};
use super::{EventConsumer, EventEnvelope};
use crate::config::CacheNamespaceConfig;
use crate::endpoint::{EndpointId, EndpointView, EventState};

/// The engine-scoped identity of one published cache block.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct EngineBlockId {
    /// Endpoint that owns the engine hash.
    endpoint: EndpointId,
    /// Event-connection generation that owns the hash.
    epoch: u64,
    /// KV-cache group that owns the hash.
    group: GroupId,
    /// Opaque identity assigned by the engine.
    hash: EngineBlockHash,
}

/// Router identity and physical-copy count for one engine hash.
#[derive(Clone, Copy, Debug)]
struct EngineBlockRecord {
    /// Router key derived from the event token block.
    router_key: BlockKey,
    /// Number of resident copies reported for this engine hash.
    resident_copies: u32,
}

/// Confirmed copies of one router key on one endpoint.
#[derive(Clone, Copy, Debug)]
struct ConfirmedEndpointEntry {
    /// Event epoch that confirmed the copies.
    epoch: u64,
    /// Number of engine-hash copies that map to the router key.
    resident_copies: u32,
}

/// Mutable maps updated as one atomic event-consumer state.
#[derive(Default)]
struct ConfirmedResidencyState {
    /// Workers whose reported block width differs from the configured width in this epoch.
    incompatible: HashSet<EndpointId>,
    /// Per-worker counts of block-size mismatches and stores with an unknown parent, respectively.
    diagnostics: HashMap<EndpointId, (u64, u64)>,
    /// Current event epoch for each endpoint.
    active_epochs: HashMap<EndpointId, u64>,
    /// Sequence and receive time of the latest applied publication per endpoint.
    last_applied: HashMap<EndpointId, (u64, Instant)>,
    /// Engine blocks used for parent lookup and removals.
    engine_block_index: HashMap<EngineBlockId, EngineBlockRecord>,
    /// Router keys and their confirmed endpoint copies.
    confirmed: HashMap<BlockKey, HashMap<EndpointId, ConfirmedEndpointEntry>>,
    /// Router keys currently confirmed for each endpoint.
    reverse: HashMap<EndpointId, HashSet<BlockKey>>,
    /// Store events skipped because their parent engine block was unavailable.
    unknown_parent_events: u64,
    /// Blocks skipped because their extra key could not be encoded.
    key_derivation_failures: u64,
    /// Engine blocks that appeared with conflicting router keys.
    engine_block_conflicts: u64,
    /// Store events whose block size differs from router configuration.
    block_size_mismatches: u64,
}

/// Thread-safe consumer for event-confirmed cache residency.
///
/// One mutex makes each decoded event batch visible atomically. The transport layer only calls
/// the [`EventConsumer`] interface and does not access these maps directly.
pub(crate) struct ConfirmedResidencyIndex {
    /// Derives stable router keys from event token blocks.
    keys: RouterKeyDeriver,
    /// Cache block size required for request and event key agreement.
    block_size: u32,
    /// Confirmed residency, reverse cleanup, and engine-block maps.
    state: Mutex<ConfirmedResidencyState>,
}

impl ConfirmedResidencyIndex {
    /// Creates an empty confirmed index for one model and tokenizer namespace.
    pub(crate) fn new(config: &CacheNamespaceConfig) -> Self {
        Self {
            keys: RouterKeyDeriver::new(config),
            block_size: config.block_size,
            state: Mutex::new(ConfirmedResidencyState::default()),
        }
    }

    /// Acquires the state and keeps usable data if an earlier holder panicked.
    fn lock(&self) -> MutexGuard<'_, ConfirmedResidencyState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Applies one stored-block event in its published block order.
    fn apply_stored(
        &self,
        state: &mut ConfirmedResidencyState,
        endpoint: &EndpointId,
        epoch: u64,
        stored: StoredBlockBatch,
    ) {
        if stored.block_size != self.block_size {
            state.incompatible.insert(endpoint.clone());
            state.diagnostics.entry(endpoint.clone()).or_default().0 += 1;
            state.block_size_mismatches = state.block_size_mismatches.saturating_add(1);
            warn!(
                endpoint = endpoint.as_str(),
                epoch,
                expected = self.block_size,
                received = stored.block_size,
                "skipping cache blocks with a mismatched block size"
            );
            return;
        }
        // The current index supports local GPU, full-attention group zero, without adapters.
        if stored.group_id.get() != 0
            || stored.lora_id.is_some()
            || stored.lora_name.is_some()
            || stored.medium != pcr_kv_events::CacheMedium::Gpu
            || stored.locality.as_deref().is_some_and(|v| v != "LOCAL")
            || stored
                .cache_spec
                .as_ref()
                .is_some_and(|s| s.kind.as_ref() != "full_attention")
        {
            return;
        }
        let namespace = self.keys.namespace(
            stored.block_size,
            stored.lora_id,
            stored.lora_name.as_deref(),
        );
        // An incremental store names its predecessor by engine hash. Resolve it on this worker
        // and epoch so the first new key extends the same chain as the request-side keys.
        let mut parent = match stored.parent_hash {
            Some(parent_hash) => {
                let identity = EngineBlockId {
                    endpoint: endpoint.clone(),
                    epoch,
                    group: stored.group_id,
                    hash: parent_hash,
                };
                let Some(entry) = state.engine_block_index.get(&identity) else {
                    state.diagnostics.entry(endpoint.clone()).or_default().1 += 1;
                    state.unknown_parent_events = state.unknown_parent_events.saturating_add(1);
                    warn!(
                        endpoint = endpoint.as_str(),
                        epoch, "skipping cache blocks with an unknown parent engine block"
                    );
                    return;
                };
                Some(entry.router_key)
            }
            None => None,
        };

        for block in stored.blocks {
            let extra_key = match block.extra_key.as_ref().map(rmp_serde::to_vec).transpose() {
                Ok(extra_key) => extra_key,
                Err(error) => {
                    state.key_derivation_failures = state.key_derivation_failures.saturating_add(1);
                    warn!(
                        endpoint = endpoint.as_str(),
                        epoch,
                        %error,
                        "skipping cache blocks with an invalid extra key"
                    );
                    return;
                }
            };
            let router_key = RouterKeyDeriver::block_key(
                &namespace,
                parent,
                &block.token_ids,
                extra_key.as_deref(),
            );
            let identity = EngineBlockId {
                endpoint: endpoint.clone(),
                epoch,
                group: stored.group_id,
                hash: block.engine_hash,
            };
            if !record_engine_block(state, identity, router_key) {
                warn!(
                    endpoint = endpoint.as_str(),
                    epoch, "skipping a conflicting engine-block mapping"
                );
                return;
            }
            add_confirmed_copy(state, endpoint, epoch, router_key);
            parent = Some(router_key);
        }
    }

    /// Applies one removal event to engine-block and confirmed copy counts.
    fn apply_removed(
        state: &mut ConfirmedResidencyState,
        endpoint: &EndpointId,
        epoch: u64,
        removed: RemovedBlockBatch,
    ) {
        if removed.group_id.get() != 0
            || removed.medium != pcr_kv_events::CacheMedium::Gpu
            || removed.locality.as_deref().is_some_and(|v| v != "LOCAL")
        {
            return;
        }
        for hash in removed.engine_hashes {
            let identity = EngineBlockId {
                endpoint: endpoint.clone(),
                epoch,
                group: removed.group_id,
                hash,
            };
            let Some(entry) = state.engine_block_index.get_mut(&identity) else {
                continue;
            };
            let router_key = entry.router_key;
            if entry.resident_copies > 1 {
                entry.resident_copies -= 1;
            } else {
                state.engine_block_index.remove(&identity);
            }
            remove_confirmed_copy(state, endpoint, epoch, router_key);
        }
    }

    /// Returns contiguous confirmed-prefix lengths aligned with the candidate order.
    pub(crate) fn confirmed_prefix_lengths(
        &self,
        keys: &[BlockKey],
        candidates: &[EndpointView],
    ) -> Vec<usize> {
        let state = self.lock();
        candidates
            .iter()
            .map(|candidate| {
                if candidate.event_state() != EventState::Synchronized {
                    return 0;
                }
                keys.iter()
                    .take_while(|key| {
                        state.confirmed.get(key).is_some_and(|endpoints| {
                            endpoints
                                .get(candidate.endpoint().id())
                                .is_some_and(|entry| entry.epoch == candidate.epoch())
                        })
                    })
                    .count()
            })
            .collect()
    }

    pub(crate) fn block_size(&self) -> usize {
        self.block_size as usize
    }

    /// A width mismatch excludes this worker from placement until a new event epoch starts.
    pub(crate) fn compatible(&self, endpoint: &EndpointId) -> bool {
        !self.lock().incompatible.contains(endpoint)
    }

    /// Counts distinct keys currently mapped on this worker. Event age starts at local receipt.
    pub(crate) fn status(&self, endpoint: &EndpointId) -> serde_json::Value {
        let state = self.lock();
        let (mismatches, parents) = state.diagnostics.get(endpoint).copied().unwrap_or_default();
        serde_json::json!({
            "entries": state.reverse.get(endpoint).map_or(0, HashSet::len),
            "compatible": !state.incompatible.contains(endpoint),
            "block_size_mismatches": mismatches, "unknown_parent_events": parents,
            "last_sequence": state.last_applied.get(endpoint).map(|(seq, _)| *seq),
            "last_event_age_seconds": state.last_applied.get(endpoint).map(|(_, at)| at.elapsed().as_secs_f64()),
        })
    }

    /// Returns the active epoch for an endpoint.
    #[cfg(test)]
    fn active_epoch(&self, endpoint: &EndpointId) -> Option<u64> {
        self.lock().active_epochs.get(endpoint).copied()
    }

    /// Returns the router key associated with one engine hash.
    #[cfg(test)]
    fn router_key(
        &self,
        endpoint: &EndpointId,
        epoch: u64,
        group: GroupId,
        hash: EngineBlockHash,
    ) -> Option<BlockKey> {
        self.lock()
            .engine_block_index
            .get(&EngineBlockId {
                endpoint: endpoint.clone(),
                epoch,
                group,
                hash,
            })
            .map(|entry| entry.router_key)
    }

    /// Returns the number of confirmed copies for one key and endpoint.
    #[cfg(test)]
    fn confirmed_copies(&self, key: BlockKey, endpoint: &EndpointId) -> u32 {
        self.lock()
            .confirmed
            .get(&key)
            .and_then(|endpoints| endpoints.get(endpoint))
            .map_or(0, |entry| entry.resident_copies)
    }

    /// Returns the number of distinct confirmed keys for one endpoint.
    #[cfg(test)]
    fn confirmed_key_count(&self, endpoint: &EndpointId) -> usize {
        self.lock().reverse.get(endpoint).map_or(0, HashSet::len)
    }

    /// Returns the number of store events skipped for unknown parents.
    #[cfg(test)]
    fn unknown_parent_events(&self) -> u64 {
        self.lock().unknown_parent_events
    }
}

impl EventConsumer for ConfirmedResidencyIndex {
    /// Replaces all prior endpoint state with an empty generation.
    fn begin_epoch(&self, endpoint: &EndpointId, epoch: u64) {
        let mut state = self.lock();
        if state.active_epochs.get(endpoint) == Some(&epoch) {
            return;
        }
        clear_endpoint(&mut state, endpoint);
        state.incompatible.remove(endpoint);
        state.active_epochs.insert(endpoint.clone(), epoch);
    }

    /// A delayed disconnect may clear only the generation that owned the failed session.
    fn invalidate(&self, endpoint: &EndpointId, epoch: u64) {
        let mut state = self.lock();
        if state.active_epochs.get(endpoint) == Some(&epoch) {
            clear_endpoint(&mut state, endpoint);
            state.active_epochs.remove(endpoint);
        }
    }

    /// Applies an event batch only when its endpoint epoch is current.
    fn apply(&self, envelope: EventEnvelope) {
        let EventEnvelope {
            endpoint,
            epoch,
            sequence,
            received_at,
            batch,
        } = envelope;
        let mut state = self.lock();
        if state.active_epochs.get(&endpoint) != Some(&epoch) {
            return;
        }
        for event in batch.events {
            match event {
                CacheEvent::BlockStored(stored) => {
                    self.apply_stored(&mut state, &endpoint, epoch, stored);
                }
                CacheEvent::BlockRemoved(removed) => {
                    Self::apply_removed(&mut state, &endpoint, epoch, removed);
                }
                CacheEvent::AllBlocksCleared => clear_endpoint(&mut state, &endpoint),
            }
        }
        state.last_applied.insert(endpoint, (sequence, received_at));
    }
}

/// Records one engine-block copy and rejects conflicting router mappings.
fn record_engine_block(
    state: &mut ConfirmedResidencyState,
    identity: EngineBlockId,
    router_key: BlockKey,
) -> bool {
    match state.engine_block_index.get_mut(&identity) {
        Some(entry) if entry.router_key == router_key => {
            entry.resident_copies = entry.resident_copies.saturating_add(1);
            true
        }
        Some(_) => {
            state.engine_block_conflicts = state.engine_block_conflicts.saturating_add(1);
            false
        }
        None => {
            state.engine_block_index.insert(
                identity,
                EngineBlockRecord {
                    router_key,
                    resident_copies: 1,
                },
            );
            true
        }
    }
}

/// Adds one confirmed endpoint copy and its reverse-index entry.
fn add_confirmed_copy(
    state: &mut ConfirmedResidencyState,
    endpoint: &EndpointId,
    epoch: u64,
    router_key: BlockKey,
) {
    let endpoints = state.confirmed.entry(router_key).or_default();
    let entry = endpoints
        .entry(endpoint.clone())
        .or_insert(ConfirmedEndpointEntry {
            epoch,
            resident_copies: 0,
        });
    if entry.epoch != epoch {
        entry.epoch = epoch;
        entry.resident_copies = 0;
    }
    entry.resident_copies = entry.resident_copies.saturating_add(1);
    state
        .reverse
        .entry(endpoint.clone())
        .or_default()
        .insert(router_key);
}

/// Removes one confirmed endpoint copy and empty forward and reverse entries.
fn remove_confirmed_copy(
    state: &mut ConfirmedResidencyState,
    endpoint: &EndpointId,
    epoch: u64,
    router_key: BlockKey,
) {
    let mut remove_endpoint = false;
    let mut remove_key = false;
    if let Some(endpoints) = state.confirmed.get_mut(&router_key) {
        if let Some(entry) = endpoints.get_mut(endpoint)
            && entry.epoch == epoch
        {
            if entry.resident_copies > 1 {
                entry.resident_copies -= 1;
            } else {
                endpoints.remove(endpoint);
                remove_endpoint = true;
            }
        }
        remove_key = endpoints.is_empty();
    }
    if remove_key {
        state.confirmed.remove(&router_key);
    }
    if remove_endpoint && let Some(keys) = state.reverse.get_mut(endpoint) {
        keys.remove(&router_key);
        if keys.is_empty() {
            state.reverse.remove(endpoint);
        }
    }
}

/// Removes all engine-block mappings and confirmed residency for one endpoint.
fn clear_endpoint(state: &mut ConfirmedResidencyState, endpoint: &EndpointId) {
    state.last_applied.remove(endpoint);
    state
        .engine_block_index
        .retain(|identity, _| &identity.endpoint != endpoint);
    let Some(keys) = state.reverse.remove(endpoint) else {
        return;
    };
    for key in keys {
        let mut remove_key = false;
        if let Some(endpoints) = state.confirmed.get_mut(&key) {
            endpoints.remove(endpoint);
            remove_key = endpoints.is_empty();
        }
        if remove_key {
            state.confirmed.remove(&key);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use pcr_kv_events::{
        CacheMedium, EventBatch, RemovedBlockBatch, StoredBlock, StoredBlockBatch, TokenId,
    };

    use super::*;

    #[test]
    fn incompatible_block_sizes_are_excluded_and_failed_sessions_clear_state() {
        let index = index();
        let endpoint = endpoint("a");
        index.begin_epoch(&endpoint, 1);
        index.apply(envelope(
            &endpoint,
            1,
            0,
            vec![stored(None, &[(10, &[1, 2])])],
        ));
        index.invalidate(&endpoint, 1);
        assert_eq!(index.confirmed_key_count(&endpoint), 0);
        index.apply(envelope(
            &endpoint,
            1,
            1,
            vec![stored(None, &[(11, &[1, 2])])],
        ));
        assert_eq!(index.confirmed_key_count(&endpoint), 0);
        index.begin_epoch(&endpoint, 2);
        let CacheEvent::BlockStored(mut wrong) = stored(None, &[(10, &[1, 2])]) else {
            unreachable!()
        };
        wrong.block_size = 16;
        index.apply(envelope(
            &endpoint,
            2,
            0,
            vec![CacheEvent::BlockStored(wrong)],
        ));
        assert!(!index.compatible(&endpoint));
        assert_eq!(index.status(&endpoint)["block_size_mismatches"], 1);
    }

    #[test]
    fn remote_removals_do_not_remove_local_residency() {
        let index = index();
        let endpoint = endpoint("a");
        index.begin_epoch(&endpoint, 1);
        index.apply(envelope(
            &endpoint,
            1,
            0,
            vec![stored(None, &[(10, &[1, 2])])],
        ));
        let CacheEvent::BlockRemoved(mut remote) = removed(&[10]) else {
            unreachable!()
        };
        remote.locality = Some("REMOTE".into());
        index.apply(envelope(
            &endpoint,
            1,
            1,
            vec![CacheEvent::BlockRemoved(remote)],
        ));
        assert_eq!(index.confirmed_key_count(&endpoint), 1);
        index.apply(envelope(&endpoint, 1, 2, vec![removed(&[10])]));
        assert_eq!(index.confirmed_key_count(&endpoint), 0);
    }

    #[test]
    fn stores_a_root_and_its_incremental_extension() {
        let index = index();
        let endpoint = endpoint("a");
        index.begin_epoch(&endpoint, 1);
        index.apply(envelope(
            &endpoint,
            1,
            0,
            vec![stored(None, &[(10, &[1, 2]), (11, &[3, 4])])],
        ));

        let parent = index
            .router_key(
                &endpoint,
                1,
                GroupId::default(),
                EngineBlockHash::Integer(11),
            )
            .expect("parent key must exist");
        index.apply(envelope(
            &endpoint,
            1,
            1,
            vec![stored(Some(11), &[(12, &[5, 6])])],
        ));

        let extension = index
            .router_key(
                &endpoint,
                1,
                GroupId::default(),
                EngineBlockHash::Integer(12),
            )
            .expect("extension key must exist");
        assert_ne!(parent.get(), extension.get());
        assert_eq!(index.confirmed_copies(extension, &endpoint), 1);
        assert_eq!(index.confirmed_key_count(&endpoint), 3);
    }

    #[test]
    fn keeps_residency_until_the_last_copy_is_removed() {
        let index = index();
        let endpoint = endpoint("a");
        index.begin_epoch(&endpoint, 1);
        index.apply(envelope(
            &endpoint,
            1,
            0,
            vec![stored(None, &[(10, &[1, 2])])],
        ));
        index.apply(envelope(
            &endpoint,
            1,
            1,
            vec![stored(None, &[(10, &[1, 2])])],
        ));
        let key = index
            .router_key(
                &endpoint,
                1,
                GroupId::default(),
                EngineBlockHash::Integer(10),
            )
            .expect("stored key must exist");
        assert_eq!(index.confirmed_copies(key, &endpoint), 2);

        index.apply(envelope(&endpoint, 1, 2, vec![removed(&[10])]));
        assert_eq!(index.confirmed_copies(key, &endpoint), 1);
        assert!(
            index
                .router_key(
                    &endpoint,
                    1,
                    GroupId::default(),
                    EngineBlockHash::Integer(10),
                )
                .is_some()
        );

        index.apply(envelope(&endpoint, 1, 3, vec![removed(&[10])]));
        assert_eq!(index.confirmed_copies(key, &endpoint), 0);
        assert_eq!(index.confirmed_key_count(&endpoint), 0);
    }

    #[test]
    fn isolates_clear_and_epoch_cleanup_by_endpoint() {
        let index = index();
        let endpoint_a = endpoint("a");
        let endpoint_b = endpoint("b");
        index.begin_epoch(&endpoint_a, 1);
        index.begin_epoch(&endpoint_b, 1);
        index.apply(envelope(
            &endpoint_a,
            1,
            0,
            vec![stored(None, &[(10, &[1, 2])])],
        ));
        index.apply(envelope(
            &endpoint_b,
            1,
            0,
            vec![stored(None, &[(20, &[1, 2])])],
        ));

        index.apply(envelope(
            &endpoint_a,
            1,
            1,
            vec![CacheEvent::AllBlocksCleared],
        ));
        assert_eq!(index.confirmed_key_count(&endpoint_a), 0);
        assert_eq!(index.confirmed_key_count(&endpoint_b), 1);

        index.begin_epoch(&endpoint_b, 2);
        assert_eq!(index.active_epoch(&endpoint_b), Some(2));
        assert_eq!(index.confirmed_key_count(&endpoint_b), 0);
        assert!(
            index
                .router_key(
                    &endpoint_b,
                    1,
                    GroupId::default(),
                    EngineBlockHash::Integer(20),
                )
                .is_none()
        );
    }

    #[test]
    fn skips_unknown_parents_and_stale_epochs() {
        let index = index();
        let endpoint = endpoint("a");
        index.begin_epoch(&endpoint, 2);
        index.apply(envelope(
            &endpoint,
            2,
            0,
            vec![stored(Some(99), &[(10, &[1, 2])])],
        ));
        index.apply(envelope(
            &endpoint,
            1,
            1,
            vec![stored(None, &[(11, &[3, 4])])],
        ));

        assert_eq!(index.unknown_parent_events(), 1);
        assert_eq!(index.confirmed_key_count(&endpoint), 0);
    }

    fn index() -> ConfirmedResidencyIndex {
        ConfirmedResidencyIndex::new(&CacheNamespaceConfig {
            model_revision: "test-model".into(),
            tokenizer_revision: "test-tokenizer".into(),
            tokenizer_path: "/tmp/test-tokenizer.json".into(),
            block_size: 2,
        })
    }

    fn endpoint(value: &str) -> EndpointId {
        value.to_owned().into()
    }

    fn envelope(
        endpoint: &EndpointId,
        epoch: u64,
        sequence: u64,
        events: Vec<CacheEvent>,
    ) -> EventEnvelope {
        EventEnvelope {
            endpoint: endpoint.clone(),
            epoch,
            sequence,
            received_at: Instant::now(),
            batch: EventBatch {
                timestamp: 1.0,
                events: events.into_boxed_slice(),
                data_parallel_rank: Some(0),
            },
        }
    }

    fn stored(parent: Option<u64>, blocks: &[(u64, &[u32])]) -> CacheEvent {
        CacheEvent::BlockStored(StoredBlockBatch {
            parent_hash: parent.map(EngineBlockHash::Integer),
            blocks: blocks
                .iter()
                .map(|(hash, tokens)| StoredBlock {
                    engine_hash: EngineBlockHash::Integer(*hash),
                    token_ids: tokens.iter().copied().map(TokenId::new).collect(),
                    extra_key: None,
                })
                .collect(),
            block_size: 2,
            lora_id: None,
            lora_name: None,
            medium: CacheMedium::Gpu,
            group_id: GroupId::default(),
            cache_spec: None,
            locality: None,
        })
    }

    fn removed(hashes: &[u64]) -> CacheEvent {
        CacheEvent::BlockRemoved(RemovedBlockBatch {
            engine_hashes: hashes
                .iter()
                .copied()
                .map(EngineBlockHash::Integer)
                .collect(),
            medium: CacheMedium::Gpu,
            group_id: GroupId::default(),
            locality: None,
        })
    }
}
