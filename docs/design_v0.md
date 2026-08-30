# RFC: prefix-cache-router — Cache-Locality-Aware Routing for Distributed LLM Inference

**Status:** Proposed
**Scope:** MVP design and evaluation plan
**Implementation:** Rust (tokio, hyper 1.x, tower)

---

## 1. Summary

prefix-cache-router is a request router for a homogeneous pool of vLLM replicas running automatic prefix
caching (APC). It maintains a near-real-time global index of which KV-cache blocks are
resident on which replica, built from the cache lifecycle events vLLM publishes over ZMQ. For
each incoming request it computes the longest contiguous reusable prefix per replica and
routes to a replica that already holds that prefix, subject to load and cache-pressure
constraints that prevent a hot prefix from saturating a single backend.

The index is advisory. The engine remains authoritative on cache residency and independently
verifies reuse by block hash. A stale or incorrect index costs latency, never correctness.

---

## 2. Background

### 2.1 The problem

A stateless L7 load balancer treats backends as interchangeable. Under APC they are not: each
replica holds a different set of warm KV blocks. Routing a request whose 4,000-token system
prompt is already resident on replica B to replica A instead does not merely miss an
optimization — it forces a full prefill recomputation of work already paid for.

The effect compounds with scale. Horizontally scaling a vLLM deployment behind a naive
Service fragments a shared working set across replicas, so each additional replica *lowers*
the fleet-wide prefix-cache hit rate. Adding capacity degrades per-request latency on exactly
the workloads — multi-turn chat, RAG over shared documents, agentic loops with long tool
preludes — where prefix caching should be most valuable.

### 2.2 Related work

| System | Locality signal | Selection |
|---|---|---|
| SGLang router | Radix tree over routing history | Cache-aware, switching to shortest-queue on imbalance |
| Ray Serve `PrefixCacheAffinityRouter` | Distributed prefix-tree actor | Tiered: prefix match when balanced, Power-of-Two-Choices when not |
| llm-d (approximate) | Character-ratio token approximation, rolling hash chain, router-local LRU | Weighted scorer composition |
| llm-d (precise) | vLLM KVEvents over ZMQ, engine block hashes, global index | Cache-affinity filter, then token-load scorer |
| NVIDIA Dynamo | KV-aware router with hierarchical block manager | Prefill and decode cost estimates |

prefix-cache-router occupies the same category as llm-d's precise path and makes no claim to a novel
routing algorithm. Its engineering contributions are specific and narrow:

1. **Token-derived cache keys.** The index is keyed on the router's own hash of the token IDs
   the engine reports, not on the engine's block hashes. This removes a cross-language
   serialization dependency that otherwise fails silently (§4).
2. **Router-local reservations.** Work dispatched but not yet reflected in worker telemetry is
   accounted for explicitly, closing the feedback delay that causes burst-time herding (§7).
3. **Age-decayed residency confidence.** Index entries carry provenance (event-confirmed
   versus router-speculative) and age, and are discounted rather than treated as binary
   truth (§8.2).
4. **Index accuracy as a first-class measurement.** Predicted prefix matches are continuously
   compared against engine-reported cache hits, making index drift observable rather than
   inferred from downstream latency (§10).

---

## 3. Goals and non-goals

### 3.1 Goals

1. Maintain a near-real-time global view of reusable KV-block residency per replica.
2. Compute the longest contiguous reusable prefix for an incoming request within a strict
   hot-path latency budget.
3. Route to maximize prefix reuse without allowing a hot prefix to concentrate load on a
   single replica.
4. Degrade safely under missing, delayed, or stale events: incorrect locality information may
   reduce performance but must never change model output.
5. Produce a trace-driven, reproducible evaluation against round-robin, least-load, session
   affinity, cache-affinity-only, and llm-d-equivalent baselines.

### 3.2 Non-goals

- Transferring KV tensors between replicas; implementing a remote KV store.
- Modifying vLLM's eviction policy or block allocator.
- Predicting request latency. Routing is a tiered policy over locality and load, not a
  latency model.
- Prefill/decode disaggregation, autoscaling, heterogeneous model parallelism.
- Cross-model cache reuse. All candidates serve one model and tokenizer revision.
- Multimodal, LoRA, and hybrid-attention support. The key namespace reserves fields for them;
  validation follows the text-only MVP.
- Kubernetes. The reference deployment is 2–4 directly addressed vLLM processes and one
  router.

---

## 4. Cache key identity

The router must decide, for a given prompt, which engine-side cache blocks correspond to it.
Two mechanisms are available; prefix-cache-router uses the second.

### 4.1 Why not recompute engine block hashes

vLLM's per-block hash chains the parent hash, the block's token IDs, and extra keys (LoRA id,
multimodal hashes, per-request `cache_salt`). Reproducing it in Rust requires:

- Pinning `PYTHONHASHSEED`, because the chain root `NONE_HASH` is derived from `urandom(32)`
  when it is unset, making it process-local and random by default.
- Pinning `--prefix-caching-hash-algo sha256_cbor`, because the default `sha256` serializes
  with Python `pickle` and is documented as not reproducible across Python or vLLM versions.
- Reimplementing canonical CBOR serialization of vLLM's exact internal key tuple.

The result couples the router to an internal serialization layout across a language boundary.
When that layout shifts, the failure mode is a silently zero hit rate — a working system that
routes randomly while reporting success.

### 4.2 Token-derived keys

`BlockStored` events carry `token_ids` alongside `block_hashes`. The router therefore derives
its own keys from the token IDs the engine itself reported:

```
K₀ = H(namespace_salt, tokens[0..B],                 extra_keys)
Kᵢ = H(namespace_salt, Kᵢ₋₁, tokens[i·B..(i+1)·B],   extra_keys)
```

`H` is BLAKE3 truncated to 128 bits. The chaining structure mirrors the engine's, so a key
identifies a block *in the context of its full preceding prefix*. Engine `block_hashes` are
retained as an opaque payload for diagnostics and for future disaggregated-transfer work, but
never appear on the lookup path.

The shared contract with the engine reduces to "these token IDs occupy this block," which is
stable across versions and portable to other engines publishing a compatible event shape.

The cost is token IDs on the wire in every event: at block size 64 and 4 bytes per token ID,
256 bytes per block event. This is tracked as `pcr_event_bytes_total` and is a stated
scaling limit (§12.5), not an assumption.

### 4.3 Namespacing

Every key is namespaced by `(model_revision, tokenizer_revision, block_size, hash_algo_version,
adapter_id, tenant_id)`, from which `namespace_salt` is derived. A collision across any of
these fields is a correctness and privacy defect rather than a performance issue, so namespace
compatibility is validated before scoring and endpoints failing validation are excluded from
candidacy entirely. This mirrors the isolation `cache_salt` provides inside the engine.

### 4.4 Contiguity

A block is reusable only in the context of every preceding block. The prefix walk starts at
block 0 and stops at the first miss; an isolated resident block at position 40 behind a miss
at position 12 contributes nothing. Because eviction is LRU over unreferenced blocks,
non-contiguous residency is reachable in practice, and counting it would systematically
over-predict hits in the direction that hurts most — routing to a replica that will perform a
full prefill anyway.

---

## 5. Architecture

Two planes with opposite latency requirements, communicating only through the residency index
and the load table.

- **Data path** (per request, sub-millisecond budget): canonicalize → prefix walk → filter →
  score → select → forward → stream → reconcile.
- **State plane** (asynchronous, throughput-oriented): event ingestion, metrics scrape,
  reservation expiry, index eviction.

No state-plane work executes inline on the data path, and no data-path operation blocks on a
state-plane lock for an unbounded interval.

```mermaid
flowchart LR
    Client(["Client<br/>OpenAI-compatible request"])

    subgraph Router["prefix-cache-router (one process)"]
        direction TB
        DP["<b>Data path</b><br/>per request, sub-ms budget<br/>tokenize → prefix walk → filter → pick"]
        SP["<b>State plane</b><br/>asynchronous<br/>ingest KV events, scrape metrics,<br/>expire reservations"]
        SP -- "residency index + load table" --> DP
    end

    A["Replica A<br/>vLLM + APC"]
    B["Replica B<br/>vLLM + APC"]
    N["Replica N<br/>vLLM + APC"]

    Client --> DP
    DP -- forward --> A
    DP --> B
    DP --> N
    A -- "KV events (ZMQ), metrics (HTTP)" --> SP
    B --> SP
    N --> SP
```

### 5.1 System assumptions

| Area | Assumption | Verification |
|---|---|---|
| Fleet | 2–4 replicas, one model revision, one tokenizer revision, APC enabled | Startup compatibility probe per endpoint |
| Engine | vLLM V1 with `--kv-events-config` publishing enabled | Subscriber handshake and first event batch required before an endpoint is routable |
| Block size | Equal to the engine's configured KV block size | Read from `BlockStored.block_size`; mismatch against config is a fatal startup error |
| Cache tier | GPU HBM only; the event `medium`/`locality` fields carry tier information for later use | — |
| Request API | OpenAI-compatible chat/completions | Body forwarded byte-identically, no re-serialization |
| Router | Single active process | Horizontal replication is future work (§12.6) |

---

## 6. Request canonicalization

The canonicalizer renders the chat template, tokenizes, and divides tokens into engine-sized
blocks, producing the ordered chained block keys of §4.2.

### 6.1 Tokenizer fidelity

The router's tokenization must not diverge from the engine's. A one-token difference anywhere
in the prefix changes every downstream chained key and zeroes the hit rate.

Tokenization runs in-process via the `tokenizers` crate, loading the same `tokenizer.json` and
chat template as the engine. A **divergence assertion harness** gates all correctness and
performance claims: in test mode, each payload is tokenized both in-process and by a reference
GPU-less vLLM render endpoint, and any token-sequence mismatch fails the run. The harness
executes over the full evaluation trace corpus before any benchmark result is considered
valid.

A configuration flag delegates tokenization to the vLLM render endpoint at request time for
templates the in-process path cannot reproduce, trading a network round trip on the hot path
for divergence-freedom by construction.

### 6.2 Tokenization cost

Tokenization, not index lookup, dominates the router's added latency: an 8K-token prompt is
roughly 32 KB of text against a ~50 µs routing decision. It is instrumented separately as
`pcr_tokenize_duration_us` so that tokenizer cost is never attributed to the routing
algorithm.

Three mechanisms bound it:

1. **Rendered-prefix cache.** A hash of the rendered system-prompt and tool-schema prelude maps
   to its token IDs. Production traffic typically shares a small number of preludes.
2. **Incremental multi-turn tokenization.** For a conversation whose earlier turns this router
   already tokenized, only the delta is tokenized. Because chat templates can alter earlier
   token positions when a generation prompt or trailing marker is appended, the cache keys on
   the *rendered* prefix, and the incremental path falls back to full tokenization whenever the
   cached rendered prefix is not a strict string prefix of the current rendered prompt. The
   divergence harness covers this path.
3. **Block-boundary truncation.** Only complete blocks are reusable, so tokenization for
   routing purposes stops at the last block boundary that can still affect the outcome.
   Combined with early termination in the prefix walk (§8.3), this bounds work on long prompts.

---

## 7. State plane

### 7.1 KV event ingestion

Each replica publishes cache lifecycle events over ZMQ (`vllm/distributed/kv_events.py`,
msgspec-encoded, `ZmqEventPublisher`):

```
BlockStored      { block_hashes, parent_block_hash, token_ids, block_size, lora_id, medium?, ... }
BlockRemoved     { block_hashes, medium?, ... }
AllBlocksCleared { }
KVEventBatch     { ts, events[] }
```

The transport provides a PUB socket for the event stream (default `tcp://*:5557`), a REQ
**replay socket** (default `tcp://*:5558`), monotonic sequence numbers, and a configurable
high-water mark beyond which events are dropped if the consumer falls behind.

The ingestor exploits this contract:

- `last_seq` is tracked per endpoint, so loss is **detectable** rather than silent.
- A sequence gap triggers a replay request for the missing range before newer events are
  applied.
- If replay fails, or the gap exceeds a configured bound, the endpoint is escalated to
  full invalidation (§9.1) rather than applying an inconsistent partial view.
- `pcr_events_dropped_total` and `pcr_replay_requests_total` are exported and alarmed.
  Sustained drops mean the ingestor is the bottleneck and the index is degrading.

Each event is wrapped with router metadata:

```rust
struct CacheEventEnvelope {
    endpoint_id: EndpointId,
    endpoint_epoch: Epoch,   // router-assigned from process/pod identity
    seq: u64,
    received_at: Instant,
    event: KvCacheEvent,
}
```

`endpoint_epoch` is assigned on subscriber connect and bumped on reconnect. Index entries carry
their epoch, so a restarted engine's stale entries are invalidated by epoch mismatch without a
scan.

Token IDs are hashed into keys at the ingest boundary and the raw IDs dropped immediately
unless diagnostic mode is explicitly enabled (§11).

### 7.2 Load tracking and reservations

Worker telemetry lags routing decisions. Between scrapes, a router can dispatch a burst whose
effect is invisible in reported fields, causing it to repeatedly select the same idle-looking
replica.

```rust
struct EndpointLoadState {
    reported_running_requests: u32,
    reported_waiting_requests: u32,
    reported_kv_utilization: f32,
    reported_prompt_tokens_per_second: f32,
    reported_generation_tokens_per_second: f32,
    locally_assigned_prefill_tokens: u64,   // reserved, not yet observed
    locally_assigned_decode_tokens: u64,
    last_update: Instant,
}
```

Reservation lifecycle:

1. **On route** — add uncached prompt tokens to `locally_assigned_prefill_tokens` and an
   expected decode length to `locally_assigned_decode_tokens`.
2. **On first response byte** — retire the prefill reservation; the work is now visible in
   worker telemetry.
3. **On stream completion** — reconcile the decode reservation against actual output length.
4. **On timeout** — expire unconditionally. A leaked reservation permanently penalizes an
   endpoint, so expiry is unconditional and monitored via
   `pcr_reservations_expired_total`.

Expected decode length is unknown at routing time and is estimated from a running p50 over
recent completions in the same prefix class. Its error affects decode-phase load balance
rather than prefix reuse, so a coarse estimate is adequate.

---

## 8. Residency index

### 8.1 Structure

```rust
type BlockKey     = u128;    // BLAKE3-128 over the chained key
type EndpointMask = u64;     // up to 64 endpoints; widen to a bitvec beyond that

struct Residency {
    mask_confirmed:   EndpointMask,   // backed by an observed BlockStored
    mask_speculative: EndpointMask,   // router-assigned, not yet event-confirmed
    epoch:     [Epoch; MAX_ENDPOINTS],
    last_seen: [CoarseInstant; MAX_ENDPOINTS],
    expires_at_spec: CoarseInstant,
}

forward: DashMap<BlockKey, Residency>              // hot path
reverse: DashMap<EndpointId, HashSet<BlockKey>>    // endpoint reset, eviction
loads:   ArcSwap<EndpointLoadTable>
```

Confirmed and speculative residency occupy separate masks rather than a per-entry flag. Expiry
becomes a bit clear, and the two are weighted differently in scoring (§8.2).

### 8.2 Residency confidence

An index entry is not binary truth; its value decays with age and with the pressure on the
replica's cache:

```
confidence(e, block) = w_kind · exp(−age / τ(kv_utilization(e)))

w_kind = 1.0          for confirmed residency
       = w_spec       for speculative residency        (default 0.6)

τ shrinks as kv_utilization rises: a replica near its cache ceiling
evicts faster, so its entries age out faster.
```

The effective match for an endpoint is its contiguous matched token count scaled by the
confidence of the *weakest* block in the matched run — a prefix is only as trustworthy as its
least certain component.

### 8.3 Prefix walk

The core hot-path operation. Given ordered block keys, produce per-endpoint contiguous match
lengths:

```rust
fn longest_contiguous_prefixes(&self, keys: &[BlockKey], candidates: EndpointMask)
    -> [MatchResult; MAX_ENDPOINTS]
{
    let mut alive = candidates;
    let mut result = [MatchResult::default(); MAX_ENDPOINTS];

    for (i, key) in keys.iter().enumerate() {
        let (present, conf) = match self.forward.get(key) {
            Some(r) => r.valid_mask_and_confidence(now),  // epoch- and TTL-checked
            None    => (0, Default::default()),
        };

        let newly_dead = alive & !present;
        for e in iter_bits(newly_dead) {
            result[e].blocks = i as u16;                 // matched blocks [0, i)
        }
        for e in iter_bits(alive & present) {
            result[e].min_confidence = result[e].min_confidence.min(conf[e]);
        }

        alive &= present;
        if alive == 0 { break; }                         // early termination
    }
    for e in iter_bits(alive) { result[e].blocks = keys.len() as u16; }
    result
}
```

One hash lookup and a small number of bitwise operations per block, terminating as soon as no
candidate survives. An 8K-token prompt at block size 64 requires at most 128 lookups; the
common case terminates far earlier. Budget: **p99 under 50 µs**, measured as
`pcr_index_walk_duration_us`.

### 8.4 Memory

Index size is bounded by the number of distinct blocks resident across the fleet:

```
bytes_per_block = 2 · n_layers · n_kv_heads · head_dim · dtype_bytes · block_size
```

For a Llama-3-8B-class model (32 layers, 8 KV heads, 128 head_dim, fp16) at block size 64 this
is ≈ 8 MB per block, so a 40 GB KV pool holds ≈ 5,000 blocks and a four-replica fleet ≈ 20,000
entries. At 64–96 bytes of index overhead per entry the index occupies single-digit megabytes.

Index memory is therefore not a constraint at the target fleet size. Consequently the index is
in-process with a bounded-LRU backstop rather than backed by a shared store: a network round
trip per lookup would cost more than each router replica maintaining the index independently
from the same event stream.

### 8.5 Concurrency

The hot path is read-heavy; ingestion is write-heavy under cache churn, and a `BlockStored`
batch touches many keys at once. `DashMap` sharding serves both, with shard contention and
read-path tail latency under write bursts measured directly.

Where sharded-lock tail latency exceeds the hot-path budget, the index switches to
epoch-based snapshots: a new immutable generation is built in the state plane and published
through `ArcSwap`, giving readers a wait-free consistent view at the cost of bounded staleness
and higher write amplification. Both modes are implemented and selectable, and the comparison
is a reported result.

---

## 9. Routing policy

A tiered policy, evaluated in order. Each tier narrows the candidate set; no tier can empty it.

```
1. Compatibility  — namespace match (§4.3). Non-matching endpoints are never candidates.
2. Health         — drop endpoints failing liveness or with a dead event subscription.
3. Pressure       — drop endpoints above the KV-utilization or queue-depth high-water mark.
                    Bypassed only when it would empty the set, in which case all endpoints
                    are retained and tier 5 governs.
4. Affinity       — score by effective match (§8.2). Retain endpoints within
                    (1 − affinity_band) of the maximum. If the maximum falls below
                    min_match_tokens, the request is treated as cold and all endpoints
                    surviving tier 3 are retained.
5. Load           — among survivors, Power-of-Two-Choices on in-flight token load
                    (reported + router-local reservations).
```

```rust
fn pick(&self, req: &CanonicalRequest) -> Result<EndpointId, RouteError> {
    let candidates = self.compatible(req)?;                      // tier 1
    let candidates = self.healthy(candidates);                   // tier 2
    let loads      = self.loads.load();

    let unpressured = self.below_pressure_limits(candidates, &loads);
    let candidates  = if unpressured == 0 { candidates } else { unpressured };  // tier 3

    let matches = self.index.longest_contiguous_prefixes(&req.block_keys, candidates);
    let warm    = self.affinity_band(&matches, req.block_size, self.cfg.affinity_band,
                                     self.cfg.min_match_tokens);                // tier 4
    let pool    = if warm == 0 { candidates } else { warm };

    let chosen = power_of_two_choices(pool, |e| {              // tier 5
        loads.in_flight_tokens(e) + self.reservations.pending_tokens(e)
    });

    self.reservations.add(chosen, req);
    self.index.speculate(chosen, &req.block_keys, self.cfg.speculative_ttl);
    Ok(chosen)
}
```

### 9.1 Hotspot avoidance

Pure affinity argmin is unstable: once a prefix becomes hot, every request carrying it targets
the single warm replica, which saturates while others idle. Published results on prefix-only
routing report exactly this collapse at high QPS.

Three layered defenses:

1. **The pressure filter (tier 3)** removes saturated replicas from candidacy outright,
   regardless of how warm their cache is. A large cache hit on an overloaded replica loses to
   a smaller hit on one with headroom.
2. **The affinity band plus Power-of-Two-Choices (tiers 4–5)** prevent deterministic herding
   when several replicas hold comparable prefixes, and break ties by real in-flight work
   including reservations the worker has not yet reported.
3. **Speculative indexing** marks the chosen replica as holding the prompt's blocks
   immediately, so the next request in a burst sharing that prefix sees it as already warm
   rather than re-deciding from a stale cold view. A short TTL (default 2 s) bounds the damage
   when a request fails or the blocks are never stored.

---

## 10. Consistency and correctness

### 10.1 Failure handling

| Failure | Detection | Behavior |
|---|---|---|
| Dropped events (HWM exceeded) | Sequence gap | Replay the missing range; on failure, escalate to endpoint invalidation |
| Delayed events | `last_seen` age | Confidence decays with age (§8.2); no hard invalidation |
| Worker restart | Subscriber reconnect | Bump `endpoint_epoch`, drop reverse-indexed entries, route load-only until events resume |
| `AllBlocksCleared` | Explicit event | Atomically clear confirmed and speculative masks for that endpoint |
| Router restart | Cold start | Empty index, load-only routing, rebuild from the event stream |
| Metrics stale | Scrape age threshold | Stop trusting reported load, retain local reservations, fail closed to conservative load-only routing |
| Endpoint fails mid-request | Connection error or 5xx | Retry only before response bytes are committed; after the first byte, propagate a streaming failure |
| Index memory pressure | Bounded-LRU watermark | Evict by confidence and age; missing metadata degrades to a predicted miss |

### 10.2 Correctness invariant

> **The routing index is never on the model-correctness path. Its failure mode is
> recomputation or degraded load balance — never the use of an unverified KV tensor.**

- A **false positive** — the router predicts a hit the worker cannot use — causes the worker to
  recompute the prefix. Latency degrades; output is identical.
- A **false negative** — the router misses reuse and selects a cold replica — wastes prefill.
  Latency degrades; output is identical.
- A **namespace collision** across model, tokenizer, adapter, tenant, or multimodal content is
  categorically different: it is a privacy defect. Namespace validation therefore precedes all
  scoring and cannot be bypassed by any routing outcome.

The router never instructs an engine to trust externally supplied tensors. It selects an
endpoint.

---

## 11. Privacy and multi-tenancy

The router discards the request body and its own tokenization once a route is chosen. It does
not, however, operate on prompt-free data: **engines stream token IDs to the router in every
`BlockStored` event**, and those sequences are trivially detokenizable. This is inherent to
token-derived keys (§4.2).

The design treats this directly:

- The KV event stream carries sensitive data. It is network-isolated, and in any multi-tenant
  deployment requires transport encryption and authentication.
- Token IDs are hashed into keys at the earliest point in the ingest path and dropped
  immediately. Raw token IDs are retained only under an explicitly enabled diagnostic mode,
  which is off by default and logged when active.
- Steady-state router memory holds keys, not tokens.
- Tenant separation in the key namespace (§4.3) also closes a timing side channel: without it,
  a tenant could infer another tenant's cached content from latency differences. This mirrors
  the purpose of the engine's own `cache_salt`.

---

## 12. Observability

| Metric | Type | Purpose |
|---|---|---|
| `pcr_predicted_match_tokens` vs `pcr_observed_cached_tokens` | histogram pair | Index accuracy — the primary health signal |
| `pcr_index_walk_duration_us` | histogram | Hot-path budget (p99 < 50 µs) |
| `pcr_tokenize_duration_us` | histogram | Reported separately from routing cost |
| `pcr_ttft_ms{endpoint}` | histogram | Outcome metric |
| `pcr_events_dropped_total`, `pcr_replay_requests_total` | counter | Silent index degradation |
| `pcr_reservations_expired_total` | counter | Reservation leak detection |
| `pcr_index_entries`, `pcr_index_bytes` | gauge | Memory bound validation |
| `pcr_endpoint_selected_total{endpoint}` | counter | Load skew and hotspot detection |
| `pcr_speculative_confirmed_total`, `pcr_speculative_expired_unconfirmed_total` | counter | Speculation quality |
| `pcr_tier_narrowed_total{tier}` | counter | Which policy tier is actually deciding routes |

The last metric matters disproportionately: if tier 5 decides nearly every route, the affinity
machinery is inert and the system is an expensive load balancer. If tier 3 fires constantly,
the fleet is undersized and locality is irrelevant. The tier histogram is what makes the policy
legible in production.

Predicted matches are compared against engine-reported cached token counts where the pinned
vLLM version exposes them in the response usage payload; otherwise the comparison falls back to
aggregate prefix-cache hit-rate metrics with coarser attribution.

---

## 13. Evaluation

### 13.1 Baselines

1. **Round-robin** — the naive Service control.
2. **Least outstanding requests.**
3. **Session affinity** — consistent hash on conversation id. The cheap approximation that
   often performs well and must be beaten honestly.
4. **Cache-affinity-only argmin** — no load awareness; demonstrates the hotspot failure mode.
5. **llm-d-equivalent weighted scorer** — normalized cache score, KV-utilization score, and
   queue score combined by tuned weights. The primary comparison.

### 13.2 Workloads

- **Multi-turn chat** — long shared system prompt, branching conversation trees, realistic
  think time. The design's best case; it must win here.
- **RAG** — large shared document prefix, distinct query suffixes.
- **Agentic** — long tool-schema prelude, high turn count, short deltas. Stresses incremental
  tokenization.
- **Unique prompts, no sharing** — required. The design must degrade gracefully to load
  balancing, and any regression against least-load is reported.
- **Hot-prefix burst** — sudden concentration on one prefix. Directly exercises §9.1.

### 13.3 Metrics

Primary: **TTFT p50/p95/p99 at matched throughput** and **goodput** (requests meeting a TTFT
SLO). Secondary: engine-reported prefix-cache hit rate, load imbalance (coefficient of
variation across replicas), router added latency, index accuracy, tier-decision distribution.

### 13.4 Methodology

- Fixed seeds; pinned vLLM version and image digest; recorded engine flags.
- Warm-up discarded; steady-state measurement window.
- Multiple runs with confidence intervals.
- **Sensitivity sweep** over `affinity_band`, `min_match_tokens`, `w_spec`, `τ`,
  `speculative_ttl`, and pressure thresholds, alongside the equivalent sweep over baseline
  scorer weights.
- The tokenizer divergence assertion (§6.1) must pass over the trace corpus, or results are
  void.

---

## 14. Milestones

Six milestones. M0 exists because the project has a single load-bearing external dependency —
that vLLM actually publishes usable KV events in the target environment — and the cost of
discovering that late is the whole project. Everything through M4 is developed against mock
replicas; real engines are used for contract verification (M0), tokenizer fidelity (M3), and
final measurement (M5).

---

### M0 — Event contract verification and test harness

Retires the dependency risk before any router code is written, and produces the rig
everything else is tested against.

**Deliverables**

- A live vLLM instance with `--kv-events-config` enabled, and a recorded working
  configuration: engine flags, `--block-size`, `--prefix-caching-hash-algo`,
  `PYTHONHASHSEED`, image digest.
- A **captured event corpus**: raw msgspec frames written to disk from a real workload,
  serving as both schema ground truth and a replay fixture for offline development.
- A **mock replica** implementing the engine's cache semantics faithfully enough to generate
  causally correct events: fixed-size block pool, `ref_cnt`, intrusive free queue with
  reverse-order insertion on free, LRU eviction on allocation. Emits `BlockStored` on block
  fill, `BlockRemoved` on eviction, `AllBlocksCleared` on reset.
- Mock transport matching the engine: ZMQ PUB with monotonic sequence numbers, REQ replay
  socket, configurable high-water mark.
- Mock serving surface: `/metrics` in the engine's format, and an OpenAI-compatible
  SSE-streaming completions endpoint with synthetic latency proportional to uncached tokens.
- **Scenario helpers** for every row of §10.1: induce a sequence gap, exceed the HWM, restart
  an endpoint with a new epoch, fire `AllBlocksCleared`, stall the metrics endpoint.

**Exit criteria**

1. `BlockStored` observed from a real engine with populated `token_ids`, and `block_size`
   matching the configured value.
2. The captured corpus decodes cleanly through the same Rust decoder the router will use.
3. The mock replays the captured corpus such that the decoder cannot distinguish mock frames
   from engine frames.
4. Every failure mode in §10.1 is reproducible by a single test helper.
5. At least eight mock replicas run concurrently on the development machine.

---

### M1 — Data path skeleton

A correct, fast, transparent proxy with no intelligence. Establishes the latency floor that
all later routing work is measured against.

**Deliverables**

- axum/hyper reverse proxy: `/v1/chat/completions` and `/v1/completions`, request body
  forwarded byte-identically without re-serialization.
- SSE streaming passthrough with no buffering and no added chunk boundaries.
- Endpoint registry: configuration loading, health checking, epoch assignment on connect.
- Round-robin selection — also serves as evaluation baseline #1.
- Prometheus `/metrics` scaffold, structured logging, graceful shutdown.
- Retry semantics per §10.1: retry before response bytes are committed, propagate a streaming
  failure afterward.

**Exit criteria**

1. Response bytes byte-identical to direct-to-replica for both streaming and non-streaming,
   verified over the full request corpus.
2. p99 added latency below 1 ms against a null backend at target concurrency.
3. Time-to-first-byte through the proxy within measurement noise of direct, confirming no
   buffering in the SSE path.
4. Endpoint failure before the first byte transparently retries; failure after the first byte
   surfaces as a streaming error rather than a silent truncation.

---

### M2 — Event ingestion and state plane

**Deliverables**

- Per-endpoint ZMQ SUB subscriber, msgspec decode into Rust types.
- Sequence tracking, gap detection, and a REQ replay client with a bounded recovery window.
- Epoch assignment on connect and bump on reconnect; reverse-index cleanup on epoch change.
- Metrics scraper populating `EndpointLoadState`.
- Reservation table (§7.2) with the full lifecycle: add on route, retire on first byte,
  reconcile on completion, unconditional expiry on timeout.
- Ingest-boundary hashing: token IDs converted to keys and dropped immediately unless
  diagnostic mode is enabled.

**Exit criteria**

1. Index state converges to the mock's ground truth after a scripted cache-state sequence
   across at least two replicas.
2. An injected sequence gap triggers replay and reconverges; a gap exceeding the recovery
   window escalates to endpoint invalidation rather than applying a partial view.
3. Endpoint restart bumps the epoch and drops stale entries, asserted directly against index
   contents rather than inferred from behavior.
4. Sustained ingest at the target event rate without drops; `pcr_events_dropped_total`
   increments when the HWM is deliberately exceeded.
5. No raw token IDs present in a heap dump taken after ingest, with diagnostic mode off
   (§11).
6. A reservation soak test shows zero leaked reservations over an extended run.

---

### M3 — Canonicalization and residency index

The correctness-critical milestone. Tokenizer fidelity is validated here or the project's
results are meaningless.

**Deliverables**

- Chat template rendering and tokenization via the `tokenizers` crate.
- Chained BLAKE3-128 key derivation with namespace salt (§4.2, §4.3).
- **Divergence assertion harness**: dual tokenization against a reference vLLM render
  endpoint, failing the run on any token-sequence mismatch.
- Residency index: forward and reverse maps, confirmed/speculative masks, epoch and age
  stamps, confidence decay (§8.2).
- Prefix walk with early termination (§8.3).
- Rendered-prefix cache and incremental multi-turn tokenization with strict-prefix fallback.
- Both concurrency modes implemented and selectable: sharded `DashMap` and `ArcSwap`
  snapshot (§8.5).

**Exit criteria**

1. Divergence harness reports zero mismatches over the full trace corpus, across at least
   three model and chat-template combinations.
2. Prefix walk p99 below 50 µs at 128 blocks and 8 endpoints, measured **under concurrent
   ingest write load**, not on a quiescent index.
3. Measured index memory falls within the §8.4 predicted bound.
4. A synthetic non-contiguous residency pattern yields a correctly truncated match length,
   confirming the §4.4 contiguity rule is enforced.
5. Incremental tokenization produces token sequences identical to the full path, or correctly
   falls back when the rendered prefix is not a strict prefix.
6. Both concurrency modes pass the same correctness suite; their tail-latency comparison is
   recorded as a result.

---

### M4 — Routing policy

**Deliverables**

- The five-tier policy (§9) behind a `Router` trait.
- Confidence decay with `τ` parameterized on KV utilization.
- Affinity band, `min_match_tokens` cold-request path, Power-of-Two-Choices on in-flight
  token load.
- Speculative indexing with TTL, and confirmation/expiry accounting.
- Tier instrumentation (`pcr_tier_narrowed_total`).
- **All five evaluation baselines implemented behind the same trait**, so comparison is a
  configuration change rather than a separate build.

**Exit criteria**

1. Under a hot-prefix burst, no replica exceeds a configured share of traffic — and the
   cache-affinity-only baseline, run identically, does exceed it. Demonstrating the failure
   mode is part of the criterion.
2. Tier distribution shows affinity deciding a substantial fraction of routes on
   shared-prefix workloads and approximately none on unique-prompt workloads.
3. Unique-prompt workload performance is within noise of the least-load baseline, confirming
   graceful degradation.
4. Property test: the pressure filter never empties the candidate set.
5. Speculative TTL calibrated against the measured routing-to-first-`BlockStored` interval
   rather than left at its default.

---

### M5 — Evaluation and writeup

**Deliverables**

- Trace generator for all five workloads (§13.2), including the adversarial unique-prompt
  and hot-prefix-burst cases.
- **Open-loop** load generator with a fixed arrival process. Closed-loop generation hides
  queueing delay and would flatter every routing policy equally, invalidating comparison.
- Benchmark orchestration against 2–4 real GPU-backed replicas.
- Sensitivity sweep over `affinity_band`, `min_match_tokens`, `w_spec`, `τ`,
  `speculative_ttl`, and pressure thresholds, plus the equivalent sweep over baseline scorer
  weights.
- Writeup with methodology, results, and reproduction instructions.

**Exit criteria**

1. All five baselines run against all five workloads, at least three runs each, with
   confidence intervals.
2. Divergence harness passes on the evaluation corpus — a hard gate; without it the numbers
   are void.
3. Sensitivity sweep complete, with the configuration-sensitivity comparison against baselines
   reported.
4. Negative and null results included, specifically the unique-prompt workload and any
   workload where session affinity is competitive (§15.4).
5. Reproduction instructions with pinned image digests, engine flags, seeds, and hardware.

---

### Sequencing notes

M0 and M1 are independent and can proceed in either order. M2 depends on M0's mock and
fixture corpus. M3 depends on M1 only for the request plumbing. M4 depends on M2 and M3. M5
depends on everything.

If the schedule compresses, the correct things to cut are the `ArcSwap` concurrency mode
(M3), incremental tokenization (M3), and the number of sensitivity sweep points (M5). The
things that must not be cut are the divergence harness (M3) and the adversarial workload
(M5): the first determines whether any result is real, and the second determines whether the
result is honest.

---

## 15. Risks and future work

1. **Tokenizer divergence** is the highest project risk. A subtle chat-template mismatch
   produces a plausible system with a silently zero hit rate. The divergence harness is built
   in M3 and gates every subsequent result.
2. **Block-boundary sensitivity.** Only complete blocks are cacheable, so a shared prefix
   ending just short of a boundary yields less reuse than expected. Measured, and potentially
   surfaced as an operator diagnostic recommending prelude padding or reordering.
3. **Confidence-decay parameters.** `τ` and `w_spec` are empirical and hardware-dependent. They
   are fit from observed disagreement between predicted matches and engine-reported hits, not
   shipped as constants.
4. **Session affinity may be competitive.** For strictly conversational traffic, consistent
   hashing on conversation id captures much of the available reuse at near-zero complexity.
   The evaluation must establish where the index-driven approach justifies its cost —
   cross-conversation shared prefixes, RAG, and agent preludes are the expected answer, and a
   null result on pure chat is a legitimate finding.
5. **Event volume at scale.** Token IDs in every event are inexpensive at four replicas; at a
   hundred replicas with high churn, ingestion may saturate before routing does. The
   hash-recompute path (§4.1) is the escape hatch, and the crossover point is measured rather
   than assumed.
6. **Multi-router convergence.** Independent routers subscribed to all endpoints converge on
   residency but not on speculative state or reservations, so they can collectively herd onto
   the same warm replica. Resolving this requires either shared reservation state or
   deliberate per-router jitter.
