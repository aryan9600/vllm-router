# High-level code design

## 1. Scope

The project uses one Rust workspace with three crates:

1. `pcr-kv-events` owns the vLLM event contract, MessagePack codec, ZMQ transport, and event
   corpus tools.
2. `pcr-mock` provides a controllable vLLM-like cache engine and serving surface.
3. `prefix-cache-router` provides endpoint management, proxying, routing policy, and cache
   state.

The crates have this dependency direction:

```text
                         ┌───────────────────┐
                         │   pcr-kv-events   │
                         │ wire types, codec │
                         │ ZMQ, corpus files │
                         └─────────┬─────────┘
                                   │
                   ┌───────────────┴────────────────┐
                   │                                │
          ┌────────▼────────┐             ┌─────────▼──────────┐
          │    pcr-mock     │             │ prefix-cache-router│
          │ fake vLLM       │             │ proxy and routing  │
          └─────────────────┘             └────────────────────┘
```

Neither `pcr-kv-events` nor `pcr-mock` depends on the router. This keeps transport and engine
mechanics below the routing layer.

## 2. Repository layout

```text
vllm-router/
├── Cargo.toml
├── rust-toolchain.toml
├── config/
│   └── example.yaml
├── crates/
│   ├── pcr-kv-events/
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── wire.rs
│   │       ├── event.rs
│   │       ├── codec.rs
│   │       ├── corpus.rs
│   │       ├── transport/
│   │       │   ├── publisher.rs
│   │       │   ├── subscriber.rs
│   │       │   └── replay.rs
│   │       └── bin/pcr-event-tool.rs
│   ├── pcr-mock/
│   │   └── src/
│   │       ├── engine.rs
│   │       ├── tokenizer.rs
│   │       ├── cache/
│   │       ├── serving/
│   │       ├── faults.rs
│   │       └── cluster.rs
│   └── prefix-cache-router/
│       └── src/
│           ├── config.rs
│           ├── endpoint/
│           ├── proxy/
│           ├── routing/
│           ├── state/
│           ├── metrics.rs
│           └── shutdown.rs
├── fixtures/
│   ├── kv-events/
│   └── openai/
├── tests/integration/
└── docs/
```

Folders are added when their milestone starts. The workspace crate boundaries are stable from
M0 onward.

## 3. Event contract crate

`pcr-kv-events` separates version-sensitive wire data from validated domain events.

### 3.1 Wire types

Wire types match the MessagePack data from vLLM. They accept:

- Integer and byte-string engine hashes.
- Missing optional fields.
- Additional event fields from newer vLLM versions.
- Additional trailing fields in the array-form event batch.
- Multiple hashes and concatenated token blocks in one `BlockStored` event.

The batch wire shape is:

```text
[timestamp, events, data_parallel_rank]
```

The PUB transport wire shape is:

```text
[topic, sequence, message_pack_payload]
```

### 3.2 Validated domain events

The decoder converts each stored event into block-sized domain values:

```rust
struct StoredBlockBatch {
    parent_hash: Option<EngineBlockHash>,
    blocks: Vec<StoredBlock>,
    block_size: u32,
    group_id: GroupId,
    medium: CacheMedium,
}

struct StoredBlock {
    engine_hash: EngineBlockHash,
    token_ids: Vec<TokenId>,
    extra_key: Option<ExtraKey>,
}
```

The conversion rejects zero block sizes, mismatched token counts, and mismatched extra-key
counts. The rest of the project receives only validated events.

### 3.3 Transport boundary

Raw ZMQ sockets stay in the transport module. Native ZMQ sockets use dedicated threads because
they are blocking and thread-bound. Tokio tasks communicate with those threads through bounded
channels.

The higher layers use asynchronous domain APIs. They do not use raw socket streams.

### 3.4 Event tool

The event tool provides these operations:

```text
pcr-event-tool capture
pcr-event-tool inspect
pcr-event-tool replay
```

Capture preserves each raw topic, sequence frame, and MessagePack payload. Inspect uses the
same Rust decoder as the router. Replay sends the captured frames for offline tests.

## 4. M0 event corpus

The Metal corpus records:

- Initial block storage.
- Incremental block storage with a parent engine hash.
- Block removal during eviction.
- Full cache clearing.
- Monotonic sequence numbers.
- Replay and its `-1` end marker.

Its manifest records the exact vLLM, vLLM Metal, MLX, Python, model, tokenizer, and engine
configuration. Wheel digests and source revisions replace a container digest on macOS.

## 5. Mock replica

`pcr-mock` owns cache semantics, synthetic serving, and fault control.

### 5.1 Engine ownership

One engine task owns all cache state. HTTP handlers send high-level commands to that task. They
do not manipulate blocks or free-queue links.

This model gives deterministic event order and avoids many cache-state locks.

### 5.2 Cache layer

The cache layer contains:

- A fixed block pool.
- Per-block reference counts.
- An intrusive free queue.
- Reverse-order insertion during free.
- LRU eviction during allocation.
- A hash-to-physical-block directory.

It publishes causally correct `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` events.

### 5.3 Serving layer

The mock exposes:

```text
POST /v1/chat/completions
POST /v1/completions
GET  /health
GET  /metrics
```

It supports streaming and non-streaming responses. Synthetic prefill latency depends on
uncached prompt tokens. Synthetic decode latency depends on generated tokens.

### 5.4 Fault controls

Test helpers can:

- Drop or delay event batches.
- Exceed the event high-water mark.
- Fail replay.
- Restart an endpoint and reset its sequence.
- Clear the cache.
- Stall metrics.
- Fail before or after a response body frame.

`MockCluster` runs at least eight replicas in one process.

## 6. Router data path

The M1 request flow is:

```text
client request
      │
      ▼
retain exact request body bytes
      │
      ▼
read healthy endpoint snapshot
      │
      ▼
round-robin cold-path fallback
      │
      ▼
remove hop-by-hop headers
      │
      ▼
send to upstream
      │
      ▼
wait for first response body frame
      │
      ├── failure ──▶ retry a different endpoint
      │
      └── success ──▶ forward first frame and remaining stream
```

The proxy reads the request body once into an immutable byte buffer. Each retry uses the same
bytes. The proxy does not parse and serialize the OpenAI JSON body.

After the first response body frame is committed, the proxy never retries. A later body error
is returned to the client without a synthetic SSE event.

## 7. Endpoint registry and routing

Each endpoint has a stable configured ID and changing runtime state:

```rust
struct Endpoint {
    id: EndpointId,
    base_url: Uri,
    event_address: String,
    replay_address: String,
}

struct EndpointState {
    epoch: Epoch,
    health: HealthState,
    last_health_check: Instant,
}
```

The registry publishes immutable snapshots. The request path does not wait for a health task to
release a state lock.

The cache-aware selector uses the residency index when it has a reusable prefix. When no prefix
residency is known, it uses round-robin across the healthy endpoint snapshot. This fallback is an
internal part of the router, not a configurable routing strategy.

## 8. Engine block index

The live vLLM test showed that an extension event contains only new token blocks and an opaque
parent engine hash. The router therefore keeps an engine-block index:

```rust
struct EngineBlockRecord {
    router_key: BlockKey,
    resident_copies: u32,
}

type EngineBlockIndex = HashMap<
    (EndpointId, Epoch, GroupId, EngineBlockHash),
    EngineBlockRecord,
>;
```

Engine hashes connect incremental store events and removal events to router keys. Incoming
request lookup never uses engine hashes.

If a parent engine hash is unknown, the ingestor requests replay. If replay cannot recover the
parent, the ingestor skips the unanchored event. This produces a safe false negative.

## 9. Router keys and residency

The router derives chained keys from complete token blocks:

```text
K0 = H(namespace, block 0)
Ki = H(namespace, Ki-1, block i)
```

The forward residency index maps each router key to confirmed and speculative endpoint masks.
The request path walks keys from block zero and stops for an endpoint at its first miss.

The reverse index maps endpoints to router keys. It supports fast cleanup after cache clearing,
endpoint invalidation, or an epoch change.

These state modules become active in M2 and M3. Their boundaries are defined during M0 and M1
to prevent a later data-path rewrite.

## 10. YAML configuration

The initial configuration shape is:

```yaml
listen: 127.0.0.1:3000

health:
  interval: 1s
  timeout: 500ms
  failure_threshold: 2

retry:
  max_attempts: 2

state:
  replay_timeout: 2s
  replay_max_events: 4096
  reconnect_delay: 250ms
  metrics_interval: 1s
  metrics_timeout: 500ms
  reservation_ttl: 30s

cache_namespace:
  model_revision: Qwen/Qwen2.5-0.5B-Instruct
  tokenizer_revision: main
  tokenizer_path: /models/qwen/tokenizer.json
  block_size: 16

endpoints:
  - id: qwen-0
    base_url: http://127.0.0.1:8001
    health_path: /health
    kv_events: tcp://127.0.0.1:5557
    kv_replay: tcp://127.0.0.1:5558
    kv_topic: qwen
```

The router loads configuration once at startup. Dynamic reload is not supported.

## 11. Test layers

Unit tests cover codecs, event validation, cache invariants, header filtering, selection, and
configuration validation.

Component tests cover ZMQ publish, subscribe, replay, event loss, SSE forwarding, and upstream
failure phases.

Integration tests cover eight mock replicas, response-body identity, health changes, retry,
graceful shutdown, and the real Metal corpus through the Rust decoder.

## 12. Implementation order

1. Create the Rust workspace and shared types.
2. Implement the vLLM MessagePack decoder.
3. Capture and commit the Metal event corpus.
4. Implement ZMQ replay and corpus tools.
5. Implement the mock cache engine.
6. Implement the mock HTTP and fault surfaces.
7. Implement YAML configuration and endpoint health.
8. Implement the transparent Hyper proxy.
9. Implement the round-robin cold-path fallback and retry.
10. Add metrics, logging, shutdown, and integration tests.
