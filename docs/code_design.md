# AtlasKV architecture

## Scope and boundary

One Rust process contains the HTTP gateway, placement/admission logic, worker registry, and
background collectors. Two real vLLM workers serve one pinned model. A distributed worker fleet
does not require a distributed scheduler control plane for this MVP. The gateway must own normal
inference traffic for its local reservations to describe outstanding work.

vLLM owns continuous batching, prefill/decode execution, physical KV-cache allocation and eviction,
and actual prefix reuse. AtlasKV owns replica placement, gateway admission, request lifecycle,
and a best-effort view of cache residency. It cannot promise per-token engine scheduling or force
cache retention through the current event interface.

```mermaid
flowchart TD
    Client[Inference clients] --> Gateway[HTTP gateway: bounds, deadlines, streaming]
    Gateway --> Facts[Request facts: model, tokens, reusable prefix]
    Facts --> Scheduler[Placement and atomic reservation]
    Scheduler --> Workers[Two real vLLM workers]
    Workers --> Events[KV event consumer and bounded replay]
    Events --> Index[Confirmed residency index]
    Index --> Scheduler
    Workers --> Health[HTTP health checks]
    Health --> Scheduler
    Workers --> Telemetry[Bounded engine telemetry collector]
    Telemetry --> Scheduler
    Telemetry -. planned .-> Cost[TTFT estimate and SLO admission]
    Cost -. planned .-> Scheduler
    Gateway --> Observability[Status, metrics, route diagnostics]
    Scheduler --> Observability
```

Solid paths exist today. Cost estimation and SLO decisions are planned. They should
be modules in the existing gateway crate first, not new services or crates without working code.

## Code map

Gateway paths are relative to `crates/prefix-cache-router/src/`. KV event paths are relative to
`crates/pcr-kv-events/src/`.

| Gateway module | Responsibility |
| --- | --- |
| `app.rs`, `main.rs` | Assemble the server and stop its background tasks on shutdown. |
| `config.rs` | Validate the model, namespace, endpoint addresses, timeouts, and limits. |
| `canonicalize.rs`, `canonicalize/chat.rs` | Encode prompts and render supported Qwen chats. |
| `bin/pcr-tokenize.rs` | Expose the gateway's token IDs for parity checks against each worker. |
| `proxy/mod.rs` | Admit requests, bound uploads, and retry eligible upstream attempts. |
| `proxy/body.rs` | Forward committed frames and release reservations on stream termination. |
| `routing/mod.rs` | Filter workers by load, compare prefixes, and reserve the chosen worker. |
| `routing/work.rs` | Derive output caps and estimate per-attempt prefill in tokens. |
| `endpoint/mod.rs`, `endpoint/health.rs` | Publish healthy workers and their event epochs. |
| `state/key.rs`, `state/residency.rs` | Derive prefix keys and track their copies on each worker. |
| `state/events.rs`, `state/sequence.rs` | Check event order and recover gaps over replay. |
| `telemetry.rs`, `telemetry/parse.rs` | Scrape engine metrics and expire worker load samples. |
| `metrics.rs` | Count request and event outcomes and record gateway timing histograms. |

| KV event crate module | Responsibility |
| --- | --- |
| `wire.rs`, `codec.rs`, `event.rs` | Decode MessagePack batches into validated cache events. |
| `transport.rs` | Receive live and replay frames. Publish retained frames for corpus tools. |
| `corpus.rs`, `bin/pcr-event-tool.rs` | Capture, inspect, and replay recorded publications. |

The worker launchers live under `scripts/` and the example gateway configuration under `config/`.
The integration tools in `tools/` exercise real engines. The protocol tests under
`crates/pcr-kv-events/tests/` also decode frames checked into `corpus/`.

## Current request path

1. Acquire a bounded admission permit, or return 503 immediately. This is a hard resource cap,
   not an SLO feasibility decision. Bound upload bytes/time and validate the requested model.
2. Buffer the original request bytes for forwarding and retry. A blocking worker tokenizes string
   completion prompts or renders and tokenizes supported Qwen chat messages. It holds a reference
   to the admission permit until encoding finishes, even if the HTTP handler times out. An unknown
   prompt shape can be forwarded when the per-worker prefill budget is disabled.
3. Select healthy, compatible workers excluding those already attempted. Under one scheduling
   mutex, calculate each worker's prefill charge and exclude workers that exceed the configured
   budget. Apply the load guard to the workers that fit, prefer the longest contiguous prefix,
   and break ties by reconciled request count and known reserved prefill.
4. Reserve one attempt, its estimated uncached prompt tokens, and its explicit output budget.
   Each retry releases its old reservation. The response body owns the successful attempt's
   reservation and permit until EOF, error or drop.
5. Forward bytes without rewriting SSE. Apply connect, first-response, stream-idle and total
   deadlines. Retry configured failures only before response commitment, with a bounded attempt
   budget. There are no retries or synthesized SSE messages after commitment.

### When an attempt can be retried

Consider an upload routed to worker A with a two-attempt budget. If A returns a configured
retryable status and the healthy snapshot contains another untried worker, the proxy abandons
A's response before reading its body. It releases A's reservation, keeps the admission permit,
and selects again using the latest snapshot. Both attempts consume the same request deadline.
A may already have performed work by the time its response reaches the gateway.

For a response the proxy will forward, it waits for the first nonempty data frame, trailers, or
end of body. An upstream read error during that wait can still trigger a retry. Once the proxy
returns the response, subsequent errors surface on that stream. The body adapter checks its idle
and total deadlines when polled. Downstream backpressure can delay the next check. Dropping the
body releases the local reservation. Engine-side cancellation is observable separately on vLLM.

## Cache state and consistency

The gateway derives chained BLAKE3 keys from token IDs and a model/tokenizer/block-size namespace.
It does not try to reproduce the engine's opaque block hash. Engine hashes connect incremental
stores and removals to router keys. Forward/reverse maps, epochs, and copy counts are maintained
under an index mutex. Prefix matching stops at the first missing block per worker.

Only local GPU full-attention group-zero stores without adapters are indexed. Block-size mismatch
excludes a worker. Namespace revisions are deployment pins, not independently discovered engine
identity. Live parity checks verify model names, optional exact engine versions, token IDs, real
stored-event/request agreement, and actual engine cache reuse.

During detected sequence-gap recovery, the worker contributes zero affinity. Replay must be
contiguous and bounded. Failed sessions clear residency. HTTP health failure invalidates the
worker epoch; stale tasks cannot republish old state. Duplicate sequence-zero payloads and a
changed sequence-zero payload are distinguished to detect observable publisher restarts.

Limits remain: there is no full-cache snapshot. Bootstrap from retained history can miss parents;
unknown parents are skipped, causing false negatives. A restart whose zero event and HTTP outage
are both missed can remain ambiguous. A lost final publication is not detected until another
sequence arrives. Event age is diagnostic, not a freshness guarantee; healthy idle caches need
not emit events. Do not equate HTTP health, event synchronization, and telemetry freshness.

The [worker-local recovery design](worker-residency-recovery.md) proposes a snapshot and change
feed for restoring a gateway after the engine's replay window expires.

## Implemented engine telemetry

Each worker has one independent scrape task and one retained observation. A single worker's slow
HTTP server cannot block another worker's scrape. The total timeout covers connection, headers,
and body; body bytes are bounded before parsing. Shutdown cancels in-progress scrapes. These
collectors publish request counts to load-aware routing independently of health and event epochs.

The current contract is vLLM V1's Prometheus text exposition, validated against the installed
0.34.0 engine: `vllm:num_requests_running`, `vllm:num_requests_waiting`,
`vllm:kv_cache_usage_perc`, and `vllm:num_preemptions_total`, selected by exact `model_name`.
Each worker endpoint must expose one engine label across these series; multiple engine IDs and
duplicate series are rejected rather than summed. This keeps the MVP's one-engine-per-worker
boundary explicit. Missing fields remain null, not zero. NaN, infinity, negative/fractional counts,
and cache fractions outside [0, 1] are rejected. KV utilization is a fraction, not a percentage
number; preemptions are the engine's cumulative counter and may reset after an engine restart.

Observation age uses a monotonic clock starting before the HTTP scrape, conservatively including
scrape time. Status also records wall-clock observation time. `unknown` means no observation;
`partial` means a successful parse with missing fields; `stale` means the configured age limit
was reached; `error` means the latest scrape failed. Only complete, recent observations following
a successful scrape are `fresh` and usable. Failures retain old values for diagnosis without
refreshing their timestamp. A partial scrape replaces all fields, so absent metrics cannot inherit
older values. The gateway exports current engine gauges only for usable observations, alongside
scrape counts, failure counts, age and usability.

Freshness describes the scrape, not an engine-internal measurement timestamp. vLLM can update its
metrics less frequently than AtlasKV polls them.

## Work reservations and reconciliation

For the load guard, use the larger of local outstanding attempts and fresh engine running plus
waiting requests per worker. Summing would double-count requests already visible to both. This is
an aggregate approximation: stale engine activity can temporarily inflate pressure, and independent
traffic plus recently dispatched local work can be undercounted. The local count updates immediately
under the scheduling lock. Each retry reads the latest available sample. KV usage and preemptions
remain diagnostic.

Reserve prompt length minus the chosen worker's confirmed matched tokens, plus a separate explicit
output budget. Charge the full prompt in load-only mode. Track unknown dimensions independently.
Prefill breaks ties when all tied workers have known local prefill and no excess engine count.
Output caps stay separate because a requested maximum may be much larger than actual generation.
A single-choice SSE stream releases its prefill charge on the first observed generated text or
token ID. The outstanding request and output budget remain charged until completion or drop.
Other response shapes retain the prefill estimate until the attempt ends.

When configured, `routing.max_prefill_tokens_per_worker` bounds these outstanding prefill charges
for each worker in this gateway. An exact fit is admissible. The capacity test, choice and charge
share one critical section so concurrent requests cannot spend the same capacity.
[Worked placement example](vllm-integration.md#when-a-warm-worker-has-too-little-prefill-capacity)

## Next scheduler design

1. **Request objectives:** carry an optional TTFT objective alongside the request arrival time.
2. **Cost and admission:** estimate queue delay plus uncached prefill and first-decode delay. Use
   a small model calibrated on real serving observations, with explicit uncertainty and missing-
   data behavior. Raw queue counts cannot be treated as milliseconds. Choose an eligible worker,
   evaluate the remaining TTFT budget, and reserve under the same lock. Reject infeasible work
   with an explicit reason. Start with immediate admit/reject; no gateway queue or tenant fairness
   is necessary for the MVP. Worker load still constrains cache preference.
3. **Stream observation:** parse SSE incrementally on a bounded side path while forwarding the
   original bytes, observe generated-token timing, and feed completion observations back to the
   estimator. Gateway first byte is not model TTFT. Chunk gaps are not necessarily token ITL;
   use engine token timing where client chunks contain multiple tokens. Do not promise ITL control
   from a replica-level scheduler alone.
4. **Operations:** add per-worker draining, verify engine cancellation, and expose decision reasons,
   predicted/observed TTFT, freshness, and rejection metrics. Provide a small dashboard and basic
   Kubernetes manifests using the same process topology.

With stale telemetry, use an explicit conservative fallback and hard caps; do not report a confident
SLO prediction. Recheck worker eligibility when making the decision. Use bounded retention for
observations. Expose the estimator's limits rather than treating a configured deadline as an SLO
guarantee. These are implementation requirements, not a comparative experiment campaign.

## Observability and demonstration

Today `/status` exposes artifact/config identity, worker health/event epochs, residency, and local
load. Response headers expose endpoint, route reason, matched tokens and attempts. Prometheus
tracks requests, failures, cancellation, load filtering, replay/gaps, tokenization/index walk and
first-byte timing. No prompt text is logged by the gateway. The real streaming tool measures
client-observed TTFT and requires a generated event plus `[DONE]` for success.

The finished demonstration should make a request's path visible: warm prefix placement, congestion
changing placement, an infeasible TTFT objective being rejected, disconnect releasing real engine
work, event loss removing affinity until recovery, and draining stopping new assignments. Correct
behavior and clear architectural explanations are the deliverables; beating another scheduler is
not a completion criterion.
