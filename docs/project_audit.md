# Scope audit: inference engineering showcase

Audit date: 2026-11-26. This describes the code after the scope cleanup, not completed SLO features.

## What we already have

| Capability | Assessment | Decision |
| --- | --- | --- |
| Real vLLM HTTP data plane | Completions/chat pass-through, SSE, original-byte forwarding | Keep; it is the serving foundation |
| Resource ownership | Atomic selection/reservation; permits and reservations released through stream lifetime | Implemented with prefill and output token reservations |
| Basic overload protection | Global request cap and body/time bounds; immediate rejection | Keep; distinguish from SLO admission |
| Health and failures | HTTP probes, bounded pre-commit retries, stream error propagation, bounded shutdown | Keep; add worker draining and engine cancellation verification |
| Event-based residency | Real stores/removals/clear, epochs, copies, gap replay, mismatch diagnostics | Keep; this is substantial inference-specific engineering |
| Tokenization | Shared completion tokenizer, pinned Qwen text chat renderer and parity CLI | Keep; tool-call rendering remains open |
| Placement | Cache locality with reconciled request counts and prefill tie-breaking, load-only fallback | Keep one primary path and an operational fallback |
| Engine telemetry | Independent bounded scrapes, exact model/engine selection, freshness and missing/error states | Fresh running and waiting counts feed the load guard |
| Diagnostics | Status, routing headers, Prometheus counters and timing | Keep; add engine load, SLO and generated-token observations |
| Real-engine tooling | Token parity, event/key agreement, actual reuse check; capture/replay and event drop relay | Keep as integration demonstrations |
| Tests | Stream ownership/deadlines, scheduler, health epochs, residency, sequence and real wire corpus | Keep; correctness tests are relevant to the showcase |

## Removed from the maintained scope

- Five-policy benchmark matrix, scheduled-arrival workload generation, statistical summaries,
  and matplotlib comparison reports. These serve a performance study rather than the selected MVP.
- Selectable round-robin, prefix-hash, and affinity-only baselines; the benchmark CLI policy override
  and prefix-hash-only configuration/key helper. Cache affinity remains inside the primary scheduler.
- Unused publisher delay/replay-disable controls left over from simulation tooling. Protocol replay,
  bounded-publication tests, and event-drop/restart controls exercised by tests remain.
- The obsolete original RFC and benchmark runbook, replaced by a current architecture and real-engine
  development runbook. No mock inference backend is restored.

Historical local results, model downloads and environment records in ignored `bench/results/` were
preserved. Retired tooling/docs were copied to `bench/results/retired-tooling/` before removal from
active source. That local archive is not a maintained or checked-in deliverable.

Configuration migration: remove `routing.prefix_hash_blocks`; select `routing.policy: load_aware`
or `least_outstanding` in YAML. The removed policies and `--policy` flag are no longer accepted.
Unknown fields continue to fail validation rather than silently changing routing behavior.

## Remaining MVP work, in order

| Step | Concrete deliverable | What it demonstrates |
| --- | --- | --- |
| 1. Live engine telemetry — implemented | Timestamped running/queued/KV/preemption snapshots, freshness and failure diagnostics | Independent observations with freshness-aware load reconciliation |
| 2. Request/work model — implemented | Prompt/output budgets, exact pinned chat rendering, reconciled work reservations | Prefill versus decode cost, cache identity, concurrent admission correctness |
| 3. TTFT-aware admission | Simple measured estimator, per-request objective, atomic admit/reject and reserve, explicit reasons | Scheduling under load and overload protection with honest prediction limits |
| 4. Lifecycle and visibility | Real engine cancellation check, per-worker drain, bounded SSE observations, dashboard | Operating an inference service and explaining its decisions |
| 5. Packaging | Basic Kubernetes manifests, documented two-worker demo and failure walkthrough | Deployment and operational ownership |

Small real-engine calibration and integration checks are still needed to make latency estimates
and cancellation behavior meaningful. There is no requirement for policy leaderboards, statistical
superiority, repeated traffic sweeps, or resume performance claims.

The present gateway is a strong starting point, but it is not yet SLO-aware. Its first-byte metric
is not TTFT; its request cap is not latency admission; its reconciled request count estimates pressure from aggregate telemetry;
and its process shutdown is not worker draining. Keeping those distinctions clear makes the
project easier to explain and avoids overstating the implementation.

## Deliberately deferred

Multi-gateway consensus/shared reservations, multiple models or tenants, fairness/priority queues,
prefill/decode disaggregation, KV transfer/offload/eviction control, autoscaling, a Go control plane,
and upstream scheduler integration. None is necessary to demonstrate the selected end-to-end
inference scheduling responsibilities. Add them only when a concrete use case requires them.

## Cleanup verification

The cleanup passed 37 Rust tests, two Python parser tests, Clippy with warnings denied, formatting,
release build, Python compilation and launcher syntax checks. A real local two-replica Metal check
with engine `/version` `0.34.0` passed 20 tokenizer cases per replica, selected the event-confirmed
worker with 160 matched tokens, and observed a 160-token increase in its engine cache-hit counter.
A separate cold request completed through the least-outstanding fallback. The local check result
is in ignored `tools/results/integration.json`; services started for it were stopped afterward.
This verifies the retained integration, not SLO behavior or comparative performance.

## Telemetry milestone verification

The telemetry implementation passed 42 Rust tests, Clippy with warnings denied, formatting and a
release build. Live validation with two local vLLM 0.34.0 Metal workers confirmed complete fresh
samples, independent collection after worker loss, and actual response-body limit enforcement.
A separate gateway with a one-byte telemetry limit retained healthy/ready status while rejecting
its metrics bodies. Existing tokenizer/cache-reuse/streaming checks also passed. Local snapshots
are in `tools/results/telemetry-fresh.json`, `telemetry-body-bound.json`, and
`telemetry-worker-loss.json`. These checks did not validate load prediction, SLO admission, or
nonzero preemption behavior. All check-owned services were stopped afterward.
