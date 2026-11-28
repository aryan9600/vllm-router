# AtlasKV

A Rust inference gateway evolving into an SLO-aware scheduler for real vLLM replicas.
The project demonstrates inference request placement, KV-cache residency, streaming lifecycle
management, and overload handling. The current implementation is a cache- and load-aware gateway;
it accounts for token work and live engine load. Latency prediction and SLO admission are next.

The MVP architecture is one gateway/scheduler process serving one pinned model across two real
workers. vLLM owns GPU execution, continuous batching, and KV allocation. AtlasKV chooses the
worker and controls admission. Existing Rust package and binary names remain `prefix-cache-router`
and `pcr-kv-events`.

## What works today

- Transparent `/v1/completions` and `/v1/chat/completions` forwarding, including SSE streams.
- Confirmed prefix residency derived from real KV events, with removals, epochs, sequence tracking,
  bounded replay, and invalidation after detected failures.
- Cache-aware placement reconciles engine queue and running counts with local outstanding requests.
  It atomically reserves estimated prefill and output budgets through completion or drop.
- Request-count admission limits, bounded bodies, connect/upload/first-response/stream/total
  deadlines, pre-commit retries, and bounded gateway shutdown.
- Independent bounded worker telemetry collection: running/waiting requests, KV utilization,
  preemptions, freshness and collection errors.
- Prometheus metrics, `/health`, `/ready`, `/status`, and response headers explaining placement.
- Real-engine tokenizer parity and cache-hit checks, a streaming demo, and recorded-event tests.

Affinity supports string completions and plain-text chat using the pinned Qwen template.
Tool calls, multimodal messages, batched prompts, adapters and salted requests use load-based
placement. Cache support is limited
to local GPU, full-attention group zero without adapters. Dropping the upstream stream releases gateway resources;
engine-side cancellation must be verified separately.

Start with [how AtlasKV integrates with vLLM](docs/vllm-integration.md) for a worked example of tokenization, cache events, and replica selection.

Read [the architecture](docs/code_design.md), [the scope audit and remaining work](docs/project_audit.md),
and [the real-engine runbook](docs/development.md).

## Build and test

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
python3 -m unittest discover -s tools -v
cargo build --release --workspace --locked
```

There is no mock inference backend. Unit tests exercise protocol/state/ownership invariants;
transport tests bind loopback sockets. Integration checks require real engines.

## Run

Install a vLLM environment for your hardware, then start two replicas in separate terminals:

```sh
scripts/run-qwen-metal-replica 8001 6201 7201 qwen-0
scripts/run-qwen-metal-replica 8002 6202 7202 qwen-1
```

For CUDA, use `scripts/run-qwen-cuda-replica` with the same four arguments and a fifth GPU index,
assigning a separate GPU to each replica. Launchers use `.venv/bin/python` unless `VLLM_PYTHON`
is set. They pin the Qwen model/tokenizer revision; the Metal launcher's `VLLM_MODEL_PATH` can
point to downloaded weights. Two Metal replicas share the device and suffice for functional demonstrations.

Set the exact `tokenizer.json` path in `config/router.yaml`, then:

```sh
target/release/prefix-cache-router --config config/router.yaml
python3 tools/real_engine.py stream --prompt 'Explain prefix caching in one paragraph.'
```

`routing.policy: load_aware` is the default. `least_outstanding` is available for troubleshooting
without affinity. `/ready` requires all configured workers to be healthy and compatible, plus
synchronized event sessions in load-aware mode; the request path can still use healthy workers
when readiness is false. `/health` reports process liveness only.

The project no longer includes policy sweeps or comparative reporting. Existing local run data
under ignored `bench/results/` is preserved. Success for the MVP is a working, understandable
system with observable placement, admission, cancellation, and recovery behavior.
