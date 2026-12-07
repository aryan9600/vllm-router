# Real-engine development and demonstration

Use two dedicated real vLLM workers serving the same pinned model, with prefix caching and KV
events enabled. The launch scripts configure the model revision, block size, publication/replay
addresses and topics. The default context length is 2048; Metal uses 256 KV blocks. Worker and
gateway block sizes must match. `VLLM_PYTHON`, `VLLM_MODEL_PATH`, `VLLM_MAX_MODEL_LEN` and
`VLLM_BLOCK_COUNT` can be set as supported by the corresponding launcher; inspect the script
before changing engine options. CUDA's memory settings assume a separate GPU per replica.

## Start and inspect

Build with `cargo build --release --workspace --locked`, install a hardware-appropriate engine
environment, and use the two launch commands in the README. Set `cache_namespace.tokenizer_path`
in `config/router.yaml` to the exact revision's tokenizer file and start:

```sh
target/release/prefix-cache-router --config config/router.yaml
curl -s http://127.0.0.1:3000/status
curl -s http://127.0.0.1:3000/metrics
```

Use another listen port if 3000 is occupied, and pass that URL to the tools with `--gateway`.
Keep `routing.policy: load_aware` for cache demonstrations. `least_outstanding` is useful when
troubleshooting the event path. Readiness is stricter than request eligibility: a missing worker
makes `/ready` fail while other healthy workers can still serve requests.

The checked-in corpus records a historical engine contract, not an installation recipe for the
latest engine. Inspect its `manifest.yaml` for provenance. Re-run the integration check for the
actual installed environment; record `/version` and package versions rather than assuming that
successful corpus decoding establishes compatibility with a different engine release.

## Verify the integration

The check resets both workers' caches. Use dedicated idle workers with no other client traffic;
local gateway outstanding counts cannot detect direct traffic. The explicit `--reset-caches`
flag acknowledges this operation. Model/version/tokenization/context checks run before the reset.

```sh
python3 tools/real_engine.py check \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --tokenizer /absolute/path/to/tokenizer.json \
  --replicas http://127.0.0.1:8001 http://127.0.0.1:8002 \
  --reset-caches \
  --output tools/results/integration.json
```

Optionally add `--engine-version` with the exact `/version` response value. The check:

1. Verifies endpoint order, model identity and the gateway tokenizer artifact hash.
2. Compares actual Rust/engine token IDs for Unicode, whitespace, special strings, and both
   special-token settings, and checks context limits.
3. Resets the real caches and waits for corresponding clear events in gateway state.
4. Warms one worker directly, waits for actual stored-event residency, then sends the same prompt
   through the gateway and requires selection of that worker with confirmed matching blocks.
5. Requires a completed stream and actual cache reuse from usage or engine prefix-hit counters.

A missing hit signal is a failure, not a manufactured success. Aggregate counters are only
attributable here because no unrelated requests run during the check. The tool does not measure
fleet performance or compare routing algorithms.

## Stream one request

```sh
python3 tools/real_engine.py stream \
  --prompt 'Explain how prefill and decode use a KV cache.' --max-tokens 64
```

Generated text goes to stderr; JSON diagnostics go to stdout. Diagnostics include endpoint,
route reason, matched tokens, attempts, client-observed TTFT, usage when available, and completion
status. A success requires a generated-token event and `[DONE]`. Usage-only or finish-only events
do not count as first token. TTFT includes the client's connection setup. This tool does not
measure per-token ITL. `--request-file request.json` accepts a completion request body for longer
or repeated prompts; it does not render chat templates.

## Operational walkthroughs

These exercise real behavior without simulated inference:

- **Warm prefix:** repeat the same sufficiently long prompt after its events reach the index.
  Inspect `x-pcr-route`, matched tokens, worker selection and actual engine cache-hit signals.
- **Concurrent load:** hold several real streams open while sending another request. Observe
  `/status` outstanding counts and the load guard. Request counts remain a coarse estimate;
  this does not demonstrate TTFT-aware admission yet.
- **Worker loss:** stop a worker long enough for HTTP health detection. Observe its epoch and
  residency invalidation, other-worker routing, and resynchronization after restart. A committed
  stream from the failed worker must fail instead of being silently retried with partial output.
- **Client disconnect:** stop a streaming client, then inspect gateway outstanding counts and real
  engine running-request state/logs. Router resource release and engine generation abort are
  distinct checks. Do not infer the second from the first.
- **Event loss:** run this relay before starting the gateway, set only that worker's `kv_events`
  address to the relay, and leave `kv_replay` pointing to the real worker:

  ```sh
  python3 tools/event_relay.py \
    --source tcp://127.0.0.1:6201 --bind tcp://127.0.0.1:6301 \
    --topic qwen-0 --drop-every 5
  ```

  The relay needs `pyzmq`; it forwards original multipart frames except selected drops. A gap
  becomes detectable on a later received sequence. Inspect replay counters and affinity recovery.
  Making replay unreachable should invalidate failed sessions and leave load-based fallback.
  Restore the original event address after the walkthrough.

Use `pcr-event-tool capture`, `inspect`, and `replay` to diagnose the protocol. Replaying a recorded
corpus is a wire/state test, not a replacement for a real inference worker.

## Development checks

```sh
cargo fmt --all -- --check
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
python3 -m unittest discover -s tools -v
```

The tests cover invariants and parser behavior, not invented engine performance. Live checks need
loopback access and real device support. Keep outputs in ignored `tools/results/`. Historical
`bench/results/` remains untouched; its archived benchmark tools are not part of the maintained
workflow.

## Inspect engine telemetry

`/status` includes a `telemetry` object for each endpoint with a sample, scrape age, last error,
scrape/failure counts and `usable`. Default collection settings are a 1-second interval, 500-ms
whole-scrape timeout, 3-second stale threshold, and 4-MiB body limit. The YAML `telemetry` section
controls all four settings. Increase the body limit if the worker's metrics response exceeds it.

Prometheus exports `pcr_telemetry_usable`, `pcr_telemetry_age_seconds`,
`pcr_telemetry_scrapes_total`, and `pcr_telemetry_scrape_failures_total` per endpoint. Complete,
fresh observations additionally export `pcr_engine_running_requests`, `pcr_engine_waiting_requests`,
`pcr_engine_kv_cache_usage`, and `pcr_engine_preemptions_total`. Missing/stale engine samples are
omitted. Check usability when graphing engine data; the last sample remains visible in JSON for
troubleshooting. Preemptions can reset and KV usage is in [0, 1].

For example, a worker can report `state: error` alongside a sample showing four running requests.
Check `last_error` for the latest scrape outcome and `age_seconds` for the age of the retained
sample. Load-aware routing uses the gateway's local outstanding count for that worker until a
fresh, complete sample arrives. A fresh sample with zero running and zero waiting requests gives
an actual observed engine count of zero.

To demonstrate collection, inspect status before, during and after a long real generation. Stop
one worker and observe that its telemetry becomes unusable while the other continues to refresh.
Restart it and verify successful fresh scrapes resume. To exercise response bounds without a mock,
start a separate gateway with `telemetry.max_body_bytes: 1`: its metric scrapes should fail while
HTTP health and event synchronization remain independent. Restore the normal bound afterward.
These signals are not yet used for latency prediction or admission.

## Inspecting active work

During an open stream, inspect each endpoint's `load` in `/status`. `reconciled_requests` is
the larger of local outstanding attempts and usable engine running plus waiting counts.
`reserved_prefill_tokens` sums estimates still charged for prefill. Once generated output is
observed, `decoding_requests` increases and the prefill charge drops. The output budget remains
in `reserved_output_tokens` until that attempt ends. Read `unknown_prefill_requests` and
`unknown_output_requests` alongside them.
All four token-accounting gauges are also available in Prometheus with a `pcr_` prefix.
The stream demo prints per-request estimates when the gateway supplies the corresponding headers.

An omitted or ambiguous output cap, beam/best-of requests, batched completion inputs, and budgets
outside the supported positive 32-bit range leave the output budget unknown. Unsupported prompt
shapes leave prefill unknown. With the default configuration both cases can be forwarded.

To exercise prefill admission, set a positive `routing.max_prefill_tokens_per_worker` in the YAML
and restart the gateway. Inspect the effective value under `routing` in `/status`. Send a cold
string prompt longer than the cap to receive HTTP 503 (`prefill_budget_exhausted`). An unsupported
prompt shape such as a batched completion returns HTTP 422 (`unknown_prefill`). In both cases,
`pcr_rejected_total` increases and the worker's selected count stays unchanged on the first
attempt. An unknown output limit alone does not prevent admission.
