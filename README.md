# prefix-cache-router

This workspace contains the event integration, mock vLLM system, and HTTP proxy described in
[`docs/design_v0.md`](docs/design_v0.md). The proxy uses round-robin only when it has no known
prefix residency.

## Workspace crates

- `pcr-kv-events`: vLLM event codec, ZMQ transport, corpus storage, capture, inspection, and
  replay.
- `pcr-mock`: controllable mock vLLM cache, OpenAI-compatible HTTP serving, faults, and local
  replica clusters.
- `prefix-cache-router`: YAML configuration, endpoint health, event-confirmed cache routing,
  transparent proxying, cold-path round-robin fallback, retry, metrics, logging, and shutdown.

## Build and test

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## Run eight mock replicas

```sh
cargo run -p pcr-mock -- --replicas 8
```

The default HTTP ports are `8100` through `8107`. Event ports start at `6100`, and replay
ports start at `7100`.

## Run the router

Update `config/router.yaml` for the upstream addresses, then run:

```sh
cargo run -p prefix-cache-router -- --config config/router.yaml
```

The router serves `/v1/completions`, `/v1/chat/completions`, `/health`, and `/metrics`.

## Run the Qwen vLLM Metal POC

Install vLLM and vLLM Metal in `.venv`. Then start the two tested replicas in separate terminals:

```sh
scripts/run-qwen-metal-replica 8001 6201 7201 qwen-0
scripts/run-qwen-metal-replica 8002 6202 7202 qwen-1
```

Set `cache_namespace.tokenizer_path` in `config/router.yaml` to the absolute path of the model's
`tokenizer.json`. Start the router with the command in the prior section.

Send the same `/v1/completions` request twice. The first request uses the round-robin fallback.
After the store event arrives, the second request uses the replica with the confirmed cached
prefix. The following counters show the two decisions:

```sh
curl -fsS http://127.0.0.1:3000/metrics | \
  rg 'pcr_(cache_affinity|fallback)_routes_total'
```

The event publisher address in the launcher uses `tcp://*:<port>` because vLLM must bind that
socket. The router uses `tcp://127.0.0.1:<port>` because it connects to the publisher.

## Event corpus tools

```sh
cargo run -p pcr-kv-events --bin pcr-event-tool -- inspect \
  --input corpus/vllm-metal-qwen2.5-0.5b-instruct/wire-corpus.yaml
```

Use `pcr-event-tool capture --help` and `pcr-event-tool replay --help` for transport options.
