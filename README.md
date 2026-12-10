# AtlasKV

AtlasKV is a Rust inference gateway that routes requests across vLLM replicas serving the same
model. When a client sends the same tokens on its next turn, one replica may already
have most of the prompt in its KV cache. AtlasKV tracks which replica holds that prefix and
whether it has room to process the rest.

## Architecture

One gateway serves both replicas. Solid arrows show the request and response path. Dotted arrows
show how background tasks keep the scheduler's view of each worker up to date.

```mermaid
flowchart TD
    accTitle: AtlasKV gateway and vLLM replicas
    Client["Inference client"] <-->|HTTP, including SSE| Proxy
    subgraph Gateway["AtlasKV · one Rust process"]
        Proxy["HTTP proxy and tokenizer"] -->|Prompt length and prefix keys| Pick
        Pick["Scheduler and local reservations"] -->|Worker choice| Proxy
        Cache["Prefix residency index"] -.-> Pick
        Load["Worker health and engine load"] -.-> Pick
    end
    Proxy <-->|Selected replica| Fleet["vLLM replicas A and B · each owns its KV cache"]
    Fleet -.->|ZeroMQ block events| Cache
    Fleet -.->|HTTP health and metrics| Load
```

## When does a warm cache win?

Suppose a 2,048-token prompt arrives. Worker B already has its first 1,024 tokens cached.
Worker A has never seen it. With a prefill budget of 4,096 tokens per worker, the decision looks
like this. *Prefill* is the work a model does to process input before it generates output.

| Worker | Prefill already reserved | New prefill needed | Total if selected |
| --- | ---: | ---: | ---: |
| A · cold | 1,024 | 2,048 | 3,072 |
| B · warm | 3,584 | 1,024 | 4,608 |

**A gets the request.** B would save half the prompt work, but taking it would exceed the budget.
A moment later, another stream on B produces its first token and releases a 2,048-token prefill
reservation. B now has room for the same prompt and can win on cache affinity while that earlier
stream is still generating.

## How the scheduler chooses a worker

For each attempt, the default `load_aware` policy considers healthy, compatible workers the
request has yet to try. It counts only consecutive cached blocks from the start of the prompt.
A worker gets zero cache credit while it recovers from a gap in its event stream.

```mermaid
flowchart TD
    accTitle: Worker selection under the load-aware policy
    Match["Find each worker's longest confirmed prefix"] --> Budget{"Prefill budget enabled?"}
    Budget -->|Yes| Fit["Keep workers with room for prompt tokens minus matched tokens"]
    Fit -->|Unknown prompt length| Unknown["422 · unknown prefill"]
    Fit -->|None fit| Full["503 · prefill budget exhausted"]
    Fit -->|At least one fits| Guard
    Budget -->|No| Guard["Keep workers within load slack of the least busy candidate"]
    Guard --> Rank["Prefer longest prefix, then lowest load"]
    Rank --> Reserve["Break ties and reserve the chosen worker under the same lock"]
    Reserve --> Send["Forward the original request"]
```

Load is the larger of the gateway's outstanding count and the worker's fresh running-plus-waiting
count. Without a usable scrape, the gateway uses its own count. If prefix length and load tie,
it prefers less reserved prefill when it can account for all tied workers' load. Remaining ties
rotate. The budget check and reservation share a lock so concurrent attempts cannot spend the
same capacity.

On supported single-choice streams, the first generated text or token ID releases prefill. The
request slot and output reservation stay held until the attempt ends. A client disconnect drops
the upstream body. Retries end at response commitment.

Both `/v1/completions` and `/v1/chat/completions` support streaming and non-streaming requests.
Cache affinity covers string prompts and plain-text chat with the pinned Qwen template.
Other shapes, including tool calls and batched prompts, use load-based routing by default.
The per-worker prefill budget is opt-in. When enabled, unknown prompt lengths receive HTTP 422
and requests that exceed every eligible worker's remaining budget receive HTTP 503.

## See a routing decision

Build the gateway with `cargo build --release --workspace --locked` and install vLLM for your
hardware. On Apple Silicon, start one replica per terminal. Both share the Metal device.

```sh
scripts/run-qwen-metal-replica 8001 6201 7201 qwen-0
scripts/run-qwen-metal-replica 8002 6202 7202 qwen-1
```

On CUDA, use `scripts/run-qwen-cuda-replica` with a fifth argument for the GPU index, one GPU
per replica. Both launchers pin the Qwen model and tokenizer revision and use `.venv/bin/python`
unless you set `VLLM_PYTHON`. On Metal, `VLLM_MODEL_PATH` can point to local weights.

Set `cache_namespace.tokenizer_path` in `config/router.yaml` to that revision's `tokenizer.json`.
To try the budget from the example, uncomment `max_prefill_tokens_per_worker: 4096`. Start the
gateway in a third terminal.

```sh
target/release/prefix-cache-router --config config/router.yaml
```

From another terminal, run this command twice to give the second request a prefix it can reuse.

```sh
python3 tools/real_engine.py stream \
  --prompt 'A coding agent sends the same source file to a language model on every turn.
Explain what the GPU can reuse when only the question at the end of the prompt changes.'
```

Alongside the generated text, the demo prints the selected endpoint, the matched prefix length
and the estimated prefill tokens. After a worker publishes its cache events, look for
`"route": "cache_affinity"` in the next decision. The integration check also verifies actual reuse
against vLLM's usage or cache-hit counters. [Real-engine runbook](docs/development.md)

## Inspect and test

- `/status` shows per-worker reservations, cache state and the latest engine scrape. `/metrics`
  exposes Prometheus counters and gauges.
- `/health` reports gateway liveness. `/ready` requires all configured workers to be healthy and
  compatible, plus synchronized event streams in load-aware mode. Individual requests can still
  use a healthy subset.

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
python3 -m unittest discover -s tools -v
```

The test suite exercises stream cleanup, concurrent admission and recovery using captured vLLM
event frames and loopback transport tests. For a walkthrough from prompt tokens to worker
selection, read the [vLLM integration guide](docs/vllm-integration.md). For the Rust request path
and planned SLO-aware scheduling work, see the [architecture](docs/code_design.md).
