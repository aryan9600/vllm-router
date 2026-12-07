# How AtlasKV routes requests using vLLM's KV cache

Suppose a client sends a long prompt, then sends it again with a follow-up question appended. During
**prefill**, the model processes the prompt and computes attention keys and values for its tokens.
During **decode**, each new token can attend to those earlier tokens using their cached keys and
values. With automatic prefix caching enabled, a vLLM worker can also reuse complete blocks from an
earlier request that began with the same token sequence. This can save prefill work on the
follow-up.

Each worker owns its GPU memory and decides which blocks it can reuse or evict. AtlasKV can choose
the worker. To do that, it needs to answer two questions: which prefix does the incoming request
need, and which workers recently reported storing it? The request tokenizer answers the first. A
stream of cache events from each worker answers the second. **Router keys** let AtlasKV join the two
answers.

## Two paths through the gateway

These paths run concurrently. Background tasks maintain a view of each replica. A request reads
that view and adds a local reservation as soon as it selects a worker.

### 1. Background synchronization, per replica

```mermaid
flowchart TD
    W["vLLM replica"]
    W -->|HTTP health result| H["Update HTTP health and endpoint snapshot"]
    W -->|HTTP metrics response| M["Record engine load, sample age and scrape errors"]
    M --> O["Expose telemetry in gateway status and metrics"]
    M --> V2["Fresh running and waiting counts available to the load guard"]
    W -->|ZMQ PUB to SUB| L["Receive topic, sequence and event batch"]
    L --> S{"Sequence in this session?"}
    S -->|Duplicate| D["Ignore frame"]
    S -->|Expected| A["Decode and apply batch for the current epoch"]
    S -->|Gap| R["Mark recovering and request replay from first missing sequence"]
    B["Subscribe and open a new epoch"] -->|Initial replay from zero| P["Read retained frames"]
    R --> P
    P -->|Contiguous replay complete| A
    P -->|Failure or incomplete gap recovery| F["Invalidate session and reconnect"]
    S -->|Detected publisher restart| F
    F --> B
    A --> I["Update engine hash mappings and per-worker prefix residency"]
    I --> V["Make synchronized, epoch-matching entries available to placement"]
    H -->|Detected outage| X["Exclude worker and invalidate its event epoch"]
```

On startup the subscriber connects before replay begins so live publications can queue during
bootstrap. During gap recovery the router holds the live frame that exposed the gap. It resumes
live processing after replay catches up, applying the held frame only if still needed. Metrics are
an independent HTTP observation. The proxy reads worker eligibility and cache residency for
placement, while operators can inspect engine load and scrape freshness alongside the decision.
[Event ingestion][ingestion] · [Health probes][health] · [Metrics collection][telemetry]

### 2. Proxy path, per request

```mermaid
flowchart TD
    C["Client sends a completion or chat request"] --> P{"Admission permit available?"}
    P -->|No| Busy["Return 503"]
    P -->|Yes| J["Read bounded body, parse JSON and validate model"]
    J --> T{"Can AtlasKV derive cache keys for this prompt?"}
    T -->|Yes| K["Tokenize locally and chain keys for complete blocks"]
    T -->|No| U["Continue without prefix matches"]
    K --> E["Read healthy, compatible endpoints and exclude previous attempts"]
    U --> E
    E --> Fit["Estimate prefill for each worker and apply optional budget"]
    Fit -->|Unknown prompt with budget enabled| Unknown["Return 422"]
    Fit -->|No worker fits budget| Full["Return 503"]
    Fit -->|Candidates remain| Mode{"Configured policy?"}
    Mode -->|least_outstanding| Min["Prefer fewest outstanding attempts"]
    Mode -->|load_aware| G["Keep workers within minimum reconciled count plus slack"]
    G --> Match{"Any contiguous prefix match in synchronized residency?"}
    Match -->|No| Tie["Lowest reconciled count, then least known reserved prefill"]
    Match -->|Yes| Max["Keep longest prefix matches"]
    Max --> Tie
    Min --> Reserve["Break ties by rotating order and reserve under the selection lock"]
    Tie --> Reserve
    Reserve --> Send["Forward original body to selected vLLM replica"]
    Send -->|Eligible pre-commit retry| Retry["Release attempt reservation"]
    Retry --> E
    Send -->|Commit response| Stream["Forward response with placement headers"]
    Stream -->|First observed generation on an eligible stream| Decode["Release prefill charge"]
    Decode --> Done
    Stream --> Done["Release reservation and permit on completion, error or drop"]
```

Each attempt reads a fresh endpoint snapshot. If no worker qualifies on the first attempt, the
gateway returns 503. The reservation counts outstanding work on that endpoint immediately, even
before the next telemetry scrape. The gateway keeps the admission permit across retries. The
worker performs its own cache lookup when it executes the forwarded request.
[Proxy lifecycle][proxy] · [Endpoint selection][scheduler]

## What lives on a worker

In this deployment, a **worker** is one routed vLLM replica with its own local cache. Each attention
layer computes a **key** and a **value** for a token. A later token uses its query to score earlier
keys, then combines the corresponding values. Keeping those tensors lets the engine reuse the work
already done for the earlier positions. Each new output token still requires a decode step.

vLLM manages that memory in a **block pool**. A physical block has an ID local to the engine. A
request's **block table** puts those IDs in token order, so consecutive parts of the prompt can
occupy different places in GPU memory. With **automatic prefix caching** (APC), two requests with
the same initial tokens can reference the same computed blocks. The physical IDs stay inside vLLM.
AtlasKV gets content hashes and token IDs through events. [vLLM's prefix caching design][apc]

When a request finishes, vLLM releases its references to the blocks. A block with zero active
references can sit in the **free queue** and still hold a reusable prefix. Another request can hit
that prefix and acquire a reference, or the allocator can reclaim the slot for different tokens.
Reclaiming the slot evicts its old cached content. This explains why AtlasKV releases the request's
routing reservation at stream completion but keeps the worker's prefix entries until a removal,
clear, or session invalidation arrives. [vLLM's block lifecycle][apc]

## From prompt text to blocks

For `/v1/completions` with a string prompt, the gateway reads the configured `tokenizer.json`,
encodes the prompt locally, and groups the resulting token IDs into complete blocks. It loads the
tokenizer once and forwards the original request bytes to vLLM. `add_special_tokens` defaults to
`true` on this path. A request can explicitly set it to `false`. An extra token near the start can
shift every subsequent block boundary, which is why the tokenizer revision and encoding options
matter even when the visible text looks identical.
[Request canonicalization](../crates/prefix-cache-router/src/canonicalize.rs)

The checked-in Qwen capture illustrates the boundary. A **61-token prompt with 16-token blocks**
produced three stored blocks. The gateway can derive keys for tokens 1–16, 17–32, and 33–48.
The remaining 13 tokens go to the engine as part of the prompt. When the client extended the prompt
to 85 tokens, vLLM reported two additional blocks. The first of those blocks crosses the old end of
the prompt. [Capture manifest](../corpus/vllm-metal-qwen2.5-0.5b-instruct/manifest.yaml) ·
[Decoded block shapes](../crates/pcr-kv-events/tests/metal_corpus.rs)

For `POST /v1/chat/completions`, the conversation arrives as a `messages` array. AtlasKV renders
string-valued system, user, and assistant turns with the pinned Qwen2.5 Instruct template. This
adds role delimiters, a default system message when needed, and the assistant generation prompt by
default. AtlasKV tokenizes the resulting string once, then derives the same block keys as for a
completion. The worker receives the original messages. Tools, multimodal content, continuation
and template overrides use load-based placement. See [chat rendering][chat].

The gateway reads `chat_template.jinja` beside `tokenizer.json` at startup. If the file is absent,
it reads the template string embedded in `tokenizer_config.json`. It compares the SHA-256 digest
of those bytes with the template its renderer implements. A mismatch disables chat prefix matching
for that gateway process. String completion prompts still use the configured tokenizer. Look for
`manifest.qwen_chat_affinity` in `/status`. Use the same default template on the replicas and the
gateway. The real-engine check compares chat token IDs with each replica and checks cache reuse
through the chat endpoint.

## The wire protocol, from publication to token blocks

A ZMQ **frame** is one byte string in a multipart message. One live publication has exactly three
frames. For sequence 1 of the checked-in capture they decode as follows.

| Frame | Encoding | Captured value |
| --- | --- | --- |
| 0 | Topic bytes | `qwen` |
| 1 | Unsigned 64-bit big-endian sequence | `00 00 00 00 00 00 00 01` |
| 2 | MessagePack array | Timestamp, ordered list of events, data-parallel rank 0 |

The sequence counts whole publications. One publication can contain a clear followed by a store,
both at the same sequence. Rank identifies the engine's data-parallel member and is optional in
the decoder. AtlasKV associates each publication with the configured endpoint and its local session
epoch. ZMQ subscribes by topic prefix, and the ingestion code checks the exact topic before applying
a batch. [Socket framing][transport] · [Wire types][wire] · [Captured publications][capture]

The only event in sequence 1 was a `BlockStored`. Here are the fields used to reconstruct its chain.
The two slices of token IDs below form one flat array on the wire.

```text
parent_block_hash = 349343159026875492
block_hashes      = [5137536395154280062, 17217995988633136447]
block_size        = 16
token_ids[0:16]  = [18526, 13, 24708, 13440, 21619, 9477, 31204, 1147,
                    1915, 38997, 18526, 13, 358, 6089, 83995, 12459]
token_ids[16:32] = [11834, 10908, 37590, 7861, 292, 2248, 8938, 13,
                    358, 6089, 83995, 12459, 11834, 10908, 37590, 7861]
extra_keys        = [null, null]
```

For each hash at position `i`, the decoder takes exactly `block_size` token IDs starting at
`i * block_size` and the optional extra key at position `i`. It rejects a mismatched token count or
a supplied extra-key array of the wrong length. A removal needs only the engine hashes and their
scope. A clear applies to the publishing endpoint. [Batch validation][codec]

Replay uses a separate ZMQ connection. These are the frames seen by the gateway's DEALER socket.
The worker's ROUTER socket also sees a client identity envelope used to send replies back.

```text
Request        [empty, first wanted sequence as 8 big-endian bytes]
Event reply    [empty, topic, sequence, MessagePack batch]
End of replay  [empty, empty, signed -1 as eight FF bytes, empty]
```

The end marker closes one replay response. Suppose the last applied sequence was 10 and the
subscriber receives 13. It holds 13 and asks for replay starting at 11. The table shows three
possible replies.

| Replay frames before the end marker | What the gateway does with live frame 13 |
| --- | --- |
| 11, 12 | Applies the held frame as the next event and resumes prefix matching. |
| 11, 12, 13 | Discards the held copy because replay already applied 13. |
| 11 only | Ends the session because 12 is still missing and clears its residency. |

On initial subscription there is no held frame. The request starts at zero, but the first retained
sequence can be higher if the publisher has trimmed its buffer. That first sequence establishes
the starting point for continuity checks. Older blocks become visible only if the gateway later
receives enough information to derive their keys.

## Why a block has two identities

- **Engine block hash.** vLLM publishes this hash in cache events. AtlasKV uses it to resolve the
  parent of an incremental store and identify the copy named in a removal. Each lookup is scoped to
  a worker, event epoch, and cache group.
- **Router key.** AtlasKV derives this key from request or event tokens. It identifies the same
  logical prefix across compatible workers. A lookup returns the workers with confirmed copies.

The launch scripts configure vLLM's `sha256_cbor` prefix hashing. AtlasKV treats the published
engine hash as opaque. For its own key it takes the first 128 bits of a BLAKE3 digest. The following
is the logical input to that digest. The implementation defines the exact encoding, including domain
tags, lengths, and presence markers.
[Key derivation](../crates/prefix-cache-router/src/state/key.rs)

```text
namespace = hash(format version, model revision, tokenizer revision, block size, adapter identity)
K1 = block_key(namespace, no parent, tokens 1–16,  extra key if present)
K2 = block_key(namespace, K1,        tokens 17–32, extra key if present)
K3 = block_key(namespace, K2,        tokens 33–48, extra key if present)
```

The parent matters because a token's attention state depends on its preceding context. If two
prompts differ in token 1 but have identical tokens 17–32, their first keys differ. That
difference propagates into their second keys. Two workers that store the same chain under the
configured namespace produce the same router keys. The namespace assumes both deployments really use
the pinned artifacts. The live parity check tests that assumption against the engines.

### Deriving K4 and K5 from the same event

Use the locality and cache-group fields to decide whether to index the event. Then look up its
`parent_block_hash` in this worker's current epoch and group. Sequence 0 established that
`349343159026875492` maps to K3. This supplies the *router key* to use as the parent for K4.
Within a store, each derived key becomes the parent for the next block.

```text
K4 = block_key(namespace, K3, token_ids[0:16],  absent)
K5 = block_key(namespace, K4, token_ids[16:32], absent)

Remember on this worker: 5137536395154280062 -> K4, 17217995988633136447 -> K5
```

On the proxy path, a request containing the same prefix starts at K1 and computes through K5
locally. K4 represents the first 64 tokens and K5 represents the first 80. Two requests sharing
the first 64 tokens but differing at token 65 share K1 through K4 and derive different fifth keys.
A worker that reported the shared chain can therefore match either request through token 64.

For a byte-level implementation, concatenate the following fields in order. All integers use
big-endian encoding. `bytes(x)` means a u64 byte length followed by the bytes of `x`. An optional
field starts with a single byte, 0 for absent or 1 followed by its encoded value for present.

```text
namespace input:
  bytes("prefix-cache-router:namespace"), u32(1), bytes(model revision), bytes(tokenizer revision),
  u32(block size), optional i64 LoRA ID, optional bytes(LoRA name)
namespace = BLAKE3(namespace input)                        # all 32 bytes

block input:
  bytes("prefix-cache-router:block"), namespace, optional 16-byte parent router key,
  u64(number of token IDs), each token ID as u32, optional bytes(encoded extra key)
router key = first 16 bytes of BLAKE3(block input)
```

For an event with a non-null extra key, AtlasKV MessagePack-encodes that decoded value. Supported
string completion requests derive keys with absent adapter and extra-key fields. The engine hash
identifies the mapping to store or consult. Endpoint, epoch, and group scope that mapping. Topic,
sequence, and timestamp describe delivery. All of these can vary across publications or workers
while the same namespace, parent, tokens, and extra key still produce the same router key.
[Hash encoding][keys] · [Event-to-key mapping][index]

## How the gateway learns and forgets residency

**Residency** means a worker holds a copy of a block. The router's index contains metadata about
those copies. The KV tensors stay on the worker. Each worker publishes ZMQ messages containing a
topic, a sequence number, and a MessagePack batch. The Rust event crate checks the wire format and
decodes the batch. The gateway applies its events in order under one index lock. The capture shows
all three kinds of update. [Event decoder](../crates/pcr-kv-events/src/codec.rs) ·
[Residency index](../crates/prefix-cache-router/src/state/residency.rs)

- **Sequence 0.** `AllBlocksCleared`, then `BlockStored`. Clear old mappings. Derive K1 through K3
  from the reported token IDs and remember the engine hash for each.
- **Sequence 1.** Incremental `BlockStored`. Look up the published parent hash, recover K3, and
  derive K4 and K5 from the two new blocks. If the parent is unknown, skip the extension.
- **Sequence 2.** Five `BlockRemoved` events, then `BlockStored`. Resolve removed hashes, decrement
  their copy counts, then index the new six-block store. A key stays resident on that worker while a
  confirmed copy survives.
- **Sequence 3.** `AllBlocksCleared`. Discard that worker's mappings. Other workers retain their own
  entries.

### Following a real engine hash through the index

In sequence 0, the worker published three hashes and 48 token IDs. The decoder pairs each hash
with the next 16 IDs. The third hash was `349343159026875492`. In sequence 1, that same number
appears as `parent_block_hash`, alongside just 32 new token IDs. The worker can describe the
extension without sending the first 48 tokens again. [Captured publications][capture]

Three mappings let AtlasKV answer different questions about that update. Here `W` denotes the
worker that published it, `E` its current event epoch, and `0` its cache group.

```text
(W, E, 0, 349343159026875492) -> K3, reported copies   # resolve a parent or removal
K3 -> {W: (E, reported copies)}                        # find workers holding this prefix
W  -> {K1, K2, K3}                                     # find keys to clean up for W
```

The first lookup supplies K3 as the parent for K4. K4 then becomes the parent for K5 within the
same batch. In sequence 2 the removals name the five old hashes in reverse order and carry no
token IDs. AtlasKV uses the same hash lookup to decrement each key's copy count. The worker ends
that batch with six keys belonging to a different prompt. A request for the old 85-token prompt
would now match zero blocks there, even though the worker has more indexed keys than before.

A **reported copy** counts a store of the same content on that worker. vLLM can have two physical
blocks with identical content. If AtlasKV observes two such stores, removing one leaves the key
available for routing. By contrast, two active requests sharing one physical block give vLLM two
references to that block. AtlasKV tracks reported stores and removals, while vLLM tracks which
requests currently use each block. [Index implementation and copy-count tests][index]

### Which cached blocks does AtlasKV count on each worker?

When worker A publishes a `BlockStored` event, it is saying “I cached these token blocks.”
AtlasKV decides whether to add them to its record of A's cache. Later, if a request begins with
those tokens, the scheduler can use that record to prefer A.

For example, suppose A reports that the first 16 tokens of a prompt are cached on its GPU.
If that block belongs to the base model and the expected cache layout, AtlasKV records a 16-token
prefix on A. If A instead reports the same tokens in remote storage, AtlasKV skips that event.
Sending the request to A would give the request access to A's GPU, while reusing the remote copy
would require a transfer.

AtlasKV checks three properties of the reported blocks:

- **Location.** The block must be in GPU memory. If the event specifies a locality, it must be
  `LOCAL`, meaning the copy is on the reporting worker.
- **Attention layout.** vLLM groups model layers that manage their cache the same way. AtlasKV
  tracks group zero in this deployment. If the event names the attention type, it must be
  `full_attention`, where a token can attend to its entire prefix. A sliding-window layer needs
  only a recent span, so its cached blocks alone cannot establish that the full prefix is present.
- **Model weights.** AtlasKV tracks the base model. It skips blocks computed with a LoRA adapter
  because an adapter changes the weights and can produce different KV values for the same tokens.

Skipping one of these events leaves the worker eligible for requests. A **block-size mismatch**
has a different consequence. If AtlasKV groups tokens in blocks of 16 and A reports blocks of 32,
their block boundaries disagree. AtlasKV marks A incompatible and excludes it from selection for
the rest of that event epoch. [Store and removal filters][index]

### How each worker publishes cache updates

The launchers enable prefix caching and configure a ZMQ event publisher on each replica. In the
gateway config, `kv_events` and `kv_topic` select that replica's live publications. `kv_replay`
points to the same publisher's retained history for recovery. HTTP completions, KV events, and
Prometheus scrapes travel independently. A request sent directly to the worker can warm the index,
because its stores arrive over the same event stream. [Replica configuration][config]

## What “confirmed” means during failure

A **sequence number** orders publications from one publisher. An **epoch** is the gateway's local
generation for a worker's event session. AtlasKV subscribes to live events and bootstraps from the
worker's retained replay history. Lookups require a synchronized session and entries from the
matching epoch. This prevents an old session from restoring mappings that a newer one discarded.
[Event sessions and replay](../crates/prefix-cache-router/src/state/events.rs) ·
[Sequence tracking](../crates/prefix-cache-router/src/state/sequence.rs)

For example, if the gateway expects sequence 11 and receives 12, it marks the worker recovering and
requests replay starting at 11. The worker contributes zero matched blocks during recovery. Once
replay covers the gap, the gateway applies any still-pending live frame and resumes affinity.
Duplicate frames are ignored. A timeout, incomplete replay, or a replay exceeding the configured
limit ends the session and invalidates its index. A detected HTTP outage also invalidates the
worker's epoch.

Synchronization establishes continuity over the events the gateway could recover. A bounded replay
history can omit old stores. A lost final eviction can remain invisible until another sequence
arrives, and a restart can escape detection if both the HTTP outage and the sequence reset go
unseen. A worker can also evict a block between selection and execution. These cases affect the
accuracy of placement. vLLM checks its actual cache and computes whatever the request still needs.

## How the gateway selects an endpoint

For `load_aware`, the gateway starts with healthy, compatible workers and excludes any it already
tried for this request. For each worker it takes the larger of its own outstanding attempt count
and the latest usable engine count (running plus waiting). A missing, partial, failed or stale
scrape leaves the local count as the only input. These counts often describe the same work. For
example, two local attempts and two engine requests yield a reconciled count of two. The engine
publishes aggregates, so overlap with direct traffic can only be estimated.

If a prefill budget is configured, the gateway first excludes workers whose charge would exceed it.
The load guard uses the minimum reconciled count among the remaining workers. The gateway keeps
workers within `minimum + load_slack` of that count. Among them it
prefers the longest contiguous prefix, then the lowest reconciled count. If workers are still tied
with known local prefill and no excess engine requests, it prefers the lowest reserved prefill.
Remaining ties rotate. The troubleshooting policy `least_outstanding` uses local attempt counts
and rotating ties. Selection and reservation share one lock.
[Scheduler](../crates/prefix-cache-router/src/routing/mod.rs) ·
[Stream ownership](../crates/prefix-cache-router/src/proxy/body.rs)

For the 61-token request, suppose A has K1–K3 and B has only K1. With `load_slack: 2`, A at two
outstanding requests and B at zero both qualify. A wins with **48 matched tokens**. If A already has
three outstanding and B has zero, only B qualifies and the match is **16 tokens**. If B has K2 but
lacks K1, its match is zero. Later blocks cannot bridge a hole in the prefix.

### What a worker reservation contains

Suppose the 61-token request asks for up to 32 output tokens. On A, a 48-token match gives a
prefill estimate of **13**. On B, a 16-token match gives **45**. AtlasKV charges the chosen worker
for that estimate and tracks **32** separately as an output budget. The input includes the partial
final block. A retry releases the old reservation and computes a new estimate for the next worker.
The confirmed match is an estimate of reuse. A block-aligned prompt can still require the final
block to be recomputed for logits.

For a successful single-choice SSE stream the first generated text or token ID releases the
prefill charge. Role announcements, usage and prompt-token IDs leave it in place. Echoed,
batched, non-streaming and multi-choice responses hold the charge until the attempt ends.
A malformed or oversized event (64 KiB limit) stops observation. Forwarding continues unchanged.
The outstanding request and output budget stay charged through completion, failure or cancellation.
For plain text completions and supported chats, the proxy returns `x-pcr-prompt-tokens` and
`x-pcr-estimated-prefill-tokens`. An explicit output cap produces `x-pcr-output-budget-tokens`.
For multiple choices the budget is the per-choice cap times `n`. Chat uses
`max_completion_tokens` when supplied and otherwise uses `max_tokens`. Unknown dimensions omit
their corresponding headers.

### When a warm worker has too little prefill capacity

Suppose `routing.max_prefill_tokens_per_worker` is 4096. A request with a 2048-token prompt
arrives. The gateway applies the following test independently to each healthy, compatible worker.

| Worker | Already reserved | Confirmed prefix | New prefill charge | Total if placed | Fits? |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 1024 | 0 | 2048 | 3072 | Yes |
| B | 3584 | 1024 | 1024 | 4608 | No |

A gets the request. Now suppose an earlier stream on B starts generating and releases 2048 tokens
of prefill. B has 1536 reserved. An identical new request would bring B to 2560, so its prefix can
win if B passes the load guard. The earlier stream still counts as outstanding on B during decode.

If every eligible worker exceeds the budget, the gateway returns HTTP 503 with error code
`prefill_budget_exhausted`. If a prompt's token length is unknown, it returns HTTP 422 with
`unknown_prefill` when the budget is enabled. Both checks happen before sending to a worker.
With the budget omitted, unknown-length prompts can still use load-based placement.
The `least_outstanding` policy gives no cache credit and charges the full known prompt length.

This cap covers estimates made by one gateway. Direct worker traffic and reservations issued by
other gateways are outside its accounting. Eviction or recomputation can change the actual GPU
work after selection. The global in-flight limit continues to bound simultaneous gateway requests,
including decode and attempts with an estimated prefill charge of zero.

## Reading a live decision

- **Placement.** `x-pcr-endpoint`, `x-pcr-route`, `x-pcr-matched-tokens`, and `x-pcr-attempts`
  describe the gateway's choice. Matched tokens are the contiguous event-confirmed block count
  multiplied by block size at selection time.
- **Worker state.** `/status` shows HTTP health, event synchronization, epoch, last sequence, cache
  entries, and outstanding attempts. A healthy worker recovering cache events can still serve a
  request through load-based placement. Its `/metrics` scrape independently supplies engine running
  and waiting counts, KV utilization, and cumulative preemptions. The load guard reconciles usable
  engine counts with local reservations.
- **Actual reuse.** The real-engine check compares local token IDs with each engine's `/tokenize`,
  warms one worker directly, waits for its store events, then sends the same request through the
  gateway. It checks engine-reported cached-token usage or a positive change in the worker's
  prefix-hit counter during isolated traffic. This answers whether the selected engine reused work
  for that request. [Real-engine runbook](development.md)

Two observations are especially useful when reading these signals together:

- A worker can report low `kv_cache_usage` while `cache.entries` stays positive. In the V1 block
  pool, utilization measures the fraction of usable blocks outside the free queue. An idle cached
  block can be on that queue and still match a prompt. The gateway's entry count measures distinct
  confirmed router keys on the worker. Neither number alone tells you whether *your* prefix fits.
- Even an exact block match can overestimate the tokens vLLM skips. Consider a 48-token prompt
  with three confirmed 16-token blocks. AtlasKV can report 48 matched tokens. On the local vLLM
  0.34.0 full-attention completion path, the engine must process the last prompt token to obtain
  **logits**, the scores used to choose the first output token. Its cache lookup caps reuse at
  47 tokens, then rounds down to complete blocks. That leaves 32 reusable tokens in this example.
  For the captured 61-token prompt the same rule allows all 48 tokens of its three full blocks.

To inspect the four captured publications locally, run this from the repository root:

```sh
cargo run --locked -p pcr-kv-events --bin pcr-event-tool -- inspect \
  --input corpus/vllm-metal-qwen2.5-0.5b-instruct/wire-corpus.yaml
```

[apc]: https://docs.vllm.ai/en/stable/design/prefix_caching/
[capture]: ../corpus/vllm-metal-qwen2.5-0.5b-instruct/wire-corpus.yaml
[index]: ../crates/prefix-cache-router/src/state/residency.rs
[config]: ../config/router.yaml
[transport]: ../crates/pcr-kv-events/src/transport.rs
[wire]: ../crates/pcr-kv-events/src/wire.rs
[codec]: ../crates/pcr-kv-events/src/codec.rs
[keys]: ../crates/prefix-cache-router/src/state/key.rs
[ingestion]: ../crates/prefix-cache-router/src/state/events.rs
[health]: ../crates/prefix-cache-router/src/endpoint/health.rs
[telemetry]: ../crates/prefix-cache-router/src/telemetry.rs
[proxy]: ../crates/prefix-cache-router/src/proxy/mod.rs
[scheduler]: ../crates/prefix-cache-router/src/routing/mod.rs
[chat]: ../crates/prefix-cache-router/src/canonicalize/chat.rs
