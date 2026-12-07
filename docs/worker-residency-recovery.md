# Worker-local residency recovery

**Proposed design.** After an AtlasKV gateway restarts, it should be able to route the next request
to a worker that still holds its prefix, even if vLLM has discarded the original store event.
The same recovery path must remove credit for a prefix evicted while the gateway was offline.

## Topology and ownership

```text
vLLM replica -- live ZMQ + replay --> worker-local Rust indexer
                                                |
                                         snapshot + changes
                                                v
client ---------------------------------> AtlasKV gateway -- inference HTTP --> vLLM replica
```

Run one indexer per replica. It consumes events while gateways are offline and maintains an
in-memory map for the currently supported local GPU blocks. Each gateway keeps a read-optimized
copy for routing. Recovery traffic runs in the background. The inference request path continues
to read its local index.

Add an optional `residency_index_url` to an endpoint. When configured, the gateway uses that
indexer as its sole source of residency for the endpoint. Existing configurations keep their
direct ZMQ ingestion. HTTP worker health and engine load collection continue independently.
The indexer API is read-only and intended for the gateway on the private worker network.

## When a worker view is usable

Three identities serve different purposes.

- **Worker generation** identifies one engine incarnation. The launcher creates a unique ID and
  generation-specific ZMQ addresses or topic before starting the pair. It supervises their
  lifetimes so a new engine cannot publish into an old indexer's stream. Reusing an endpoint
  name, TCP port, or sequence zero is insufficient to establish identity.
- **View ID** identifies a continuous indexer history. The indexer issues a new ID after its
  own restart or loss of continuity that requires rebuilding from a new baseline. A client
  holding the previous ID must discard its cursor even if the engine stayed up.
- **Gateway epoch** identifies the gateway's current ingestion task for an endpoint. Health
  invalidation or reconnection supersedes it. Only the current task may install or update a view.

The indexer starts in `recovering`. It subscribes first, then requests vLLM replay from zero.
It can establish a baseline from a supervised empty engine with continuous coverage from startup,
a contiguous replay beginning at zero, or an observed `AllBlocksCleared` in this generation.
For a clear in the middle of a batch, apply only the suffix after that clear to the empty map.
A replay beginning at sequence 700 without a clear gives no evidence about earlier stores.

A known gap suspends publication of usable state while the indexer attempts bounded replay.
If replay cannot bridge it, retire the view ID and wait for a valid baseline. An indexer restart
alone cannot recover an engine's old cache from a trimmed log. It must report `recovering`.
Periodically probe the next expected sequence via replay so a final dropped live eviction can be
discovered while it remains in the worker buffer. Expose probe failures and bound the age of a
successful continuity check. Coverage describes observed publications for supported blocks.
Eviction can still race a routing decision.

## Public HTTP API v1

Each configured base URL serves one worker. All responses use JSON. Successful data responses
include `endpoint_id`, `worker_generation`, `view_id`, and `namespace`. The namespace identifies
the model revision, tokenizer revision, block size, and router-key format version. Reject an
identity or namespace mismatch before changing local state.

| Method and path | Contract |
| --- | --- |
| `GET /v1/status` | State, compatibility, identity, next sequence and oldest retained cursor. |
| `GET /v1/snapshot` | One immutable image of supported mappings and the first unapplied sequence. |
| `GET /v1/changes` | Ordered page for one generation, view, and cursor. Empty pages are valid. |

The cursor is the **next** worker publication sequence. A snapshot at cursor 43 includes the
effects of sequence 42. Use decimal strings for sequence numbers and integer engine hashes to
preserve all 64 bits in JSON. One snapshot entry looks like this:

```json
{
  "group": 0,
  "engine_hash": {"kind": "u64", "value": "18446744073709551614"},
  "router_key": "000000000000000000000000000000ab",
  "copies": 2
}
```

The other engine hash encoding is tagged `bytes` with a hex value. Router keys are 16 bytes
encoded as 32 hex digits. A snapshot carries `cursor`, `compatible`, and `entries`. Each
entry has a unique group/hash identity and a positive copy count. These records suffice both
for removing individual copies and for resolving a future store's parent engine hash.
The payload contains derived mappings. Prompt text and token IDs stay off this API.

`/v1/changes` requires `worker_generation`, `view_id`, and `from` (inclusive). The first request
captures `through`, the exclusive high-water mark. Subsequent pages pass that same `through` as
a query parameter. For example:

```http
GET /v1/changes?worker_generation=w7&view_id=v3&from=44&through=45 HTTP/1.1
```

Every response echoes `from`, `through`, `next`, and the contiguous batches
in `[from, next)`. For example, at `from=43`, `through=45`, a one-batch page contains sequence
43 and returns `next=44`. A page can be empty when `from == through`. Intermediate pages
must advance. After catching up, omit `through` on the next poll to capture a newer target.

Each batch carries its sequence, resulting compatibility, and ordered operations:
`set(group, hash, router_key, copies)` replaces the absolute copy count, `remove(group, hash)`
deletes the mapping, and `clear` clears this worker's mappings. Emit a batch even when all
events were filtered out so the cursor advances. Preserve the order of a clear followed by a
store in the same publication.

| Result | Gateway action |
| --- | --- |
| 400, invalid or future cursor | Withdraw affinity and rebootstrap after checking the cursor. |
| 409, generation or view changed | Invalidate this worker's view and start a fresh bootstrap. |
| 410, cursor older than the journal | Discard staging and fetch a new snapshot. |
| 503, recovering or resource limit | Withhold affinity, report the reason, retry with backoff. |

Errors carry a stable `reason` and the current source identity when known.
Bound journal bytes and batches, snapshot bytes and entries, page bytes, and transfer time.
For the two-worker MVP, send a single size-limited snapshot. Exceeding a limit returns an
explicit error. Never truncate an image or split an atomic publication to fit a page.

## Core business logic

**Apply at the worker.** Extract the per-worker store/remove/clear rules from the existing
residency index into a shared Rust component. The indexer validates a batch, resolves parent
hashes, and preserves copy counts and block-size compatibility using those rules. Commit the
map change, journal entry, and next cursor together under one writer. Duplicate sequences do
not increment counts twice. Capture a bounded immutable snapshot and its cursor under the same
writer boundary, then serialize and send outside the lock. [Current residency logic][residency]

**Install at the gateway.** Mark the endpoint recovering. Decode and validate the snapshot into
a private map. Rebuild router-key totals by summing copies for each key and rebuild the reverse
index from the same records. Reject duplicate identities, invalid counts, or overflow. Read and
apply the change pages through a fixed high-water mark, checking identity and sequence on every
page. Publish the resulting map and cursor atomically for the still-current gateway epoch.
Expose it to prefix matching only after installation. A concurrent invalidation wins over a
late installer. Healthy compatible workers can still serve using load while recovery runs.
A known block-size mismatch continues to exclude the worker. [Current event sessions][events]

**Follow live changes.** Poll changes from the installed cursor. Apply each complete publication
and advance the cursor atomically. On a failed poll, gap, source reset, or expiry of the
configured poll freshness limit, withdraw affinity for that worker. Resume from its cursor if
history still covers it, otherwise bootstrap again. Event inactivity is normal for an idle worker.
Successful empty polls renew freshness only while the indexer itself reports usable continuity.

For example, a snapshot at cursor 43 includes prefix P. While the gateway downloads it, the
indexer accepts an eviction of P at sequence 43. The first changes call returns a target of at
least 44. The gateway applies the eviction before publishing the staged map. If 43 has already
fallen out of the journal, it discards the staged map. Events after the captured target are
picked up by subsequent polls. This handoff preserves observed evictions through the target.

## Acceptance checks

1. Replay a recorded worker event stream continuously and compare it with snapshot-plus-changes
   at each cut. Include duplicate stores, last-copy removal, a child store referencing a parent
   from the snapshot, and clear-then-store in one batch.
2. Force an eviction during transfer, journal rollover between pages, truncated responses, and
   a worker restart on the same endpoint. No partial map or superseded task may publish affinity.
3. With real vLLM, warm P on A, stop only the gateway, then advance the worker replay window
   while P remains resident. Inspect restored mappings before resending P. Verify the route
   and confirm engine reuse from request usage or an isolated prefix-hit counter.
4. Repeat with P evicted during downtime. The restored gateway must award zero matched blocks
   for P on A if its first block was evicted. Separately start the indexer against trimmed
   history with no known baseline and verify that it declines to serve a usable snapshot.

Expose generation, view ID, cursor, source state, last successful sync, and failure reason in
gateway status per worker. These distinguish a healthy empty cache from a recovering index.
Implementation can land as a shared state model, the worker indexer, then the gateway consumer
and real-engine checks. Prefill/decode reservation accounting is independent of this protocol.

[residency]: ../crates/prefix-cache-router/src/state/residency.rs
[events]: ../crates/prefix-cache-router/src/state/events.rs
