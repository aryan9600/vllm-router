# vLLM Metal Qwen event corpus

This corpus contains raw `MessagePack` payloads captured from the vLLM ZMQ event publisher.
Each `*.payload.b64` file is the exact payload frame encoded as Base64. Line breaks are not part
of the frame.

The manifest records the raw topic and sequence frames, payload checksums, runtime versions,
engine settings, and request inputs. Replay returned the four live frames without byte changes,
then returned the documented `-1` end marker.

`wire-corpus.yaml` is the portable input for `pcr-event-tool inspect` and
`pcr-event-tool replay`. The detailed manifest and separate payload files remain the audit form.

Reset events are emitted on the next scheduler step. The first clear event is in the same batch
as the initial store. A one-token prompt caused the final clear event to be published without a
new stored block.

The nightly vLLM Metal release asset was no longer available when the manifest was written. The
manifest therefore records its original wheel identity and the SHA-256 digest of its installed
`RECORD` file. It does not claim that this digest is the wheel digest.
