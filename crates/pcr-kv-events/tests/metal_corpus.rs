use std::{fs, path::Path};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use pcr_kv_events::{CacheEvent, EventCorpus, decode_event_batch, encode_event_batch};
use sha2::{Digest, Sha256};

const CORPUS_ROOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/vllm-metal-qwen2.5-0.5b-instruct"
);
const TOPIC_BASE64: &str = "cXdlbg==";

struct FrameExpectation {
    sequence: u64,
    sequence_base64: &'static str,
    payload_file: &'static str,
    payload_sha256: &'static str,
    event_kinds: &'static [EventKind],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EventKind {
    Stored,
    Removed,
    Cleared,
}

const FRAMES: &[FrameExpectation] = &[
    FrameExpectation {
        sequence: 0,
        sequence_base64: "AAAAAAAAAAA=",
        payload_file: "live/000-reset-and-initial-store.payload.b64",
        payload_sha256: "f00f94d6889653123ad7fdc7263e73e1b9214719d0cdd244e4e33ab592ae3698",
        event_kinds: &[EventKind::Cleared, EventKind::Stored],
    },
    FrameExpectation {
        sequence: 1,
        sequence_base64: "AAAAAAAAAAE=",
        payload_file: "live/001-incremental-store.payload.b64",
        payload_sha256: "5d69fb19ad0c32dcdc5e52d9eba4552d692d82e47f2f3543ecbdf32f581937f3",
        event_kinds: &[EventKind::Stored],
    },
    FrameExpectation {
        sequence: 2,
        sequence_base64: "AAAAAAAAAAI=",
        payload_file: "live/002-eviction.payload.b64",
        payload_sha256: "cfd513d9c1392c4af8d38fe284a0c585152f9b1104cdae8666d47be14009e5ef",
        event_kinds: &[
            EventKind::Removed,
            EventKind::Removed,
            EventKind::Removed,
            EventKind::Removed,
            EventKind::Removed,
            EventKind::Stored,
        ],
    },
    FrameExpectation {
        sequence: 3,
        sequence_base64: "AAAAAAAAAAM=",
        payload_file: "live/003-final-clear.payload.b64",
        payload_sha256: "e27b381edb979d5b80e65bcdaad1253210f170392cd81e0290b54399f05ca90d",
        event_kinds: &[EventKind::Cleared],
    },
];

#[test]
fn decodes_the_live_metal_corpus() {
    let topic = decode_base64(TOPIC_BASE64);
    assert_eq!(topic, b"qwen");

    for expected in FRAMES {
        let sequence = decode_sequence(expected.sequence_base64);
        assert_eq!(sequence, expected.sequence);

        let payload = load_payload(expected.payload_file);
        assert_eq!(sha256(&payload), expected.payload_sha256);

        let batch = decode_event_batch(&payload).expect("captured payload must decode");
        let actual_kinds = batch.events.iter().map(event_kind).collect::<Vec<_>>();
        assert_eq!(actual_kinds, expected.event_kinds);
    }
}

#[test]
fn preserves_the_observed_store_shapes() {
    let initial = decode_frame(0);
    let CacheEvent::BlockStored(initial_store) = &initial.events[1] else {
        panic!("expected the initial store event");
    };
    assert_eq!(initial_store.blocks.len(), 3);
    assert!(initial_store.parent_hash.is_none());

    let extension = decode_frame(1);
    let CacheEvent::BlockStored(extension_store) = &extension.events[0] else {
        panic!("expected the extension store event");
    };
    assert_eq!(extension_store.blocks.len(), 2);
    assert!(extension_store.parent_hash.is_some());

    let eviction = decode_frame(2);
    let CacheEvent::BlockStored(eviction_store) = &eviction.events[5] else {
        panic!("expected the eviction store event");
    };
    assert_eq!(eviction_store.blocks.len(), 6);
}

#[test]
fn records_the_replay_end_marker() {
    let end_sequence = decode_base64("//////////8=");
    let bytes: [u8; 8] = end_sequence
        .try_into()
        .expect("end marker must have eight bytes");

    assert_eq!(i64::from_be_bytes(bytes), -1);
}

#[test]
fn round_trips_captured_events_through_the_domain_encoder() {
    for index in 0..FRAMES.len() {
        let original = decode_frame(index);
        let encoded = encode_event_batch(&original).expect("validated batch must encode");
        let decoded = decode_event_batch(&encoded).expect("encoded batch must decode");
        assert_eq!(decoded, original);
    }
}

#[test]
fn portable_wire_corpus_matches_the_audit_payloads() {
    let corpus = EventCorpus::read(Path::new(CORPUS_ROOT).join("wire-corpus.yaml"))
        .expect("portable corpus must parse");
    assert_eq!(corpus.frames.len(), FRAMES.len());
    for (index, frame) in corpus.frames.iter().enumerate() {
        let publication = frame.decode().expect("portable frame must decode");
        assert_eq!(publication.sequence, FRAMES[index].sequence);
        assert_eq!(
            publication.payload.as_ref(),
            load_payload(FRAMES[index].payload_file)
        );
    }
}

fn decode_frame(index: usize) -> pcr_kv_events::EventBatch {
    let payload = load_payload(FRAMES[index].payload_file);
    decode_event_batch(&payload).expect("captured payload must decode")
}

fn load_payload(relative_path: &str) -> Vec<u8> {
    let path = Path::new(CORPUS_ROOT).join(relative_path);
    let encoded = fs::read_to_string(path).expect("captured payload must be readable");
    let compact = encoded
        .chars()
        .filter(|character| !character.is_ascii_whitespace())
        .collect::<String>();
    decode_base64(&compact)
}

fn decode_sequence(encoded: &str) -> u64 {
    let bytes: [u8; 8] = decode_base64(encoded)
        .try_into()
        .expect("sequence frame must have eight bytes");
    u64::from_be_bytes(bytes)
}

fn decode_base64(encoded: &str) -> Vec<u8> {
    STANDARD.decode(encoded).expect("Base64 data must decode")
}

fn sha256(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}

fn event_kind(event: &CacheEvent) -> EventKind {
    match event {
        CacheEvent::BlockStored(_) => EventKind::Stored,
        CacheEvent::BlockRemoved(_) => EventKind::Removed,
        CacheEvent::AllBlocksCleared => EventKind::Cleared,
    }
}
