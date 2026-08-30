use pcr_kv_events::{
    CacheEvent, CacheMedium, DecodeError, EngineBlockHash, EventValidationError, decode_event_batch,
};
use rmpv::Value;

#[test]
fn decodes_grouped_stored_blocks_from_the_live_shape() {
    let hashes = [
        8_755_940_144_244_814_758,
        10_240_780_833_231_806_964,
        15_742_048_241_056_677_982,
    ];
    let token_ids = (0_u64..48).collect::<Vec<_>>();
    let event = stored_event(
        hashes.iter().copied().map(Value::from).collect(),
        Value::Nil,
        token_ids,
        16,
        Some(vec![Value::Nil, Value::Nil, Value::Nil]),
    );
    let payload = encode(&batch(
        vec![event],
        Some(0),
        vec![Value::from("publisher-epoch")],
    ));

    let decoded = decode_event_batch(&payload).expect("live-shaped event must decode");

    assert_eq!(
        decoded.timestamp.to_bits(),
        1_787_657_892.927_006_f64.to_bits()
    );
    assert_eq!(decoded.data_parallel_rank, Some(0));
    let CacheEvent::BlockStored(stored) = &decoded.events[0] else {
        panic!("expected a stored event");
    };
    assert_eq!(stored.block_size, 16);
    assert_eq!(stored.blocks.len(), 3);
    assert_eq!(stored.medium, CacheMedium::Gpu);
    assert_eq!(stored.group_id.get(), 0);
    assert_eq!(stored.lora_id, None);
    assert_eq!(stored.lora_name, None);
    assert_eq!(
        stored.cache_spec.as_ref().map(|spec| spec.kind.as_ref()),
        Some("full_attention")
    );

    for (index, block) in stored.blocks.iter().enumerate() {
        assert_eq!(block.engine_hash, EngineBlockHash::Integer(hashes[index]));
        let expected_start = u32::try_from(index * 16).expect("test value fits in u32");
        let actual = block
            .token_ids
            .iter()
            .copied()
            .map(pcr_kv_events::TokenId::get)
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            (expected_start..expected_start + 16).collect::<Vec<_>>()
        );
    }
}

#[test]
fn decodes_an_incremental_event_with_an_integer_parent() {
    let parent = 15_742_048_241_056_677_982;
    let hashes = [13_720_293_378_351_623_u64, 13_387_965_846_072_861_192_u64];
    let event = stored_event(
        hashes.iter().copied().map(Value::from).collect(),
        Value::from(parent),
        (100_u64..132).collect(),
        16,
        None,
    );
    let payload = encode(&batch(vec![event], Some(0), Vec::new()));

    let decoded = decode_event_batch(&payload).expect("extension event must decode");

    let CacheEvent::BlockStored(stored) = &decoded.events[0] else {
        panic!("expected a stored event");
    };
    assert_eq!(stored.parent_hash, Some(EngineBlockHash::Integer(parent)));
    assert_eq!(stored.blocks.len(), 2);
    assert!(stored.blocks.iter().all(|block| block.extra_key.is_none()));
}

#[test]
fn decodes_byte_hashes_and_unknown_event_fields() {
    let parent = vec![0xaa; 32];
    let child = vec![0xbb; 32];
    let event = map(vec![
        ("type", Value::from("BlockStored")),
        (
            "block_hashes",
            Value::Array(vec![Value::Binary(child.clone())]),
        ),
        ("parent_block_hash", Value::Binary(parent.clone())),
        (
            "token_ids",
            Value::Array((0_u64..16).map(Value::from).collect()),
        ),
        ("block_size", Value::from(16)),
        ("locality", Value::from("LOCAL")),
        ("future_field", Value::from("ignored")),
    ]);
    let payload = encode(&batch(vec![event], None, Vec::new()));

    let decoded = decode_event_batch(&payload).expect("byte hashes must decode");

    assert_eq!(decoded.data_parallel_rank, None);
    let CacheEvent::BlockStored(stored) = &decoded.events[0] else {
        panic!("expected a stored event");
    };
    assert_eq!(
        stored.parent_hash,
        Some(EngineBlockHash::Bytes(parent.into_boxed_slice()))
    );
    assert_eq!(
        stored.blocks[0].engine_hash,
        EngineBlockHash::Bytes(child.into_boxed_slice())
    );
    assert_eq!(stored.medium, CacheMedium::Unspecified);
    assert_eq!(stored.locality.as_deref(), Some("LOCAL"));
}

#[test]
fn decodes_removal_and_clear_events_without_a_rank_field() {
    let removed = map(vec![
        ("type", Value::from("BlockRemoved")),
        (
            "block_hashes",
            Value::Array(vec![Value::from(42_u64), Value::Binary(vec![1, 2, 3])]),
        ),
        ("medium", Value::from("CPU")),
        ("group_idx", Value::from(2)),
        ("locality", Value::from("REMOTE")),
    ]);
    let cleared = map(vec![("type", Value::from("AllBlocksCleared"))]);
    let payload = encode(&Value::Array(vec![
        Value::F64(10.5),
        Value::Array(vec![removed, cleared]),
    ]));

    let decoded = decode_event_batch(&payload).expect("removal batch must decode");

    assert_eq!(decoded.data_parallel_rank, None);
    let CacheEvent::BlockRemoved(removed) = &decoded.events[0] else {
        panic!("expected a removal event");
    };
    assert_eq!(removed.engine_hashes.len(), 2);
    assert_eq!(removed.medium, CacheMedium::Cpu);
    assert_eq!(removed.group_id.get(), 2);
    assert_eq!(removed.locality.as_deref(), Some("REMOTE"));
    assert_eq!(decoded.events[1], CacheEvent::AllBlocksCleared);
}

#[test]
fn rejects_a_stored_event_with_an_incomplete_token_shape() {
    let event = stored_event(
        vec![Value::from(1_u64), Value::from(2_u64)],
        Value::Nil,
        vec![10, 11, 12],
        2,
        None,
    );
    let payload = encode(&batch(vec![event], Some(0), Vec::new()));

    let error = decode_event_batch(&payload).expect_err("invalid token shape must fail");

    assert!(matches!(
        error,
        DecodeError::InvalidEvent {
            index: 0,
            source: EventValidationError::TokenCount {
                expected: 4,
                actual: 3,
                block_count: 2,
                block_size: 2,
            },
        }
    ));
}

#[test]
fn rejects_misaligned_extra_keys() {
    let event = stored_event(
        vec![Value::from(1_u64), Value::from(2_u64)],
        Value::Nil,
        vec![10, 11, 12, 13],
        2,
        Some(vec![Value::Nil]),
    );
    let payload = encode(&batch(vec![event], Some(0), Vec::new()));

    let error = decode_event_batch(&payload).expect_err("misaligned extra keys must fail");

    assert!(matches!(
        error,
        DecodeError::InvalidEvent {
            index: 0,
            source: EventValidationError::ExtraKeyCount {
                expected: 2,
                actual: 1,
            },
        }
    ));
}

#[test]
fn rejects_invalid_message_pack() {
    let error = decode_event_batch(&[0xc1]).expect_err("reserved marker must fail");

    assert!(matches!(error, DecodeError::MessagePack(_)));
}

fn stored_event(
    hashes: Vec<Value>,
    parent: Value,
    token_ids: Vec<u64>,
    block_size: u64,
    extra_keys: Option<Vec<Value>>,
) -> Value {
    let mut fields = vec![
        ("type", Value::from("BlockStored")),
        ("block_hashes", Value::Array(hashes)),
        ("parent_block_hash", parent),
        (
            "token_ids",
            Value::Array(token_ids.into_iter().map(Value::from).collect()),
        ),
        ("block_size", Value::from(block_size)),
        ("lora_id", Value::Nil),
        ("medium", Value::from("GPU")),
        ("lora_name", Value::Nil),
        ("group_idx", Value::from(0)),
        ("kv_cache_spec_kind", Value::from("full_attention")),
    ];
    if let Some(extra_keys) = extra_keys {
        fields.push(("extra_keys", Value::Array(extra_keys)));
    }
    map(fields)
}

fn batch(events: Vec<Value>, rank: Option<u64>, trailing: Vec<Value>) -> Value {
    let mut fields = vec![Value::F64(1_787_657_892.927_006), Value::Array(events)];
    if let Some(rank) = rank {
        fields.push(Value::from(rank));
    }
    fields.extend(trailing);
    Value::Array(fields)
}

fn map(entries: Vec<(&str, Value)>) -> Value {
    Value::Map(
        entries
            .into_iter()
            .map(|(key, value)| (Value::from(key), value))
            .collect(),
    )
}

fn encode(value: &Value) -> Vec<u8> {
    let mut payload = Vec::new();
    rmpv::encode::write_value(&mut payload, value).expect("test value must encode");
    payload
}
