//! What the reader makes of a header: the structure, and what it refuses.

mod support;

use std::fs;

use recipebook::{CacheType, Error, LayerKind, ModelFile};
use recipebook_gguf::GgufFiles;
use support::{dense_entries, gguf, model, V};

#[test]
fn reader_snapshot() {
    let facts = read(&model("qwen3", &dense_entries(2, 8, 128))).unwrap();
    assert_eq!(facts.reader, recipebook_gguf::READER);
    // Keep the version with its complete output. A changed reader needs a new snapshot.
    let expected = recipebook::FileFacts {
        reader: "gguf/2".into(),
        size_bytes: 314,
        structure: recipebook::ModelStructure {
            architecture: "qwen3".into(),
            trained_context: 4096,
            expert_count: 0,
            license: Some("apache-2.0".into()),
            chat: None,
            embedding: Some(false),
            cache_types: vec![CacheType::F16, CacheType::Q8_0, CacheType::Q4_0],
            layers: Some(vec![
                LayerKind::Attention {
                    kv_heads: 8,
                    key_length: 128,
                    value_length: 128,
                    window: None,
                };
                2
            ]),
            vocabulary_size: None,
            hidden_size: None,
        },
    };
    assert_eq!(facts, expected);
}

fn read(bytes: &[u8]) -> Result<recipebook::FileFacts, Error> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    fs::write(&path, bytes).unwrap();
    GgufFiles.read(&path)
}

#[test]
fn a_dense_model_has_a_cache_in_every_layer() {
    let facts = read(&model("qwen3", &dense_entries(36, 8, 128))).unwrap();
    let s = facts.structure;
    assert_eq!(
        (
            s.architecture.as_str(),
            s.trained_context,
            s.mixture_of_experts()
        ),
        ("qwen3", 4096, false)
    );
    assert_eq!(s.license.as_deref(), Some("apache-2.0"));
    assert_eq!(s.layers.as_ref().unwrap().len(), 36);
    assert_eq!(s.cache_bytes_per_token(CacheType::F16), Some(147_456));
    assert_eq!(s.recurrent_state_bytes(), None);
}

#[test]
fn a_head_size_missing_from_the_file_is_the_embedding_shared_by_the_heads() {
    let bytes = model(
        "llama",
        &[
            ("block_count", V::U32(2)),
            ("context_length", V::U32(2048)),
            ("embedding_length", V::U32(4096)),
            ("attention.head_count", V::U32(32)),
            ("attention.head_count_kv", V::U32(8)),
        ],
    );
    let s = read(&bytes).unwrap().structure;
    assert_eq!(
        s.layers.unwrap()[0],
        LayerKind::Attention {
            kv_heads: 8,
            key_length: 128,
            value_length: 128,
            window: None
        }
    );
}

#[test]
fn a_model_without_kv_heads_given_uses_the_heads() {
    let bytes = model(
        "old",
        &[
            ("block_count", V::U32(1)),
            ("context_length", V::U32(2048)),
            ("embedding_length", V::U32(64)),
            ("attention.head_count", V::U32(2)),
        ],
    );
    assert_eq!(
        read(&bytes).unwrap().structure.layers.unwrap()[0],
        LayerKind::Attention {
            kv_heads: 2,
            key_length: 32,
            value_length: 32,
            window: None
        }
    );
}

#[test]
fn kv_heads_per_layer_with_zero_meaning_no_cache() {
    let bytes = model(
        "mixed",
        &[
            ("block_count", V::U32(3)),
            ("context_length", V::U32(2048)),
            ("attention.head_count_kv", V::ArrU32(vec![4, 0, 4])),
            ("attention.key_length", V::U32(64)),
            ("attention.value_length", V::U32(64)),
        ],
    );
    let layers = read(&bytes).unwrap().structure.layers.unwrap();
    assert_eq!(layers[1], LayerKind::Stateless);
    assert!(matches!(
        layers[0],
        LayerKind::Attention { kv_heads: 4, .. }
    ));
}

fn hybrid(layers: u32, nextn: Option<u32>) -> Vec<u8> {
    let mut entries = vec![
        ("block_count", V::U32(layers)),
        ("context_length", V::U32(262_144)),
        ("attention.head_count_kv", V::U32(4)),
        ("attention.key_length", V::U32(256)),
        ("attention.value_length", V::U32(256)),
        ("ssm.conv_kernel", V::U32(4)),
        ("ssm.state_size", V::U32(128)),
        ("ssm.group_count", V::U32(16)),
        ("ssm.inner_size", V::U32(6144)),
        ("full_attention_interval", V::U32(4)),
    ];
    if let Some(n) = nextn {
        entries.push(("nextn_predict_layers", V::U32(n)));
    }
    model("hybrid", &entries)
}

#[test]
fn a_hybrid_model_has_one_attention_layer_in_each_interval_and_leaves_out_a_next_token_head() {
    let s = read(&hybrid(65, Some(1))).unwrap().structure;
    let layers = s.layers.as_ref().unwrap();
    assert_eq!(layers.len(), 64);
    assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l, LayerKind::Attention { .. }))
            .count(),
        16
    );
    assert!(
        matches!(layers[3], LayerKind::Attention { .. })
            && matches!(layers[2], LayerKind::Recurrent { .. })
    );
    // The figures llama.cpp logs for a model of this shape: 5.625 MiB of convolution and 144 MiB of state.
    assert_eq!(
        s.recurrent_state_bytes(),
        Some((5_898_240 + 150_994_944) as u64)
    );
    assert_eq!(s.cache_bytes_per_token(CacheType::F16), Some(65_536));
}

#[test]
fn a_model_that_is_hybrid_but_does_not_say_how_often_has_no_layers() {
    let mut entries = vec![
        ("block_count", V::U32(4)),
        ("context_length", V::U32(100)),
        ("ssm.conv_kernel", V::U32(4)),
        ("ssm.state_size", V::U32(16)),
        ("ssm.inner_size", V::U32(64)),
        ("ssm.group_count", V::U32(1)),
    ];
    entries.push(("attention.head_count_kv", V::U32(1)));
    let s = read(&model("mamba-like", &entries)).unwrap().structure;
    assert!(
        s.layers.is_none(),
        "not understood, so absent and not guessed"
    );
    assert_eq!(s.trained_context, 100, "what the header does say stays");
}

#[test]
fn gemma_uses_separate_slots_and_widths_without_claiming_dense_reuse() {
    let mut entries = vec![
        ("block_count", V::U32(2)),
        ("context_length", V::U32(4096)),
        ("attention.head_count", V::U32(16)),
        ("attention.head_count_kv", V::ArrU32(vec![8, 1])),
        ("attention.key_length", V::U32(512)),
        ("attention.value_length", V::U32(512)),
        ("attention.key_length_swa", V::U32(256)),
        ("attention.value_length_swa", V::U32(256)),
        ("attention.sliding_window", V::U32(1024)),
        (
            "attention.sliding_window_pattern",
            V::ArrBool(vec![true, false]),
        ),
        ("attention.shared_kv_layers", V::U32(0)),
    ];
    let parse = |values: &[(&str, V)]| read(&model("gemma4", values)).unwrap().structure;
    let s = parse(&entries);
    assert_eq!(s.prefix_reuse(), None);
    assert_eq!(s.cache_bytes_per_token(CacheType::F16), None);
    assert_eq!(
        s.cache_bytes_for_slots(CacheType::F16, 4096, Some(1536)),
        Some(8192 * 1536 + 2048 * 4096)
    );
    assert_eq!(
        s.cache_bytes_for_slots(CacheType::F16, u64::MAX, Some(1)),
        None
    );
    for (i, bad) in [
        (3, V::ArrU32(vec![8])),
        (3, V::ArrU32(vec![8, 0])),
        (7, V::U32(0)),
        (8, V::U32(4097)),
        (9, V::ArrBool(vec![false])),
        (10, V::U32(1)),
    ] {
        let old = std::mem::replace(&mut entries[i].1, bad);
        assert!(parse(&entries).layers.is_none());
        entries[i].1 = old;
    }
    for i in 2..entries.len() {
        let old = entries.remove(i);
        assert!(parse(&entries).layers.is_none());
        entries.insert(i, old);
    }
}

#[test]
fn sliding_windows_and_compressed_caches_have_no_layers() {
    for extra in [
        ("attention.sliding_window", V::U32(1024)),
        ("attention.kv_lora_rank", V::U32(512)),
        ("attention.key_length_swa", V::U32(128)),
    ] {
        let mut entries = dense_entries(2, 8, 128);
        entries.push(extra);
        assert!(read(&model("x", &entries))
            .unwrap()
            .structure
            .layers
            .is_none());
    }
}

#[test]
fn experts_make_a_mixture_of_experts() {
    let mut entries = dense_entries(2, 8, 128);
    entries.push(("expert_count", V::U32(128)));
    assert!(read(&model("moe", &entries))
        .unwrap()
        .structure
        .mixture_of_experts());
}

#[test]
fn unusable_dimensions_give_no_layers_and_no_panic() {
    for bad in [
        vec![("block_count", V::U32(0))],
        vec![
            ("attention.head_count_kv", V::U32(u32::MAX)),
            ("attention.key_length", V::U32(u32::MAX)),
        ],
    ] {
        let mut entries = dense_entries(2, 8, 128);
        entries.retain(|(k, _)| !bad.iter().any(|(b, _)| b == k));
        entries.extend(bad);
        let result = read(&model("x", &entries));
        match result {
            Ok(f) => assert!(f.structure.layers.is_none()),
            Err(e) => assert_eq!(e.code(), "unsupported_format"),
        }
    }
}

#[test]
fn a_header_without_what_a_model_needs_is_an_unsupported_format() {
    assert_eq!(
        read(&gguf(3, &[("general.name", V::Str("x"))]))
            .unwrap_err()
            .code(),
        "unsupported_format"
    );
    assert_eq!(
        read(&gguf(3, &[("general.architecture", V::Str("x"))]))
            .unwrap_err()
            .code(),
        "unsupported_format"
    );
}

#[test]
fn a_foreign_truncated_or_new_file_is_an_unsupported_format() {
    assert_eq!(
        read(b"not a model at all").unwrap_err().code(),
        "unsupported_format"
    );
    assert_eq!(read(b"").unwrap_err().code(), "unsupported_format");
    let good = model("qwen3", &dense_entries(2, 8, 128));
    for cut in [3, 8, 20, good.len() - 1] {
        assert_eq!(
            read(&good[..cut]).unwrap_err().code(),
            "unsupported_format",
            "cut at {cut}"
        );
    }
    let mut v1 = good.clone();
    v1[4..8].copy_from_slice(&9u32.to_le_bytes());
    assert_eq!(read(&v1).unwrap_err().code(), "unsupported_format");
}

#[test]
fn a_value_over_a_limit_is_an_error_and_never_an_allocation() {
    let many = {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        b
    };
    assert_eq!(read(&many).unwrap_err().code(), "header_over_limit");

    let long_key = "k".repeat(2000);
    assert_eq!(
        read(&gguf(3, &[(&long_key, V::U32(1))]))
            .unwrap_err()
            .code(),
        "header_over_limit"
    );

    let long_text = "t".repeat(5000);
    assert_eq!(
        read(&gguf(3, &[("general.architecture", V::Str(&long_text))]))
            .unwrap_err()
            .code(),
        "header_over_limit"
    );

    // Declared arrays far bigger than the file, of fixed-size and of other elements.
    for element in [4u32, 8] {
        let e = read(&gguf(
            3,
            &[("tokenizer.x", V::ArrDeclared(element, 1 << 40))],
        ))
        .unwrap_err();
        assert_eq!(e.code(), "header_over_limit");
        let e = read(&gguf(
            3,
            &[("tokenizer.x", V::ArrDeclared(element, 1 << 20))],
        ))
        .unwrap_err();
        assert_eq!(
            e.code(),
            "unsupported_format",
            "cut short, not an allocation"
        );
    }
}

#[test]
fn big_tokenizer_arrays_are_skipped_without_being_kept() {
    let tokens: Vec<String> = (0..20_000).map(|i| format!("token{i}")).collect();
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let entries = vec![
        ("tokenizer.ggml.tokens", V::ArrStr(refs)),
        ("tokenizer.ggml.token_type", V::ArrU32(vec![1; 50_000])),
    ];
    let m = model("qwen3", &dense_entries(2, 8, 128));
    // The tokenizer comes first in the file, as it does in real ones, then the model's entries.
    let mut file = gguf(3, &entries);
    let model_part = m[24..].to_vec();
    let model_entries = u64::from_le_bytes(m[16..24].try_into().unwrap());
    file[16..24].copy_from_slice(&(2 + model_entries).to_le_bytes());
    file.extend(model_part);
    let s = read(&file).unwrap().structure;
    assert_eq!(s.layers.unwrap().len(), 2);
}

#[test]
fn a_missing_file_is_unreadable() {
    let e = GgufFiles
        .read(std::path::Path::new("/nonexistent/m.gguf"))
        .unwrap_err();
    assert_eq!(e.code(), "unreadable_file");
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(
        GgufFiles.read(dir.path()).unwrap_err().code(),
        "unreadable_file",
        "a folder is not a file"
    );
}

#[test]
fn an_interval_of_attention_layers_without_recurrent_keys_has_no_layers() {
    let mut entries = dense_entries(40, 2, 256);
    entries.push(("full_attention_interval", V::U32(4)));
    let s = read(&model("odd", &entries)).unwrap().structure;
    assert!(
        s.layers.is_none(),
        "the other layers are not known, so no figure"
    );
}

#[test]
fn the_expert_count_is_kept_so_one_expert_can_be_told_from_many() {
    for (count, moe) in [(0, false), (1, true), (256, true)] {
        let mut entries = dense_entries(2, 8, 128);
        entries.push(("expert_count", V::U32(count)));
        let s = read(&model("x", &entries)).unwrap().structure;
        assert_eq!(
            (s.expert_count, s.mixture_of_experts()),
            (u64::from(count), moe)
        );
    }
}

/// A GGUF file whose entries are the architecture, a layer count and a context, then `extra`
/// entries with their keys as given, so a key outside the architecture can be written.
fn with_entries(extra: &[(&str, V)]) -> Vec<u8> {
    let mut all: Vec<(&str, V)> = vec![
        ("general.architecture", V::Str("qwen2")),
        ("qwen2.block_count", V::U32(2)),
        ("qwen2.context_length", V::U32(4096)),
    ];
    for (k, v) in extra {
        all.push((
            k,
            match v {
                V::Str(s) => V::Str(s),
                V::U32(n) => V::U32(*n),
                _ => panic!("not needed by a test"),
            },
        ));
    }
    gguf(3, &all)
}

const TEMPLATE: &str = "tokenizer.chat_template";

#[test]
fn the_chat_template_of_a_file_says_what_its_text_says() {
    let all = "{%- if enable_thinking is defined %}{%- endif %}{%- if tools %}{%- endif %}\
               {{ raise_exception('Conversation roles must alternate user/assistant') }}\
               {{ raise_exception('System message must be at the beginning.') }}";
    let chat = read(&with_entries(&[(TEMPLATE, V::Str(all))]))
        .unwrap()
        .structure
        .chat
        .unwrap();
    assert_eq!(
        (
            chat.thinking_switch,
            chat.tool_calling,
            chat.roles_alternate,
            chat.system_first
        ),
        (true, true, true, true)
    );
    let none = read(&with_entries(&[(TEMPLATE, V::Str("{{ messages }}"))]))
        .unwrap()
        .structure
        .chat
        .unwrap();
    assert_eq!(
        none,
        recipebook::ChatFacts::default(),
        "a template that says nothing says no"
    );
}

#[test]
fn a_file_with_no_template_has_no_template_facts() {
    assert_eq!(read(&with_entries(&[])).unwrap().structure.chat, None);
}

#[test]
fn a_template_over_the_limit_is_skipped_and_is_not_an_error() {
    let long = "x".repeat(recipebook::MAX_TEMPLATE_BYTES as usize + 1);
    let s = read(&with_entries(&[(TEMPLATE, V::Str(&long))]))
        .unwrap()
        .structure;
    assert_eq!(s.chat, None, "no template facts");
    assert_eq!(
        s.trained_context, 4096,
        "the rest of the header still counts"
    );
    let at_limit = format!(
        "{}tools",
        "x".repeat(recipebook::MAX_TEMPLATE_BYTES as usize - 5)
    );
    assert!(
        read(&with_entries(&[(TEMPLATE, V::Str(&at_limit))]))
            .unwrap()
            .structure
            .chat
            .unwrap()
            .tool_calling
    );
}

#[test]
fn a_template_that_is_not_utf8_is_still_searched() {
    let mut bytes = with_entries(&[(TEMPLATE, V::Str("tools ??"))]);
    let at = bytes.len() - 2;
    bytes[at] = 0xff;
    bytes[at + 1] = 0xfe;
    assert!(read(&bytes).unwrap().structure.chat.unwrap().tool_calling);
}

#[test]
fn a_pooling_type_makes_an_embedding_model() {
    let embedding = read(&with_entries(&[("qwen2.pooling_type", V::U32(3))]))
        .unwrap()
        .structure;
    assert_eq!(embedding.embedding, Some(true));
    assert_eq!(
        read(&with_entries(&[])).unwrap().structure.embedding,
        Some(false)
    );
}

#[test]
fn the_vocabulary_is_the_length_of_the_token_list_and_the_width_is_the_embedding_length() {
    let tokens = vec!["a"; 5000]; // over the length of an array that is kept, so only its length is read
    let bytes = gguf(
        3,
        &[
            ("general.architecture", V::Str("qwen3")),
            ("qwen3.block_count", V::U32(2)),
            ("qwen3.context_length", V::U32(4096)),
            ("qwen3.embedding_length", V::U32(2560)),
            ("qwen3.attention.head_count_kv", V::U32(8)),
            ("qwen3.attention.key_length", V::U32(128)),
            ("qwen3.attention.value_length", V::U32(128)),
            ("tokenizer.ggml.tokens", V::ArrStr(tokens)),
        ],
    );
    let s = read(&bytes).unwrap().structure;
    assert_eq!(s.vocabulary_size, Some(5000));
    assert_eq!(s.hidden_size, Some(2560));
}

#[test]
fn a_file_without_a_token_list_or_an_embedding_length_has_neither_fact() {
    let s = read(&model("qwen3", &dense_entries(2, 8, 128)))
        .unwrap()
        .structure;
    assert_eq!((s.vocabulary_size, s.hidden_size), (None, None));
}
