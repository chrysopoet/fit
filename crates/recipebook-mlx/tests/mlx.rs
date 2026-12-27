//! What the adapter makes of a model folder: the structure, the identity, and what it refuses.

use std::fs;

use recipebook::{CacheType, Error, FileFacts, LayerKind, ModelFile, ModelStructure};
use recipebook_mlx::{MlxFiles, MAX_CONFIG_BYTES};
use recipebook_testkit::{model_file_contract, ModelFileCase};
use serde_json::{json, Value};

#[test]
fn reader_snapshot() {
    let facts = read(&with("num_hidden_layers", json!(2))).unwrap();
    assert_eq!(facts.reader, recipebook_mlx::READER);
    // Keep the version with its complete output. A changed reader needs a new snapshot.
    let expected = recipebook::FileFacts {
        reader: "mlx/4".into(),
        size_bytes: 328,
        structure: recipebook::ModelStructure {
            architecture: "qwen3".into(),
            trained_context: 40960,
            expert_count: 0,
            license: None,
            chat: None,
            embedding: None,
            cache_types: vec![CacheType::F16, CacheType::MlxQ8G64, CacheType::MlxQ4G64],
            layers: Some(vec![
                LayerKind::Attention {
                    kv_heads: 8,
                    key_length: 128,
                    value_length: 128,
                    window: None,
                };
                2
            ]),
            vocabulary_size: Some(151936),
            hidden_size: Some(1024),
        },
    };
    assert_eq!(facts, expected);
}

/// The `config.json` of the small model the ADR was checked against.
fn qwen3_config() -> Value {
    json!({
        "architectures": ["Qwen3ForCausalLM"], "head_dim": 128, "hidden_size": 1024, "max_position_embeddings": 40960,
        "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
        "quantization": {"group_size": 64, "bits": 4}, "rope_scaling": null, "sliding_window": null,
        "use_sliding_window": false, "vocab_size": 151936
    })
}

fn folder(config: &Value, weights: &[(&str, &[u8])]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    for (name, bytes) in weights {
        fs::write(dir.path().join(name), bytes).unwrap();
    }
    dir
}

fn read(config: &Value) -> Result<FileFacts, Error> {
    MlxFiles.read(folder(config, &[("model.safetensors", b"w")]).path())
}

fn with(key: &str, value: Value) -> Value {
    let mut c = qwen3_config();
    c[key] = value;
    c
}

fn without(key: &str) -> Value {
    let mut c = qwen3_config();
    c.as_object_mut().unwrap().remove(key);
    c
}

#[test]
fn a_dense_model_has_a_16_bit_cache_in_every_layer() {
    let facts = read(&qwen3_config()).unwrap();
    let s = facts.structure;
    assert_eq!(
        (
            s.architecture.as_str(),
            s.trained_context,
            s.mixture_of_experts(),
            s.license.clone()
        ),
        ("qwen3", 40960, false, None)
    );
    assert_eq!(s.layers.as_ref().unwrap().len(), 28);
    // What mlx-lm holds for this model: 114,688 bytes for each token of context.
    assert_eq!(s.cache_bytes_per_token(CacheType::F16), Some(114_688));
    assert_eq!(
        s.cache_bytes_per_token(CacheType::Q8_0),
        None,
        "an MLX cache is not llama.cpp's q8_0"
    );
    assert_eq!(s.cache_bytes_per_token(CacheType::Q4_0), None);
    assert_eq!(s.recurrent_state_bytes(), None);
}

#[test]
fn affine_groups_are_per_head_and_do_not_apply_to_rotating_or_partial_rows() {
    let s = read(&qwen3_config()).unwrap().structure;
    for (name, bytes) in [("mlx_q8_g64", 68), ("mlx_q4_g64", 36)] {
        let cache = CacheType::parse(name).unwrap();
        assert_eq!(s.cache_bytes_per_token(cache), Some(28 * 8 * 2 * 2 * bytes));
        let short = read(&with("head_dim", json!(32))).unwrap().structure;
        assert_eq!(short.cache_bytes_per_token(cache), None);
        let mut rotating = with("sliding_window", json!(512));
        rotating["model_type"] = json!("gemma3_text");
        rotating["use_sliding_window"] = json!(true);
        rotating["sliding_window_pattern"] = json!(2);
        let window = read(&rotating).unwrap().structure;
        assert!(window.layers.is_some());
        assert_eq!(window.cache_bytes_for_slots(cache, 1024, Some(512)), None);
    }
}

#[test]
fn a_head_size_missing_from_the_config_is_the_hidden_size_shared_by_the_heads() {
    let s = read(&without("head_dim")).unwrap().structure;
    assert_eq!(
        s.layers.unwrap()[0],
        LayerKind::Attention {
            kv_heads: 8,
            key_length: 64,
            value_length: 64,
            window: None
        }
    );
}

#[test]
fn kv_heads_missing_from_the_config_are_the_attention_heads() {
    let s = read(&without("num_key_value_heads")).unwrap().structure;
    assert!(matches!(
        s.layers.unwrap()[0],
        LayerKind::Attention { kv_heads: 16, .. }
    ));
}

#[test]
fn gemma_rotates_local_caches_and_counts_shared_layers_once() {
    let mut text = json!({
        "model_type":"gemma3_text", "num_hidden_layers":4, "max_position_embeddings":4096,
        "num_attention_heads":8, "num_key_value_heads":2, "head_dim":64,
        "sliding_window":512, "sliding_window_pattern":2
    });
    let s = read(&text).unwrap().structure;
    assert_eq!(
        s.cache_bytes_for_slots(CacheType::F16, 2048, Some(512)),
        Some(2 * 512 * 2560)
    );
    assert_eq!(s.prefix_reuse(), None);
    text["model_type"] = json!("gemma4_text");
    text["num_kv_shared_layers"] = json!(2);
    text["global_head_dim"] = json!(256);
    text["attention_k_eq_v"] = json!(true);
    text["num_global_key_value_heads"] = json!(1);
    text["layer_types"] = json!([
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention"
    ]);
    let s = read(&json!({"model_type":"gemma4","text_config":text}))
        .unwrap()
        .structure;
    assert_eq!(s.cache_bytes_per_token(CacheType::F16), None);
    assert_eq!(
        s.cache_bytes_for_slots(CacheType::F16, 2048, Some(512)),
        Some(1024 * 2048 + 512 * 512)
    );
    assert_eq!(s.layers.unwrap()[2..], [const { LayerKind::Stateless }; 2]);
    for (key, bad) in [
        ("layer_types", json!(["full_attention"])),
        ("num_kv_shared_layers", json!(3)),
        ("num_kv_shared_layers", json!(5)),
        ("kv_lora_rank", json!(32)),
        ("head_dim", json!(0)),
        ("use_sliding_window", json!(false)),
    ] {
        let mut malformed = text.clone();
        malformed[key] = bad;
        assert!(read(&malformed).unwrap().structure.layers.is_none());
    }
}

#[test]
fn what_is_not_a_plain_dense_cache_has_no_layers_and_keeps_the_rest() {
    let mut no_heads = without("num_attention_heads");
    no_heads
        .as_object_mut()
        .unwrap()
        .remove("num_key_value_heads");
    let mut windowed = with("sliding_window", json!(4096));
    windowed["use_sliding_window"] = json!(true);
    let mut window_without_switch = with("sliding_window", json!(4096));
    window_without_switch
        .as_object_mut()
        .unwrap()
        .remove("use_sliding_window");
    let cases = [
        windowed,
        window_without_switch,
        with("layer_types", json!(["full_attention"])),
        with("kv_lora_rank", json!(512)),
        with("full_attention_interval", json!(4)),
        with("linear_num_value_heads", json!(32)),
        with("ssm_state_size", json!(16)),
        with("conv_kernel", json!(4)),
        no_heads,
    ];
    for (i, config) in cases.iter().enumerate() {
        let s = read(config).unwrap().structure;
        assert!(s.layers.is_none(), "case {i}");
        assert_eq!(s.trained_context, 40960, "what the config does say stays");
    }
}

#[test]
fn a_window_that_is_switched_off_is_not_a_window() {
    let mut config = with("sliding_window", json!(4096));
    config["use_sliding_window"] = json!(false);
    assert!(read(&config).unwrap().structure.layers.is_some());
}

#[test]
fn experts_make_a_mixture_of_experts() {
    for key in ["num_experts", "num_local_experts", "n_routed_experts"] {
        assert!(
            read(&with(key, json!(64)))
                .unwrap()
                .structure
                .mixture_of_experts(),
            "{key}"
        );
    }
    assert!(!read(&with("num_experts", json!(0)))
        .unwrap()
        .structure
        .mixture_of_experts());
}

#[test]
fn a_config_without_what_every_model_needs_is_an_unsupported_format() {
    for key in ["model_type", "num_hidden_layers", "max_position_embeddings"] {
        assert_eq!(
            read(&without(key)).unwrap_err().code(),
            "unsupported_format",
            "{key}"
        );
    }
    assert_eq!(
        read(&with("num_hidden_layers", json!(0)))
            .unwrap_err()
            .code(),
        "unsupported_format"
    );
    assert_eq!(
        read(&with("num_hidden_layers", json!(28.5)))
            .unwrap_err()
            .code(),
        "unsupported_format"
    );
    assert_eq!(
        read(&json!([1, 2])).unwrap_err().code(),
        "unsupported_format"
    );
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    fs::write(dir.path().join("config.json"), "not json").unwrap();
    assert_eq!(
        MlxFiles.read(dir.path()).unwrap_err().code(),
        "unsupported_format"
    );
}

#[test]
fn unusable_dimensions_give_no_layers_and_no_panic() {
    for config in [
        with("num_key_value_heads", json!(u64::MAX)),
        with("head_dim", json!(0)),
        with("head_dim", json!(-3)),
        with("head_dim", json!("big")),
    ] {
        assert!(read(&config).unwrap().structure.layers.is_none());
    }
}

#[test]
fn a_config_over_a_limit_is_an_error_and_never_an_allocation() {
    let big = format!(
        "{{\"model_type\": \"{}\"}}",
        "x".repeat(MAX_CONFIG_BYTES as usize)
    );
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    fs::write(dir.path().join("config.json"), big).unwrap();
    assert_eq!(
        MlxFiles.read(dir.path()).unwrap_err().code(),
        "header_over_limit"
    );

    let mut nested = qwen3_config();
    nested["a"] = json!([[[[[[[[[[1]]]]]]]]]]);
    assert_eq!(read(&nested).unwrap_err().code(), "header_over_limit");
}

#[test]
fn a_folder_is_a_model_only_with_a_config_and_a_weight_file() {
    let no_weights = folder(&qwen3_config(), &[("tokenizer.json", b"{}")]);
    assert!(
        MlxFiles.accepts(no_weights.path()).unwrap(),
        "a config makes it look like a model"
    );
    assert_eq!(
        MlxFiles.read(no_weights.path()).unwrap_err().code(),
        "unsupported_format"
    );
    assert_eq!(
        MlxFiles.identify(no_weights.path()).unwrap_err().code(),
        "unsupported_format"
    );

    let empty = tempfile::tempdir().unwrap();
    assert!(!MlxFiles.accepts(empty.path()).unwrap());
    fs::write(empty.path().join("model.safetensors"), b"w").unwrap();
    assert_eq!(
        MlxFiles.read(empty.path()).unwrap_err().code(),
        "unsupported_format"
    );

    let file = empty.path().join("model.safetensors");
    assert!(
        !MlxFiles.accepts(&file).unwrap(),
        "a file is not a model folder"
    );
    assert_eq!(
        MlxFiles.read(&file).unwrap_err().code(),
        "unsupported_format"
    );
    assert_eq!(
        MlxFiles
            .read(&empty.path().join("none"))
            .unwrap_err()
            .code(),
        "unreadable_file"
    );
}

#[test]
fn the_size_is_the_config_and_the_weight_files() {
    let dir = folder(
        &qwen3_config(),
        &[
            ("model-00001-of-00002.safetensors", &[0; 100]),
            ("model-00002-of-00002.safetensors", &[0; 50]),
            ("tokenizer.json", &[0; 999]),
        ],
    );
    let config_len = fs::metadata(dir.path().join("config.json")).unwrap().len();
    assert_eq!(
        MlxFiles.read(dir.path()).unwrap().size_bytes,
        150 + config_len
    );
    assert_eq!(
        MlxFiles.stamp(dir.path()).unwrap().size_bytes,
        150 + config_len
    );
}

#[test]
fn the_identity_follows_the_config_and_the_weights_and_nothing_else() {
    let a = folder(&qwen3_config(), &[("model.safetensors", b"weights")]);
    let id = MlxFiles.identify(a.path()).unwrap();
    assert_eq!(id, MlxFiles.identify(a.path()).unwrap());

    // The tokenizer and the index are left out, and the folder's name does not matter.
    let b = folder(
        &qwen3_config(),
        &[
            ("model.safetensors", b"weights"),
            ("tokenizer.json", b"x"),
            ("model.safetensors.index.json", b"{}"),
        ],
    );
    assert_eq!(MlxFiles.identify(b.path()).unwrap(), id);

    let other_weights = folder(&qwen3_config(), &[("model.safetensors", b"weightz")]);
    assert_ne!(MlxFiles.identify(other_weights.path()).unwrap(), id);
    let other_config = folder(
        &with("quantization", json!({"bits": 8})),
        &[("model.safetensors", b"weights")],
    );
    assert_ne!(MlxFiles.identify(other_config.path()).unwrap(), id);
    let renamed = folder(&qwen3_config(), &[("model-1.safetensors", b"weights")]);
    assert_ne!(
        MlxFiles.identify(renamed.path()).unwrap(),
        id,
        "a weight file's name is part of the manifest"
    );
}

#[test]
fn a_manifest_of_two_files_is_the_sha256_of_name_tab_hash_lines() {
    // sha256("a") and sha256("b"); the identity is sha256 of the manifest text.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("config.json"), "a").unwrap();
    fs::write(dir.path().join("m.safetensors"), "b").unwrap();
    let sha_a = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb";
    let sha_b = "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d";
    let manifest = format!("config.json\t{sha_a}\nm.safetensors\t{sha_b}\n");
    let want = sha256(manifest.as_bytes());
    assert_eq!(MlxFiles.identify(dir.path()).unwrap().as_str(), want);
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn a_changed_weight_file_changes_the_stamp() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"one")]);
    let before = MlxFiles.stamp(dir.path()).unwrap();
    fs::write(dir.path().join("model.safetensors"), b"three").unwrap();
    assert_ne!(before, MlxFiles.stamp(dir.path()).unwrap());
}

#[cfg(unix)]
#[test]
fn weight_files_that_are_links_are_followed_as_in_a_download_cache() {
    let blobs = tempfile::tempdir().unwrap();
    fs::write(blobs.path().join("blob"), b"weights").unwrap();
    let dir = folder(&qwen3_config(), &[]);
    std::os::unix::fs::symlink(
        blobs.path().join("blob"),
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    let plain = folder(&qwen3_config(), &[("model.safetensors", b"weights")]);
    assert_eq!(
        MlxFiles.identify(dir.path()).unwrap(),
        MlxFiles.identify(plain.path()).unwrap()
    );
    assert_eq!(
        MlxFiles.stamp(dir.path()).unwrap().size_bytes,
        MlxFiles.stamp(plain.path()).unwrap().size_bytes
    );
}

#[test]
fn mlx_folders_pass_the_model_file_contract() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", &[7; 64])]);
    let foreign = dir.path().join("model.safetensors");
    let empty = tempfile::tempdir().unwrap();
    let expected = FileFacts {
        reader: recipebook_mlx::READER.into(),
        size_bytes: 64 + fs::metadata(dir.path().join("config.json")).unwrap().len(),
        structure: ModelStructure {
            architecture: "qwen3".into(),
            trained_context: 40960,
            expert_count: 0,
            chat: None,
            embedding: None,
            license: None,
            cache_types: vec![CacheType::F16, CacheType::MlxQ8G64, CacheType::MlxQ4G64],
            layers: Some(vec![
                LayerKind::Attention {
                    kv_heads: 8,
                    key_length: 128,
                    value_length: 128,
                    window: None
                };
                28
            ]),
            vocabulary_size: Some(151936),
            hidden_size: Some(1024),
        },
    };
    model_file_contract(
        &MlxFiles,
        &ModelFileCase {
            valid: dir.path(),
            expected,
            missing: &dir.path().join("none"),
            foreign: &foreign,
            folder: empty.path(),
        },
    );
}

fn with_file(dir: &tempfile::TempDir, name: &str, text: &str) {
    fs::write(dir.path().join(name), text).unwrap();
}

fn chat_of(dir: &tempfile::TempDir) -> Option<recipebook::ChatFacts> {
    MlxFiles.read(dir.path()).unwrap().structure.chat
}

#[test]
fn a_template_in_the_tokenizer_config_says_what_its_text_says() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    assert_eq!(
        chat_of(&dir),
        None,
        "a folder with no tokenizer config has no template facts"
    );
    with_file(
        &dir,
        "tokenizer_config.json",
        &json!({"chat_template": "{% if enable_thinking %}{% endif %}{{ tools }}"}).to_string(),
    );
    let chat = chat_of(&dir).unwrap();
    assert_eq!(
        (
            chat.thinking_switch,
            chat.tool_calling,
            chat.roles_alternate,
            chat.system_first
        ),
        (true, true, false, false)
    );
}

#[test]
fn a_list_of_named_templates_is_searched_as_one_and_a_tool_use_template_means_tools() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    let list = json!({"chat_template": [
        {"name": "default", "template": "{{ raise_exception('roles must alternate') }}"},
        {"name": "tool_use", "template": "{{ messages }}"},
    ]});
    with_file(&dir, "tokenizer_config.json", &list.to_string());
    let chat = chat_of(&dir).unwrap();
    assert!(
        chat.roles_alternate && chat.tool_calling,
        "tool_use says the model handles tools"
    );
    let plain = json!({"chat_template": [{"name": "default", "template": "{{ messages }}"}]});
    with_file(&dir, "tokenizer_config.json", &plain.to_string());
    assert_eq!(chat_of(&dir), Some(recipebook::ChatFacts::default()));
}

#[test]
fn sarvam_m_refuses_a_later_system_message() {
    // https://huggingface.co/mlx-community/sarvam-m-6bit/blob/main/chat_template.jinja
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    with_file(
        &dir,
        "chat_template.jinja",
        "{{- raise_exception('System message can only be the first message!') }}",
    );
    let facts = chat_of(&dir).unwrap();
    assert!(facts.system_first);
    assert!(!facts.roles_alternate);
}

#[test]
fn a_template_file_is_used_before_the_tokenizer_config() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    with_file(
        &dir,
        "tokenizer_config.json",
        &json!({"chat_template": "{{ messages }}"}).to_string(),
    );
    with_file(&dir, "chat_template.jinja", "{{ tools }}");
    assert!(chat_of(&dir).unwrap().tool_calling);
}

#[test]
fn a_template_that_cannot_be_used_gives_no_template_facts_and_is_not_an_error() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    for text in [
        "not json",
        "[]",
        r#"{"chat_template": 5}"#,
        r#"{"chat_template": ""}"#,
        r#"{"other": 1}"#,
    ] {
        with_file(&dir, "tokenizer_config.json", text);
        assert_eq!(chat_of(&dir), None, "{text}");
    }
    let long = "x".repeat(recipebook::MAX_TEMPLATE_BYTES as usize + 1);
    with_file(
        &dir,
        "tokenizer_config.json",
        &json!({"chat_template": long}).to_string(),
    );
    assert_eq!(chat_of(&dir), None);
    let nested = json!({"chat_template": "tools", "a": [[[[[[[[[[1]]]]]]]]]]});
    with_file(&dir, "tokenizer_config.json", &nested.to_string());
    assert_eq!(chat_of(&dir), None, "nested deeper than the limit");
    fs::remove_file(dir.path().join("tokenizer_config.json")).unwrap();
    with_file(
        &dir,
        "chat_template.jinja",
        &"y".repeat(recipebook::MAX_TEMPLATE_BYTES as usize + 1),
    );
    assert_eq!(chat_of(&dir), None, "a template file over the limit");
    assert!(
        MlxFiles.read(dir.path()).is_ok(),
        "the rest of the folder still reads"
    );
}

#[test]
fn architecture_alone_does_not_identify_an_embedding_model() {
    assert_eq!(read(&qwen3_config()).unwrap().structure.embedding, None);
}

#[test]
fn a_pooling_module_declares_embedding_without_changing_identity() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    let before = MlxFiles.stamp(dir.path()).unwrap();
    let id = MlxFiles.identify(dir.path()).unwrap();
    // The pipeline of mlx-community/Qwen3-Embedding-0.6B-8bit, revision 407ad232.
    let modules = json!([
        {"type": "sentence_transformers.models.Transformer", "path": ""},
        {"type": "sentence_transformers.models.Pooling", "path": "1_Pooling"},
        {"type": "sentence_transformers.models.Normalize", "path": "2_Normalize"}
    ]);
    with_file(&dir, "modules.json", &modules.to_string());
    let later = std::time::UNIX_EPOCH + std::time::Duration::from_millis(before.modified_ms + 2000);
    fs::OpenOptions::new()
        .write(true)
        .open(dir.path().join("modules.json"))
        .unwrap()
        .set_modified(later)
        .unwrap();
    let facts = MlxFiles.read(dir.path()).unwrap();
    assert_eq!(facts.structure.embedding, Some(true));
    assert_eq!(facts.size_bytes, before.size_bytes);
    assert_ne!(MlxFiles.stamp(dir.path()).unwrap(), before);
    assert_eq!(MlxFiles.identify(dir.path()).unwrap(), id);
    fs::remove_file(dir.path().join("modules.json")).unwrap();
    assert_eq!(MlxFiles.read(dir.path()).unwrap().structure.embedding, None);
}

#[test]
fn invalid_or_ambiguous_modules_leave_embedding_unknown() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    let pool = json!({"type": "sentence_transformers.models.Pooling"});
    let mut deep = pool.clone();
    deep["extra"] = serde_json::from_str("[[[[[[[[0]]]]]]]]").unwrap();
    let mut large = pool.clone();
    large["extra"] = json!("x".repeat(MAX_CONFIG_BYTES as usize));
    for text in [
        "[".to_owned(),
        pool.to_string(),
        json!([pool, null]).to_string(),
        json!([deep]).to_string(),
        json!([large]).to_string(),
        json!([{"type": "other.Pooling", "path": "1_Pooling"}]).to_string(),
        json!([{"type": "sentence_transformers.models.PoolingExtra"}]).to_string(),
    ] {
        with_file(&dir, "modules.json", &text);
        assert_eq!(MlxFiles.read(dir.path()).unwrap().structure.embedding, None);
    }
}

#[test]
fn a_changed_template_changes_the_stamp_and_not_the_identity() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", b"w")]);
    let (stamp, id) = (
        MlxFiles.stamp(dir.path()).unwrap(),
        MlxFiles.identify(dir.path()).unwrap(),
    );
    // Make the template file's time later than the weights, as a rewrite would.
    std::thread::sleep(std::time::Duration::from_millis(30));
    with_file(
        &dir,
        "tokenizer_config.json",
        &json!({"chat_template": "tools"}).to_string(),
    );
    assert_ne!(MlxFiles.stamp(dir.path()).unwrap(), stamp);
    assert_eq!(MlxFiles.identify(dir.path()).unwrap(), id);
}

/// The `config.json` of a model that also reads images, shaped as Devstral Small 2's MLX
/// conversion: the language model's settings are under `text_config`.
fn multimodal_config() -> Value {
    json!({
        "architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
        "quantization": {"group_size": 64, "bits": 4}, "vision_config": {"num_hidden_layers": 24},
        "text_config": {
            "head_dim": 128, "hidden_size": 5120, "max_position_embeddings": 393216, "model_type": "ministral3",
            "num_attention_heads": 32, "num_hidden_layers": 40, "num_key_value_heads": 8, "sliding_window": null
        }
    })
}

#[test]
fn a_model_that_reads_images_is_read_from_its_text_config() {
    let facts = read(&multimodal_config()).unwrap();
    let s = &facts.structure;
    assert_eq!(
        s.architecture, "mistral3",
        "the architecture is the folder's own"
    );
    assert_eq!(s.trained_context, 393_216);
    let layers = s.layers.as_ref().expect("a dense text model has layers");
    assert_eq!(
        layers.len(),
        40,
        "the text model's layers, not the vision model's"
    );
    assert!(layers.iter().all(|l| *l
        == LayerKind::Attention {
            kv_heads: 8,
            key_length: 128,
            value_length: 128,
            window: None
        }));
}

#[test]
fn a_text_config_that_is_not_an_object_or_lacks_a_key_is_an_unsupported_format() {
    let mut c = multimodal_config();
    c["text_config"] = json!("text");
    assert_eq!(read(&c).unwrap_err().code(), "unsupported_format");
    let mut c = multimodal_config();
    c["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("num_hidden_layers");
    assert_eq!(read(&c).unwrap_err().code(), "unsupported_format");
}

#[test]
fn a_text_model_that_is_not_dense_has_no_layers() {
    let mut c = multimodal_config();
    c["text_config"]["sliding_window"] = json!(4096);
    assert_eq!(read(&c).unwrap().structure.layers, None);
}

/// The language model of `mlx-community/Qwen3.8-27B-4bit`'s `config.json`: 64 layers, every
/// fourth of them attention, the rest gated delta networks.
fn hybrid_config() -> Value {
    json!({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text", "num_hidden_layers": 64, "max_position_embeddings": 262144,
            "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256, "hidden_size": 5120,
            "full_attention_interval": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_value_head_dim": 128
        }
    })
}

#[test]
fn a_hybrid_model_has_the_cache_and_recurrent_state_mlx_holds_for_it() {
    let s = read(&hybrid_config()).unwrap().structure;
    // What mlx-lm 0.32.2 held for this model after 4,096 tokens: 65,536 bytes a token in the 16
    // attention layers, and per sequence 48 × (61,440 + 3,145,728) bytes in the recurrent ones.
    assert_eq!(s.cache_bytes_per_token(CacheType::F16), Some(65_536));
    assert_eq!(s.recurrent_state_bytes(), Some(153_944_064));
    assert_eq!(
        s.prefix_reuse(),
        Some(recipebook::PrefixReuse::HybridWithCheckpoints)
    );
    let layers = s.layers.unwrap();
    assert_eq!(layers.len(), 64);
    assert!(matches!(layers[3], LayerKind::Attention { .. }));
    assert!(matches!(
        layers[0],
        LayerKind::Recurrent {
            conv_values: 30_720,
            conv_value_bytes: 2,
            state_values: 786_432
        }
    ));
}

#[test]
fn a_list_of_layer_types_says_which_layers_attend() {
    let mut c = hybrid_config();
    let kinds: Vec<&str> = (0..64)
        .map(|i| {
            if i % 2 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    c["text_config"]["layer_types"] = json!(kinds);
    let layers = read(&c).unwrap().structure.layers.unwrap();
    assert!(matches!(layers[0], LayerKind::Attention { .. }));
    assert!(matches!(layers[1], LayerKind::Recurrent { .. }));
}

#[test]
fn a_hybrid_config_that_cannot_be_read_whole_has_no_layers() {
    let cases: [(&str, Value); 6] = [
        ("linear_num_value_heads", Value::Null),
        ("linear_key_head_dim", json!(0)),
        ("full_attention_interval", Value::Null),
        ("layer_types", json!(["full_attention"])),
        ("layer_types", json!(vec!["mamba"; 64])),
        ("sliding_window", json!(4096)),
    ];
    for (key, value) in cases {
        let mut c = hybrid_config();
        c["text_config"][key] = value.clone();
        assert_eq!(read(&c).unwrap().structure.layers, None, "{key} = {value}");
    }
}

#[test]
fn the_vocabulary_and_the_width_come_from_the_config_and_a_bad_value_is_absent() {
    let dir = folder(&qwen3_config(), &[("model.safetensors", &[7; 64])]);
    let s = MlxFiles.read(dir.path()).unwrap().structure;
    assert_eq!(
        (s.vocabulary_size, s.hidden_size),
        (Some(151_936), Some(1024))
    );
    let mut config = qwen3_config();
    config["vocab_size"] = json!("many");
    let dir = folder(&config, &[("model.safetensors", &[7; 64])]);
    assert_eq!(
        MlxFiles.read(dir.path()).unwrap().structure.vocabulary_size,
        None
    );
}
