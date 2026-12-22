//! The command as a person or a script uses it: the real binary, its standard output, its error
//! text, its exit codes, and its JSON checked against its own schema.

#[path = "../../recipebook-gguf/tests/support/mod.rs"]
mod support;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};
use support::{dense_entries, model};

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Env {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("model.gguf"),
            model("qwen3", &dense_entries(36, 8, 128)),
        )
        .unwrap();
        Env { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_recipebook"));
        c.args(args)
            .current_dir(self.dir.path())
            .env("RECIPEBOOK_DIR", self.path("store"))
            .env_remove("NO_COLOR");
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).stdin(Stdio::null()).output().unwrap()
    }

    fn run_with_input(&self, args: &[&str], input: &str) -> Output {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or_else(|e| panic!("not JSON ({e}): {}", text(bytes)))
}

fn schema() -> Value {
    json(&Env::new().run(&["schema"]).stdout)
}

/// Checks a value against the schema of one output (or of the input) of the schema document.
fn assert_valid(part: &str, name: &str, value: &Value) {
    let mut root = schema();
    root["$ref"] = json!(format!("#/{part}/{name}"));
    let validator = jsonschema::validator_for(&root).unwrap();
    let errors: Vec<String> = validator
        .iter_errors(value)
        .map(|e| e.to_string())
        .collect();
    assert!(
        errors.is_empty(),
        "{part}/{name} does not accept {value}: {errors:?}"
    );
}

fn record_json(model: &str, fact: &str, value: Value, machine: &str, at: u64) -> String {
    json!({"model": model, "fact": fact, "value": value, "measured_at_ms": at, "conditions": {
        "engine": "llama.cpp", "engine_version": "b1", "machine": machine, "cache_type": "f16", "context": "4096"}})
    .to_string()
}

fn model_id(env: &Env) -> String {
    json(&env.run(&["show", "model.gguf", "--json"]).stdout)["model"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn inspect_refresh_and_explain_with_portable_fixtures() {
    let env = Env::new();
    let output = env.run(&[
        "show",
        "model.gguf",
        "--inspect",
        "--explain",
        "cache_bytes_per_token",
        "--json",
    ]);
    assert!(!env.path("store").exists());
    let report = json(&output.stdout);
    assert_valid("outputs", "explain", &report);
    assert_eq!(report["file_cache_type"], "f16");
    assert_eq!(report["cached_file"], false);
    assert_eq!(report["matching"][0]["unit"], "bytes");
    let id = model_id(&env);
    let name = "generation_tokens_per_second";
    let trace = |engine| {
        json(
            &env.run(&[
                "show",
                "--id",
                &id,
                "--engine",
                engine,
                "--explain",
                name,
                "--json",
            ])
            .stdout,
        )
    };
    assert_eq!(trace("other")["status"], "missing_metadata");
    let record = record_json(&id, name, json!(42.0), "m5", 10);
    assert!(env.run_with_input(&["record"], &record).status.success());
    let absent = trace("other");
    assert_valid("outputs", "explain", &absent);
    assert_eq!(absent["status"], "conditions_unmatched");
    assert!(absent["next"].as_str().unwrap().contains(&id));
    assert_eq!(trace("llama.cpp")["matching"][0]["value"], 42.0);
    let folder = mlx_folder(&env);
    let original = json(&env.run(&["show", "mlx-model", "--json"]).stdout);
    fs::write(folder.join("model.safetensors"), [1u8; 64]).unwrap();
    let refreshed = json(
        &env.run(&["show", "mlx-model", "--refresh", "--json"])
            .stdout,
    );
    assert_ne!(original["model"], refreshed["model"]);
}

#[test]
fn import_preview_refuses_changed_input_and_newer_recommendations() {
    let env = Env::new();
    let id = model_id(&env);
    let input = |n| {
        profile_json(
            &id,
            "publisher",
            10,
            json!([{"fact": "trained_context", "value": n}]),
        )
    };
    let preview = env.run_with_input(&["import", "--dry-run", "--json"], &input(100));
    assert_valid("outputs", "import_preview", &json(&preview.stdout));
    fs::write(env.path("preview.json"), preview.stdout).unwrap();
    let apply =
        |n| env.run_with_input(&["import", "--expect", "preview.json", "--json"], &input(n));
    assert_eq!(apply(200).status.code(), Some(2));
    assert!(apply(100).status.success());
    assert_eq!(apply(100).status.code(), Some(2));
}

#[test]
fn show_prints_the_facts_of_a_file_as_text_and_as_json() {
    let env = Env::new();
    let o = env.run(&["show", "model.gguf"]);
    assert_eq!(o.status.code(), Some(0));
    assert!(text(&o.stderr).is_empty());
    let out = text(&o.stdout);
    assert!(out.starts_with("model "));
    assert!(
        out.contains("cache_bytes_per_token = 147456 bytes (file)"),
        "{out}"
    );
    assert!(out.contains("prefix_reuse = dense (file)"));

    let o = env.run(&["show", "model.gguf", "--json"]);
    assert_eq!(o.status.code(), Some(0));
    let v = json(&o.stdout);
    assert_valid("outputs", "show", &v);
    let fact = |name: &str| {
        v["facts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["fact"] == name)
            .cloned()
    };
    assert_eq!(fact("cache_bytes_per_token").unwrap()["value"], 147_456);
    assert_eq!(
        fact("cache_bytes_per_token").unwrap()["conditions"],
        json!({"cache_type": "f16"})
    );
    assert_eq!(fact("trained_context").unwrap()["unit"], "tokens");
    assert!(
        fact("generation_tokens_per_second").is_none(),
        "never measured, so absent"
    );
}

#[test]
fn the_cache_type_changes_the_cache_fact() {
    let env = Env::new();
    let v = json(
        &env.run(&["show", "model.gguf", "--cache-type", "q8_0", "--json"])
            .stdout,
    );
    let cache = v["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["fact"] == "cache_bytes_per_token")
        .unwrap()
        .clone();
    assert_eq!(cache["value"], 78_336);
}

#[test]
fn a_recorded_value_is_read_back_and_the_newest_wins() {
    let env = Env::new();
    let id = model_id(&env);
    for (value, at) in [(40.0, 10), (42.5, 30), (41.0, 20)] {
        let o = env.run_with_input(
            &["record", "--json"],
            &record_json(&id, "generation_tokens_per_second", json!(value), "m5", at),
        );
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        assert_valid("outputs", "record", &json(&o.stdout));
    }
    let v = json(&env.run(&["show", "--id", &id, "--json"]).stdout);
    assert_valid("outputs", "show", &v);
    let speed = v["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["fact"] == "generation_tokens_per_second")
        .unwrap()
        .clone();
    assert_eq!(
        (
            speed["value"].clone(),
            speed["layer"].clone(),
            speed["measured_at_ms"].clone()
        ),
        (json!(42.5), json!("measured"), json!(30))
    );

    let other = env.run_with_input(
        &["record"],
        &record_json(&id, "generation_tokens_per_second", json!(30.0), "m1", 99),
    );
    assert_eq!(
        text(&other.stdout),
        format!("recorded generation_tokens_per_second for {id}\n")
    );
    let m5 = json(
        &env.run(&["show", "--id", &id, "--machine", "m5", "--json"])
            .stdout,
    );
    let speed = m5["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["fact"] == "generation_tokens_per_second")
        .unwrap()
        .clone();
    assert_eq!(
        speed["value"], 42.5,
        "the newer m1 record does not answer a question about m5"
    );
}

#[test]
fn record_reads_a_file_with_input_and_stamps_the_time_when_none_is_given() {
    let env = Env::new();
    let id = model_id(&env);
    let mut input = serde_json::from_str::<Value>(&record_json(
        &id,
        "prompt_tokens_per_second",
        json!(300),
        "m5",
        1,
    ))
    .unwrap();
    input.as_object_mut().unwrap().remove("measured_at_ms");
    fs::write(env.path("speed.json"), input.to_string()).unwrap();
    let o = env.run(&["record", "--input", "speed.json", "--json"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
    let v = json(&o.stdout);
    assert!(
        v["record"]["measured_at_ms"].as_u64().unwrap() > 1_700_000_000_000,
        "the time of the command"
    );
    assert_eq!(v["record"]["value"], 300.0);
}

#[test]
fn list_prints_the_models_kept() {
    let env = Env::new();
    assert_eq!(text(&env.run(&["list"]).stdout), "");
    assert_eq!(
        json(&env.run(&["list", "--json"]).stdout),
        json!({"models": []})
    );
    let id = model_id(&env);
    assert_eq!(text(&env.run(&["list"]).stdout), format!("{id}\n"));
    let v = json(&env.run(&["list", "--json"]).stdout);
    assert_valid("outputs", "list", &v);
    assert_eq!(v["models"][0], id.as_str());
}

fn failure(env: &Env, args: &[&str]) -> (i32, Value, String) {
    let mut with_json = args.to_vec();
    with_json.push("--json");
    let o = env.run(&with_json);
    assert!(
        o.stdout.is_empty(),
        "an error prints nothing on standard output"
    );
    let v = json(&o.stderr);
    assert_valid("outputs", "error", &v);
    let plain = env.run(args);
    assert!(plain.stdout.is_empty());
    (o.status.code().unwrap(), v, text(&plain.stderr))
}

#[test]
fn errors_have_a_stable_code_one_line_of_text_and_the_exit_codes_of_the_principles() {
    let env = Env::new();
    fs::write(env.path("notes.txt"), "hello").unwrap();
    let unknown = "ab".repeat(32);
    let cases: [(&[&str], i32, &str); 6] = [
        (&["show", "--id", &unknown], 2, "unknown_model"),
        (&["show", "--id", "nothex"], 2, "invalid_input"),
        (&["show", "missing.gguf"], 1, "unreadable_file"),
        (&["show", "notes.txt"], 2, "unsupported_format"),
        (
            &["show", "model.gguf", "--cache-type", "f32"],
            2,
            "invalid_input",
        ),
        (&["show"], 2, "usage"),
    ];
    for (args, exit, code) in cases {
        let (got_exit, v, plain) = failure(&env, args);
        assert_eq!(
            (got_exit, v["error"]["code"].as_str().unwrap()),
            (exit, code),
            "{args:?}"
        );
        assert!(
            plain.starts_with("recipebook: ") && plain.trim_end().lines().count() == 1,
            "one line: {plain:?}"
        );
    }
}

#[test]
fn json_before_a_usage_error_gives_a_json_error_wherever_it_is() {
    let env = Env::new();
    let o = env.run(&["--json", "frobnicate"]);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(2), json!("usage"))
    );
    let o = env.run(&["list", "--nope", "--json"]);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(2), json!("usage"))
    );
}

#[test]
fn a_bad_record_is_refused_with_its_own_code_and_stores_nothing() {
    let env = Env::new();
    let id = model_id(&env);
    let bad = |v: Value| env.run_with_input(&["record", "--json"], &v.to_string());
    let good = serde_json::from_str::<Value>(&record_json(
        &id,
        "generation_tokens_per_second",
        json!(1.5),
        "m",
        1,
    ))
    .unwrap();

    let mut missing = good.clone();
    missing["conditions"]
        .as_object_mut()
        .unwrap()
        .remove("machine");
    assert_eq!(
        json(&bad(missing).stderr)["error"]["code"],
        "missing_condition"
    );

    let mut license = good.clone();
    license["fact"] = json!("license");
    license["value"] = json!("mit");
    assert_eq!(
        json(&bad(license).stderr)["error"]["code"],
        "not_measurable"
    );

    let mut kind = good.clone();
    kind["value"] = json!("fast");
    assert_eq!(json(&bad(kind).stderr)["error"]["code"], "invalid_input");

    let mut unknown_field = good.clone();
    unknown_field["extra"] = json!(1);
    assert_eq!(
        json(&bad(unknown_field).stderr)["error"]["code"],
        "invalid_input"
    );

    assert_eq!(
        json(&env.run_with_input(&["record", "--json"], "not json").stderr)["error"]["code"],
        "invalid_input"
    );
    let o = env.run(&["record", "--input", "nothing.json", "--json"]);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(1), json!("unreadable_file"))
    );

    let v = json(&env.run(&["show", "--id", &id, "--json"]).stdout);
    assert!(
        v["facts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["layer"] == "file"),
        "nothing was stored"
    );
}

#[test]
fn record_with_empty_standard_input_is_an_invalid_input_and_never_waits() {
    // With no terminal on standard input the command reads it to the end. The terminal case, which
    // stops with a usage error instead of waiting, needs a pseudo-terminal and is not run here.
    let env = Env::new();
    let o = env.run(&["record", "--json"]);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(2), json!("invalid_input"))
    );
}

#[test]
fn every_command_has_help_and_the_record_help_names_the_schema() {
    let env = Env::new();
    for args in [
        &["--help"][..],
        &["show", "--help"],
        &["record", "--help"],
        &["list", "--help"],
        &["schema", "--help"],
    ] {
        let o = env.run(args);
        assert_eq!(o.status.code(), Some(0));
        assert!(text(&o.stdout).lines().count() > 3, "{args:?}");
    }
    assert!(text(&env.run(&["record", "--help"]).stdout).contains("recipebook schema"));
    assert!(text(&env.run(&["--version"]).stdout).starts_with("recipebook "));
}

#[test]
fn the_start_here_text_names_only_commands_that_run() {
    let env = Env::new();
    let id = model_id(&env);
    fs::write(
        env.path("speed.json"),
        record_json(&id, "generation_tokens_per_second", json!(40.5), "m5", 1),
    )
    .unwrap();
    fs::write(
        env.path("profile.json"),
        profile_json(
            &id,
            "someone",
            1,
            json!([{"fact": "trained_context", "value": 4096}]),
        ),
    )
    .unwrap();
    let help = text(&env.run(&["--help"]).stdout);
    let start = help
        .split("Start here:")
        .nth(1)
        .expect("the root help has a start-here text");
    let commands: Vec<&str> = start
        .lines()
        .filter(|l| l.trim_start().starts_with("recipebook ") && l.starts_with("  "))
        .collect();
    assert!(commands.len() >= 3);
    for line in commands {
        let command = line.trim().split("  ").next().unwrap();
        let args: Vec<&str> = command.split_whitespace().skip(1).collect();
        let o = env.run(&args);
        assert_eq!(
            o.status.code(),
            Some(0),
            "`{command}` must run: {}",
            text(&o.stderr)
        );
    }
    assert!(help.contains("recipebook schema"));
}

#[test]
fn the_schema_is_json_with_the_three_parts_and_lists_every_fact_and_error_code() {
    let s = schema();
    for part in ["input", "outputs", "$defs"] {
        assert!(s.get(part).is_some(), "{part}");
    }
    assert_eq!(s["$schema"], "https://json-schema.org/draft/2020-12/schema");
    let facts: Vec<&str> = s["$defs"]["fact_name"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["const"].as_str().unwrap())
        .collect();
    assert_eq!(facts.len(), recipebook::FACTS.len());
    let effective = s["$defs"]["fact_name"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["const"] == "effective_context")
        .unwrap();
    assert_eq!(
        effective["x-needs"],
        json!([
            "engine",
            "cache_type",
            "probe",
            "probe_version",
            "tested_context"
        ])
    );
    assert_eq!(effective["x-unit"], "tokens");
    let codes: Vec<&str> = s["$defs"]["error"]["properties"]["error"]["properties"]["code"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    for code in recipebook::Error::CODES {
        assert!(codes.contains(code), "{code}");
    }
    assert!(codes.contains(&"usage"));
}

#[test]
fn the_schema_is_a_snapshot_so_a_change_to_the_interface_shows_in_review() {
    let printed = text(&Env::new().run(&["schema"]).stdout);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots/schema.json");
    if std::env::var_os("UPDATE_SNAPSHOTS").is_some() {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, &printed).unwrap();
    }
    let stored = fs::read_to_string(&path)
        .expect("tests/snapshots/schema.json; make it with UPDATE_SNAPSHOTS=1 cargo test");
    assert_eq!(
        printed, stored,
        "the schema changed: review it, then UPDATE_SNAPSHOTS=1 cargo test"
    );
}

#[test]
fn the_input_schema_and_the_parser_accept_and_refuse_the_same_inputs() {
    let env = Env::new();
    let id = model_id(&env);
    let good = serde_json::from_str::<Value>(&record_json(
        &id,
        "effective_context",
        json!(12000),
        "m5",
        5,
    ))
    .unwrap();
    let mut good = good;
    good["conditions"] = json!({"engine": "e", "cache_type": "q8_0", "probe": "recall", "probe_version": "1", "tested_context": "32768"});
    let with = |key: &str, v: Value| {
        let mut x = good.clone();
        x[key] = v;
        x
    };
    let without = |key: &str| {
        let mut x = good.clone();
        x.as_object_mut().unwrap().remove(key);
        x
    };
    let cond = |k: &str, v: Value| {
        let mut x = good.clone();
        x["conditions"][k] = v;
        x
    };
    let inputs = [
        good.clone(),
        without("measured_at_ms"),
        with("fact", json!("nope")),
        with("model", json!("abc")),
        with("extra", json!(1)),
        without("model"),
        without("value"),
        with("measured_at_ms", json!(-1)),
        with("measured_at_ms", json!("soon")),
        cond("cache_type", json!("f32")),
        cond("tested_context", json!("0")),
        cond("tested_context", json!("032768")),
        cond("nope", json!("x")),
        cond("engine", json!("")),
        cond("engine", json!(3)),
    ];
    for input in inputs {
        let validator = jsonschema::validator_for(&{
            let mut root = schema();
            root["$ref"] = json!("#/input/record");
            root
        })
        .unwrap();
        let by_schema = validator.is_valid(&input);
        let o = env.run_with_input(&["record", "--json"], &input.to_string());
        let by_parser = o.status.code() == Some(0);
        assert_eq!(
            by_schema,
            by_parser,
            "schema says {by_schema}, the command says {by_parser} for {input}: {}",
            text(&o.stderr)
        );
    }
}

/// An MLX model folder: a config and a weight file, as a download makes one.
fn mlx_folder(env: &Env) -> PathBuf {
    let dir = env.path("mlx-model");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        json!({"model_type": "qwen3", "num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128,
               "max_position_embeddings": 40960, "num_attention_heads": 16, "sliding_window": null, "use_sliding_window": false})
        .to_string(),
    )
    .unwrap();
    fs::write(dir.join("model.safetensors"), [0u8; 64]).unwrap();
    dir
}

#[test]
fn an_mlx_folder_and_a_gguf_file_give_the_same_shape_of_output() {
    let env = Env::new();
    let folder = mlx_folder(&env);
    let mlx = json(
        &env.run(&["show", folder.to_str().unwrap(), "--json"])
            .stdout,
    );
    assert_valid("outputs", "show", &mlx);
    let gguf = json(&env.run(&["show", "model.gguf", "--json"]).stdout);
    let names = |v: &Value| {
        v["facts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["fact"].as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    let mlx_names = names(&mlx);
    assert!(
        mlx_names.iter().all(|n| names(&gguf).contains(n)),
        "{mlx_names:?}"
    );
    let cache = mlx["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["fact"] == "cache_bytes_per_token")
        .unwrap()
        .clone();
    assert_eq!(cache["value"], 114_688);
    assert_ne!(mlx["model"], gguf["model"]);
    assert!(
        text(&env.run(&["list"]).stdout).lines().count() == 2,
        "both models are kept"
    );
}

#[test]
fn an_mlx_folder_has_no_cache_fact_for_a_cache_type_that_is_not_mlxs() {
    let env = Env::new();
    let folder = mlx_folder(&env);
    let v = json(
        &env.run(&[
            "show",
            folder.to_str().unwrap(),
            "--cache-type",
            "q8_0",
            "--json",
        ])
        .stdout,
    );
    assert!(
        v["facts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["fact"] != "cache_bytes_per_token"),
        "absent, not estimated"
    );
    assert!(v["facts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["fact"] == "trained_context"));
}

#[test]
fn a_folder_that_is_not_a_model_is_an_unsupported_format() {
    let env = Env::new();
    let empty = env.path("empty");
    fs::create_dir_all(&empty).unwrap();
    let o = env.run(&["show", empty.to_str().unwrap(), "--json"]);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(2), json!("unsupported_format"))
    );
}

#[test]
fn show_prints_the_chat_template_facts_and_the_pooling_of_a_file() {
    let env = Env::new();
    let with_template = support::gguf(
        3,
        &[
            ("general.architecture", support::V::Str("qwen2")),
            ("qwen2.block_count", support::V::U32(2)),
            ("qwen2.context_length", support::V::U32(4096)),
            ("qwen2.pooling_type", support::V::U32(3)),
            (
                "tokenizer.chat_template",
                support::V::Str("{% if enable_thinking %}{% endif %}{{ tools }}"),
            ),
        ],
    );
    fs::write(env.path("templated.gguf"), with_template).unwrap();
    let v = json(&env.run(&["show", "templated.gguf", "--json"]).stdout);
    assert_valid("outputs", "show", &v);
    let flag = |name: &str| {
        v["facts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["fact"] == name)
            .map(|f| f["value"].clone())
    };
    assert_eq!(flag("thinking_switch"), Some(json!(true)));
    assert_eq!(flag("tool_calling"), Some(json!(true)));
    assert_eq!(flag("roles_alternate"), Some(json!(false)));
    assert_eq!(flag("system_first"), Some(json!(false)));
    assert_eq!(flag("embedding_model"), Some(json!(true)));

    let plain = json(&env.run(&["show", "model.gguf", "--json"]).stdout);
    let has = |name: &str| {
        plain["facts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["fact"] == name)
    };
    assert!(
        !has("tool_calling"),
        "a file with no template has no template facts"
    );
    assert!(
        has("embedding_model"),
        "a GGUF file always says whether it pools"
    );
}

fn profile_json(model: &str, source: &str, at: u64, facts: Value) -> String {
    json!({"version": 1, "model": model, "source": source, "issued_at_ms": at, "facts": facts})
        .to_string()
}

fn fact_of(v: &Value, name: &str) -> Option<Value> {
    v["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["fact"] == name)
        .cloned()
}

#[test]
fn an_imported_profile_is_shown_with_its_source_and_a_new_one_from_the_source_replaces_it() {
    let env = Env::new();
    let id = model_id(&env);
    let first = profile_json(
        &id,
        "publisher",
        10,
        json!([{"fact": "trained_context", "value": 8192}]),
    );
    let o = env.run_with_input(&["import", "--json"], &first);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
    let done = json(&o.stdout);
    assert_valid("outputs", "import", &done);
    assert_eq!(
        (
            done["kept"].clone(),
            done["replaced"].clone(),
            done["source"].clone()
        ),
        (json!(1), json!(0), json!("publisher"))
    );

    let shown = json(&env.run(&["show", "--id", &id, "--json"]).stdout);
    assert_valid("outputs", "show", &shown);
    let ctx = fact_of(&shown, "trained_context").unwrap();
    assert_eq!(
        (
            ctx["value"].clone(),
            ctx["layer"].clone(),
            ctx["source"].clone()
        ),
        (json!(8192), json!("recommended"), json!("publisher"))
    );
    assert_eq!(
        fact_of(&shown, "file_size_bytes").unwrap()["source"],
        Value::Null,
        "the file layer has no source"
    );
    assert!(text(&env.run(&["show", "--id", &id]).stdout)
        .contains("trained_context = 8192 tokens (recommended: publisher)"));

    let second = profile_json(
        &id,
        "publisher",
        20,
        json!([{"fact": "trained_context", "value": 16384}]),
    );
    let done = json(&env.run_with_input(&["import", "--json"], &second).stdout);
    assert_eq!(done["replaced"], 1);
    let none = profile_json(&id, "publisher", 30, json!([]));
    let o = env.run_with_input(&["import"], &none);
    assert_eq!(
        text(&o.stdout),
        format!("imported 0 facts from publisher for {id} (1 replaced)\n")
    );
    let back = json(&env.run(&["show", "--id", &id, "--json"]).stdout);
    assert_eq!(
        fact_of(&back, "trained_context").unwrap()["layer"],
        "file",
        "taken back"
    );
}

#[test]
fn import_reads_a_file_and_stamps_the_time_when_none_is_given() {
    let env = Env::new();
    let id = model_id(&env);
    let doc = json!({"version": 1, "model": id, "source": "me", "facts": [{"fact": "thinking_switch", "value": true}]});
    fs::write(env.path("profile.json"), doc.to_string()).unwrap();
    let o = env.run(&["import", "--input", "profile.json", "--json"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
    let shown = json(&env.run(&["show", "--id", &id, "--json"]).stdout);
    let f = fact_of(&shown, "thinking_switch").unwrap();
    assert!(
        f["measured_at_ms"].as_u64().unwrap() > 1_700_000_000_000,
        "the time of the command"
    );
}

#[test]
fn a_refused_profile_has_a_code_and_changes_nothing() {
    let env = Env::new();
    let id = model_id(&env);
    let good = profile_json(
        &id,
        "s",
        1,
        json!([{"fact": "trained_context", "value": 1}]),
    );
    env.run_with_input(&["import"], &good);
    let before = env.run(&["show", "--id", &id, "--json"]).stdout;
    let cases = [
        (
            profile_json(
                &id,
                "s",
                2,
                json!([{"fact": "trained_context", "value": 2}, {"fact": "generation_tokens_per_second", "value": 1.0}]),
            ),
            "missing_condition",
        ),
        (
            profile_json(
                &id,
                "s",
                2,
                json!([{"fact": "trained_context", "value": "x"}]),
            ),
            "invalid_input",
        ),
        (profile_json(&id, "", 2, json!([])), "invalid_input"),
        ("not json".to_string(), "invalid_input"),
    ];
    for (doc, code) in cases {
        let o = env.run_with_input(&["import", "--json"], &doc);
        assert_eq!(
            (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
            (Some(2), json!(code)),
            "{doc}"
        );
        assert_eq!(
            env.run(&["show", "--id", &id, "--json"]).stdout,
            before,
            "nothing changed"
        );
    }
    let o = env.run(&["import", "--input", "nothing.json", "--json"]);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(1), json!("unreadable_file"))
    );
    let big = format!(
        "{{\"version\":1,\"model\":\"{id}\",\"source\":\"{}\",\"facts\":[]}}",
        "x".repeat(1 << 20)
    );
    let o = env.run_with_input(&["import", "--json"], &big);
    assert_eq!(
        (o.status.code(), json(&o.stderr)["error"]["code"].clone()),
        (Some(2), json!("invalid_input"))
    );
}

#[test]
fn the_import_schema_and_the_parser_accept_and_refuse_the_same_documents() {
    let env = Env::new();
    let id = model_id(&env);
    let good = serde_json::from_str::<Value>(&profile_json(
        &id,
        "publisher",
        5,
        json!([{"fact": "trained_context", "value": 8192, "conditions": {"machine": "m5"}}, {"fact": "thinking_switch", "value": false}]),
    ))
    .unwrap();
    let with = |k: &str, v: Value| {
        let mut x = good.clone();
        x[k] = v;
        x
    };
    let without = |k: &str| {
        let mut x = good.clone();
        x.as_object_mut().unwrap().remove(k);
        x
    };
    let fact = |i: usize, k: &str, v: Value| {
        let mut x = good.clone();
        x["facts"][i][k] = v;
        x
    };
    let inputs = [
        good.clone(),
        without("issued_at_ms"),
        with("facts", json!([])),
        with("version", json!(2)),
        without("version"),
        without("model"),
        with("model", json!("abc")),
        without("source"),
        with("source", json!("")),
        with("extra", json!(1)),
        without("facts"),
        fact(0, "fact", json!("nope")),
        fact(0, "extra", json!(1)),
        fact(0, "value", json!("x")),
        fact(0, "value", json!(-1)),
        fact(1, "value", json!(1)),
        fact(0, "conditions", json!({"nope": "x"})),
        fact(0, "conditions", json!({"cache_type": "f32"})),
        fact(0, "conditions", json!({"engine": 3})),
        with(
            "facts",
            json!(vec![json!({"fact": "thinking_switch", "value": true}); 257]),
        ),
    ];
    let mut root = schema();
    root["$ref"] = json!("#/input/import");
    let validator = jsonschema::validator_for(&root).unwrap();
    for input in inputs {
        // The schema does not know the rules a fact has beyond its kind, so a document it accepts may
        // still be refused by the import; every document it refuses is refused by the command too.
        let by_schema = validator.is_valid(&input);
        let o = env.run_with_input(&["import", "--json"], &input.to_string());
        let by_command = o.status.code() == Some(0);
        if by_command {
            assert!(
                by_schema,
                "the command accepts what the schema refuses: {input}"
            );
        }
        if !by_schema {
            assert!(
                !by_command,
                "the command accepts what the schema refuses: {input}"
            );
        }
    }
}
