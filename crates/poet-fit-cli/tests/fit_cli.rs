//! End-to-end tests of `poet-fit check` and `poet-fit fit` (text, JSON, --explain,
//! llama.cpp and MLX engines, error codes, actionable human advice, and schema conformance).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use poet_fit_calc::llamacpp::BUFFERS_BYTES as LLAMACPP_BUFFERS;
use poet_fit_calc::mlx::BUFFERS_BYTES as MLX_BUFFERS;
use poet_fit_calc::testkit::dense_gguf;
use serde_json::Value;

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn write_gguf(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        fs::write(&path, dense_gguf(4, 8, 128, 32_768)).unwrap();
        path
    }

    fn write_mlx(&self, name: &str) -> PathBuf {
        let dir = self.path(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"llama","num_hidden_layers":4,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":32768}"#,
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        dir
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_poet-fit"))
            .args(args)
            .current_dir(self.dir.path())
            .env("POET_FIT_DIR", self.path("store"))
            .output()
            .unwrap()
    }
}

fn json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes)
        .unwrap_or_else(|e| panic!("not JSON ({e}):\n{}", String::from_utf8_lossy(bytes)))
}

fn validate_output(schema_doc: &Value, output_name: &str, value: &Value) {
    let mut root = schema_doc.clone();
    root["$ref"] = Value::String(format!("#/outputs/{output_name}"));
    let validator = jsonschema::validator_for(&root).unwrap();
    if let Err(err) = validator.validate(value) {
        panic!("schema violation for {output_name}: {err}\nvalue: {value}");
    }
}

#[test]
fn check_and_fit_validate_against_schema_for_llama_cpp_and_mlx() {
    let env = Env::new();
    let schema_doc = json(&env.run(&["schema"]).stdout);
    let gguf = env.write_gguf("model.gguf");
    let mlx = env.write_mlx("model-mlx");

    // 1. check (llama.cpp, fits)
    let out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "4k",
        "--budget",
        "2GiB",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out.stdout);
    validate_output(&schema_doc, "check", &v);
    assert_eq!(v["fits"], true);
    assert_eq!(v["engine"], "llama.cpp");
    assert_eq!(v["estimate"]["engine_buffers_bytes"], LLAMACPP_BUFFERS);

    // 2. check --explain (llama.cpp)
    let out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "4k",
        "--budget",
        "2GiB",
        "--explain",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out.stdout);
    validate_output(&schema_doc, "decision", &v);
    assert_eq!(v["shortfall_bytes"], 0);
    assert_eq!(v["result"]["fits"], true);

    // 3. fit (llama.cpp, finds context)
    let out = env.run(&[
        "fit",
        gguf.to_str().unwrap(),
        "--budget",
        "2GiB",
        "--step",
        "1k",
        "--lowest",
        "1k",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out.stdout);
    validate_output(&schema_doc, "fit", &v);
    assert_eq!(v["context"], 32_768);

    // 4. MLX defaults to f16 and refuses GGUF cache types
    let out = env.run(&[
        "check",
        mlx.to_str().unwrap(),
        "--engine",
        "mlx",
        "--context",
        "4k",
        "--budget",
        "8GiB",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out.stdout);
    validate_output(&schema_doc, "check", &v);
    assert_eq!(v["engine"], "MLX");
    assert_eq!(v["estimate"]["cache_type"], "f16");
    assert!(v["estimate"]["engine_buffers_bytes"].as_u64().unwrap() >= MLX_BUFFERS);

    let refused = env.run(&[
        "check",
        mlx.to_str().unwrap(),
        "--engine",
        "mlx",
        "--cache-type",
        "q8_0",
        "--context",
        "4k",
        "--budget",
        "8GiB",
        "--json",
    ]);
    assert_eq!(refused.status.code(), Some(2));
    let err = json(&refused.stderr);
    validate_output(&schema_doc, "error", &err);
    assert_eq!(err["error"]["code"], "cache_type_unsupported");

    // 5. MLX shortfall with --explain suggests a smaller prefill step
    let shortfall = env.run(&[
        "check",
        mlx.to_str().unwrap(),
        "--engine",
        "mlx",
        "--context",
        "4k",
        "--budget",
        "1900MiB",
        "--explain",
        "--json",
    ]);
    assert_eq!(shortfall.status.code(), Some(0));
    let v = json(&shortfall.stdout);
    validate_output(&schema_doc, "decision", &v);
    assert_eq!(v["result"]["fits"], false);
    assert!(v["shortfall_bytes"].as_u64().unwrap() > 0);
    assert_eq!(v["mlx_alternative"]["prefill_step"], 512);

    // 6. Error with --explain matches diagnostic schema
    let diag = env.run(&[
        "check",
        mlx.to_str().unwrap(),
        "--engine",
        "mlx",
        "--prefill-step",
        "256",
        "--context",
        "4k",
        "--budget",
        "8GiB",
        "--explain",
        "--json",
    ]);
    assert_eq!(diag.status.code(), Some(2));
    let err = json(&diag.stderr);
    validate_output(&schema_doc, "diagnostic", &err);
    assert_eq!(err["error"]["code"], "invalid_request");
}

#[test]
fn check_and_fit_text_output_and_help_work() {
    let env = Env::new();
    let gguf = env.write_gguf("model.gguf");
    for args in [&["check", "--help"][..], &["fit", "--help"]] {
        let out = env.run(args);
        assert_eq!(out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&out.stdout).lines().count() > 5);
    }
    let out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "4k",
        "--budget",
        "2GiB",
    ]);
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("fits:"), "{stdout}");
    assert!(stdout.contains("engine buffers"), "{stdout}");

    let out = env.run(&["fit", gguf.to_str().unwrap(), "--budget", "2GiB"]);
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("largest context that fits:"), "{stdout}");
}

#[test]
fn check_and_fit_print_actionable_advice_without_changing_json_schema() {
    let env = Env::new();
    let schema_doc = json(&env.run(&["schema"]).stdout);
    let gguf = env.write_gguf("model.gguf");
    const MIB: u64 = 1024 * 1024;

    // 1. Weights fit, f16 KV at 32k (512 MiB) pushes over budget, q8_0 KV (272 MiB) fits.
    let kv_budget = format!("{}B", LLAMACPP_BUFFERS + 350 * MIB);
    let out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "32k",
        "--budget",
        &kv_budget,
    ]);
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("does not fit:"), "{stdout}");
    assert!(
        stdout.contains("suggestion: weights fit, but KV cache exceeds budget;"),
        "{stdout}"
    );
    assert!(stdout.contains("--cache-type q8_0"), "{stdout}");
    assert!(stdout.contains("reduce --context to "), "{stdout}");

    // JSON output remains strictly valid against the existing schema (no extra keys).
    let json_out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "32k",
        "--budget",
        &kv_budget,
        "--json",
    ]);
    assert_eq!(json_out.status.code(), Some(0));
    let v = json(&json_out.stdout);
    validate_output(&schema_doc, "check", &v);
    assert_eq!(v["fits"], false);

    // 2. `fit` with --lowest 32k cannot fit f16, suggests q8_0 and lowering --lowest.
    let fit_out = env.run(&[
        "fit",
        gguf.to_str().unwrap(),
        "--lowest",
        "32k",
        "--budget",
        &kv_budget,
    ]);
    assert_eq!(fit_out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&fit_out.stdout);
    assert!(stdout.contains("no context in the range fits"), "{stdout}");
    assert!(stdout.contains("suggestion:"), "{stdout}");
    assert!(stdout.contains("--cache-type q8_0"), "{stdout}");
    assert!(stdout.contains("lower --lowest to "), "{stdout}");

    // 3. Tight margin (< 10% of budget) suggests quantized KV cache or smaller context.
    let tight_budget = format!("{}B", LLAMACPP_BUFFERS + 530 * MIB);
    let tight_out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "32k",
        "--budget",
        &tight_budget,
    ]);
    assert_eq!(tight_out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&tight_out.stdout);
    assert!(stdout.contains("fits:"), "{stdout}");
    assert!(stdout.contains("suggestion: tight margin"), "{stdout}");
    assert!(stdout.contains("--cache-type q8_0"), "{stdout}");

    // 4. Budget smaller than engine buffers cannot fit at any context or cache type.
    let tiny_out = env.run(&[
        "check",
        gguf.to_str().unwrap(),
        "--context",
        "4k",
        "--budget",
        "100MiB",
    ]);
    assert_eq!(tiny_out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&tiny_out.stdout);
    assert!(stdout.contains("does not fit:"), "{stdout}");
    assert!(
        stdout.contains("suggestion: model weights and engine overhead exceed"),
        "{stdout}"
    );
}
