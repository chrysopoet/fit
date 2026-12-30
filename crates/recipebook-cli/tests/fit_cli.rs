//! End-to-end tests of `recipebook check` and `recipebook fit` (text, JSON, --explain,
//! llama.cpp and MLX engines, error codes, and schema conformance).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use recipebook_fit::llamacpp::BUFFERS_BYTES as LLAMACPP_BUFFERS;
use recipebook_fit::mlx::BUFFERS_BYTES as MLX_BUFFERS;
use recipebook_fit::testkit::dense_gguf;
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
        Command::new(env!("CARGO_BIN_EXE_recipebook"))
            .args(args)
            .current_dir(self.dir.path())
            .env("RECIPEBOOK_DIR", self.path("store"))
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
