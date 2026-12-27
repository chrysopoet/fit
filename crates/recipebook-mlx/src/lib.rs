//! The recipebook adapter for MLX model folders. A model is a folder with a `config.json` and one
//! or more `*.safetensors` files. It holds no decision: what a structure means is recipebook's.
//! Its README lists what it reads and what it refuses.

#![warn(missing_docs)]

mod config;
mod template;

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use recipebook::{Error, FileFacts, FileStamp, ModelFile, ModelId, Result};
use sha2::{Digest, Sha256};

pub use config::{structure, ConfigError, MAX_CONFIG_BYTES, MAX_DEPTH};
pub use template::{from_jinja, from_tokenizer_config, Template, MAX_TOKENIZER_CONFIG_BYTES};

/// This reader and its version, the `reader` of the facts it gives. Raise the number with any
/// change to what [`MlxFiles`] reads from a model folder, so facts an older reader kept are read
/// again.
pub const READER: &str = "mlx/4";

/// The most weight files a model folder may have.
pub const MAX_WEIGHT_FILES: usize = 4096;

/// The name of the file that makes a folder a model.
const CONFIG: &str = "config.json";
const WEIGHTS_SUFFIX: &str = ".safetensors";
/// The files that can hold the chat template, the first that has one being used.
const JINJA: &str = "chat_template.jinja";
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
const MODULES: &str = "modules.json";

/// The adapter of [`ModelFile`] for MLX model folders.
#[derive(Debug, Default, Clone, Copy)]
pub struct MlxFiles;

fn unreadable(path: &Path, detail: impl std::fmt::Display) -> Error {
    Error::UnreadableFile {
        path: path.display().to_string(),
        detail: detail.to_string(),
    }
}

fn unsupported(path: &Path, detail: impl Into<String>) -> Error {
    Error::UnsupportedFormat {
        path: path.display().to_string(),
        detail: detail.into(),
    }
}

/// A file of the model: its name and path, size and modification time in milliseconds.
struct Part {
    name: String,
    path: PathBuf,
    size: u64,
    modified_ms: u64,
}

fn part(name: String, path: PathBuf) -> Result<Part> {
    // Metadata follows links, since a model folder from a download cache links to its blobs.
    let meta = fs::metadata(&path).map_err(|e| unreadable(&path, e))?;
    let modified_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    if !meta.is_file() {
        return Err(unsupported(&path, "not a file"));
    }
    Ok(Part {
        name,
        path,
        size: meta.len(),
        modified_ms,
    })
}

/// `config.json` and the weight files of a folder, sorted by name. A folder with no `config.json`
/// or no weight file is not a model.
fn parts(dir: &Path) -> Result<Vec<Part>> {
    fs::metadata(dir).map_err(|e| unreadable(dir, e))?;
    let config = dir.join(CONFIG);
    if !config.is_file() {
        return Err(unsupported(dir, "the folder has no config.json"));
    }
    let mut weights = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| unreadable(dir, e))? {
        let entry = entry.map_err(|e| unreadable(dir, e))?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| unsupported(dir, "a file name is not UTF-8"))?;
        if name.ends_with(WEIGHTS_SUFFIX) {
            if weights.len() >= MAX_WEIGHT_FILES {
                return Err(Error::HeaderOverLimit {
                    path: dir.display().to_string(),
                    detail: "too many weight files".into(),
                });
            }
            weights.push(part(name, entry.path())?);
        }
    }
    if weights.is_empty() {
        return Err(unsupported(dir, "the folder has no .safetensors file"));
    }
    weights.push(part(CONFIG.to_string(), config)?);
    weights.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(weights)
}

fn sha256_hex(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| unreadable(path, e))?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| unreadable(path, e))?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

impl ModelFile for MlxFiles {
    fn accepts(&self, path: &Path) -> Result<bool> {
        let meta = fs::metadata(path).map_err(|e| unreadable(path, e))?;
        Ok(meta.is_dir() && path.join(CONFIG).is_file())
    }

    fn stamp(&self, path: &Path) -> Result<FileStamp> {
        let real = fs::canonicalize(path).map_err(|e| unreadable(path, e))?;
        let parts = parts(&real)?;
        Ok(FileStamp {
            path: real.display().to_string(),
            size_bytes: parts.iter().map(|p| p.size).sum(),
            // Optional metadata affects facts without changing the model's identity.
            modified_ms: parts
                .iter()
                .map(|p| p.modified_ms)
                .chain(
                    [JINJA, TOKENIZER_CONFIG, MODULES]
                        .iter()
                        .filter_map(|name| {
                            part(name.to_string(), real.join(name))
                                .ok()
                                .map(|p| p.modified_ms)
                        }),
                )
                .max()
                .unwrap_or(0),
        })
    }

    fn identify(&self, path: &Path) -> Result<ModelId> {
        let mut manifest = String::new();
        for p in parts(path)? {
            manifest.push_str(&format!("{}\t{}\n", p.name, sha256_hex(&p.path)?));
        }
        let hex: String = Sha256::digest(manifest.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        ModelId::parse(&hex)
    }

    fn read(&self, path: &Path) -> Result<FileFacts> {
        let parts = parts(path)?;
        let config = path.join(CONFIG);
        let mut bytes = Vec::new();
        File::open(&config)
            .and_then(|f| f.take(MAX_CONFIG_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| unreadable(&config, e))?;
        let structure = structure(&bytes).map_err(|e| match e {
            ConfigError::Malformed(detail) => unsupported(path, detail),
            ConfigError::OverLimit(detail) => Error::HeaderOverLimit {
                path: path.display().to_string(),
                detail,
            },
        })?;
        let mut structure = structure;
        structure.embedding = embedding(path);
        structure.chat = chat_template(path).map(|t| {
            let mut chat = recipebook::chat_facts(&t.text);
            chat.tool_calling |= t.tool_use;
            chat
        });
        Ok(FileFacts {
            reader: READER.into(),
            size_bytes: parts.iter().map(|p| p.size).sum(),
            structure,
        })
    }

    fn reader(&self, _path: &Path) -> Result<String> {
        Ok(READER.into())
    }
}

/// A Sentence Transformers pipeline explicitly pools token vectors. Its module paths
/// and Python types are data only. Never load a module or follow its path.
fn embedding(dir: &Path) -> Option<bool> {
    let path = dir.join(MODULES);
    if !path.is_file() {
        return None;
    }
    let bytes = small_file(&path, MAX_CONFIG_BYTES)?;
    let modules: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    if config::depth(&modules) > MAX_DEPTH {
        return None;
    }
    let mut pooling = false;
    for module in modules.as_array()? {
        let kind = module.get("type")?.as_str()?;
        pooling |= kind == "sentence_transformers.models.Pooling";
    }
    pooling.then_some(true)
}

/// Missing, unreadable or oversized optional metadata supplies no facts.
fn small_file(path: &Path, limit: u64) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .ok()?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 <= limit).then_some(bytes)
}

/// The chat template of a folder: `chat_template.jinja` when there is one, else the one in
/// `tokenizer_config.json`.
fn chat_template(dir: &Path) -> Option<Template> {
    let jinja = dir.join(JINJA);
    if jinja.exists() {
        return from_jinja(&small_file(&jinja, recipebook::MAX_TEMPLATE_BYTES)?);
    }
    from_tokenizer_config(&small_file(
        &dir.join(TOKENIZER_CONFIG),
        MAX_TOKENIZER_CONFIG_BYTES,
    )?)
}
