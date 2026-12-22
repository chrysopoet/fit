//! The recipebook adapter for the profile store: plain versioned JSON files in a folder, readable
//! by their owner only. It holds no decision: which fact wins is recipebook's. Its README
//! describes the layout.

#![warn(missing_docs)]

mod codec;

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use recipebook::{Error, FileFacts, FileStamp, ModelDoc, ModelId, ProfileStore, Record, Result};
use serde_json::{json, Map, Value as Json};

pub use codec::VERSION;

/// The environment variable that sets the folder, after the flag and before the default.
pub const DIR_VARIABLE: &str = "RECIPEBOOK_DIR";
/// The largest file the store reads, in bytes.
pub const MAX_FILE_BYTES: u64 = 64 << 20;
/// The most file identities the store remembers. The oldest are forgotten first.
pub const MAX_IDENTITIES: usize = 4096;

/// Where the store is: the folder from the flag, else from `RECIPEBOOK_DIR`, else
/// `~/.chrysopoet/recipebook`. `env` reads an environment variable.
pub fn location(flag: Option<&Path>, env: &dyn Fn(&str) -> Option<String>) -> Result<PathBuf> {
    if let Some(dir) = flag {
        return Ok(dir.to_path_buf());
    }
    if let Some(dir) = env(DIR_VARIABLE).filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let home = env("HOME")
        .filter(|h| !h.is_empty())
        .or_else(|| env("USERPROFILE").filter(|h| !h.is_empty()));
    match home {
        Some(home) => Ok(PathBuf::from(home).join(".chrysopoet").join("recipebook")),
        None => Err(Error::StoreFailed {
            detail: "no home folder is set to keep the store in".into(),
        }),
    }
}

/// The adapter of [`ProfileStore`] for a folder.
#[derive(Debug, Clone)]
pub struct FsStore {
    dir: PathBuf,
    max_identities: usize,
}

fn failed(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::StoreFailed {
        detail: format!("{}: {e}", path.display()),
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

impl FsStore {
    /// A handle for read-only lookup, without creating directories or a lock file.
    pub fn inspect(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            max_identities: MAX_IDENTITIES,
        }
    }

    /// The store in a folder, which is made, private to its owner, when it is not there.
    pub fn open(dir: &Path) -> Result<FsStore> {
        Self::open_remembering(dir, MAX_IDENTITIES)
    }

    /// The store in a folder, remembering at most `max_identities` file identities.
    pub fn open_remembering(dir: &Path, max_identities: usize) -> Result<FsStore> {
        let store = FsStore {
            max_identities,
            ..Self::inspect(dir)
        };
        store.make_dir(&store.models_dir())?;
        Ok(store)
    }

    fn models_dir(&self) -> PathBuf {
        self.dir.join("models")
    }

    fn model_path(&self, id: &ModelId) -> PathBuf {
        self.models_dir().join(format!("{id}.json"))
    }

    fn identities_path(&self) -> PathBuf {
        self.dir.join("identities.json")
    }

    fn make_dir(&self, dir: &Path) -> Result<()> {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(dir).map_err(|e| failed(dir, e))
    }

    /// Runs `change` holding the store's lock, so that two processes do not lose each other's write.
    fn locked<T>(&self, change: impl FnOnce() -> Result<T>) -> Result<T> {
        let path = self.dir.join(".lock");
        let lock = self.open_file(&path, true)?;
        lock.lock().map_err(|e| failed(&path, e))?;
        let result = change();
        drop(lock);
        result
    }

    fn open_file(&self, path: &Path, write: bool) -> Result<File> {
        let mut options = OpenOptions::new();
        options.read(true).write(write).create(write);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(path).map_err(|e| failed(path, e))
    }

    /// The JSON object in a file, or none when there is no such file.
    fn read_object(&self, path: &Path) -> Result<Option<Map<String, Json>>> {
        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(failed(path, e)),
        };
        let mut text = String::new();
        (&mut file)
            .take(MAX_FILE_BYTES + 1)
            .read_to_string(&mut text)
            .map_err(|e| failed(path, e))?;
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err(failed(path, "the file is over the size limit"));
        }
        let json: Json = serde_json::from_str(&text).map_err(|e| failed(path, e))?;
        let object = json
            .as_object()
            .cloned()
            .ok_or_else(|| failed(path, "not a JSON object"))?;
        codec::check_version(&object).map_err(|e| match e {
            Error::StoreFailed { detail } => failed(path, detail),
            other => other,
        })?;
        Ok(Some(object))
    }

    /// Writes a file by writing a finished copy beside it and renaming it into place, so a reader
    /// sees the old file or the new one, never half of one.
    fn write_object(&self, path: &Path, object: Json) -> Result<()> {
        let tmp = path.with_extension(format!(
            "tmp{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let text = serde_json::to_string_pretty(&object).map_err(|e| failed(path, e))?;
        let write = || -> std::io::Result<()> {
            let mut file = self
                .open_file(&tmp, true)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            file.write_all(text.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::rename(&tmp, path)
        };
        write().map_err(|e| {
            let _ = fs::remove_file(&tmp);
            failed(path, e)
        })
    }

    fn read_doc(&self, id: &ModelId) -> Result<Option<ModelDoc>> {
        let path = self.model_path(id);
        let Some(o) = self.read_object(&path)? else {
            return Ok(None);
        };
        let with_path = |e: Error| match e {
            Error::StoreFailed { detail } => failed(&path, detail),
            other => other,
        };
        let list = |key: &str| {
            o.get(key)
                .and_then(Json::as_array)
                .cloned()
                .ok_or_else(|| failed(&path, format!("{key} is not a list")))
        };
        Ok(Some(ModelDoc {
            file: match o.get("file") {
                None | Some(Json::Null) => None,
                Some(f) => Some(codec::file_from_json(f).map_err(with_path)?),
            },
            recommended: list("recommended")?
                .iter()
                .map(|f| codec::recommended_from_json(f).map_err(with_path))
                .collect::<Result<_>>()?,
            records: list("records")?
                .iter()
                .map(|r| codec::record_from_json(r).map_err(with_path))
                .collect::<Result<_>>()?,
        }))
    }

    fn write_doc(&self, id: &ModelId, doc: &ModelDoc) -> Result<()> {
        let object = json!({
            "version": VERSION,
            "file": doc.file.as_ref().map(codec::file_to_json),
            "recommended": doc.recommended.iter().map(codec::recommended_to_json).collect::<Vec<_>>(),
            "records": doc.records.iter().map(codec::record_to_json).collect::<Vec<_>>(),
        });
        self.write_object(&self.model_path(id), object)
    }

    fn identities(&self) -> Result<Vec<(FileStamp, ModelId)>> {
        let path = self.identities_path();
        let Some(o) = self.read_object(&path)? else {
            return Ok(Vec::new());
        };
        let list = o
            .get("entries")
            .and_then(Json::as_array)
            .ok_or_else(|| failed(&path, "entries is not a list"))?;
        list.iter()
            .map(|e| {
                let e = e
                    .as_object()
                    .ok_or_else(|| failed(&path, "an entry is not an object"))?;
                let text = |k: &str| {
                    e.get(k)
                        .and_then(Json::as_str)
                        .ok_or_else(|| failed(&path, format!("{k} is not text")))
                };
                let number = |k: &str| {
                    e.get(k)
                        .and_then(Json::as_u64)
                        .ok_or_else(|| failed(&path, format!("{k} is not a whole number")))
                };
                Ok((
                    FileStamp {
                        path: text("path")?.to_string(),
                        size_bytes: number("size_bytes")?,
                        modified_ms: number("modified_ms")?,
                    },
                    ModelId::parse(text("id")?)?,
                ))
            })
            .collect()
    }
}

impl ProfileStore for FsStore {
    fn read(&self, id: &ModelId) -> Result<Option<ModelDoc>> {
        self.read_doc(id)
    }

    fn keep_file(&self, id: &ModelId, file: &FileFacts) -> Result<()> {
        self.locked(|| {
            let mut doc = self.read_doc(id)?.unwrap_or_default();
            doc.file = Some(file.clone());
            self.write_doc(id, &doc)
        })
    }

    fn append(&self, id: &ModelId, record: &Record) -> Result<()> {
        self.locked(|| {
            let mut doc = self.read_doc(id)?.unwrap_or_default();
            doc.records.push(record.clone());
            self.write_doc(id, &doc)
        })
    }

    fn replace_recommended(
        &self,
        id: &ModelId,
        source: &str,
        facts: &[recipebook::Fact],
    ) -> Result<usize> {
        self.locked(|| {
            let mut doc = self.read_doc(id)?.unwrap_or_default();
            let before = doc.recommended.len();
            doc.recommended
                .retain(|f| f.source.as_deref() != Some(source));
            let replaced = before - doc.recommended.len();
            doc.recommended.extend(facts.iter().cloned());
            self.write_doc(id, &doc)?;
            Ok(replaced)
        })
    }

    fn replace_if_current(
        &self,
        id: &ModelId,
        source: &str,
        before: &[recipebook::Fact],
        after: &[recipebook::Fact],
    ) -> Result<bool> {
        self.locked(|| {
            let mut doc = self.read_doc(id)?.unwrap_or_default();
            if !doc
                .recommended
                .iter()
                .filter(|f| f.source.as_deref() == Some(source))
                .eq(before)
            {
                return Ok(false);
            }
            if before != after {
                doc.recommended
                    .retain(|f| f.source.as_deref() != Some(source));
                doc.recommended.extend_from_slice(after);
                self.write_doc(id, &doc)?;
            }
            Ok(true)
        })
    }

    fn list(&self) -> Result<Vec<ModelId>> {
        let dir = self.models_dir();
        let mut ids = Vec::new();
        for entry in fs::read_dir(&dir).map_err(|e| failed(&dir, e))? {
            let name = entry.map_err(|e| failed(&dir, e))?.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .and_then(|stem| ModelId::parse(stem).ok())
            {
                ids.push(id);
            }
        }
        ids.sort();
        Ok(ids)
    }

    fn identity(&self, stamp: &FileStamp) -> Result<Option<ModelId>> {
        Ok(self
            .identities()?
            .into_iter()
            .find(|(s, _)| s == stamp)
            .map(|(_, id)| id))
    }

    fn keep_identity(&self, stamp: &FileStamp, id: &ModelId) -> Result<()> {
        self.locked(|| {
            let mut all = self.identities()?;
            all.retain(|(s, _)| s.path != stamp.path);
            all.push((stamp.clone(), id.clone()));
            if all.len() > self.max_identities {
                all.drain(..all.len() - self.max_identities);
            }
            let entries: Vec<Json> = all
                .iter()
                .map(|(s, id)| json!({"path": s.path, "size_bytes": s.size_bytes, "modified_ms": s.modified_ms, "id": id.as_str()}))
                .collect();
            self.write_object(&self.identities_path(), json!({"version": VERSION, "entries": entries}))
        })
    }
}
