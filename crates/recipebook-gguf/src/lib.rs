//! The recipebook adapter for GGUF files. It reads a file's header with a bounded reader, maps
//! it to a model's structure, and hashes the file for its identity. It holds no decision: what a
//! structure means is recipebook's. Its README lists what it reads and what it refuses.

#![warn(missing_docs)]

mod header;
mod structure;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::UNIX_EPOCH;

use recipebook::{Error, FileFacts, FileStamp, ModelFile, ModelId, Result};
use sha2::{Digest, Sha256};

pub use header::{
    read_header, read_header_stream, Entries, HeaderError, Kept, MAX_ENTRIES, MAX_KEPT_ARRAY,
    MAX_KEPT_STRING, MAX_KEY_LEN, MAX_SKIPPED_ARRAY,
};
pub use structure::{structure, wanted, StructureError};

/// The adapter of [`ModelFile`] for GGUF files.
#[derive(Debug, Default, Clone, Copy)]
pub struct GgufFiles;

/// This reader and its version, the `reader` of the facts it gives. Raise the number with any
/// change to what [`GgufFiles`] reads from a header, so facts an older reader kept are read again.
pub const READER: &str = "gguf/1";

fn unreadable(path: &Path, e: &std::io::Error) -> Error {
    Error::UnreadableFile {
        path: path.display().to_string(),
        detail: e.kind().to_string(),
    }
}

impl ModelFile for GgufFiles {
    fn accepts(&self, path: &Path) -> Result<bool> {
        // Checked before the open, because Windows refuses to open a folder as a file.
        if !std::fs::metadata(path)
            .map_err(|e| unreadable(path, &e))?
            .is_file()
        {
            return Ok(false);
        }
        let mut file = File::open(path).map_err(|e| unreadable(path, &e))?;
        let mut magic = [0u8; 4];
        Ok(file.read_exact(&mut magic).is_ok() && &magic == b"GGUF")
    }

    fn stamp(&self, path: &Path) -> Result<FileStamp> {
        let real = std::fs::canonicalize(path).map_err(|e| unreadable(path, &e))?;
        let meta = std::fs::metadata(&real).map_err(|e| unreadable(path, &e))?;
        if !meta.is_file() {
            return Err(Error::UnreadableFile {
                path: path.display().to_string(),
                detail: "not a file".into(),
            });
        }
        let modified_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        Ok(FileStamp {
            path: real.display().to_string(),
            size_bytes: meta.len(),
            modified_ms,
        })
    }

    fn identify(&self, path: &Path) -> Result<ModelId> {
        let mut file = File::open(path).map_err(|e| unreadable(path, &e))?;
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf).map_err(|e| unreadable(path, &e))?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        ModelId::parse(&hex)
    }

    fn read(&self, path: &Path) -> Result<FileFacts> {
        let file = File::open(path).map_err(|e| unreadable(path, &e))?;
        let meta = file.metadata().map_err(|e| unreadable(path, &e))?;
        if !meta.is_file() {
            return Err(Error::UnreadableFile {
                path: path.display().to_string(),
                detail: "not a file".into(),
            });
        }
        let name = path.display().to_string();
        let entries = read_header(file, meta.len(), wanted).map_err(|e| match e {
            HeaderError::Malformed(detail) => Error::UnsupportedFormat {
                path: name.clone(),
                detail,
            },
            HeaderError::OverLimit(detail) => Error::HeaderOverLimit {
                path: name.clone(),
                detail,
            },
            HeaderError::Io(detail) => Error::UnreadableFile {
                path: name.clone(),
                detail,
            },
        })?;
        let structure = structure(&entries).map_err(|StructureError::Missing(key)| {
            Error::UnsupportedFormat {
                path: name,
                detail: format!("the header has no usable {key}"),
            }
        })?;
        Ok(FileFacts {
            reader: READER.into(),
            size_bytes: meta.len(),
            structure,
        })
    }

    fn reader(&self, _path: &Path) -> Result<String> {
        Ok(READER.into())
    }
}
