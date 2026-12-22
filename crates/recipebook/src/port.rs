//! The two ports the core needs from outside. An adapter implements one; the core never names an
//! adapter. Each adapter passes the contract in `recipebook-testkit`.

use std::path::Path;

use crate::error::Result;
use crate::fact::{Fact, Record};
use crate::model::{FileFacts, ModelId};

/// What identifies the state of a file without reading it: its real path, size and modification time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileStamp {
    /// The real path of the file.
    pub path: String,
    /// The size of the file in bytes.
    pub size_bytes: u64,
    /// The modification time, in milliseconds since the Unix epoch.
    pub modified_ms: u64,
}

/// A model format: how to identify a file and read its header.
pub trait ModelFile {
    /// Whether a path is in this adapter's format, found cheaply and without reading the weights.
    /// A path that cannot be looked at is an error, so a missing file is never taken for a
    /// foreign one.
    fn accepts(&self, path: &Path) -> Result<bool>;

    /// The stamp of a file, to find out whether it changed since its identity was worked out.
    fn stamp(&self, path: &Path) -> Result<FileStamp>;

    /// The identity of a file: the SHA-256 of all its bytes.
    fn identify(&self, path: &Path) -> Result<ModelId>;

    /// The size and structure of a file, read from its header without loading the weights.
    fn read(&self, path: &Path) -> Result<FileFacts>;

    /// The reader that [`read`](ModelFile::read) would use for a path, and its version: the
    /// `reader` of the facts it gives. It reads nothing from the file, so a caller can tell
    /// whether facts it kept are still those this reader gives.
    fn reader(&self, path: &Path) -> Result<String>;
}

/// What the store keeps for one model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelDoc {
    /// What was read from the model's file, when it was read.
    pub file: Option<FileFacts>,
    /// The facts of a recommended profile.
    pub recommended: Vec<Fact>,
    /// The records of measured values, oldest first.
    pub records: Vec<Record>,
}

/// Where profiles and records are kept.
pub trait ProfileStore {
    /// What is kept for a model, or `None` when nothing is.
    fn read(&self, id: &ModelId) -> Result<Option<ModelDoc>>;

    /// Keeps what was read from a model's file, replacing an earlier copy.
    fn keep_file(&self, id: &ModelId, file: &FileFacts) -> Result<()>;

    /// Adds a record. Records already kept are not changed or removed.
    fn append(&self, id: &ModelId, record: &Record) -> Result<()>;

    /// Swaps the recommended facts of one source for a model, in one write: the facts of that
    /// source are replaced by `facts`, and those of other sources stay. Gives how many facts of
    /// the source were replaced.
    fn replace_recommended(&self, id: &ModelId, source: &str, facts: &[Fact]) -> Result<usize>;

    /// Compare and replace one source. Concurrent stores must hold their write
    /// lock across both operations. The default is for single-writer stores.
    fn replace_if_current(
        &self,
        id: &ModelId,
        source: &str,
        before: &[Fact],
        after: &[Fact],
    ) -> Result<bool> {
        let doc = self.read(id)?.unwrap_or_default();
        if !doc
            .recommended
            .iter()
            .filter(|f| f.source.as_deref() == Some(source))
            .eq(before)
        {
            return Ok(false);
        }
        if before != after {
            self.replace_recommended(id, source, after)?;
        }
        Ok(true)
    }

    /// The models something is kept for, in a fixed order.
    fn list(&self) -> Result<Vec<ModelId>>;

    /// The identity worked out for a file in this state, if one was kept.
    fn identity(&self, stamp: &FileStamp) -> Result<Option<ModelId>>;

    /// Keeps the identity worked out for a file in this state.
    fn keep_identity(&self, stamp: &FileStamp, id: &ModelId) -> Result<()>;
}

impl<T: ModelFile + ?Sized> ModelFile for &T {
    fn accepts(&self, path: &Path) -> Result<bool> {
        (**self).accepts(path)
    }
    fn stamp(&self, path: &Path) -> Result<FileStamp> {
        (**self).stamp(path)
    }
    fn identify(&self, path: &Path) -> Result<ModelId> {
        (**self).identify(path)
    }
    fn read(&self, path: &Path) -> Result<FileFacts> {
        (**self).read(path)
    }
    fn reader(&self, path: &Path) -> Result<String> {
        (**self).reader(path)
    }
}

impl<T: ProfileStore + ?Sized> ProfileStore for &T {
    fn read(&self, id: &ModelId) -> Result<Option<ModelDoc>> {
        (**self).read(id)
    }
    fn keep_file(&self, id: &ModelId, file: &FileFacts) -> Result<()> {
        (**self).keep_file(id, file)
    }
    fn append(&self, id: &ModelId, record: &Record) -> Result<()> {
        (**self).append(id, record)
    }
    fn replace_recommended(&self, id: &ModelId, source: &str, facts: &[Fact]) -> Result<usize> {
        (**self).replace_recommended(id, source, facts)
    }
    fn replace_if_current(
        &self,
        id: &ModelId,
        source: &str,
        before: &[Fact],
        after: &[Fact],
    ) -> Result<bool> {
        (**self).replace_if_current(id, source, before, after)
    }
    fn list(&self) -> Result<Vec<ModelId>> {
        (**self).list()
    }
    fn identity(&self, stamp: &FileStamp) -> Result<Option<ModelId>> {
        (**self).identity(stamp)
    }
    fn keep_identity(&self, stamp: &FileStamp, id: &ModelId) -> Result<()> {
        (**self).keep_identity(stamp, id)
    }
}
