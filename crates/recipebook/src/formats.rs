//! [`Formats`]: the model formats a product composes, tried in order. Which format a path is in is
//! decided here, once, so no command or product repeats the decision.

use std::path::Path;

use crate::error::{Error, Result};
use crate::model::{FileFacts, ModelId};
use crate::port::{FileStamp, ModelFile};

/// Model formats in an order. It is a [`ModelFile`] itself: for a path it uses the first adapter
/// that accepts it.
#[derive(Default)]
pub struct Formats {
    adapters: Vec<Box<dyn ModelFile>>,
}

impl Formats {
    /// No formats yet.
    pub fn new() -> Formats {
        Formats::default()
    }

    /// These formats with one more, tried after the ones already added.
    pub fn with(mut self, adapter: impl ModelFile + 'static) -> Formats {
        self.adapters.push(Box::new(adapter));
        self
    }

    fn adapter_for(&self, path: &Path) -> Result<&dyn ModelFile> {
        for adapter in &self.adapters {
            if adapter.accepts(path)? {
                return Ok(adapter.as_ref());
            }
        }
        Err(Error::UnsupportedFormat {
            path: path.display().to_string(),
            detail: "no supported format reads it".into(),
        })
    }
}

impl ModelFile for Formats {
    fn accepts(&self, path: &Path) -> Result<bool> {
        for adapter in &self.adapters {
            if adapter.accepts(path)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn stamp(&self, path: &Path) -> Result<FileStamp> {
        self.adapter_for(path)?.stamp(path)
    }

    fn identify(&self, path: &Path) -> Result<ModelId> {
        self.adapter_for(path)?.identify(path)
    }

    fn read(&self, path: &Path) -> Result<FileFacts> {
        self.adapter_for(path)?.read(path)
    }

    fn reader(&self, path: &Path) -> Result<String> {
        self.adapter_for(path)?.reader(path)
    }
}
