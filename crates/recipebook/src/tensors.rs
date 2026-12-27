//! Compare the complete inventory with one loader's selection.

use std::collections::BTreeMap;

use crate::ModelId;

/// Identity of the model and loader that produced the selection.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Loader<'a> {
    /// Exact model digest.
    pub model: &'a ModelId,
    /// Engine identifier.
    pub engine: &'a str,
    /// Loader revision, including options affecting selection.
    pub revision: &'a str,
}

/// One named tensor in a complete file inventory.
pub struct Tensor<'a> {
    /// Unique logical name.
    pub name: &'a str,
    /// Verified payload identity within this model, shared by exact aliases.
    pub storage: u64,
    /// Stored payload size.
    pub bytes: u64,
}

/// Unique file payload bytes, excluding metadata and runtime transformations.
#[derive(Debug, PartialEq, Eq)]
pub struct Weights {
    /// Upper bound for distinct stored bytes selected by any loader.
    pub inventory: u64,
    /// Known selection for the current model and build.
    pub selected: Option<u64>,
}

/// Reject contradictory inventories and overflow. A missing, stale or
/// unresolvable selection leaves only the inventory bound.
pub fn weights(
    tensors: &[Tensor<'_>],
    current: Loader<'_>,
    selection: Option<(Loader<'_>, &[&str])>,
) -> Option<Weights> {
    let mut names = BTreeMap::new();
    let mut sizes = BTreeMap::new();
    let mut inventory = 0_u64;
    for tensor in tensors {
        if tensor.name.is_empty() || names.insert(tensor.name, tensor.storage).is_some() {
            return None;
        }
        match sizes.insert(tensor.storage, tensor.bytes) {
            Some(bytes) if bytes != tensor.bytes => return None,
            Some(_) => (),
            None => inventory = inventory.checked_add(tensor.bytes)?,
        }
    }
    let selected = selection.and_then(|(loader, requested)| {
        if loader != current || loader.engine.trim().is_empty() || loader.revision.trim().is_empty()
        {
            return None;
        }
        let mut bytes = 0_u64;
        for name in requested {
            let storage = names.get(name)?;
            bytes = bytes.checked_add(sizes.remove(storage).unwrap_or(0))?;
        }
        Some(bytes)
    });
    Some(Weights {
        inventory,
        selected,
    })
}
