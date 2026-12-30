//! Aligned memory estimates for overlapping jobs. All values are bytes.
//! Keep physical footprint and resident memory on separate timelines.
use crate::{Error, Result, MAX_BYTES};
use std::collections::{BTreeMap, BTreeSet};

/// One worker in a phase. Zero bytes records a known idle or absent worker.
/// Split private copies away from any shared extent before constructing this row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resident {
    /// Stable worker identity within the timeline.
    pub worker: u64,
    /// Resident weight bytes. Charge them in full when sharing is unknown.
    pub weights: u64,
    /// Identity of the exact same immutable resident extent across workers.
    /// A matching model name or digest alone does not establish sharing.
    pub shared: Option<u64>,
    /// Private key and value cache at this phase.
    pub kv: u64,
    /// Other private live memory, including compute and recurrent state.
    pub active: u64,
    /// Private storage held for reuse, excluding all live allocations.
    pub reserve: u64,
}

/// Memory at one point on a common timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phase {
    /// Each worker charged in full, including its view of shared pages.
    pub summed: u64,
    /// Estimated group bytes after counting each verified shared extent once.
    pub unique: u64,
}

/// Maxima over supplied phases. Unsampled spikes remain unknown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peaks {
    /// Per-phase estimates in input order.
    pub phases: Vec<Phase>,
    /// Maximum unique group estimate at any supplied phase.
    pub simultaneous: u64,
    /// Sum of individual maxima, even when they occurred at different times.
    pub independent: u64,
}

fn invalid(detail: &str) -> Error {
    Error::InvalidRequest {
        detail: detail.into(),
    }
}

fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .filter(|&v| v <= MAX_BYTES)
        .ok_or_else(|| invalid("resident bytes exceed the supported range"))
}

/// Estimate peaks with the same explicit roster in every phase. Reject a
/// missing, duplicate or unexpected worker and inconsistent shared sizes.
/// A phase is a complete simultaneous observation or forecast, never a sum
/// of lifetime peaks. This function does not measure OS memory pressure.
pub fn peaks(roster: &[u64], timeline: &[&[Resident]]) -> Result<Peaks> {
    let mut maxima: BTreeMap<_, _> = roster.iter().map(|&id| (id, 0)).collect();
    if maxima.len() != roster.len() || roster.is_empty() || timeline.is_empty() {
        return Err(invalid("need distinct workers and at least one phase"));
    }
    let mut extents = BTreeMap::new();
    let mut phases = Vec::with_capacity(timeline.len());
    let mut simultaneous = 0;
    for &rows in timeline {
        if rows.len() != roster.len() {
            return Err(invalid("incomplete worker coverage"));
        }
        let mut seen = BTreeSet::new();
        let mut charged = BTreeSet::new();
        let mut phase = Phase {
            summed: 0,
            unique: 0,
        };
        for r in rows {
            let maximum = maxima
                .get_mut(&r.worker)
                .filter(|_| seen.insert(r.worker))
                .ok_or_else(|| invalid("unexpected or repeated worker"))?;
            let private = add(add(r.kv, r.active)?, r.reserve)?;
            let all = add(private, r.weights)?;
            *maximum = (*maximum).max(all);
            phase.summed = add(phase.summed, all)?;
            let mut charge = all;
            if let Some(key) = r.shared {
                if r.weights == 0 || *extents.entry(key).or_insert(r.weights) != r.weights {
                    return Err(invalid("inconsistent shared weight extent"));
                }
                if !charged.insert(key) {
                    charge = private;
                }
            }
            phase.unique = add(phase.unique, charge)?;
        }
        simultaneous = simultaneous.max(phase.unique);
        phases.push(phase);
    }
    let independent = maxima.into_values().try_fold(0, add)?;
    Ok(Peaks {
        phases,
        simultaneous,
        independent,
    })
}

/// One phase of a generation-to-verification handoff. All three rows must
/// identify different allocations, using stable worker IDs even when idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handoff<'a> {
    /// Caller identity binding model, runtime, cache configuration and machine.
    pub profile: &'a str,
    /// Model and KV still resident, including any unconfirmed release.
    pub retained: Resident,
    /// Additional allocations during reload, including transient workspace.
    pub reload: Resident,
    /// Compiler and verifier allocations.
    pub verifier: Resident,
}

/// Per-phase and peak bounds for one immutable profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Envelope {
    /// Profile these bounds apply to.
    pub profile: String,
    /// Budget used for each phase.
    pub budget: crate::Budget,
    /// Allocation estimates including any demonstrated sharing.
    pub peaks: Peaks,
    /// Zero-based index of the first phase over the supplied budget.
    pub first_excess: Option<usize>,
}

/// Host pressure must be checked independently for this profile at dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pressure {
    /// A current reading permits work.
    Normal,
    /// Pressure prevents overlap.
    Elevated,
    /// Missing, stale or incomplete evidence.
    Unknown,
}

impl Envelope {
    /// Whether both memory checks pass. This does not grant tool permissions.
    pub fn fits(&self, profile: &str, pressure: Pressure) -> bool {
        profile == self.profile && self.first_excess.is_none() && pressure == Pressure::Normal
    }
}

/// Bound simultaneous memory across the supplied phases. Represent any
/// retained KV until the runtime confirms release. Recompute on profile
/// changes. Do not mix RSS and footprint observations in a single estimate.
pub fn envelope(phases: &[Handoff<'_>], budget: crate::Budget) -> Result<Envelope> {
    crate::Budget::given(budget.bytes)?;
    let first = phases.first().ok_or_else(|| invalid("missing handoff"))?;
    let profile = first.profile;
    let workers = |p: &Handoff<'_>| [p.retained.worker, p.reload.worker, p.verifier.worker];
    let roster = workers(first);
    if profile.trim().is_empty()
        || phases
            .iter()
            .any(|p| p.profile != profile || workers(p) != roster)
    {
        return Err(invalid("missing profile or changed handoff identity"));
    }
    let rows: Vec<_> = phases
        .iter()
        .map(|p| [p.retained, p.reload, p.verifier])
        .collect();
    let timeline: Vec<_> = rows.iter().map(|p| p.as_slice()).collect();
    let peaks = peaks(&roster, &timeline)?;
    let first_excess = peaks.phases.iter().position(|p| p.unique > budget.bytes);
    Ok(Envelope {
        profile: profile.to_owned(),
        budget,
        peaks,
        first_excess,
    })
}
