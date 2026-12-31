//! Offline estimates for equal-sized work units on independent memory pools.
//! The caller owns device identity, calibration and live admission.
use crate::units::{Allocated, Capacity};
use crate::MAX_BYTES;
use std::num::NonZeroU64;

/// Memory that belongs to a device even when no work is assigned.
#[derive(Clone, Copy, Debug)]
pub struct Device {
    /// Physical limit.
    pub limit: Capacity,
    /// Unavailable to this workload.
    pub reserve: Allocated,
    /// Runtime already resident.
    pub fixed: Allocated,
    /// Sustained transfer bytes per second for this path, if known.
    pub bandwidth: Option<NonZeroU64>,
}

/// Cost of assigning homogeneous units to one device.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    /// One copy per active device.
    pub replica: Allocated,
    /// Peak concurrent transfer buffer on an active device.
    pub staging: Allocated,
    /// Resident allocation for each unit.
    pub per_unit: NonZeroU64,
    /// Bytes moved per unit over the calibrated path.
    pub transfer_bytes: u64,
}

/// A local bound, independent of free space on other devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bound {
    /// Units that fit after all active overhead.
    pub max_units: u64,
    /// Rounded up per unit. Unknown bandwidth leaves a nonempty transfer unpriced.
    pub transfer_ns: Option<u64>,
}

impl Device {
    /// Bound a hypothetical assignment. Missing memory calibration, inconsistent
    /// base charges and out-of-range values give no bound.
    pub fn bound(self, calibration: Option<Cost>) -> Option<Bound> {
        let cost = calibration?;
        if self.limit.0 == 0
            || self.limit.0 > MAX_BYTES
            || cost.per_unit.get() > MAX_BYTES
            || cost.replica.0 > MAX_BYTES
            || cost.staging.0 > MAX_BYTES
        {
            return None;
        }
        let usable = self
            .limit
            .0
            .checked_sub(self.reserve.0)?
            .checked_sub(self.fixed.0)?;
        let available = usable
            .saturating_sub(cost.replica.0)
            .saturating_sub(cost.staging.0);
        let transfer_ns = if cost.transfer_bytes == 0 {
            Some(0)
        } else {
            self.bandwidth.and_then(|rate| {
                (u128::from(cost.transfer_bytes) * 1_000_000_000)
                    .div_ceil(u128::from(rate.get()))
                    .try_into()
                    .ok()
            })
        };
        Some(Bound {
            max_units: available / cost.per_unit,
            transfer_ns,
        })
    }
}

/// Check an exact partition in device order. Reject missing rows and work
/// counted twice. A zero assignment requires no replica or calibration.
pub fn fits(total: u64, bounds: &[Option<Bound>], units: &[u64]) -> bool {
    !bounds.is_empty()
        && bounds.len() == units.len()
        && bounds
            .iter()
            .zip(units)
            .try_fold(total, |remaining, (bound, &count)| {
                if count != 0 && count > bound.as_ref()?.max_units {
                    return None;
                }
                remaining.checked_sub(count)
            })
            == Some(0)
}
