//! Explicit memory quantities at adapter boundaries.
//!
//! ```compile_fail,E0308
//! use poet_fit_calc::units::{Capacity, Resident};
//! Capacity(100).margin(Resident(90));
//! ```
//!
//! ```compile_fail,E0308
//! use poet_fit_calc::{units::Allocated, Estimate};
//! fn attach(estimate: Estimate) {
//!     estimate.with_residency(Some(Allocated(90)));
//! }
//! ```

use crate::{Budget, Estimate};

/// Predicted allocation in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocated(pub u64);

/// Measured resident bytes, potentially less or more than predicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resident(pub u64);

/// Available capacity in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity(pub u64);

impl Capacity {
    /// Signed headroom after a predicted allocation.
    pub fn margin(self, prediction: Allocated) -> i128 {
        i128::from(self.0) - i128::from(prediction.0)
    }
}

impl Budget {
    /// Limit used by the estimator, including any GPU limit.
    pub fn capacity(&self) -> Capacity {
        Capacity(self.bytes)
    }
}

impl Estimate {
    /// Total predicted allocation. This is independent of observed residency.
    pub fn allocated(&self) -> Allocated {
        Allocated(self.total_bytes)
    }

    /// Attach an optional observation without modifying the prediction.
    pub fn with_residency(self, resident: Option<Resident>) -> Comparison {
        Comparison {
            estimate: self,
            resident,
        }
    }
}

/// A prediction paired with an optional reading for the same workload.
pub struct Comparison {
    estimate: Estimate,
    resident: Option<Resident>,
}

impl Comparison {
    /// Predicted allocation.
    pub fn allocated(&self) -> Allocated {
        self.estimate.allocated()
    }

    /// Observed memory when reported.
    pub fn resident(&self) -> Option<Resident> {
        self.resident
    }

    /// Recover all original terms and engine assumptions intact.
    pub fn into_estimate(self) -> Estimate {
        self.estimate
    }
}

const UNIT_SCALES: [(&str, u64); 9] = [
    ("KiB", 1 << 10),
    ("MiB", 1 << 20),
    ("GiB", 1 << 30),
    ("TiB", 1 << 40),
    ("KB", 1_000),
    ("MB", 1_000_000),
    ("GB", 1_000_000_000),
    ("TB", 1_000_000_000_000),
    ("B", 1),
];

/// Supported case-sensitive size unit suffixes, in display order.
pub const SIZE_UNITS: [&str; 9] = ["KiB", "MiB", "GiB", "TiB", "KB", "MB", "GB", "TB", "B"];

/// Parse a case-sensitive decimal or binary byte size (`B`, `KB`..`TB`, `KiB`..`TiB`), rounded down
/// to whole bytes. Rejects unitless values, negative or non-finite values, and overflow.
pub fn bytes(value: &str) -> Option<u64> {
    let (number, scale) = UNIT_SCALES
        .iter()
        .find_map(|(unit, scale)| value.strip_suffix(unit).map(|n| (n, *scale)))?;
    if number.is_empty() {
        return None;
    }
    if number.bytes().all(|b| b.is_ascii_digit()) {
        return number.parse::<u64>().ok()?.checked_mul(scale);
    }
    if !number.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
        return None;
    }
    let parsed: f64 = number.parse().ok()?;
    let size = parsed * (scale as f64);
    (size.is_finite() && size >= 0.0 && size < u64::MAX as f64).then_some(size as u64)
}

#[test]
fn binary_and_decimal_inputs_have_distinct_margins() {
    assert_eq!(bytes("1GB"), Some(1_000_000_000));
    assert_eq!(bytes("1GiB"), Some(1_073_741_824));
    assert_eq!(bytes("256MiB"), Some(256 << 20));
    assert_eq!(bytes("1.5GB"), Some(1_500_000_000));
    assert_eq!(bytes("0B"), Some(0));
    assert_eq!(bytes("1B"), Some(1));
    for input in [
        "",
        "1",
        "1G",
        "GiB",
        "1gb",
        "-1GiB",
        "1e400GiB",
        "NaNGiB",
        "infGiB",
        "12 GiB",
        "18446744073709551615GB",
    ] {
        assert_eq!(bytes(input), None, "{input:?}");
    }
    assert_eq!(
        Capacity(1_000_000_000).margin(Allocated(1 << 30)),
        -73_741_824
    );
}
