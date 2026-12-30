//! Explicit memory quantities at adapter boundaries.
//!
//! ```compile_fail
//! use proportion::units::{Capacity, Resident};
//! Capacity(100).margin(Resident(90));
//! ```
//!
//! ```compile_fail
//! use proportion::{Estimate, units::Allocated};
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

/// Whole, case-sensitive B, GB or GiB input. Reject unitless values and overflow.
pub fn bytes(value: &str) -> Option<u64> {
    let (digits, scale) = if let Some(n) = value.strip_suffix("GiB") {
        (n, 1_u64 << 30)
    } else if let Some(n) = value.strip_suffix("GB") {
        (n, 1_000_000_000)
    } else {
        (value.strip_suffix('B')?, 1)
    };
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()?.checked_mul(scale)
}

#[test]
fn binary_and_decimal_inputs_have_distinct_margins() {
    assert_eq!(bytes("1GB"), Some(1_000_000_000));
    assert_eq!(bytes("1GiB"), Some(1_073_741_824));
    assert_eq!(bytes("1B"), Some(1));
    for input in ["1", "1G", "1gb", "18446744073709551615GB"] {
        assert_eq!(bytes(input), None);
    }
    assert_eq!(
        Capacity(1_000_000_000).margin(Allocated(1 << 30)),
        -73_741_824
    );
}
