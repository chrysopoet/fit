//! Synthetic independent pools for the offline scheduler.
use recipebook_fit::device::{fits, Bound, Cost, Device};
use recipebook_fit::units::{Allocated, Capacity};
use std::num::NonZeroU64;

#[test]
fn local_capacity_rejects_an_aggregate_fit_and_keeps_equal_devices_symmetric() {
    let mut bounds = Vec::new();
    for row in include_str!("devices.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields: [u64; 10] = row
            .split_whitespace()
            .skip(1)
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let [limit, reserve, fixed, replica, staging, per_unit, bytes, bandwidth, max_units, ns] =
            fields;
        let device = Device {
            limit: Capacity(limit),
            reserve: Allocated(reserve),
            fixed: Allocated(fixed),
            bandwidth: NonZeroU64::new(bandwidth),
        };
        let cost = Cost {
            replica: Allocated(replica),
            staging: Allocated(staging),
            per_unit: per_unit.try_into().unwrap(),
            transfer_bytes: bytes,
        };
        let bound = device.bound(Some(cost));
        assert_eq!(
            bound,
            Some(Bound {
                max_units,
                transfer_ns: Some(ns)
            })
        );
        assert!(fits(max_units, &[bound], &[max_units]));
        assert!(!fits(max_units + 1, &[bound], &[max_units + 1]));
        assert!(fits(
            2 * max_units,
            &[bound, bound],
            &[max_units, max_units]
        ));
        assert_eq!(device.bound(None), None);
        assert_eq!(
            Device {
                bandwidth: None,
                ..device
            }
            .bound(Some(cost))
            .unwrap()
            .transfer_ns,
            None
        );
        assert_eq!(
            Device {
                fixed: Allocated(u64::MAX),
                ..device
            }
            .bound(Some(cost)),
            None
        );
        bounds.push(bound);
    }
    assert!(fits(12, &bounds, &[3, 9]));
    assert!(!fits(12, &bounds, &[6, 6]));
    assert!(!fits(12, &bounds, &[3, 8]));
    assert!(!fits(11, &bounds, &[3, 9]));
    assert!(!fits(3, &bounds, &[3]));
    assert!(!fits(1, &[None], &[1]));
    assert!(fits(3, &[bounds[0], None], &[3, 0]));
}
