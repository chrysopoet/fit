//! Shared weight pages, private cache growth and delayed release.
use recipebook_fit::residency::{peaks, Resident};
use recipebook_fit::MAX_BYTES;

#[derive(Clone, Copy)]
enum Event {
    Generate(u64),
    RequestRelease,
    ConfirmRelease,
    Build(u64),
    Restore,
}

// Scripted sizes in GiB. Observe the old allocation until acknowledgement.
fn schedule(events: &[Event], can_restore: bool) -> Option<u64> {
    let gib = 1 << 30;
    let mut model = row(0, 0);
    let mut pending = false;
    let mut phases = Vec::new();
    for event in events {
        let mut compiler = row(1, 0);
        match *event {
            Event::Generate(kv) => {
                if pending {
                    return None;
                }
                model.weights = 14 * gib;
                model.kv = kv * gib;
                model.reserve = 2 * gib;
            }
            Event::RequestRelease => pending = true,
            Event::ConfirmRelease if pending => {
                model = row(0, 0);
                pending = false;
            }
            Event::Build(n) => compiler.active = n * gib,
            Event::Restore if can_restore && !pending && model.weights == 0 => {
                model.weights = 14 * gib;
                model.active = 4 * gib;
            }
            _ => return None,
        }
        phases.push([model, compiler]);
        model.active = 0;
    }
    let timeline: Vec<_> = phases.iter().map(|p| p.as_slice()).collect();
    Some(peaks(&[0, 1], &timeline).unwrap().simultaneous / gib)
}

#[test]
fn clean_build_slow_failure_and_repeated_repairs_keep_unreleased_bytes() {
    use Event::*;
    let clean = [Generate(2), Build(6)];
    assert_eq!(schedule(&clean, false), Some(24));
    let early = [Generate(2), RequestRelease, Build(10), ConfirmRelease];
    assert_eq!(schedule(&early, false), Some(28));
    let slow = [
        Generate(2),
        RequestRelease,
        ConfirmRelease,
        Build(10),
        Restore,
        Generate(3),
    ];
    assert_eq!(schedule(&slow, false), None);
    assert_eq!(schedule(&slow, true), Some(19));
    let retries = [
        Generate(2),
        Build(5),
        Generate(3),
        Build(5),
        Generate(4),
        Build(5),
    ];
    assert_eq!(schedule(&retries, true), Some(25));
}

fn row(worker: u64, weights: u64) -> Resident {
    Resident {
        worker,
        weights,
        ..Resident::default()
    }
}

#[test]
fn separate_independent_peaks_from_overlap_and_charge_reserves() {
    let first = Resident {
        shared: Some(5),
        kv: 2,
        active: 4,
        ..row(1, 10)
    };
    let next = Resident {
        kv: 6,
        active: 0,
        reserve: 2,
        ..first
    };
    let peer = Resident {
        worker: 2,
        active: 9,
        ..first
    };
    let warm = Resident {
        worker: 2,
        reserve: 3,
        ..row(2, 0)
    };
    let p = peaks(&[1, 2], &[&[first, peer], &[warm, next]]).unwrap();
    assert_eq!(p.independent, 39);
    assert_eq!(p.phases[0].summed, 37);
    assert_eq!(p.phases[0].unique, 27);
    assert_eq!(p.phases[1].unique, 21);
    assert_eq!(p.simultaneous, 27);
    let unknown = Resident {
        shared: None,
        ..peer
    };
    assert_eq!(
        peaks(&[1, 2], &[&[first, unknown]]).unwrap().simultaneous,
        37
    );
}

#[test]
fn missing_workers_conflicting_sizes_and_overflow_cannot_look_like_a_fit() {
    let a = Resident {
        shared: Some(1),
        ..row(1, 16)
    };
    let b = Resident {
        worker: 2,
        weights: 8,
        ..a
    };
    assert!(peaks(&[1, 2], &[&[a, b]]).is_err());
    assert!(peaks(&[1, 2], &[&[a, a]]).is_err());
    assert!(peaks(&[1, 2], &[&[a]]).is_err());
    assert!(peaks(&[1], &[&[b]]).is_err());
    assert!(peaks(&[1, 1], &[&[a, a]]).is_err());
    assert!(peaks(&[1], &[]).is_err());
    assert!(peaks(&[1], &[&[a], &[Resident { weights: 17, ..a }]]).is_err());
    assert!(peaks(&[1], &[&[Resident { kv: u64::MAX, ..a }]]).is_err());
    assert!(peaks(
        &[1, 2],
        &[&[row(1, MAX_BYTES), row(2, 0)], &[row(1, 0), row(2, 1)]]
    )
    .is_err());
}
