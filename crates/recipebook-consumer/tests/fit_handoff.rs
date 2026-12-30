//! A profile-bound overlap check with archived shared and private mapping peaks.
use recipebook_fit::residency::{envelope, Handoff, Pressure, Resident};
use recipebook_fit::Budget;

fn allocation(worker: u64, active: u64) -> Resident {
    Resident {
        worker,
        active,
        ..Resident::default()
    }
}

#[test]
fn separate_fits_do_not_allow_an_overlapping_reload() {
    let budget = Budget::given(24 << 30).unwrap();
    let retained = Resident {
        weights: 14 << 30,
        kv: 3 << 30,
        reserve: 1 << 30,
        ..allocation(0, 0)
    };
    let model = Handoff {
        profile: "dense-v1",
        retained,
        reload: allocation(1, 0),
        verifier: allocation(2, 0),
    };
    let verify = Handoff {
        retained: allocation(0, 0),
        verifier: allocation(2, 5 << 30),
        ..model
    };
    let reload = Handoff {
        retained,
        reload: allocation(1, 2 << 30),
        ..verify
    };
    let serial = envelope(&[model, verify], budget).unwrap();
    assert!(serial.fits(model.profile, Pressure::Normal));
    assert!(!serial.fits(model.profile, Pressure::Elevated));
    assert!(!serial.fits(model.profile, Pressure::Unknown));
    assert!(!serial.fits("other", Pressure::Normal));
    let combined = envelope(&[model, reload, verify], budget).unwrap();
    assert_eq!(combined.first_excess, Some(1));
    assert_eq!(combined.peaks.simultaneous, 25 << 30);
    assert!(!combined.fits(model.profile, Pressure::Normal));
    assert!(envelope(
        &[
            model,
            Handoff {
                profile: "other",
                ..verify
            }
        ],
        budget
    )
    .is_err());
    assert!(envelope(
        &[Handoff {
            profile: "",
            ..model
        }],
        budget
    )
    .is_err());
    assert!(envelope(
        &[
            model,
            Handoff {
                reload: verify.verifier,
                ..verify
            }
        ],
        budget
    )
    .is_err());
}

#[test]
fn unknown_sharing_cannot_take_credit_for_clean_pages() {
    // Sequester 20261227T065244-3ef6. Compare the increment only. The
    // counter does not tell us how much of the clean file was charged.
    let clean = 22_790_912;
    let dirty = 39_387_904;
    let extent = 16 << 20;
    let budget = Budget::given(24 << 20).unwrap();
    let retained = Resident {
        weights: extent,
        shared: Some(9),
        ..allocation(0, 0)
    };
    let known = Handoff {
        profile: "mapped-16",
        retained,
        reload: Resident {
            worker: 1,
            ..retained
        },
        verifier: allocation(2, 0),
    };
    let unknown = Handoff {
        reload: Resident {
            shared: None,
            ..known.reload
        },
        ..known
    };
    let first = envelope(&[known], budget).unwrap();
    assert_eq!(first.peaks.simultaneous, extent);
    assert_eq!(first.peaks.phases[0].summed, 2 * extent);
    assert!(first.fits(known.profile, Pressure::Normal));
    let next = envelope(&[known, unknown], budget).unwrap();
    assert_eq!(next.first_excess, Some(1));
    assert_eq!(next.peaks.simultaneous, 2 * extent);
    let increment = next.peaks.simultaneous - first.peaks.simultaneous;
    assert!(increment >= dirty - clean && increment - (dirty - clean) < 1 << 20);
    assert!(!next.fits(known.profile, Pressure::Normal));
}
