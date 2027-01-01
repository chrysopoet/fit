//! Microarchitecture-calibrated CPU phase sizing bounds for Apple Silicon clusters.
//!
//! Grounded on `materith/cpu/timing-ooo-harness` (`0ebb3b2`, batch `20270101T003217-2b03`) and
//! `materith/cpu/branch-and-csel` (`c98bc9e`, batch `20270101T003622-c862`), this module separates:
//!
//! - **Branch-heavy scalar / parser phases** (misprediction penalty, L1 BTB spill cliff at
//!   `1024–2048` taken branches, predictable never-taken bounds checks, and `csel` crossover
//!   between `1%` and `5%` misprediction rate),
//! - **Out-of-order scalar ALU / FP64 FMA phases** (6-wide ALU `5.73 IPC`, 4-wide FP64 FMA
//!   `3.92 IPC`, LDQ knee `192–256`, STQ knee `64–96`), and
//! - **Dense NEON / SME2 vector compute phases** on Super vs Performance clusters,
//!
//! while reporting explicit `[low_ns, mid_ns, high_ns]` uncertainty ranges (covering `64 B`
//! loop-entry alignment jitter and `QOS_CLASS_BACKGROUND` Performance-cluster DVFS spread) and
//! **explicitly refusing uncalibrated hardware**.

#![forbid(unsafe_code)]

use std::fmt;

/// CPU cluster on a heterogeneous Apple Silicon package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuCluster {
    /// High-frequency wide out-of-order Super core cluster (`4.356 GHz` calibrated on M5 Pro).
    Super,
    /// Efficiency / Performance background cluster (`1.323 GHz` nominal BG, `1.3–2.5 GHz` DVFS band).
    Performance,
}

/// Hardware target for CPU microarchitecture sizing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuHardwareProfile {
    /// Calibrated Apple M5 Pro (`5` Super + `10` Performance cores, `materith/cpu/*` verified).
    AppleM5Pro {
        /// Active cluster executing the phase.
        cluster: CpuCluster,
    },
    /// Any target without verified microarchitectural calibration — explicitly refused.
    Uncalibrated {
        /// Human-readable hardware name.
        name: String,
    },
}

/// Dominant microarchitectural bottleneck identified for a CPU phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuRegime {
    /// Branch misprediction pipeline flush penalty dominates.
    BranchMispredictBound,
    /// L1 BTB capacity spill (`> 2048` taken branches) doubles branch front-end latency.
    BtbCapacityBound,
    /// Scalar out-of-order ALU / FP64 FMA issue width dominates.
    OooAluThroughput,
    /// Load/Store queue capacity (`LDQ > 256` or `STQ > 96`) throttles OoO window.
    OooLoadStoreQueueBound,
    /// Dense 128-bit NEON SIMD vector pipes dominate.
    DenseNeonCompute,
    /// Dense SME2 matrix/streaming-vector unit dominates (Super cluster).
    DenseSme2Compute,
}

/// Workload phase shape fed into [`estimate_cpu_phase`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CpuPhaseKind {
    /// Branch-heavy scalar or parser loop.
    BranchHeavyScalar {
        /// Total scalar instructions / loop iterations.
        ops: u64,
        /// Fraction of ops that are data-dependent conditional branches (`0.0..=1.0`).
        branch_fraction: f64,
        /// Fraction of conditional branches mispredicted (`0.0..=1.0`).
        mispredict_rate: f64,
        /// Number of distinct taken branch targets active in the loop (L1 BTB pressure).
        distinct_taken_branches: u32,
        /// Count of predictable never-taken bounds or overflow checks (`adds + b.vs`).
        predictable_checks: u64,
        /// Whether the branch body is lightweight symmetric ALU eligible for ARM64 `csel`.
        csel_convertible: bool,
    },
    /// Out-of-order scalar ALU / FP64 FMA loop with optional load/store queue pressure.
    OooScalarAlu {
        /// Total scalar operations.
        ops: u64,
        /// Fraction of operations that are FP64 FMA (`0.0..=1.0`); remainder are integer ALU.
        fma_fraction: f64,
        /// In-flight loads in the inner window (Super LDQ knee ~192–256).
        live_loads: u32,
        /// In-flight stores in the inner window (Super STQ knee ~64–96).
        live_stores: u32,
    },
    /// Dense vectorizable NEON or SME2 compute loop.
    DenseVector {
        /// Total data elements processed.
        elements: u64,
        /// Scalar-equivalent operations per element.
        ops_per_element: u32,
        /// Element width in bits (`8`, `16`, `32`, or `64`).
        element_bits: u32,
        /// Whether the kernel is matrix/outer-product eligible for SME2.
        sme2_eligible: bool,
    },
}

/// Errors returned when validating hardware calibration or workload inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum CpuMicroarchError {
    /// Hardware profile lacks verified microarchitectural calibration.
    UncalibratedHardware(String),
    /// Workload specifies zero operations or elements.
    ZeroWork,
    /// Active core count must be at least 1 and within calibrated cluster size.
    InvalidCoreCount {
        /// Requested active cores.
        requested: u32,
        /// Maximum calibrated cores in the cluster.
        max_cluster_cores: u32,
    },
    /// Fraction or rate was NaN, infinite, or outside `[0.0, 1.0]`.
    InvalidFraction {
        /// Parameter name.
        field: &'static str,
        /// Provided value.
        value: f64,
    },
    /// Element bit width is unsupported (`8`, `16`, `32`, or `64`).
    InvalidElementBits(u32),
}

impl fmt::Display for CpuMicroarchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UncalibratedHardware(name) => {
                write!(f, "uncalibrated CPU hardware profile: {name}")
            }
            Self::ZeroWork => write!(f, "workload must specify at least one operation"),
            Self::InvalidCoreCount {
                requested,
                max_cluster_cores,
            } => write!(
                f,
                "invalid active_cores {requested}: must be in 1..={max_cluster_cores}"
            ),
            Self::InvalidFraction { field, value } => {
                write!(f, "{field} must be finite in 0.0..=1.0, got {value}")
            }
            Self::InvalidElementBits(bits) => {
                write!(f, "element_bits must be one of 8, 16, 32, 64; got {bits}")
            }
        }
    }
}

impl std::error::Error for CpuMicroarchError {}

/// Calibrated CPU phase estimate with explicit uncertainty bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuMicroarchEstimate {
    /// Dominant microarchitectural bottleneck.
    pub dominant_regime: CpuRegime,
    /// Optimistic lower bound in nanoseconds (best alignment and upper DVFS end).
    pub low_ns: f64,
    /// Nominal calibrated point estimate in nanoseconds.
    pub mid_ns: f64,
    /// Conservative upper bound in nanoseconds (worst 64 B alignment and lower DVFS end).
    pub high_ns: f64,
    /// Effective per-core throughput in operations per cycle.
    pub effective_ops_per_cycle: f64,
    /// Estimated extra cycles per branch from L1 BTB capacity spill (`0.0` below 1024 branches).
    pub btb_extra_cycles_per_branch: f64,
    /// Whether replacing conditional branches with `csel` is predicted to win.
    pub recommend_csel: bool,
    /// Calibrated `64 B` loop-entry alignment uncertainty (`%`).
    pub alignment_uncertainty_pct: f64,
    /// Calibrated cluster DVFS frequency uncertainty (`%`).
    pub dvfs_uncertainty_pct: f64,
}

#[derive(Debug, Clone, Copy)]
struct ClusterCalibration {
    max_cores: u32,
    freq_ghz_low: f64,
    freq_ghz_mid: f64,
    freq_ghz_high: f64,
    alu_ipc: f64,
    fma_ipc: f64,
    neon_pipes: f64,
    sme2_multiplier: f64,
    mispredict_penalty_ns: f64,
    csel_op_ns: f64,
    csel_crossover_rate: f64,
    btb_knee_low: u32,
    btb_knee_high: u32,
    ldq_knee: u32,
    stq_knee: u32,
    predictable_check_cycles: f64,
    alignment_jitter_pct: f64,
}

fn calibration_for(hw: &CpuHardwareProfile) -> Result<ClusterCalibration, CpuMicroarchError> {
    match hw {
        CpuHardwareProfile::AppleM5Pro {
            cluster: CpuCluster::Super,
        } => Ok(ClusterCalibration {
            max_cores: 5,
            freq_ghz_low: 4.25,
            freq_ghz_mid: 4.356,
            freq_ghz_high: 4.45,
            alu_ipc: 5.73,
            fma_ipc: 3.92,
            neon_pipes: 4.0,
            sme2_multiplier: 4.0,
            mispredict_penalty_ns: 3.812,
            csel_op_ns: 1.54,
            csel_crossover_rate: 0.03,
            btb_knee_low: 1024,
            btb_knee_high: 2048,
            ldq_knee: 256,
            stq_knee: 96,
            predictable_check_cycles: 0.015,
            alignment_jitter_pct: 10.1,
        }),
        CpuHardwareProfile::AppleM5Pro {
            cluster: CpuCluster::Performance,
        } => Ok(ClusterCalibration {
            max_cores: 10,
            // QOS_CLASS_BACKGROUND DVFS fluctuates between ~1.3 and 2.5 GHz
            // (materith/cpu/branch-and-csel & timing-ooo-harness).
            freq_ghz_low: 1.30,
            freq_ghz_mid: 1.323,
            freq_ghz_high: 2.50,
            alu_ipc: 3.60,
            fma_ipc: 2.40,
            neon_pipes: 2.0,
            sme2_multiplier: 1.0,
            mispredict_penalty_ns: 9.372,
            csel_op_ns: 3.05,
            csel_crossover_rate: 0.03,
            btb_knee_low: 1024,
            btb_knee_high: 2048,
            ldq_knee: 128,
            stq_knee: 64,
            predictable_check_cycles: 0.025,
            alignment_jitter_pct: 17.9,
        }),
        CpuHardwareProfile::Uncalibrated { name } => {
            Err(CpuMicroarchError::UncalibratedHardware(name.clone()))
        }
    }
}

fn check_fraction(field: &'static str, value: f64) -> Result<(), CpuMicroarchError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(CpuMicroarchError::InvalidFraction { field, value });
    }
    Ok(())
}

/// Estimates CPU phase latency with explicit `[low_ns, mid_ns, high_ns]` uncertainty bounds.
///
/// Refuses uncalibrated hardware profiles with [`CpuMicroarchError::UncalibratedHardware`].
pub fn estimate_cpu_phase(
    phase: CpuPhaseKind,
    hw: &CpuHardwareProfile,
    active_cores: u32,
) -> Result<CpuMicroarchEstimate, CpuMicroarchError> {
    let cal = calibration_for(hw)?;
    if active_cores == 0 || active_cores > cal.max_cores {
        return Err(CpuMicroarchError::InvalidCoreCount {
            requested: active_cores,
            max_cluster_cores: cal.max_cores,
        });
    }
    let cores = f64::from(active_cores);
    let align_frac = cal.alignment_jitter_pct / 100.0;
    let dvfs_uncertainty_pct =
        ((cal.freq_ghz_high - cal.freq_ghz_low) / cal.freq_ghz_mid * 100.0).max(0.0);

    match phase {
        CpuPhaseKind::BranchHeavyScalar {
            ops,
            branch_fraction,
            mispredict_rate,
            distinct_taken_branches,
            predictable_checks,
            csel_convertible,
        } => {
            if ops == 0 {
                return Err(CpuMicroarchError::ZeroWork);
            }
            check_fraction("branch_fraction", branch_fraction)?;
            check_fraction("mispredict_rate", mispredict_rate)?;

            let ops_f = ops as f64;
            let branches = ops_f * branch_fraction;
            let mispredicts = branches * mispredict_rate;

            // L1 BTB spill: 1.0 cyc <= 1024, ramps across 1024..2048, +1.0 cyc at >= 4096.
            let btb_extra_cycles = if distinct_taken_branches <= cal.btb_knee_low {
                0.0
            } else if distinct_taken_branches <= cal.btb_knee_high {
                0.5 * f64::from(distinct_taken_branches - cal.btb_knee_low)
                    / f64::from(cal.btb_knee_high - cal.btb_knee_low)
            } else {
                1.0
            };

            let base_cycles = ops_f / cal.alu_ipc
                + (predictable_checks as f64) * cal.predictable_check_cycles
                + branches * btb_extra_cycles;
            let base_mid_ns = base_cycles / cal.freq_ghz_mid;
            let branch_penalty_ns = mispredicts * cal.mispredict_penalty_ns;

            let recommend_csel = csel_convertible && mispredict_rate >= cal.csel_crossover_rate;
            let (mid_per_core_ns, regime) = if recommend_csel {
                // Pinned csel eliminates misprediction penalty at flat ~1.54 ns (Super) per branch.
                let csel_ns = (ops_f * (1.0 - branch_fraction) / cal.alu_ipc
                    + (predictable_checks as f64) * cal.predictable_check_cycles)
                    / cal.freq_ghz_mid
                    + branches * cal.csel_op_ns;
                let total_branch_ns = base_mid_ns + branch_penalty_ns;
                if csel_ns < total_branch_ns {
                    (csel_ns, CpuRegime::OooAluThroughput)
                } else {
                    (total_branch_ns, CpuRegime::BranchMispredictBound)
                }
            } else {
                let total = base_mid_ns + branch_penalty_ns;
                let regime = if branch_penalty_ns >= base_mid_ns * 0.35 {
                    CpuRegime::BranchMispredictBound
                } else if btb_extra_cycles >= 0.5 && branches * btb_extra_cycles >= ops_f * 0.15 {
                    CpuRegime::BtbCapacityBound
                } else {
                    CpuRegime::OooAluThroughput
                };
                (total, regime)
            };

            let mid_ns = mid_per_core_ns / cores;
            let effective_ops_per_cycle = ops_f / (mid_per_core_ns * cal.freq_ghz_mid);

            // Scale frequency uncertainty across the calibrated DVFS band plus 64 B alignment jitter.
            let low_ns = mid_ns * (cal.freq_ghz_mid / cal.freq_ghz_high) * (1.0 - 0.5 * align_frac);
            let high_ns = mid_ns * (cal.freq_ghz_mid / cal.freq_ghz_low) * (1.0 + align_frac);

            Ok(CpuMicroarchEstimate {
                dominant_regime: regime,
                low_ns,
                mid_ns,
                high_ns,
                effective_ops_per_cycle,
                btb_extra_cycles_per_branch: btb_extra_cycles,
                recommend_csel,
                alignment_uncertainty_pct: cal.alignment_jitter_pct,
                dvfs_uncertainty_pct,
            })
        }
        CpuPhaseKind::OooScalarAlu {
            ops,
            fma_fraction,
            live_loads,
            live_stores,
        } => {
            if ops == 0 {
                return Err(CpuMicroarchError::ZeroWork);
            }
            check_fraction("fma_fraction", fma_fraction)?;

            let ops_f = ops as f64;
            let blended_ipc = (1.0 - fma_fraction) * cal.alu_ipc + fma_fraction * cal.fma_ipc;

            // Load/Store queue saturation above calibrated LDQ/STQ knees reduces effective IPC.
            let ldq_pressure = if live_loads > cal.ldq_knee {
                f64::from(live_loads) / f64::from(cal.ldq_knee)
            } else {
                1.0
            };
            let stq_pressure = if live_stores > cal.stq_knee {
                f64::from(live_stores) / f64::from(cal.stq_knee)
            } else {
                1.0
            };
            let queue_throttle = ldq_pressure.max(stq_pressure);
            let effective_ipc = blended_ipc / queue_throttle;
            let regime = if queue_throttle > 1.05 {
                CpuRegime::OooLoadStoreQueueBound
            } else {
                CpuRegime::OooAluThroughput
            };

            let mid_cycles = ops_f / effective_ipc;
            let mid_ns = (mid_cycles / cal.freq_ghz_mid) / cores;
            let low_ns = (mid_cycles / cal.freq_ghz_high) / cores * (1.0 - 0.5 * align_frac);
            let high_ns = (mid_cycles / cal.freq_ghz_low) / cores * (1.0 + align_frac);

            Ok(CpuMicroarchEstimate {
                dominant_regime: regime,
                low_ns,
                mid_ns,
                high_ns,
                effective_ops_per_cycle: effective_ipc,
                btb_extra_cycles_per_branch: 0.0,
                recommend_csel: false,
                alignment_uncertainty_pct: cal.alignment_jitter_pct,
                dvfs_uncertainty_pct,
            })
        }
        CpuPhaseKind::DenseVector {
            elements,
            ops_per_element,
            element_bits,
            sme2_eligible,
        } => {
            if elements == 0 || ops_per_element == 0 {
                return Err(CpuMicroarchError::ZeroWork);
            }
            if !matches!(element_bits, 8 | 16 | 32 | 64) {
                return Err(CpuMicroarchError::InvalidElementBits(element_bits));
            }
            let lanes_per_128b = 128.0 / f64::from(element_bits);
            let use_sme2 = sme2_eligible && cal.sme2_multiplier > 1.0;
            let ops_per_cycle = if use_sme2 {
                lanes_per_128b * cal.neon_pipes * cal.sme2_multiplier
            } else {
                lanes_per_128b * cal.neon_pipes
            };
            let regime = if use_sme2 {
                CpuRegime::DenseSme2Compute
            } else {
                CpuRegime::DenseNeonCompute
            };

            let total_ops = (elements as f64) * f64::from(ops_per_element);
            let mid_cycles = total_ops / ops_per_cycle;
            let mid_ns = (mid_cycles / cal.freq_ghz_mid) / cores;
            let low_ns = (mid_cycles / cal.freq_ghz_high) / cores * (1.0 - 0.25 * align_frac);
            let high_ns = (mid_cycles / cal.freq_ghz_low) / cores * (1.0 + 0.5 * align_frac);

            Ok(CpuMicroarchEstimate {
                dominant_regime: regime,
                low_ns,
                mid_ns,
                high_ns,
                effective_ops_per_cycle: ops_per_cycle,
                btb_extra_cycles_per_branch: 0.0,
                recommend_csel: false,
                alignment_uncertainty_pct: cal.alignment_jitter_pct,
                dvfs_uncertainty_pct,
            })
        }
    }
}

/// Naive single-number core-count heuristic baseline (`ops / (cores * nominal_ghz * 2.0_ipc)`),
/// exposed for comparative evaluation against [`estimate_cpu_phase`].
#[must_use]
pub fn naive_core_count_estimate_ns(ops: u64, active_cores: u32, nominal_ghz: f64) -> f64 {
    let denom = f64::from(active_cores.max(1)) * nominal_ghz.max(0.1) * 2.0;
    (ops as f64) / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_uncalibrated_hardware_explicitly() {
        let hw = CpuHardwareProfile::Uncalibrated {
            name: "unknown-x86-server".to_string(),
        };
        let err = estimate_cpu_phase(
            CpuPhaseKind::OooScalarAlu {
                ops: 10_000,
                fma_fraction: 0.0,
                live_loads: 32,
                live_stores: 16,
            },
            &hw,
            1,
        )
        .expect_err("uncalibrated hardware must fail closed");
        assert_eq!(
            err,
            CpuMicroarchError::UncalibratedHardware("unknown-x86-server".to_string())
        );
    }

    #[test]
    fn distinguishes_branch_heavy_csel_crossover_ooo_and_vector_phases_with_uncertainty() {
        let super_hw = CpuHardwareProfile::AppleM5Pro {
            cluster: CpuCluster::Super,
        };
        let perf_hw = CpuHardwareProfile::AppleM5Pro {
            cluster: CpuCluster::Performance,
        };

        // 1. High-mispredict branch-heavy parser (non-csel-convertible) is BranchMispredictBound
        //    and orders of magnitude slower than dense NEON/SME2 for the same op count.
        let branchy = estimate_cpu_phase(
            CpuPhaseKind::BranchHeavyScalar {
                ops: 100_000,
                branch_fraction: 0.25,
                mispredict_rate: 0.25,
                distinct_taken_branches: 512,
                predictable_checks: 10_000,
                csel_convertible: false,
            },
            &super_hw,
            1,
        )
        .expect("branchy");
        assert_eq!(branchy.dominant_regime, CpuRegime::BranchMispredictBound);
        assert!(!branchy.recommend_csel);
        assert!(branchy.low_ns < branchy.mid_ns && branchy.mid_ns < branchy.high_ns);

        // 2. csel-convertible 25% mispredict loop recommends csel and beats branching.
        let csel = estimate_cpu_phase(
            CpuPhaseKind::BranchHeavyScalar {
                ops: 100_000,
                branch_fraction: 0.25,
                mispredict_rate: 0.25,
                distinct_taken_branches: 64,
                predictable_checks: 0,
                csel_convertible: true,
            },
            &super_hw,
            1,
        )
        .expect("csel");
        assert!(csel.recommend_csel);
        assert!(csel.mid_ns < branchy.mid_ns);

        // 3. BTB capacity spill (>2048 taken branches) adds +1.0 cyc/branch.
        let btb_spill = estimate_cpu_phase(
            CpuPhaseKind::BranchHeavyScalar {
                ops: 100_000,
                branch_fraction: 0.30,
                mispredict_rate: 0.005,
                distinct_taken_branches: 4096,
                predictable_checks: 0,
                csel_convertible: false,
            },
            &super_hw,
            1,
        )
        .expect("btb spill");
        assert_eq!(btb_spill.dominant_regime, CpuRegime::BtbCapacityBound);
        assert!((btb_spill.btb_extra_cycles_per_branch - 1.0).abs() < 1e-9);

        // 4. Dense NEON / SME2 vector phase is >10x faster than branch-heavy scalar on Super,
        //    and Performance cluster reports wider DVFS + alignment uncertainty bounds.
        let dense_super = estimate_cpu_phase(
            CpuPhaseKind::DenseVector {
                elements: 100_000,
                ops_per_element: 2,
                element_bits: 32,
                sme2_eligible: true,
            },
            &super_hw,
            1,
        )
        .expect("dense super");
        let dense_perf = estimate_cpu_phase(
            CpuPhaseKind::DenseVector {
                elements: 100_000,
                ops_per_element: 2,
                element_bits: 32,
                sme2_eligible: true,
            },
            &perf_hw,
            1,
        )
        .expect("dense perf");
        assert_eq!(dense_super.dominant_regime, CpuRegime::DenseSme2Compute);
        assert_eq!(dense_perf.dominant_regime, CpuRegime::DenseNeonCompute);
        assert!(dense_super.mid_ns * 10.0 < branchy.mid_ns);
        assert!(dense_perf.dvfs_uncertainty_pct > dense_super.dvfs_uncertainty_pct);
        assert!(dense_perf.alignment_uncertainty_pct > dense_super.alignment_uncertainty_pct);
    }

    #[test]
    fn detects_ldq_stq_saturation_and_predictable_bounds_checks_stay_tiny() {
        let super_hw = CpuHardwareProfile::AppleM5Pro {
            cluster: CpuCluster::Super,
        };
        let clean_ooo = estimate_cpu_phase(
            CpuPhaseKind::OooScalarAlu {
                ops: 100_000,
                fma_fraction: 0.0,
                live_loads: 64,
                live_stores: 32,
            },
            &super_hw,
            1,
        )
        .expect("clean ooo");
        let stq_bound = estimate_cpu_phase(
            CpuPhaseKind::OooScalarAlu {
                ops: 100_000,
                fma_fraction: 0.0,
                live_loads: 64,
                live_stores: 192,
            },
            &super_hw,
            1,
        )
        .expect("stq bound");
        assert_eq!(clean_ooo.dominant_regime, CpuRegime::OooAluThroughput);
        assert_eq!(stq_bound.dominant_regime, CpuRegime::OooLoadStoreQueueBound);
        assert!(stq_bound.mid_ns > clean_ooo.mid_ns * 1.8);

        // Predictable never-taken bounds checks add <= 2% overhead on Super.
        let no_checks = estimate_cpu_phase(
            CpuPhaseKind::BranchHeavyScalar {
                ops: 100_000,
                branch_fraction: 0.0,
                mispredict_rate: 0.0,
                distinct_taken_branches: 16,
                predictable_checks: 0,
                csel_convertible: false,
            },
            &super_hw,
            1,
        )
        .expect("no checks");
        let with_checks = estimate_cpu_phase(
            CpuPhaseKind::BranchHeavyScalar {
                ops: 100_000,
                branch_fraction: 0.0,
                mispredict_rate: 0.0,
                distinct_taken_branches: 16,
                predictable_checks: 20_000,
                csel_convertible: false,
            },
            &super_hw,
            1,
        )
        .expect("with checks");
        let overhead_pct = (with_checks.mid_ns - no_checks.mid_ns) / no_checks.mid_ns * 100.0;
        assert!(overhead_pct <= 2.0, "overhead was {overhead_pct:.2}%");
    }
}
