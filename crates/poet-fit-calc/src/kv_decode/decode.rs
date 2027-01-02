use super::{KvDecodeError, KvPrecision};

/// Attention geometry for single-token decode across `seq_len` cached KV positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeShape {
    /// Number of transformer layers.
    pub layers: u64,
    /// Number of query heads per layer.
    pub q_heads: u64,
    /// Number of key/value heads per layer.
    pub kv_heads: u64,
    /// Dimension of each head (`d`).
    pub head_dim: u64,
    /// Cached sequence length read by the decode token.
    pub seq_len: u64,
}

impl DecodeShape {
    /// Constructs a decode attention shape.
    pub const fn new(
        layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        seq_len: u64,
    ) -> Self {
        Self {
            layers,
            q_heads,
            kv_heads,
            head_dim,
            seq_len,
        }
    }

    /// Validates that every dimension is positive and `q_heads` divides cleanly by `kv_heads`.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        for (name, value) in [
            ("layers", self.layers),
            ("q_heads", self.q_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("seq_len", self.seq_len),
        ] {
            if value == 0 {
                return Err(KvDecodeError::Zero(name));
            }
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(KvDecodeError::Grouping);
        }
        Ok(())
    }

    /// Grouped-query attention ratio (`q_heads / kv_heads`).
    pub fn gqa_ratio(&self) -> Result<u64, KvDecodeError> {
        self.validate()?;
        Ok(self.q_heads / self.kv_heads)
    }
}

/// Hardware roofline ceilings for split-K single-token KV-cache decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodeHardware {
    /// Sustained DRAM streaming bandwidth in decimal `GB/s` (`1e9 B/s`).
    pub dram_bandwidth_gbps: f64,
    /// System Level Cache capacity in bytes (`0` disables the SLC-spill boundary band).
    pub slc_bytes: u64,
    /// Bandwidth multiplier in `(0.0, 1.0]` applied in the SLC-spill band
    /// `[slc_bytes, 2 * slc_bytes]`.
    pub slc_boundary_factor: f64,
    /// FP16 scalar online-softmax compute ceiling in `GFLOP/s`.
    pub fp16_softmax_ridge_gflops: f64,
    /// INT8 inline-dequantization + scalar online-softmax compute ceiling in `GFLOP/s`.
    pub int8_softmax_ridge_gflops: f64,
    /// Fixed per-layer dispatch and split-K reduction overhead in microseconds.
    pub launch_overhead_us: f64,
}

impl DecodeHardware {
    /// Apple M5 Pro 16-core GPU calibration derived from `materith/gpu/kv-cache-attention`
    /// (batch `20270101T001148-c74c`, `head_dim = 128`, `num_kv_heads = 8`).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            dram_bandwidth_gbps: 245.0,
            slc_bytes: 24 << 20,
            slc_boundary_factor: 0.80,
            fp16_softmax_ridge_gflops: 1505.0,
            int8_softmax_ridge_gflops: 1315.0,
            launch_overhead_us: 6.0,
        }
    }

    /// Validates that every hardware ceiling is finite and within physical bounds.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        if !self.dram_bandwidth_gbps.is_finite() || self.dram_bandwidth_gbps <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("dram_bandwidth_gbps"));
        }
        if !self.slc_boundary_factor.is_finite()
            || self.slc_boundary_factor <= 0.0
            || self.slc_boundary_factor > 1.0
        {
            return Err(KvDecodeError::InvalidHardware("slc_boundary_factor"));
        }
        if !self.fp16_softmax_ridge_gflops.is_finite() || self.fp16_softmax_ridge_gflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("fp16_softmax_ridge_gflops"));
        }
        if !self.int8_softmax_ridge_gflops.is_finite() || self.int8_softmax_ridge_gflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("int8_softmax_ridge_gflops"));
        }
        if !self.launch_overhead_us.is_finite() || self.launch_overhead_us < 0.0 {
            return Err(KvDecodeError::InvalidHardware("launch_overhead_us"));
        }
        Ok(())
    }
}

/// Dominant physical bottleneck for a single-token KV-cache decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeRegime {
    /// Dominated by sustained DRAM streaming bandwidth.
    MemoryBandwidth,
    /// Dominated by memory bandwidth inside the SLC-spill boundary transition band.
    SlcBoundary,
    /// Dominated by the scalar online-softmax (and inline dequantization) compute ridge.
    ScalarSoftmaxRidge,
}

/// Sizing verdict comparing INT8 per-head-token KV cache against FP16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int8Verdict {
    /// INT8 reduces both KV memory footprint and predicted decode latency.
    LatencyAndCapacityWin,
    /// INT8 reduces KV memory footprint (~0.51x) but does not speed up decode because
    /// inline dequantization lowers the scalar online-softmax compute ridge below FP16.
    CapacityWinOnly,
}

/// Two-regime KV-cache decode cost estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvDecodeEstimate {
    /// KV storage precision evaluated.
    pub precision: KvPrecision,
    /// KV bytes read per transformer layer for one decode token.
    pub kv_bytes_per_layer: u64,
    /// Total KV bytes read across all `layers`.
    pub total_kv_bytes: u64,
    /// Attention FLOPs (`4 * q_heads * seq_len * head_dim`) per layer.
    pub attention_flops_per_layer: u64,
    /// Arithmetic intensity (`FLOP / byte`).
    pub arithmetic_intensity: f64,
    /// Memory-bound time component per layer in microseconds.
    pub memory_time_per_layer_us: f64,
    /// Compute-ridge time component per layer in microseconds.
    pub compute_time_per_layer_us: f64,
    /// Predicted per-layer decode attention latency in microseconds.
    pub estimated_per_layer_us: f64,
    /// Predicted total decode attention latency across all layers in microseconds.
    pub estimated_total_us: f64,
    /// Predicted effective KV bandwidth in decimal `GB/s`.
    pub effective_bandwidth_gbps: f64,
    /// Predicted effective attention throughput in `GFLOP/s`.
    pub effective_gflops: f64,
    /// Dominant bottleneck regime.
    pub regime: DecodeRegime,
}

/// Side-by-side comparison of FP16 and INT8 per-head-token KV-cache decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvPrecisionComparison {
    /// Baseline FP16 estimate.
    pub fp16: KvDecodeEstimate,
    /// Candidate INT8 per-head-token estimate.
    pub int8: KvDecodeEstimate,
    /// Predicted speedup (`fp16_us / int8_us`; `< 1.0` means INT8 is slower than FP16).
    pub speedup_vs_fp16: f64,
    /// Memory ratio (`int8_bytes / fp16_bytes`).
    pub kv_bytes_ratio: f64,
    /// Practical sizing recommendation.
    pub verdict: Int8Verdict,
}

/// Estimates single-token KV-cache decode latency, effective throughput, and dominant regime.
pub fn estimate_kv_decode(
    shape: DecodeShape,
    precision: KvPrecision,
    hw: DecodeHardware,
) -> Result<KvDecodeEstimate, KvDecodeError> {
    shape.validate()?;
    hw.validate()?;

    let vec_bytes = precision
        .bytes_per_vector(shape.head_dim)
        .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?;
    let kv_bytes_per_layer = super::checked_product(
        "kv_bytes_per_layer",
        &[2, shape.kv_heads, shape.seq_len, vec_bytes],
    )?;
    let total_kv_bytes = kv_bytes_per_layer
        .checked_mul(shape.layers)
        .ok_or(KvDecodeError::Overflow("total_kv_bytes"))?;
    let attention_flops_per_layer = super::checked_product(
        "attention_flops_per_layer",
        &[4, shape.q_heads, shape.seq_len, shape.head_dim],
    )?;

    let in_slc_band = hw.slc_bytes > 0
        && kv_bytes_per_layer >= hw.slc_bytes
        && kv_bytes_per_layer <= hw.slc_bytes.saturating_mul(2);
    let band_bw_gbps = if in_slc_band {
        hw.dram_bandwidth_gbps * hw.slc_boundary_factor
    } else {
        hw.dram_bandwidth_gbps
    };
    let ridge_gflops = match precision {
        KvPrecision::Fp16 => hw.fp16_softmax_ridge_gflops,
        KvPrecision::Int8PerHeadToken => hw.int8_softmax_ridge_gflops,
    };

    let memory_time_per_layer_us = (kv_bytes_per_layer as f64) / (band_bw_gbps * 1e3);
    let compute_time_per_layer_us = (attention_flops_per_layer as f64) / (ridge_gflops * 1e3);
    let (body_us, regime) = if compute_time_per_layer_us > memory_time_per_layer_us {
        (compute_time_per_layer_us, DecodeRegime::ScalarSoftmaxRidge)
    } else if in_slc_band {
        (memory_time_per_layer_us, DecodeRegime::SlcBoundary)
    } else {
        (memory_time_per_layer_us, DecodeRegime::MemoryBandwidth)
    };
    let estimated_per_layer_us = body_us + hw.launch_overhead_us;
    let estimated_total_us = estimated_per_layer_us * (shape.layers as f64);
    let arithmetic_intensity = (attention_flops_per_layer as f64) / (kv_bytes_per_layer as f64);
    let effective_bandwidth_gbps = (kv_bytes_per_layer as f64) / (estimated_per_layer_us * 1e3);
    let effective_gflops = (attention_flops_per_layer as f64) / (estimated_per_layer_us * 1e3);

    Ok(KvDecodeEstimate {
        precision,
        kv_bytes_per_layer,
        total_kv_bytes,
        attention_flops_per_layer,
        arithmetic_intensity,
        memory_time_per_layer_us,
        compute_time_per_layer_us,
        estimated_per_layer_us,
        estimated_total_us,
        effective_bandwidth_gbps,
        effective_gflops,
        regime,
    })
}

/// Compares FP16 and INT8 per-head-token KV-cache decode for the same attention shape and hardware.
pub fn compare_kv_precision(
    shape: DecodeShape,
    hw: DecodeHardware,
) -> Result<KvPrecisionComparison, KvDecodeError> {
    let fp16 = estimate_kv_decode(shape, KvPrecision::Fp16, hw)?;
    let int8 = estimate_kv_decode(shape, KvPrecision::Int8PerHeadToken, hw)?;
    let speedup_vs_fp16 = fp16.estimated_per_layer_us / int8.estimated_per_layer_us;
    let kv_bytes_ratio = (int8.kv_bytes_per_layer as f64) / (fp16.kv_bytes_per_layer as f64);
    let verdict = if speedup_vs_fp16 > 1.0 {
        Int8Verdict::LatencyAndCapacityWin
    } else {
        Int8Verdict::CapacityWinOnly
    };
    Ok(KvPrecisionComparison {
        fp16,
        int8,
        speedup_vs_fp16,
        kv_bytes_ratio,
        verdict,
    })
}
