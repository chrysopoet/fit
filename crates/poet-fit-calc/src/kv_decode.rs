//! Two-regime KV-cache decode, paged-KV, Metal 4 MPP prefill, and hybrid linear/full-attention
//! KV-sizing roofline estimator.
//!
//! Captures:
//! - Contiguous and paged scalar Split-K decode across DRAM STREAM bandwidth, the SLC-spill
//!   transition band, block-table fragmentation overhead, and FP16/INT8 scalar online-softmax
//!   compute ridges (`materith/gpu/kv-cache-attention`, batch `20270101T001148-c74c`).
//! - Zero-`tgKV` GQA-packed Metal 4 MPP FlashAttention-2 crossover across `M = 1..64`, the
//!   `5.7–5.8x` `tgKV` staging cliff when paged `block_size < BN = 64` vs zero-copy `B == 64`
//!   device block tensor slices (`16 KiB` = 1 macOS ARM64 VM page), and fused `BM = 32` prefill
//!   vs `BM = 64`, `cooperative_tensor_layout::linear`, and materialized 3-pass `O(M * S)`
//!   attention (`materith/gpu/kv-cache-paged-and-prefill-attention`, batch `20270101T105412-0aac`).
//! - Hybrid full-attention vs linear/GDN/SSM layer-split KV-cache sizing and quantization bounds,
//!   separating compressible full-attention KV bytes from incompressible fixed recurrent state so
//!   INT8, Q4, and sub-4-bit KV compression savings are credited strictly to full-attention layers.

/// Storage precision of a layer's key/value cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    /// IEEE 754 binary16 keys and values (`2 * head_dim` bytes per head-token vector).
    Fp16,
    /// Symmetric 8-bit integer keys and values with one FP16 scale per head-token
    /// (`head_dim + 2` bytes per head-token vector).
    Int8PerHeadToken,
}

impl KvPrecision {
    /// Bytes stored for one key OR value vector of length `head_dim`.
    pub fn bytes_per_vector(self, head_dim: u64) -> Option<u64> {
        match self {
            KvPrecision::Fp16 => head_dim.checked_mul(2),
            KvPrecision::Int8PerHeadToken => head_dim.checked_add(2),
        }
    }
}

/// Validation or arithmetic error for KV-cache decode roofline estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDecodeError {
    /// A required shape dimension was zero.
    Zero(&'static str),
    /// `q_heads` is not a multiple of `kv_heads`.
    Grouping,
    /// A hardware calibration parameter was non-finite or out of range.
    InvalidHardware(&'static str),
    /// Intermediate byte or FLOP arithmetic overflowed `u64`.
    Overflow(&'static str),
    /// The requested kernel and precision/layout combination is not calibrated or supported.
    UnsupportedCombination(&'static str),
}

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

fn checked_product(name: &'static str, factors: &[u64]) -> Result<u64, KvDecodeError> {
    factors.iter().try_fold(1u64, |acc, &f| {
        acc.checked_mul(f).ok_or(KvDecodeError::Overflow(name))
    })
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
    let kv_bytes_per_layer = checked_product(
        "kv_bytes_per_layer",
        &[2, shape.kv_heads, shape.seq_len, vec_bytes],
    )?;
    let total_kv_bytes = kv_bytes_per_layer
        .checked_mul(shape.layers)
        .ok_or(KvDecodeError::Overflow("total_kv_bytes"))?;
    let attention_flops_per_layer = checked_product(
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

/// Physical layout of the KV cache read by an attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvLayout {
    /// Contiguous linear KV buffer.
    Contiguous,
    /// Paged KV pool with sequentially assigned physical blocks of `block_size` tokens.
    PagedSequential {
        /// Number of KV tokens stored per physical block (`> 0`).
        block_size: u64,
    },
    /// Paged KV pool with randomly shuffled physical blocks of `block_size` tokens.
    PagedShuffled {
        /// Number of KV tokens stored per physical block (`> 0`).
        block_size: u64,
    },
}

impl KvLayout {
    /// Block size in tokens for paged layouts, or `None` for contiguous buffers.
    pub const fn block_size(self) -> Option<u64> {
        match self {
            KvLayout::Contiguous => None,
            KvLayout::PagedSequential { block_size } | KvLayout::PagedShuffled { block_size } => {
                Some(block_size)
            }
        }
    }

    /// Returns `true` when the KV cache uses a block table rather than a contiguous slab.
    pub const fn is_paged(self) -> bool {
        !matches!(self, KvLayout::Contiguous)
    }

    /// Validates that any paged layout specifies a positive `block_size`.
    pub fn validate(self) -> Result<(), KvDecodeError> {
        if self.block_size() == Some(0) {
            return Err(KvDecodeError::Zero("block_size"));
        }
        Ok(())
    }
}

/// Query-tile variant for Metal 4 MPP FlashAttention-2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MppBlockM {
    /// Default zero-`tgKV` fused `BM = 32` tile (`12 KiB` threadgroup SRAM, peak occupancy;
    /// uses `BM = 16` at `M <= 4`).
    Bm32,
    /// Wider `BM = 64` tile (`24 KiB` threadgroup SRAM, `-12%` occupancy penalty on M5 Pro).
    Bm64,
    /// macOS 27.3 `matmul2d_cooperative_tensor_layout::linear` (`execution_simdgroup`).
    LinearLayout,
}

/// Paged-KV access policy for Metal 4 MPP FlashAttention-2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MppPagingMode {
    /// Select zero-copy device block tensor slices whenever `block_size >= mpp_bn_tokens` and
    /// `block_size % mpp_bn_tokens == 0`; otherwise stage blocks through `16 KiB` `tgKV`.
    Auto,
    /// Force `16 KiB` `tgKV` gather staging even when `block_size == mpp_bn_tokens` (ablation).
    ForceTgKvStaging,
}

/// Attention kernel family evaluated by [`estimate_kv_attention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKernel {
    /// Two-stage scalar Split-K online-softmax kernel (supports FP16 and INT8 per-head-token).
    ScalarSplitK,
    /// Fused zero-`tgKV` Metal 4 MPP FlashAttention-2 (`mpp::tensor_ops::matmul2d`, FP16 KV).
    MppFlash2 {
        /// Query-tile / layout variant.
        block_m: MppBlockM,
        /// Paged-KV direct-slice vs `tgKV` staging selection.
        paging: MppPagingMode,
    },
    /// Materialized 3-pass `O(M * S)` FP32 score-matrix prefill baseline (FP16 KV).
    MppMaterialized3Pass,
}

impl AttentionKernel {
    /// Default fused zero-`tgKV` Metal 4 MPP FlashAttention-2 (`BM = 32`, automatic direct paging).
    pub const fn mpp_flash2_default() -> Self {
        Self::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::Auto,
        }
    }
}

/// Generalized attention geometry covering single-token decode (`query_len = 1`),
/// speculative verification / chunked decode (`query_len = 2..=64`), and prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    /// Number of transformer layers.
    pub layers: u64,
    /// Number of query heads per layer.
    pub q_heads: u64,
    /// Number of key/value heads per layer.
    pub kv_heads: u64,
    /// Dimension of each head (`d`).
    pub head_dim: u64,
    /// Number of query tokens (`M`).
    pub query_len: u64,
    /// Number of cached KV sequence positions (`S`).
    pub seq_len: u64,
    /// Whether causal triangular masking halves effective attention pairs.
    pub causal: bool,
}

impl AttentionShape {
    /// Constructs an attention geometry.
    pub const fn new(
        layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        query_len: u64,
        seq_len: u64,
        causal: bool,
    ) -> Self {
        Self {
            layers,
            q_heads,
            kv_heads,
            head_dim,
            query_len,
            seq_len,
            causal,
        }
    }

    /// Converts a single-token [`DecodeShape`] into a non-causal `query_len = 1` [`AttentionShape`].
    pub const fn from_decode(shape: DecodeShape) -> Self {
        Self {
            layers: shape.layers,
            q_heads: shape.q_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            query_len: 1,
            seq_len: shape.seq_len,
            causal: false,
        }
    }

    /// Validates that all dimensions are positive and `q_heads` is a multiple of `kv_heads`.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        for (name, value) in [
            ("layers", self.layers),
            ("q_heads", self.q_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("query_len", self.query_len),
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

/// Hardware calibration constants for scalar Split-K, paged KV, and Metal 4 MPP prefill rooflines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionHardware {
    /// Base scalar Split-K decode hardware constants.
    pub decode: DecodeHardware,
    /// Fixed block-table address overhead fraction for paged scalar Split-K (`0.005` = `+0.5%`).
    pub scalar_paged_base_overhead: f64,
    /// Per-block loop boundary overhead numerator divided by `block_size` (`0.14`).
    pub scalar_paged_per_block_overhead: f64,
    /// Sustained Metal 4 MPP zero-`tgKV` 2D tensor DRAM streaming bandwidth in `GB/s` (`274.0`).
    pub mpp_dram_bandwidth_gbps: f64,
    /// Native MPP `BN` KV tile width in tokens (`64`: `64 * 128 * 2 B = 16 KiB` = 1 ARM64 VM page).
    pub mpp_bn_tokens: u64,
    /// Block-table overhead fraction for zero-copy direct paged MPP slices (`0.01` = `+1.0%`).
    pub mpp_direct_paged_overhead: f64,
    /// Peak fused zero-`tgKV` `BM = 32` MPP FlashAttention-2 throughput in `TFLOP/s` (`19.6`).
    pub mpp_bm32_tflops: f64,
    /// Occupancy multiplier in `(0.0, 1.0]` for `BM = 64` (`24 KiB` TG SRAM) vs `BM = 32` (`0.88`).
    pub mpp_bm64_factor: f64,
    /// Sustained throughput for `matmul2d_cooperative_tensor_layout::linear` in `TFLOP/s` (`7.9`).
    pub mpp_linear_tflops: f64,
    /// Sustained throughput ceiling on the `16 KiB` `tgKV` staging cliff in `TFLOP/s` (`2.58`).
    pub mpp_staged_tgkv_tflops: f64,
    /// Cross-wave K/V DRAM reload efficiency multiplier when `kv_bytes > slc_bytes` and `M > 8` (`0.88`).
    pub mpp_slc_spill_compute_factor: f64,
    /// Single-kernel fused Metal 4 MPP dispatch overhead in microseconds (`1.5`).
    pub mpp_launch_overhead_us: f64,
    /// DRAM bytes moved per materialized score element in 3-pass `O(M * S)` attention (`16.0`).
    pub materialized_score_bytes_per_pair: f64,
}

impl AttentionHardware {
    /// Apple M5 Pro 16-core Metal 4 GPU calibration grounded in `materith/gpu/kv-cache-attention`
    /// (`20270101T001148-c74c`) and `materith/gpu/kv-cache-paged-and-prefill-attention`
    /// (`20270101T105412-0aac`, `head_dim = 128`, `num_kv_heads = 8`, `gqa = 4`).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            decode: DecodeHardware::apple_m5_pro_calibrated(),
            scalar_paged_base_overhead: 0.005,
            scalar_paged_per_block_overhead: 0.14,
            mpp_dram_bandwidth_gbps: 274.0,
            mpp_bn_tokens: 64,
            mpp_direct_paged_overhead: 0.01,
            mpp_bm32_tflops: 19.6,
            mpp_bm64_factor: 0.88,
            mpp_linear_tflops: 7.9,
            mpp_staged_tgkv_tflops: 2.58,
            mpp_slc_spill_compute_factor: 0.88,
            mpp_launch_overhead_us: 1.5,
            materialized_score_bytes_per_pair: 16.0,
        }
    }

    /// Validates that every calibration parameter is finite and physically valid.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        self.decode.validate()?;
        if !self.scalar_paged_base_overhead.is_finite() || self.scalar_paged_base_overhead < 0.0 {
            return Err(KvDecodeError::InvalidHardware("scalar_paged_base_overhead"));
        }
        if !self.scalar_paged_per_block_overhead.is_finite()
            || self.scalar_paged_per_block_overhead < 0.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "scalar_paged_per_block_overhead",
            ));
        }
        if !self.mpp_dram_bandwidth_gbps.is_finite() || self.mpp_dram_bandwidth_gbps <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_dram_bandwidth_gbps"));
        }
        if self.mpp_bn_tokens == 0 {
            return Err(KvDecodeError::InvalidHardware("mpp_bn_tokens"));
        }
        if !self.mpp_direct_paged_overhead.is_finite() || self.mpp_direct_paged_overhead < 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_direct_paged_overhead"));
        }
        if !self.mpp_bm32_tflops.is_finite() || self.mpp_bm32_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_bm32_tflops"));
        }
        if !self.mpp_bm64_factor.is_finite()
            || self.mpp_bm64_factor <= 0.0
            || self.mpp_bm64_factor > 1.0
        {
            return Err(KvDecodeError::InvalidHardware("mpp_bm64_factor"));
        }
        if !self.mpp_linear_tflops.is_finite() || self.mpp_linear_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_linear_tflops"));
        }
        if !self.mpp_staged_tgkv_tflops.is_finite() || self.mpp_staged_tgkv_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_staged_tgkv_tflops"));
        }
        if !self.mpp_slc_spill_compute_factor.is_finite()
            || self.mpp_slc_spill_compute_factor <= 0.0
            || self.mpp_slc_spill_compute_factor > 1.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "mpp_slc_spill_compute_factor",
            ));
        }
        if !self.mpp_launch_overhead_us.is_finite() || self.mpp_launch_overhead_us < 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_launch_overhead_us"));
        }
        if !self.materialized_score_bytes_per_pair.is_finite()
            || self.materialized_score_bytes_per_pair <= 0.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "materialized_score_bytes_per_pair",
            ));
        }
        Ok(())
    }
}

/// Memory access path taken by a Metal 4 MPP FlashAttention-2 kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedMppAccessPath {
    /// Not applicable (scalar Split-K or materialized 3-pass kernel).
    NotApplicable,
    /// Contiguous direct device tensor reads into `matmul2d`.
    ContiguousDirect,
    /// Paged zero-copy device block tensor slices (`block_size >= BN && block_size % BN == 0`).
    ZeroCopyBlockSlice,
    /// Paged gather through `16 KiB` threadgroup SRAM (`tgKV` staging cliff; `5.7–5.8x` slower).
    TgKvStagedCliff,
}

/// Dominant physical bottleneck for an attention step across scalar, paged, MPP, and prefill modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionRegime {
    /// Scalar Split-K dominated by sustained DRAM streaming bandwidth (plus any paged indirection).
    ScalarMemoryBandwidth,
    /// Scalar Split-K dominated by memory bandwidth inside the SLC-spill boundary transition band.
    ScalarSlcBoundary,
    /// Scalar Split-K dominated by the scalar online-softmax compute ridge.
    ScalarSoftmaxRidge,
    /// Metal 4 MPP zero-`tgKV` direct device reads, memory-bandwidth bound (e.g. `M = 1..4` decode).
    MppDirectMemoryBandwidth,
    /// Metal 4 MPP zero-`tgKV` direct device reads, tensor-op compute-ridge bound.
    MppDirectComputeRidge,
    /// Metal 4 MPP paged KV trapped on the `16 KiB` `tgKV` staging cliff (`block_size < BN`).
    MppTgKvStagingCliff,
    /// Materialized 3-pass `O(M * S)` attention dominated by score-matrix DRAM traffic.
    MaterializedScoreBandwidth,
}

/// Roofline estimate for contiguous/paged decode, speculative verify, or prefill attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvAttentionEstimate {
    /// Kernel family evaluated.
    pub kernel: AttentionKernel,
    /// KV storage precision evaluated.
    pub precision: KvPrecision,
    /// KV buffer layout evaluated.
    pub layout: KvLayout,
    /// Metal 4 MPP paged/contiguous memory access path classification.
    pub access_path: PagedMppAccessPath,
    /// KV bytes read per transformer layer.
    pub kv_bytes_per_layer: u64,
    /// Total KV bytes read across all `layers`.
    pub total_kv_bytes: u64,
    /// Effective attention FLOPs per layer (`4 * q_heads * M * S * head_dim`, halved if causal).
    pub attention_flops_per_layer: u64,
    /// Memory-bound time component per layer in microseconds.
    pub memory_time_per_layer_us: f64,
    /// Compute-ridge time component per layer in microseconds.
    pub compute_time_per_layer_us: f64,
    /// Predicted per-layer attention latency in microseconds.
    pub estimated_per_layer_us: f64,
    /// Predicted total attention latency across all layers in microseconds.
    pub estimated_total_us: f64,
    /// Predicted effective KV streaming bandwidth in decimal `GB/s`.
    pub effective_bandwidth_gbps: f64,
    /// Predicted effective attention throughput in `TFLOP/s`.
    pub effective_tflops: f64,
    /// Dominant physical bottleneck regime.
    pub regime: AttentionRegime,
}

impl KvAttentionEstimate {
    /// Returns `true` when this configuration falls onto the Metal 4 MPP `tgKV` staging cliff.
    pub const fn hits_tgkv_staging_cliff(&self) -> bool {
        matches!(self.access_path, PagedMppAccessPath::TgKvStagedCliff)
    }
}

/// Side-by-side comparison of scalar Split-K vs zero-`tgKV` Metal 4 MPP FlashAttention-2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KernelCrossoverComparison {
    /// Baseline two-stage scalar Split-K estimate.
    pub scalar: KvAttentionEstimate,
    /// Candidate zero-`tgKV` Metal 4 MPP FlashAttention-2 (`BM = 32`) estimate.
    pub mpp: KvAttentionEstimate,
    /// Predicted speedup (`scalar_us / mpp_us`; `> 1.0` means MPP beats scalar Split-K).
    pub mpp_speedup_vs_scalar: f64,
    /// `true` when Metal 4 MPP is strictly faster than scalar Split-K.
    pub mpp_wins: bool,
}

/// Side-by-side comparison of a candidate paged block size against native `BN`-aligned zero-copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagedMppCliffComparison {
    /// Candidate paged configuration (`block_size`).
    pub candidate: KvAttentionEstimate,
    /// Native `BN`-aligned zero-copy paged configuration (`block_size = hw.mpp_bn_tokens`).
    pub zero_copy: KvAttentionEstimate,
    /// Predicted speedup (`candidate_us / zero_copy_us`) from adopting `BN`-aligned zero-copy blocks.
    pub zero_copy_speedup: f64,
    /// `true` when `candidate` hits the `tgKV` staging cliff while `zero_copy` avoids it.
    pub cliff_triggered: bool,
}

/// Side-by-side prefill comparison of fused `BM = 32` against `BM = 64`, `linear`, and `O(M * S)` 3-pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillVariantComparison {
    /// Fused zero-`tgKV` `BM = 32` FlashAttention-2 (`12 KiB` TG SRAM).
    pub fused_bm32: KvAttentionEstimate,
    /// Fused `BM = 64` FlashAttention-2 (`24 KiB` TG SRAM).
    pub fused_bm64: KvAttentionEstimate,
    /// macOS 27.3 `matmul2d_cooperative_tensor_layout::linear` FlashAttention-2.
    pub linear_layout: KvAttentionEstimate,
    /// Materialized 3-pass `O(M * S)` score-matrix baseline.
    pub materialized_3pass: KvAttentionEstimate,
    /// Speedup of fused `BM = 32` over materialized 3-pass (`materialized_us / bm32_us`).
    pub bm32_speedup_vs_materialized: f64,
    /// Speedup of fused `BM = 32` over `BM = 64` (`bm64_us / bm32_us`).
    pub bm32_speedup_vs_bm64: f64,
    /// Speedup of fused `BM = 32` over `linear` layout (`linear_us / bm32_us`).
    pub bm32_speedup_vs_linear: f64,
}

/// Single configuration input for batch roofline sweeps via [`evaluate_attention_sweep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionQuery {
    /// Attention geometry (`layers`, `q_heads`, `kv_heads`, `head_dim`, `query_len`, `seq_len`, `causal`).
    pub shape: AttentionShape,
    /// KV storage precision.
    pub precision: KvPrecision,
    /// Contiguous or paged KV layout.
    pub layout: KvLayout,
    /// Attention kernel family to estimate.
    pub kernel: AttentionKernel,
}

impl AttentionQuery {
    /// Constructs an attention sweep query.
    pub const fn new(
        shape: AttentionShape,
        precision: KvPrecision,
        layout: KvLayout,
        kernel: AttentionKernel,
    ) -> Self {
        Self {
            shape,
            precision,
            layout,
            kernel,
        }
    }
}

/// Classifies whether a paged KV `block_size` achieves zero-copy Metal 4 MPP device block tensor
/// slices or falls onto the `16 KiB` `tgKV` staging cliff (`block_size < hw.mpp_bn_tokens` or
/// non-multiple of `hw.mpp_bn_tokens`).
pub fn classify_paged_mpp_block_size(
    block_size: u64,
    hw: AttentionHardware,
) -> Result<PagedMppAccessPath, KvDecodeError> {
    if block_size == 0 {
        return Err(KvDecodeError::Zero("block_size"));
    }
    hw.validate()?;
    if block_size >= hw.mpp_bn_tokens && block_size.is_multiple_of(hw.mpp_bn_tokens) {
        Ok(PagedMppAccessPath::ZeroCopyBlockSlice)
    } else {
        Ok(PagedMppAccessPath::TgKvStagedCliff)
    }
}

/// Estimates per-layer and total attention latency, effective bandwidth/throughput, access path,
/// and dominant regime across contiguous/paged scalar Split-K, Metal 4 MPP FlashAttention-2, and
/// materialized 3-pass prefill.
pub fn estimate_kv_attention(
    shape: AttentionShape,
    precision: KvPrecision,
    layout: KvLayout,
    kernel: AttentionKernel,
    hw: AttentionHardware,
) -> Result<KvAttentionEstimate, KvDecodeError> {
    hw.validate()?;
    let prep = PreparedAttentionHardware::from_validated(hw);
    estimate_prepared(shape, precision, layout, kernel, &prep)
}

/// Compares scalar Split-K against default fused zero-`tgKV` Metal 4 MPP FlashAttention-2 (`FP16`).
pub fn compare_decode_kernel(
    shape: AttentionShape,
    layout: KvLayout,
    hw: AttentionHardware,
) -> Result<KernelCrossoverComparison, KvDecodeError> {
    let scalar = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        layout,
        AttentionKernel::ScalarSplitK,
        hw,
    )?;
    let mpp = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        layout,
        AttentionKernel::mpp_flash2_default(),
        hw,
    )?;
    let mpp_speedup_vs_scalar = scalar.estimated_per_layer_us / mpp.estimated_per_layer_us;
    Ok(KernelCrossoverComparison {
        scalar,
        mpp,
        mpp_speedup_vs_scalar,
        mpp_wins: mpp_speedup_vs_scalar > 1.0,
    })
}

/// Compares a paged KV block size (`small_block_size`) against native `BN`-aligned zero-copy
/// (`block_size = hw.mpp_bn_tokens`) under Metal 4 MPP FlashAttention-2.
pub fn compare_paged_mpp_cliff(
    shape: AttentionShape,
    candidate_block_size: u64,
    hw: AttentionHardware,
) -> Result<PagedMppCliffComparison, KvDecodeError> {
    let candidate = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled {
            block_size: candidate_block_size,
        },
        AttentionKernel::mpp_flash2_default(),
        hw,
    )?;
    let zero_copy = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled {
            block_size: hw.mpp_bn_tokens,
        },
        AttentionKernel::mpp_flash2_default(),
        hw,
    )?;
    let zero_copy_speedup = candidate.estimated_per_layer_us / zero_copy.estimated_per_layer_us;
    let cliff_triggered =
        candidate.hits_tgkv_staging_cliff() && !zero_copy.hits_tgkv_staging_cliff();
    Ok(PagedMppCliffComparison {
        candidate,
        zero_copy,
        zero_copy_speedup,
        cliff_triggered,
    })
}

/// Compares fused zero-`tgKV` `BM = 32` prefill against `BM = 64`, `linear` layout, and
/// materialized 3-pass `O(M * S)` attention on contiguous FP16 KV caches.
pub fn compare_prefill_variants(
    shape: AttentionShape,
    hw: AttentionHardware,
) -> Result<PrefillVariantComparison, KvDecodeError> {
    let fused_bm32 = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::Auto,
        },
        hw,
    )?;
    let fused_bm64 = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm64,
            paging: MppPagingMode::Auto,
        },
        hw,
    )?;
    let linear_layout = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::LinearLayout,
            paging: MppPagingMode::Auto,
        },
        hw,
    )?;
    let materialized_3pass = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppMaterialized3Pass,
        hw,
    )?;
    let bm32_speedup_vs_materialized =
        materialized_3pass.estimated_per_layer_us / fused_bm32.estimated_per_layer_us;
    let bm32_speedup_vs_bm64 =
        fused_bm64.estimated_per_layer_us / fused_bm32.estimated_per_layer_us;
    let bm32_speedup_vs_linear =
        linear_layout.estimated_per_layer_us / fused_bm32.estimated_per_layer_us;
    Ok(PrefillVariantComparison {
        fused_bm32,
        fused_bm64,
        linear_layout,
        materialized_3pass,
        bm32_speedup_vs_materialized,
        bm32_speedup_vs_bm64,
        bm32_speedup_vs_linear,
    })
}

#[derive(Clone, Copy)]
struct PreparedAttentionHardware {
    slc_bytes: u64,
    slc_band_hi: u64,
    scalar_launch_us: f64,
    inv_dram_bw_e3: f64,
    inv_slc_bw_e3: f64,
    inv_fp16_ridge_e3: f64,
    inv_int8_ridge_e3: f64,
    scalar_paged_one_plus_base: f64,
    scalar_paged_per_block_overhead: f64,
    inv_mpp_dram_bw_e3: f64,
    inv_mpp_paged_dram_bw_e3: f64,
    mpp_bn_tokens: u64,
    mpp_bn_is_pow2: bool,
    mpp_bn_mask: u64,
    inv_mpp_bm32_e6: f64,
    inv_mpp_bm64_e6: f64,
    inv_mpp_linear_e6: f64,
    inv_mpp_staged_e6: f64,
    inv_mpp_slc_spill: f64,
    mpp_launch_us: f64,
    materialized_score_bytes_per_pair: f64,
}

impl PreparedAttentionHardware {
    #[inline]
    fn from_validated(hw: AttentionHardware) -> Self {
        let dram_e3 = hw.decode.dram_bandwidth_gbps * 1e3;
        let mpp_bw_e3 = hw.mpp_dram_bandwidth_gbps * 1e3;
        Self {
            slc_bytes: hw.decode.slc_bytes,
            slc_band_hi: hw.decode.slc_bytes.saturating_mul(2),
            scalar_launch_us: hw.decode.launch_overhead_us,
            inv_dram_bw_e3: 1.0 / dram_e3,
            inv_slc_bw_e3: 1.0 / (dram_e3 * hw.decode.slc_boundary_factor),
            inv_fp16_ridge_e3: 1.0 / (hw.decode.fp16_softmax_ridge_gflops * 1e3),
            inv_int8_ridge_e3: 1.0 / (hw.decode.int8_softmax_ridge_gflops * 1e3),
            scalar_paged_one_plus_base: 1.0 + hw.scalar_paged_base_overhead,
            scalar_paged_per_block_overhead: hw.scalar_paged_per_block_overhead,
            inv_mpp_dram_bw_e3: 1.0 / mpp_bw_e3,
            inv_mpp_paged_dram_bw_e3: (1.0 + hw.mpp_direct_paged_overhead) / mpp_bw_e3,
            mpp_bn_tokens: hw.mpp_bn_tokens,
            mpp_bn_is_pow2: hw.mpp_bn_tokens.is_power_of_two(),
            mpp_bn_mask: hw.mpp_bn_tokens.wrapping_sub(1),
            inv_mpp_bm32_e6: 1.0 / (hw.mpp_bm32_tflops * 1e6),
            inv_mpp_bm64_e6: 1.0 / (hw.mpp_bm32_tflops * hw.mpp_bm64_factor * 1e6),
            inv_mpp_linear_e6: 1.0 / (hw.mpp_linear_tflops * 1e6),
            inv_mpp_staged_e6: 1.0 / (hw.mpp_staged_tgkv_tflops * 1e6),
            inv_mpp_slc_spill: 1.0 / hw.mpp_slc_spill_compute_factor,
            mpp_launch_us: hw.mpp_launch_overhead_us,
            materialized_score_bytes_per_pair: hw.materialized_score_bytes_per_pair,
        }
    }

    #[inline(always)]
    fn is_zero_copy_block(&self, block_size: u64) -> bool {
        if self.mpp_bn_is_pow2 {
            block_size >= self.mpp_bn_tokens && (block_size & self.mpp_bn_mask) == 0
        } else {
            block_size >= self.mpp_bn_tokens && block_size.is_multiple_of(self.mpp_bn_tokens)
        }
    }
}

#[inline(always)]
fn fast_hypot(a: f64, b: f64) -> f64 {
    if a < 1e150 && b < 1e150 {
        (a * a + b * b).sqrt()
    } else {
        a.hypot(b)
    }
}

#[inline(always)]
fn validate_shape_fast(shape: &AttentionShape) -> Result<(), KvDecodeError> {
    if (shape.layers
        | shape.q_heads
        | shape.kv_heads
        | shape.head_dim
        | shape.query_len
        | shape.seq_len)
        == 0
    {
        return shape.validate();
    }
    if !shape.q_heads.is_multiple_of(shape.kv_heads) {
        return Err(KvDecodeError::Grouping);
    }
    Ok(())
}

#[inline(always)]
fn estimate_prepared(
    shape: AttentionShape,
    precision: KvPrecision,
    layout: KvLayout,
    kernel: AttentionKernel,
    prep: &PreparedAttentionHardware,
) -> Result<KvAttentionEstimate, KvDecodeError> {
    validate_shape_fast(&shape)?;
    let block_size_opt = layout.block_size();
    if block_size_opt == Some(0) {
        return Err(KvDecodeError::Zero("block_size"));
    }

    let is_mpp = !matches!(kernel, AttentionKernel::ScalarSplitK);
    if is_mpp && precision != KvPrecision::Fp16 {
        return Err(KvDecodeError::UnsupportedCombination(
            "mpp_kernels_require_fp16_kv",
        ));
    }

    let vec_bytes = match precision {
        KvPrecision::Fp16 => shape
            .head_dim
            .checked_mul(2)
            .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?,
        KvPrecision::Int8PerHeadToken => shape
            .head_dim
            .checked_add(2)
            .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?,
    };
    let kv_bytes_per_layer = 2u64
        .checked_mul(shape.kv_heads)
        .and_then(|v| v.checked_mul(shape.seq_len))
        .and_then(|v| v.checked_mul(vec_bytes))
        .ok_or(KvDecodeError::Overflow("kv_bytes_per_layer"))?;
    let total_kv_bytes = kv_bytes_per_layer
        .checked_mul(shape.layers)
        .ok_or(KvDecodeError::Overflow("total_kv_bytes"))?;
    let full_flops = 4u64
        .checked_mul(shape.q_heads)
        .and_then(|v| v.checked_mul(shape.query_len))
        .and_then(|v| v.checked_mul(shape.seq_len))
        .and_then(|v| v.checked_mul(shape.head_dim))
        .ok_or(KvDecodeError::Overflow("attention_flops_per_layer"))?;
    let attention_flops_per_layer = if shape.causal {
        full_flops >> 1
    } else {
        full_flops
    };
    let kv_bytes_f = kv_bytes_per_layer as f64;
    let flops_f = attention_flops_per_layer as f64;

    match kernel {
        AttentionKernel::ScalarSplitK => {
            let in_slc_band = prep.slc_bytes > 0
                && kv_bytes_per_layer >= prep.slc_bytes
                && kv_bytes_per_layer <= prep.slc_band_hi;
            let inv_bw = if in_slc_band {
                prep.inv_slc_bw_e3
            } else {
                prep.inv_dram_bw_e3
            };
            let paged_mult = match block_size_opt {
                None => 1.0,
                Some(b) => {
                    prep.scalar_paged_one_plus_base
                        + prep.scalar_paged_per_block_overhead / (b as f64)
                }
            };
            let inv_ridge = match precision {
                KvPrecision::Fp16 => prep.inv_fp16_ridge_e3,
                KvPrecision::Int8PerHeadToken => prep.inv_int8_ridge_e3,
            };
            let memory_time_per_layer_us = (kv_bytes_f * paged_mult) * inv_bw;
            let compute_time_per_layer_us = flops_f * inv_ridge;
            let (body_us, regime) = if compute_time_per_layer_us > memory_time_per_layer_us {
                (
                    compute_time_per_layer_us,
                    AttentionRegime::ScalarSoftmaxRidge,
                )
            } else if in_slc_band {
                (memory_time_per_layer_us, AttentionRegime::ScalarSlcBoundary)
            } else {
                (
                    memory_time_per_layer_us,
                    AttentionRegime::ScalarMemoryBandwidth,
                )
            };
            let estimated_per_layer_us = body_us + prep.scalar_launch_us;
            let inv_est = 1.0 / estimated_per_layer_us;
            Ok(KvAttentionEstimate {
                kernel,
                precision,
                layout,
                access_path: PagedMppAccessPath::NotApplicable,
                kv_bytes_per_layer,
                total_kv_bytes,
                attention_flops_per_layer,
                memory_time_per_layer_us,
                compute_time_per_layer_us,
                estimated_per_layer_us,
                estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
                effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
                effective_tflops: flops_f * (inv_est * 1e-6),
                regime,
            })
        }
        AttentionKernel::MppMaterialized3Pass => {
            let score_pairs = shape
                .q_heads
                .checked_mul(shape.query_len)
                .and_then(|v| v.checked_mul(shape.seq_len))
                .ok_or(KvDecodeError::Overflow("materialized_score_pairs"))?;
            let total_dram_bytes =
                (score_pairs as f64) * prep.materialized_score_bytes_per_pair + kv_bytes_f;
            let memory_time_per_layer_us = total_dram_bytes * prep.inv_dram_bw_e3;
            let compute_time_per_layer_us = flops_f * prep.inv_mpp_bm32_e6;
            let (body_us, regime) = if compute_time_per_layer_us > memory_time_per_layer_us {
                (
                    compute_time_per_layer_us,
                    AttentionRegime::MppDirectComputeRidge,
                )
            } else {
                (
                    memory_time_per_layer_us,
                    AttentionRegime::MaterializedScoreBandwidth,
                )
            };
            let estimated_per_layer_us = body_us + prep.scalar_launch_us;
            let inv_est = 1.0 / estimated_per_layer_us;
            Ok(KvAttentionEstimate {
                kernel,
                precision,
                layout,
                access_path: PagedMppAccessPath::NotApplicable,
                kv_bytes_per_layer,
                total_kv_bytes,
                attention_flops_per_layer,
                memory_time_per_layer_us,
                compute_time_per_layer_us,
                estimated_per_layer_us,
                estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
                effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
                effective_tflops: flops_f * (inv_est * 1e-6),
                regime,
            })
        }
        AttentionKernel::MppFlash2 { block_m, paging } => {
            let access_path = match block_size_opt {
                None => PagedMppAccessPath::ContiguousDirect,
                Some(block_size) => match paging {
                    MppPagingMode::ForceTgKvStaging => PagedMppAccessPath::TgKvStagedCliff,
                    MppPagingMode::Auto => {
                        if prep.is_zero_copy_block(block_size) {
                            PagedMppAccessPath::ZeroCopyBlockSlice
                        } else {
                            PagedMppAccessPath::TgKvStagedCliff
                        }
                    }
                },
            };

            let (memory_time_per_layer_us, compute_time_per_layer_us, regime) = match access_path {
                PagedMppAccessPath::TgKvStagedCliff => (
                    kv_bytes_f * prep.inv_mpp_dram_bw_e3,
                    flops_f * prep.inv_mpp_staged_e6,
                    AttentionRegime::MppTgKvStagingCliff,
                ),
                PagedMppAccessPath::ContiguousDirect | PagedMppAccessPath::ZeroCopyBlockSlice => {
                    let mem_us = if matches!(access_path, PagedMppAccessPath::ContiguousDirect) {
                        kv_bytes_f * prep.inv_mpp_dram_bw_e3
                    } else {
                        kv_bytes_f * prep.inv_mpp_paged_dram_bw_e3
                    };
                    let mut inv_ridge_e6 = match block_m {
                        MppBlockM::Bm32 => prep.inv_mpp_bm32_e6,
                        MppBlockM::Bm64 => prep.inv_mpp_bm64_e6,
                        MppBlockM::LinearLayout => prep.inv_mpp_linear_e6,
                    };
                    if prep.slc_bytes > 0
                        && kv_bytes_per_layer > prep.slc_bytes
                        && shape.query_len > 8
                    {
                        inv_ridge_e6 *= prep.inv_mpp_slc_spill;
                    }
                    if shape.causal {
                        let bm = match block_m {
                            MppBlockM::Bm64 => 192.0,
                            MppBlockM::Bm32 | MppBlockM::LinearLayout => 96.0,
                        };
                        inv_ridge_e6 *= 1.0 + bm / (shape.seq_len as f64);
                    }
                    let comp_us = flops_f * inv_ridge_e6;
                    let reg = if comp_us > mem_us {
                        AttentionRegime::MppDirectComputeRidge
                    } else {
                        AttentionRegime::MppDirectMemoryBandwidth
                    };
                    (mem_us, comp_us, reg)
                }
                PagedMppAccessPath::NotApplicable => unreachable!(),
            };

            let body_us = fast_hypot(memory_time_per_layer_us, compute_time_per_layer_us);
            let estimated_per_layer_us = body_us + prep.mpp_launch_us;
            let inv_est = 1.0 / estimated_per_layer_us;
            Ok(KvAttentionEstimate {
                kernel,
                precision,
                layout,
                access_path,
                kv_bytes_per_layer,
                total_kv_bytes,
                attention_flops_per_layer,
                memory_time_per_layer_us,
                compute_time_per_layer_us,
                estimated_per_layer_us,
                estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
                effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
                effective_tflops: flops_f * (inv_est * 1e-6),
                regime,
            })
        }
    }
}

/// Evaluates a batch of attention configurations against a shared calibrated [`AttentionHardware`],
/// clearing and filling `out` in order with exact parity to [`estimate_kv_attention`].
pub fn evaluate_attention_sweep(
    queries: &[AttentionQuery],
    hw: AttentionHardware,
    out: &mut Vec<KvAttentionEstimate>,
) -> Result<(), KvDecodeError> {
    hw.validate()?;
    let prep = PreparedAttentionHardware::from_validated(hw);
    out.clear();
    out.reserve(queries.len());
    for query in queries {
        out.push(estimate_prepared(
            query.shape,
            query.precision,
            query.layout,
            query.kernel,
            &prep,
        )?);
    }
    Ok(())
}

/// KV-cache quantization format for dense and hybrid memory-sizing analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuantFormat {
    /// IEEE 754 binary16 keys and values (`2 * head_dim` bytes per head-token vector).
    Fp16,
    /// Symmetric 8-bit keys and values with one FP16 scale per head-token (`head_dim + 2` bytes).
    Int8PerHeadToken,
    /// `llama.cpp` 8-bit block quantization (`34` bytes per 32 values; `8.5` bits/value).
    Q8_0,
    /// `llama.cpp` 4-bit block quantization (`18` bytes per 32 values; `4.5` bits/value).
    Q4_0,
    /// MLX affine 8-bit groups of 64 values (`68` bytes per 64 values; `8.5` bits/value).
    MlxQ8G64,
    /// MLX affine 4-bit groups of 64 values (`36` bytes per 64 values; `4.5` bits/value).
    MlxQ4G64,
    /// Sub-4-bit 3-bit affine/LUT groups of 64 values (`28` bytes per 64 values: 24 B payload +
    /// 4 B FP16 scale/bias; `3.5` bits/value).
    Sub4Bit3BitG64,
    /// Sub-4-bit 2-bit affine/LUT groups of 64 values (`20` bytes per 64 values: 16 B payload +
    /// 4 B FP16 scale/bias; `2.5` bits/value).
    Sub4Bit2BitG64,
}

impl KvQuantFormat {
    /// Every supported KV-cache quantization format in descending bit-width order.
    pub const ALL: [KvQuantFormat; 8] = [
        Self::Fp16,
        Self::Int8PerHeadToken,
        Self::Q8_0,
        Self::MlxQ8G64,
        Self::Q4_0,
        Self::MlxQ4G64,
        Self::Sub4Bit3BitG64,
        Self::Sub4Bit2BitG64,
    ];

    /// Stable machine-readable name of this KV quantization format.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8PerHeadToken => "int8_per_head_token",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::MlxQ8G64 => "mlx_q8_g64",
            Self::MlxQ4G64 => "mlx_q4_g64",
            Self::Sub4Bit3BitG64 => "sub4_3bit_g64",
            Self::Sub4Bit2BitG64 => "sub4_2bit_g64",
        }
    }

    /// Converts a decode roofline [`KvPrecision`] into its corresponding [`KvQuantFormat`].
    pub const fn from_kv_precision(precision: KvPrecision) -> Self {
        match precision {
            KvPrecision::Fp16 => Self::Fp16,
            KvPrecision::Int8PerHeadToken => Self::Int8PerHeadToken,
        }
    }

    /// Bytes stored for one key OR value vector of length `head_dim`.
    ///
    /// Returns [`KvDecodeError::Zero`] if `head_dim == 0`, [`KvDecodeError::UnsupportedCombination`]
    /// if `head_dim` is not a multiple of the format's quantization group size, or
    /// [`KvDecodeError::Overflow`] on `u64` overflow.
    pub fn bytes_per_vector(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        if head_dim == 0 {
            return Err(KvDecodeError::Zero("head_dim"));
        }
        match self {
            Self::Fp16 => head_dim
                .checked_mul(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            Self::Int8PerHeadToken => head_dim
                .checked_add(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            Self::Q8_0 => block_quant_bytes(head_dim, 32, 34, "head_dim_not_aligned_to_q32"),
            Self::Q4_0 => block_quant_bytes(head_dim, 32, 18, "head_dim_not_aligned_to_q32"),
            Self::MlxQ8G64 => block_quant_bytes(head_dim, 64, 68, "head_dim_not_aligned_to_g64"),
            Self::MlxQ4G64 => block_quant_bytes(head_dim, 64, 36, "head_dim_not_aligned_to_g64"),
            Self::Sub4Bit3BitG64 => {
                block_quant_bytes(head_dim, 64, 28, "head_dim_not_aligned_to_g64")
            }
            Self::Sub4Bit2BitG64 => {
                block_quant_bytes(head_dim, 64, 20, "head_dim_not_aligned_to_g64")
            }
        }
    }
}

fn block_quant_bytes(
    head_dim: u64,
    group_size: u64,
    bytes_per_group: u64,
    misaligned_reason: &'static str,
) -> Result<u64, KvDecodeError> {
    if !head_dim.is_multiple_of(group_size) {
        return Err(KvDecodeError::UnsupportedCombination(misaligned_reason));
    }
    (head_dim / group_size)
        .checked_mul(bytes_per_group)
        .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
}

/// Layer-ratio split separating compressible full-attention layers from fixed-state linear,
/// Gated DeltaNet (GDN), or State Space Model (SSM) layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridLayerSplit {
    /// Number of full-attention layers whose KV cache grows with `seq_len` and compresses under
    /// KV-cache quantization.
    pub full_attention_layers: u64,
    /// Number of linear-attention / GDN / SSM layers whose recurrent state is fixed per sequence
    /// and does not compress under KV-cache quantization.
    pub linear_layers: u64,
    /// Number of query heads per full-attention layer.
    pub q_heads: u64,
    /// Number of key/value heads per full-attention layer.
    pub kv_heads: u64,
    /// Dimension of each attention head (`d`).
    pub head_dim: u64,
    /// Fixed incompressible recurrent + convolution state bytes per linear layer per sequence.
    pub recurrent_state_bytes_per_layer: u64,
}

impl HybridLayerSplit {
    /// Constructs a dense transformer split (`linear_layers = 0`, `recurrent_state_bytes_per_layer = 0`).
    pub const fn dense(layers: u64, q_heads: u64, kv_heads: u64, head_dim: u64) -> Self {
        Self {
            full_attention_layers: layers,
            linear_layers: 0,
            q_heads,
            kv_heads,
            head_dim,
            recurrent_state_bytes_per_layer: 0,
        }
    }

    /// Constructs a hybrid full-attention + linear/GDN/SSM layer split.
    pub const fn hybrid(
        full_attention_layers: u64,
        linear_layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        recurrent_state_bytes_per_layer: u64,
    ) -> Self {
        Self {
            full_attention_layers,
            linear_layers,
            q_heads,
            kv_heads,
            head_dim,
            recurrent_state_bytes_per_layer,
        }
    }

    /// Validates layer counts, recurrent-state consistency, and full-attention head geometry.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        let total = self.total_layers()?;
        if total == 0 {
            return Err(KvDecodeError::Zero("total_layers"));
        }
        if self.linear_layers > 0 && self.recurrent_state_bytes_per_layer == 0 {
            return Err(KvDecodeError::Zero("recurrent_state_bytes_per_layer"));
        }
        if self.linear_layers == 0 && self.recurrent_state_bytes_per_layer > 0 {
            return Err(KvDecodeError::UnsupportedCombination(
                "recurrent_state_without_linear_layers",
            ));
        }
        if self.full_attention_layers > 0 {
            for (name, value) in [
                ("q_heads", self.q_heads),
                ("kv_heads", self.kv_heads),
                ("head_dim", self.head_dim),
            ] {
                if value == 0 {
                    return Err(KvDecodeError::Zero(name));
                }
            }
            if !self.q_heads.is_multiple_of(self.kv_heads) {
                return Err(KvDecodeError::Grouping);
            }
        }
        Ok(())
    }

    /// Total number of decoder layers (`full_attention_layers + linear_layers`).
    pub fn total_layers(&self) -> Result<u64, KvDecodeError> {
        self.full_attention_layers
            .checked_add(self.linear_layers)
            .ok_or(KvDecodeError::Overflow("total_layers"))
    }

    /// Fraction of decoder layers using full attention (`full_attention_layers / total_layers`).
    pub fn full_attention_layer_ratio(&self) -> Result<f64, KvDecodeError> {
        self.validate()?;
        Ok((self.full_attention_layers as f64) / (self.total_layers()? as f64))
    }

    /// Fraction of decoder layers using linear/SSM recurrent state (`linear_layers / total_layers`).
    pub fn linear_layer_ratio(&self) -> Result<f64, KvDecodeError> {
        self.validate()?;
        Ok((self.linear_layers as f64) / (self.total_layers()? as f64))
    }

    /// Returns `true` when the architecture mixes both full-attention and linear/SSM layers.
    pub const fn is_hybrid(&self) -> bool {
        self.full_attention_layers > 0 && self.linear_layers > 0
    }
}

/// Memory-sizing breakdown separating compressible full-attention KV bytes from incompressible
/// fixed linear/GDN/SSM recurrent state bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridKvSizing {
    /// KV-cache quantization format applied strictly to full-attention layers.
    pub format: KvQuantFormat,
    /// Cached sequence length in tokens per sequence.
    pub seq_len: u64,
    /// Number of concurrent sequences.
    pub sequences: u64,
    /// Compressible full-attention KV bytes per full-attention layer for one sequence.
    pub full_attention_kv_bytes_per_layer: u64,
    /// Compressible full-attention KV bytes across all full-attention layers for one sequence.
    pub full_attention_kv_bytes_per_seq: u64,
    /// Compressible full-attention KV bytes across all concurrent sequences.
    pub full_attention_kv_bytes_total: u64,
    /// Incompressible fixed linear/SSM recurrent state bytes for one sequence.
    pub recurrent_state_bytes_per_seq: u64,
    /// Incompressible fixed linear/SSM recurrent state bytes across all concurrent sequences.
    pub recurrent_state_bytes_total: u64,
    /// Total cache + recurrent state bytes for one sequence.
    pub total_state_bytes_per_seq: u64,
    /// Total cache + recurrent state bytes across all concurrent sequences.
    pub total_state_bytes_total: u64,
    /// Fraction of total cache+state bytes belonging to full-attention layers (`full_kv / total`).
    /// For FP16 this equals the analytical Amdahl upper bound on net KV compression savings.
    pub compressible_share: f64,
}

/// Side-by-side hybrid KV quantization comparison against an FP16 baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridKvCompressionReport {
    /// Baseline sizing with FP16 full-attention KV and unchanged recurrent state.
    pub fp16: HybridKvSizing,
    /// Candidate sizing with `format` applied strictly to full-attention layers.
    pub quantized: HybridKvSizing,
    /// Savings fraction within full-attention layers alone (`1 - quant_full_kv / fp16_full_kv`).
    pub full_attention_kv_savings_fraction: f64,
    /// Net total cache+state savings fraction (`(fp16_total - quant_total) / fp16_total`).
    /// Satisfies `net_total_savings_fraction == full_attention_kv_savings_fraction * fp16.compressible_share`.
    pub net_total_savings_fraction: f64,
    /// Analytical upper bound on net total savings even at 0-bit full-attention KV
    /// (`fp16.compressible_share`).
    pub theoretical_compression_ceiling_fraction: f64,
    /// Exact total bytes saved across all concurrent sequences.
    pub saved_bytes_total: u64,
    /// Bytes a naive dense-only estimator would falsely credit by applying
    /// `full_attention_kv_savings_fraction` to the incompressible recurrent state.
    pub naive_dense_overstatement_bytes: u64,
    /// Fraction-point overstatement of naive dense compression vs true hybrid net savings
    /// (`full_attention_kv_savings_fraction - net_total_savings_fraction`).
    pub naive_dense_overstatement_fraction: f64,
}

/// Single-token hybrid decode state + attention roofline estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridDecodeEstimate {
    /// KV storage precision applied strictly to full-attention layers.
    pub precision: KvPrecision,
    /// Full-attention decode estimate over `full_attention_layers`, or `None` when
    /// `full_attention_layers == 0`.
    pub full_attention: Option<KvDecodeEstimate>,
    /// Compressible full-attention KV bytes across `full_attention_layers`.
    pub full_attention_kv_bytes: u64,
    /// Incompressible fixed linear/SSM recurrent state bytes across `linear_layers`.
    pub recurrent_state_bytes: u64,
    /// Total resident cache + recurrent state bytes per sequence.
    pub total_state_bytes: u64,
    /// DRAM read+write traffic per linear layer for one decode token (`2 * state_per_layer`).
    pub linear_state_traffic_bytes_per_layer: u64,
    /// Total DRAM traffic across all linear layers for one decode token.
    pub linear_state_traffic_bytes_total: u64,
    /// Predicted decode latency per linear/SSM layer in microseconds.
    pub linear_time_per_layer_us: f64,
    /// Predicted total decode latency across all linear/SSM layers in microseconds.
    pub linear_total_us: f64,
    /// Predicted total decode latency across all full-attention layers in microseconds.
    pub full_attention_total_us: f64,
    /// Combined single-token decode latency (`full_attention_total_us + linear_total_us`).
    pub estimated_total_us: f64,
}

/// Side-by-side hybrid FP16 vs INT8 per-head-token decode comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridPrecisionComparison {
    /// Baseline FP16 hybrid decode estimate.
    pub fp16: HybridDecodeEstimate,
    /// Candidate INT8 per-head-token hybrid decode estimate (quantizing full-attention layers only).
    pub int8: HybridDecodeEstimate,
    /// Net single-token decode speedup (`fp16.estimated_total_us / int8.estimated_total_us`).
    pub net_speedup_vs_fp16: f64,
    /// Net total resident state ratio (`int8.total_state_bytes / fp16.total_state_bytes`).
    pub net_state_bytes_ratio: f64,
    /// Full-attention-only KV ratio (`int8_full_kv / fp16_full_kv`, or `1.0` if no full layers).
    pub full_attention_kv_bytes_ratio: f64,
    /// Practical sizing verdict for the hybrid model.
    pub verdict: Int8Verdict,
}

/// Computes exact dense or hybrid cache + recurrent-state sizing with quantization credited
/// strictly to full-attention layers.
pub fn estimate_hybrid_kv_sizing(
    split: HybridLayerSplit,
    seq_len: u64,
    sequences: u64,
    format: KvQuantFormat,
) -> Result<HybridKvSizing, KvDecodeError> {
    split.validate()?;
    if seq_len == 0 {
        return Err(KvDecodeError::Zero("seq_len"));
    }
    if sequences == 0 {
        return Err(KvDecodeError::Zero("sequences"));
    }

    let full_attention_kv_bytes_per_layer = if split.full_attention_layers == 0 {
        0
    } else {
        let vec_bytes = format.bytes_per_vector(split.head_dim)?;
        checked_product(
            "full_attention_kv_bytes_per_layer",
            &[2, split.kv_heads, seq_len, vec_bytes],
        )?
    };
    let full_attention_kv_bytes_per_seq = full_attention_kv_bytes_per_layer
        .checked_mul(split.full_attention_layers)
        .ok_or(KvDecodeError::Overflow("full_attention_kv_bytes_per_seq"))?;
    let full_attention_kv_bytes_total = full_attention_kv_bytes_per_seq
        .checked_mul(sequences)
        .ok_or(KvDecodeError::Overflow("full_attention_kv_bytes_total"))?;

    let recurrent_state_bytes_per_seq = split
        .linear_layers
        .checked_mul(split.recurrent_state_bytes_per_layer)
        .ok_or(KvDecodeError::Overflow("recurrent_state_bytes_per_seq"))?;
    let recurrent_state_bytes_total = recurrent_state_bytes_per_seq
        .checked_mul(sequences)
        .ok_or(KvDecodeError::Overflow("recurrent_state_bytes_total"))?;

    let total_state_bytes_per_seq = full_attention_kv_bytes_per_seq
        .checked_add(recurrent_state_bytes_per_seq)
        .ok_or(KvDecodeError::Overflow("total_state_bytes_per_seq"))?;
    let total_state_bytes_total = full_attention_kv_bytes_total
        .checked_add(recurrent_state_bytes_total)
        .ok_or(KvDecodeError::Overflow("total_state_bytes_total"))?;
    let compressible_share =
        (full_attention_kv_bytes_total as f64) / (total_state_bytes_total as f64);

    Ok(HybridKvSizing {
        format,
        seq_len,
        sequences,
        full_attention_kv_bytes_per_layer,
        full_attention_kv_bytes_per_seq,
        full_attention_kv_bytes_total,
        recurrent_state_bytes_per_seq,
        recurrent_state_bytes_total,
        total_state_bytes_per_seq,
        total_state_bytes_total,
        compressible_share,
    })
}

/// Compares an FP16 baseline against a candidate [`KvQuantFormat`] across a dense or hybrid
/// layer split, reporting true net savings, the analytical compression ceiling, and naive-dense
/// overstatement.
pub fn compare_hybrid_kv_quantization(
    split: HybridLayerSplit,
    seq_len: u64,
    sequences: u64,
    format: KvQuantFormat,
) -> Result<HybridKvCompressionReport, KvDecodeError> {
    let fp16 = estimate_hybrid_kv_sizing(split, seq_len, sequences, KvQuantFormat::Fp16)?;
    let quantized = estimate_hybrid_kv_sizing(split, seq_len, sequences, format)?;

    let full_attention_kv_savings_fraction = if fp16.full_attention_kv_bytes_total == 0 {
        0.0
    } else {
        let fp16_f = fp16.full_attention_kv_bytes_total as f64;
        let quant_f = quantized.full_attention_kv_bytes_total as f64;
        (fp16_f - quant_f) / fp16_f
    };
    let fp16_total_f = fp16.total_state_bytes_total as f64;
    let quant_total_f = quantized.total_state_bytes_total as f64;
    let net_total_savings_fraction = (fp16_total_f - quant_total_f) / fp16_total_f;
    let theoretical_compression_ceiling_fraction = fp16.compressible_share;
    let saved_bytes_total = fp16
        .total_state_bytes_total
        .saturating_sub(quantized.total_state_bytes_total);
    let naive_dense_overstatement_bytes = ((fp16.recurrent_state_bytes_total as f64)
        * full_attention_kv_savings_fraction)
        .round()
        .max(0.0) as u64;
    let naive_dense_overstatement_fraction =
        full_attention_kv_savings_fraction - net_total_savings_fraction;

    Ok(HybridKvCompressionReport {
        fp16,
        quantized,
        full_attention_kv_savings_fraction,
        net_total_savings_fraction,
        theoretical_compression_ceiling_fraction,
        saved_bytes_total,
        naive_dense_overstatement_bytes,
        naive_dense_overstatement_fraction,
    })
}

/// Estimates single-token decode state traffic and latency across both full-attention and
/// fixed-state linear/GDN/SSM layers.
///
/// For a dense model (`linear_layers == 0`), this matches [`estimate_kv_decode`] with `0.000 us`
/// and `0`-byte drift.
pub fn estimate_hybrid_kv_decode(
    split: HybridLayerSplit,
    seq_len: u64,
    precision: KvPrecision,
    hw: DecodeHardware,
) -> Result<HybridDecodeEstimate, KvDecodeError> {
    split.validate()?;
    hw.validate()?;
    if seq_len == 0 {
        return Err(KvDecodeError::Zero("seq_len"));
    }

    let (full_attention, full_attention_kv_bytes, full_attention_total_us) =
        if split.full_attention_layers == 0 {
            (None, 0, 0.0)
        } else {
            let est = estimate_kv_decode(
                DecodeShape::new(
                    split.full_attention_layers,
                    split.q_heads,
                    split.kv_heads,
                    split.head_dim,
                    seq_len,
                ),
                precision,
                hw,
            )?;
            let kv_bytes = est.total_kv_bytes;
            let total_us = est.estimated_total_us;
            (Some(est), kv_bytes, total_us)
        };

    let recurrent_state_bytes = split
        .linear_layers
        .checked_mul(split.recurrent_state_bytes_per_layer)
        .ok_or(KvDecodeError::Overflow("recurrent_state_bytes"))?;
    let total_state_bytes = full_attention_kv_bytes
        .checked_add(recurrent_state_bytes)
        .ok_or(KvDecodeError::Overflow("total_state_bytes"))?;

    let (
        linear_state_traffic_bytes_per_layer,
        linear_state_traffic_bytes_total,
        linear_time_per_layer_us,
        linear_total_us,
    ) =
        if split.linear_layers == 0 {
            (0, 0, 0.0, 0.0)
        } else {
            // Each linear/SSM layer reads and updates its fixed recurrent state once per decode step.
            let traffic_per_layer = split.recurrent_state_bytes_per_layer.checked_mul(2).ok_or(
                KvDecodeError::Overflow("linear_state_traffic_bytes_per_layer"),
            )?;
            let traffic_total = traffic_per_layer
                .checked_mul(split.linear_layers)
                .ok_or(KvDecodeError::Overflow("linear_state_traffic_bytes_total"))?;
            let per_layer_us =
                (traffic_per_layer as f64) / (hw.dram_bandwidth_gbps * 1e3) + hw.launch_overhead_us;
            let total_us = per_layer_us * (split.linear_layers as f64);
            (traffic_per_layer, traffic_total, per_layer_us, total_us)
        };

    Ok(HybridDecodeEstimate {
        precision,
        full_attention,
        full_attention_kv_bytes,
        recurrent_state_bytes,
        total_state_bytes,
        linear_state_traffic_bytes_per_layer,
        linear_state_traffic_bytes_total,
        linear_time_per_layer_us,
        linear_total_us,
        full_attention_total_us,
        estimated_total_us: full_attention_total_us + linear_total_us,
    })
}

/// Compares FP16 and INT8 per-head-token decode on a dense or hybrid architecture.
pub fn compare_hybrid_kv_precision(
    split: HybridLayerSplit,
    seq_len: u64,
    hw: DecodeHardware,
) -> Result<HybridPrecisionComparison, KvDecodeError> {
    let fp16 = estimate_hybrid_kv_decode(split, seq_len, KvPrecision::Fp16, hw)?;
    let int8 = estimate_hybrid_kv_decode(split, seq_len, KvPrecision::Int8PerHeadToken, hw)?;
    let net_speedup_vs_fp16 = fp16.estimated_total_us / int8.estimated_total_us;
    let net_state_bytes_ratio = (int8.total_state_bytes as f64) / (fp16.total_state_bytes as f64);
    let full_attention_kv_bytes_ratio = if fp16.full_attention_kv_bytes == 0 {
        1.0
    } else {
        (int8.full_attention_kv_bytes as f64) / (fp16.full_attention_kv_bytes as f64)
    };
    let verdict = if net_speedup_vs_fp16 > 1.0 {
        Int8Verdict::LatencyAndCapacityWin
    } else {
        Int8Verdict::CapacityWinOnly
    };
    Ok(HybridPrecisionComparison {
        fp16,
        int8,
        net_speedup_vs_fp16,
        net_state_bytes_ratio,
        full_attention_kv_bytes_ratio,
        verdict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_regime_kv_decode_captures_slc_dip_and_gqa8_int8_capacity_only_verdict() {
        let hw = DecodeHardware::apple_m5_pro_calibrated();

        let slc_fp16 = estimate_kv_decode(
            DecodeShape::new(1, 32, 8, 128, 8_192),
            KvPrecision::Fp16,
            hw,
        )
        .unwrap();
        assert_eq!(slc_fp16.regime, DecodeRegime::SlcBoundary);
        assert_eq!(slc_fp16.kv_bytes_per_layer, 32 << 20);

        let gqa1_128k = estimate_kv_decode(
            DecodeShape::new(1, 8, 8, 128, 131_072),
            KvPrecision::Fp16,
            hw,
        )
        .unwrap();
        let gqa4_128k = estimate_kv_decode(
            DecodeShape::new(1, 32, 8, 128, 131_072),
            KvPrecision::Fp16,
            hw,
        )
        .unwrap();
        assert_eq!(gqa1_128k.regime, DecodeRegime::MemoryBandwidth);
        assert_eq!(gqa4_128k.regime, DecodeRegime::MemoryBandwidth);
        assert!((gqa4_128k.estimated_per_layer_us - gqa1_128k.estimated_per_layer_us).abs() < 1e-9);

        let gqa8_128k = estimate_kv_decode(
            DecodeShape::new(1, 64, 8, 128, 131_072),
            KvPrecision::Fp16,
            hw,
        )
        .unwrap();
        assert_eq!(gqa8_128k.regime, DecodeRegime::ScalarSoftmaxRidge);
        assert!(gqa8_128k.estimated_per_layer_us > gqa4_128k.estimated_per_layer_us * 1.25);

        let cmp1 = compare_kv_precision(DecodeShape::new(1, 8, 8, 128, 131_072), hw).unwrap();
        assert_eq!(cmp1.verdict, Int8Verdict::LatencyAndCapacityWin);
        assert!(cmp1.speedup_vs_fp16 > 1.7);

        let cmp4 = compare_kv_precision(DecodeShape::new(1, 32, 8, 128, 131_072), hw).unwrap();
        assert_eq!(cmp4.verdict, Int8Verdict::LatencyAndCapacityWin);
        assert!(cmp4.speedup_vs_fp16 > 1.15 && cmp4.speedup_vs_fp16 < 1.45);
        assert_eq!(cmp4.int8.regime, DecodeRegime::ScalarSoftmaxRidge);

        let cmp8 = compare_kv_precision(DecodeShape::new(1, 64, 8, 128, 131_072), hw).unwrap();
        assert_eq!(cmp8.verdict, Int8Verdict::CapacityWinOnly);
        assert!(cmp8.speedup_vs_fp16 < 1.0);
        assert_eq!(cmp8.fp16.regime, DecodeRegime::ScalarSoftmaxRidge);
        assert_eq!(cmp8.int8.regime, DecodeRegime::ScalarSoftmaxRidge);
    }

    #[test]
    fn rejects_invalid_shapes_and_hardware() {
        let hw = DecodeHardware::apple_m5_pro_calibrated();
        assert_eq!(
            estimate_kv_decode(DecodeShape::new(0, 8, 8, 128, 1024), KvPrecision::Fp16, hw),
            Err(KvDecodeError::Zero("layers"))
        );
        assert_eq!(
            estimate_kv_decode(DecodeShape::new(1, 10, 8, 128, 1024), KvPrecision::Fp16, hw),
            Err(KvDecodeError::Grouping)
        );
        let mut bad = hw;
        bad.dram_bandwidth_gbps = -1.0;
        assert_eq!(
            estimate_kv_decode(DecodeShape::new(1, 8, 8, 128, 1024), KvPrecision::Fp16, bad),
            Err(KvDecodeError::InvalidHardware("dram_bandwidth_gbps"))
        );
    }

    #[test]
    fn paged_kv_and_metal4_mpp_prefill_roofline_captures_cliff_crossover_and_prefill() {
        let hw = AttentionHardware::apple_m5_pro_calibrated();

        // 1. M=1 scalar Split-K paged fragmentation is tiny (+0.7-4.0% across B=64..4).
        let s32k = AttentionShape::new(1, 32, 8, 128, 1, 32_768, false);
        let contig = estimate_kv_attention(
            s32k,
            KvPrecision::Fp16,
            KvLayout::Contiguous,
            AttentionKernel::ScalarSplitK,
            hw,
        )
        .unwrap();
        let paged_b64 = estimate_kv_attention(
            s32k,
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 64 },
            AttentionKernel::ScalarSplitK,
            hw,
        )
        .unwrap();
        let paged_b16 = estimate_kv_attention(
            s32k,
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 16 },
            AttentionKernel::ScalarSplitK,
            hw,
        )
        .unwrap();
        let paged_b4 = estimate_kv_attention(
            s32k,
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 4 },
            AttentionKernel::ScalarSplitK,
            hw,
        )
        .unwrap();
        assert!(paged_b64.estimated_per_layer_us > contig.estimated_per_layer_us);
        assert!(paged_b16.estimated_per_layer_us > paged_b64.estimated_per_layer_us);
        assert!(paged_b4.estimated_per_layer_us > paged_b16.estimated_per_layer_us);
        assert!(paged_b16.estimated_per_layer_us / contig.estimated_per_layer_us < 1.03);
        assert!(paged_b4.estimated_per_layer_us / contig.estimated_per_layer_us < 1.05);

        // 2. Zero-tgKV Metal 4 MPP beats scalar Split-K starting at M=1, makes M=4 nearly free,
        //    and scales to ~10x at M=64.
        let m1 = compare_decode_kernel(
            AttentionShape::new(1, 32, 8, 128, 1, 8_192, false),
            KvLayout::Contiguous,
            hw,
        )
        .unwrap();
        assert!(m1.mpp_wins);
        assert!(m1.mpp_speedup_vs_scalar > 1.3 && m1.mpp_speedup_vs_scalar < 1.6);
        assert_eq!(m1.mpp.regime, AttentionRegime::MppDirectMemoryBandwidth);

        let m4 = compare_decode_kernel(
            AttentionShape::new(1, 32, 8, 128, 4, 8_192, false),
            KvLayout::Contiguous,
            hw,
        )
        .unwrap();
        assert!(m4.mpp_wins);
        assert!(m4.mpp_speedup_vs_scalar > 2.5);
        assert!(m4.mpp.estimated_per_layer_us / m1.mpp.estimated_per_layer_us < 1.05);

        let m64 = compare_decode_kernel(
            AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
            KvLayout::Contiguous,
            hw,
        )
        .unwrap();
        assert!(m64.mpp_wins);
        assert!(m64.mpp_speedup_vs_scalar > 9.0);
        assert_eq!(m64.mpp.regime, AttentionRegime::MppDirectComputeRidge);

        // 3. Paged MPP tgKV staging cliff whenever block_size < BN=64 vs zero-copy at B==64.
        assert_eq!(
            classify_paged_mpp_block_size(16, hw).unwrap(),
            PagedMppAccessPath::TgKvStagedCliff
        );
        assert_eq!(
            classify_paged_mpp_block_size(64, hw).unwrap(),
            PagedMppAccessPath::ZeroCopyBlockSlice
        );
        let cliff =
            compare_paged_mpp_cliff(AttentionShape::new(1, 32, 8, 128, 64, 8_192, false), 16, hw)
                .unwrap();
        assert!(cliff.cliff_triggered);
        assert_eq!(cliff.candidate.regime, AttentionRegime::MppTgKvStagingCliff);
        assert_eq!(
            cliff.zero_copy.access_path,
            PagedMppAccessPath::ZeroCopyBlockSlice
        );
        assert!(cliff.zero_copy_speedup > 5.0);

        // 4. Fused BM=32 prefill beats materialized 3-pass O(S^2), BM=64, and linear layout.
        let prefill_full =
            compare_prefill_variants(AttentionShape::new(1, 32, 8, 128, 2_048, 2_048, false), hw)
                .unwrap();
        assert!(prefill_full.bm32_speedup_vs_materialized > 2.2);
        assert!(prefill_full.bm32_speedup_vs_bm64 > 1.1);
        assert!(prefill_full.bm32_speedup_vs_linear > 2.2);
        assert_eq!(
            prefill_full.materialized_3pass.regime,
            AttentionRegime::MaterializedScoreBandwidth
        );

        // 5. Fail-closed on unsupported INT8 + MPP and invalid block_size == 0.
        assert_eq!(
            estimate_kv_attention(
                s32k,
                KvPrecision::Int8PerHeadToken,
                KvLayout::Contiguous,
                AttentionKernel::mpp_flash2_default(),
                hw,
            ),
            Err(KvDecodeError::UnsupportedCombination(
                "mpp_kernels_require_fp16_kv"
            ))
        );
        assert_eq!(
            classify_paged_mpp_block_size(0, hw),
            Err(KvDecodeError::Zero("block_size"))
        );

        // 6. Batch sweep matches per-query estimation bit-for-bit.
        let queries = [
            AttentionQuery::new(
                s32k,
                KvPrecision::Fp16,
                KvLayout::PagedShuffled { block_size: 16 },
                AttentionKernel::ScalarSplitK,
            ),
            AttentionQuery::new(
                AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
                KvPrecision::Fp16,
                KvLayout::PagedShuffled { block_size: 16 },
                AttentionKernel::mpp_flash2_default(),
            ),
            AttentionQuery::new(
                AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
                KvPrecision::Fp16,
                KvLayout::PagedShuffled { block_size: 64 },
                AttentionKernel::mpp_flash2_default(),
            ),
            AttentionQuery::new(
                AttentionShape::new(1, 32, 8, 128, 2_048, 2_048, true),
                KvPrecision::Fp16,
                KvLayout::Contiguous,
                AttentionKernel::MppMaterialized3Pass,
            ),
        ];
        let mut sweep = Vec::new();
        evaluate_attention_sweep(&queries, hw, &mut sweep).unwrap();
        assert_eq!(sweep.len(), queries.len());
        for (q, est) in queries.iter().zip(sweep.iter()) {
            let single =
                estimate_kv_attention(q.shape, q.precision, q.layout, q.kernel, hw).unwrap();
            assert_eq!(est, &single);
        }

        // 7. Edge cases: B=96 non-multiple triggers cliff, B=128 multiple stays zero-copy,
        //    ForceTgKvStaging overrides B=64 to cliff, and from_decode matches estimate_kv_decode.
        assert_eq!(
            classify_paged_mpp_block_size(96, hw).unwrap(),
            PagedMppAccessPath::TgKvStagedCliff
        );
        assert_eq!(
            classify_paged_mpp_block_size(128, hw).unwrap(),
            PagedMppAccessPath::ZeroCopyBlockSlice
        );
        let forced = estimate_kv_attention(
            AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 64 },
            AttentionKernel::MppFlash2 {
                block_m: MppBlockM::Bm32,
                paging: MppPagingMode::ForceTgKvStaging,
            },
            hw,
        )
        .unwrap();
        assert!(forced.hits_tgkv_staging_cliff());
        assert_eq!(forced.regime, AttentionRegime::MppTgKvStagingCliff);

        let dec_shape = DecodeShape::new(32, 32, 8, 128, 32_768);
        let legacy = estimate_kv_decode(dec_shape, KvPrecision::Fp16, hw.decode).unwrap();
        let unified = estimate_kv_attention(
            AttentionShape::from_decode(dec_shape),
            KvPrecision::Fp16,
            KvLayout::Contiguous,
            AttentionKernel::ScalarSplitK,
            hw,
        )
        .unwrap();
        assert!((legacy.estimated_total_us - unified.estimated_total_us).abs() < 1e-9);
    }

    #[test]
    fn hybrid_kv_sizing_splits_full_attention_and_recurrent_state_with_amdahl_bounds() {
        // Qwen3.5/3.6/3.8-style 40-layer hybrid: 10 full-attention + 30 linear/GDN layers.
        // 4 KV heads x 128 head_dim => 2 * 4 * 128 * 2 B = 2048 B/tok/full-layer = 20,480 B/tok.
        // At S = 8,192 tokens: full-attention FP16 KV = 160 MiB (167,772,160 B).
        // 30 linear layers x 8 MiB fixed recurrent state/layer = 240 MiB (251,658,240 B).
        // Compressible share = 160 / (160 + 240) = 0.40 exactly.
        let recurrent_per_layer = 8 << 20;
        let hybrid = HybridLayerSplit::hybrid(10, 30, 32, 4, 128, recurrent_per_layer);
        let dense = HybridLayerSplit::dense(40, 32, 4, 128);

        assert!(hybrid.is_hybrid());
        assert!(!dense.is_hybrid());
        assert_eq!(hybrid.total_layers().unwrap(), 40);
        assert!((hybrid.full_attention_layer_ratio().unwrap() - 0.25).abs() < 1e-12);
        assert!((hybrid.linear_layer_ratio().unwrap() - 0.75).abs() < 1e-12);

        // Compare sub-4-bit 3-bit KV quantization on hybrid vs dense:
        // Dense full-attention savings = 1 - (28*2)/(128*2) = 1 - 56/256 = 78.125%.
        // Hybrid net savings = 78.125% * 0.40 = 31.25% (~31% hybrid vs ~78% dense).
        let dense_3bit =
            compare_hybrid_kv_quantization(dense, 8_192, 1, KvQuantFormat::Sub4Bit3BitG64).unwrap();
        let hybrid_3bit =
            compare_hybrid_kv_quantization(hybrid, 8_192, 1, KvQuantFormat::Sub4Bit3BitG64)
                .unwrap();

        assert_eq!(dense_3bit.fp16.recurrent_state_bytes_total, 0);
        assert_eq!(dense_3bit.naive_dense_overstatement_bytes, 0);
        assert!((dense_3bit.theoretical_compression_ceiling_fraction - 1.0).abs() < 1e-12);
        assert!((dense_3bit.full_attention_kv_savings_fraction - 0.78125).abs() < 1e-12);
        assert!((dense_3bit.net_total_savings_fraction - 0.78125).abs() < 1e-12);

        assert_eq!(hybrid_3bit.fp16.full_attention_kv_bytes_total, 160 << 20);
        assert_eq!(hybrid_3bit.fp16.recurrent_state_bytes_total, 240 << 20);
        assert_eq!(hybrid_3bit.quantized.recurrent_state_bytes_total, 240 << 20);
        assert_eq!(hybrid_3bit.fp16.total_state_bytes_total, 400 << 20);
        assert_eq!(
            hybrid_3bit.quantized.full_attention_kv_bytes_total,
            35 << 20
        );
        assert_eq!(hybrid_3bit.quantized.total_state_bytes_total, 275 << 20);
        assert_eq!(hybrid_3bit.saved_bytes_total, 125 << 20);
        assert!((hybrid_3bit.theoretical_compression_ceiling_fraction - 0.40).abs() < 1e-12);
        assert!((hybrid_3bit.full_attention_kv_savings_fraction - 0.78125).abs() < 1e-12);
        assert!((hybrid_3bit.net_total_savings_fraction - 0.3125).abs() < 1e-12);
        assert!(
            hybrid_3bit.net_total_savings_fraction
                < hybrid_3bit.theoretical_compression_ceiling_fraction
        );
        // Naive dense formula falsely claims 78.125% of 240 MiB = 187.5 MiB extra savings.
        assert_eq!(hybrid_3bit.naive_dense_overstatement_bytes, 196_608_000);
        assert!((hybrid_3bit.naive_dense_overstatement_fraction - 0.46875).abs() < 1e-12);

        // Verify exact Amdahl law identity across all 8 KV quantization formats and multi-sequence.
        for format in KvQuantFormat::ALL {
            let r1 = compare_hybrid_kv_quantization(hybrid, 32_768, 1, format).unwrap();
            let r4 = compare_hybrid_kv_quantization(hybrid, 32_768, 4, format).unwrap();
            assert_eq!(
                r1.quantized.recurrent_state_bytes_total,
                r1.fp16.recurrent_state_bytes_total
            );
            assert_eq!(r4.saved_bytes_total, r1.saved_bytes_total * 4);
            let amdahl =
                r1.full_attention_kv_savings_fraction * r1.theoretical_compression_ceiling_fraction;
            assert!((r1.net_total_savings_fraction - amdahl).abs() < 1e-12);
            assert!(
                r1.net_total_savings_fraction
                    <= r1.theoretical_compression_ceiling_fraction + 1e-12
            );
        }

        // Compressible share grows monotonically with sequence length because recurrent state is O(1).
        let short_ctx = estimate_hybrid_kv_sizing(hybrid, 2_048, 1, KvQuantFormat::Fp16).unwrap();
        let long_ctx = estimate_hybrid_kv_sizing(hybrid, 65_536, 1, KvQuantFormat::Fp16).unwrap();
        assert_eq!(
            short_ctx.recurrent_state_bytes_total,
            long_ctx.recurrent_state_bytes_total
        );
        assert!(long_ctx.compressible_share > short_ctx.compressible_share);

        // Pure linear/SSM model (0 full layers): KV quantization saves 0 bytes.
        let pure_linear = HybridLayerSplit::hybrid(0, 32, 0, 0, 0, 1 << 20);
        let linear_q4 =
            compare_hybrid_kv_quantization(pure_linear, 16_384, 1, KvQuantFormat::Q4_0).unwrap();
        assert_eq!(linear_q4.saved_bytes_total, 0);
        assert_eq!(linear_q4.full_attention_kv_savings_fraction, 0.0);
        assert_eq!(linear_q4.net_total_savings_fraction, 0.0);
        assert_eq!(linear_q4.theoretical_compression_ceiling_fraction, 0.0);
    }

    #[test]
    fn hybrid_kv_decode_matches_dense_zero_drift_and_rejects_invalid_splits() {
        let hw = DecodeHardware::apple_m5_pro_calibrated();

        // Dense hybrid split (0 linear layers) must have 0.000 us and 0-byte drift vs estimate_kv_decode.
        let dense = HybridLayerSplit::dense(32, 32, 8, 128);
        let dense_shape = DecodeShape::new(32, 32, 8, 128, 32_768);
        for prec in [KvPrecision::Fp16, KvPrecision::Int8PerHeadToken] {
            let baseline = estimate_kv_decode(dense_shape, prec, hw).unwrap();
            let via_hybrid = estimate_hybrid_kv_decode(dense, 32_768, prec, hw).unwrap();
            assert_eq!(via_hybrid.full_attention, Some(baseline));
            assert_eq!(via_hybrid.full_attention_kv_bytes, baseline.total_kv_bytes);
            assert_eq!(via_hybrid.recurrent_state_bytes, 0);
            assert_eq!(via_hybrid.total_state_bytes, baseline.total_kv_bytes);
            assert_eq!(via_hybrid.linear_total_us, 0.0);
            assert_eq!(via_hybrid.estimated_total_us, baseline.estimated_total_us);
        }

        // Hybrid 10 full + 30 linear decode: INT8 reduces full-attention KV bytes (~0.5078x)
        // while leaving recurrent state bytes and linear step latency strictly unchanged.
        let hybrid = HybridLayerSplit::hybrid(10, 30, 32, 4, 128, 4 << 20);
        let cmp = compare_hybrid_kv_precision(hybrid, 65_536, hw).unwrap();
        assert_eq!(cmp.fp16.recurrent_state_bytes, 120 << 20);
        assert_eq!(cmp.int8.recurrent_state_bytes, 120 << 20);
        assert_eq!(cmp.fp16.linear_total_us, cmp.int8.linear_total_us);
        assert!(cmp.fp16.linear_total_us > 0.0);
        assert!(cmp.full_attention_kv_bytes_ratio < 0.52);
        assert!(cmp.net_state_bytes_ratio > cmp.full_attention_kv_bytes_ratio);
        assert!(cmp.net_state_bytes_ratio < 1.0);

        // Negative controls: fail closed on invalid layer splits, misaligned head_dim, zero inputs.
        assert_eq!(
            estimate_hybrid_kv_sizing(
                HybridLayerSplit::hybrid(0, 0, 32, 8, 128, 0),
                1024,
                1,
                KvQuantFormat::Fp16
            ),
            Err(KvDecodeError::Zero("total_layers"))
        );
        assert_eq!(
            estimate_hybrid_kv_sizing(
                HybridLayerSplit::hybrid(10, 30, 32, 4, 128, 0),
                1024,
                1,
                KvQuantFormat::Fp16
            ),
            Err(KvDecodeError::Zero("recurrent_state_bytes_per_layer"))
        );
        assert_eq!(
            estimate_hybrid_kv_sizing(
                HybridLayerSplit::hybrid(32, 0, 32, 8, 128, 1024),
                1024,
                1,
                KvQuantFormat::Fp16
            ),
            Err(KvDecodeError::UnsupportedCombination(
                "recurrent_state_without_linear_layers"
            ))
        );
        assert_eq!(
            estimate_hybrid_kv_sizing(
                HybridLayerSplit::dense(32, 32, 8, 96),
                1024,
                1,
                KvQuantFormat::MlxQ4G64
            ),
            Err(KvDecodeError::UnsupportedCombination(
                "head_dim_not_aligned_to_g64"
            ))
        );
        assert_eq!(
            estimate_hybrid_kv_sizing(dense, 0, 1, KvQuantFormat::Fp16),
            Err(KvDecodeError::Zero("seq_len"))
        );
        assert_eq!(
            estimate_hybrid_kv_sizing(dense, 1024, 0, KvQuantFormat::Fp16),
            Err(KvDecodeError::Zero("sequences"))
        );
    }
}
