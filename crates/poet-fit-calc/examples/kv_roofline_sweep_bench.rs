//! Deterministic benchmark harness for `poet_fit_calc::kv_decode::evaluate_attention_sweep`.
//!
//! Runs a realistic 8,192-configuration planning grid spanning scalar Split-K (FP16/INT8,
//! contiguous and paged B=4..64), Metal 4 MPP FlashAttention-2 (M=1..512, contiguous, paged
//! B=16 staged cliff vs B=64 zero-copy, BM=32/BM=64/linear), and materialized 3-pass prefill.
//! Prints median sweep time in microseconds and an FNV-1a checksum over quantized results.

use std::time::Instant;

use poet_fit_calc::kv_decode::{
    evaluate_attention_sweep, AttentionHardware, AttentionKernel, AttentionQuery, AttentionShape,
    KvAttentionEstimate, KvLayout, KvPrecision, MppBlockM, MppPagingMode,
};

fn build_sweep_grid() -> Vec<AttentionQuery> {
    let mut queries = Vec::with_capacity(8_192);
    let seq_lens = [
        2_048u64, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144,
    ];
    let query_lens = [1u64, 4, 8, 16, 32, 64, 256, 512];
    let layers_set = [1u64, 32];
    let gqa_set = [(8u64, 8u64), (32, 8), (64, 8), (32, 4)];
    let layouts = [
        KvLayout::Contiguous,
        KvLayout::PagedSequential { block_size: 16 },
        KvLayout::PagedShuffled { block_size: 4 },
        KvLayout::PagedShuffled { block_size: 16 },
        KvLayout::PagedShuffled { block_size: 32 },
        KvLayout::PagedShuffled { block_size: 64 },
    ];
    let kernels = [
        AttentionKernel::ScalarSplitK,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::Auto,
        },
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::ForceTgKvStaging,
        },
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm64,
            paging: MppPagingMode::Auto,
        },
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::LinearLayout,
            paging: MppPagingMode::Auto,
        },
        AttentionKernel::MppMaterialized3Pass,
    ];

    'outer: for &layers in &layers_set {
        for &(q_heads, kv_heads) in &gqa_set {
            for &seq_len in &seq_lens {
                for &query_len in &query_lens {
                    let causal = query_len >= 256 && query_len <= seq_len;
                    let shape = AttentionShape::new(
                        layers, q_heads, kv_heads, 128, query_len, seq_len, causal,
                    );
                    for &layout in &layouts {
                        for &kernel in &kernels {
                            let prec = if matches!(kernel, AttentionKernel::ScalarSplitK)
                                && query_len == 1
                                && seq_len >= 32_768
                            {
                                KvPrecision::Int8PerHeadToken
                            } else {
                                KvPrecision::Fp16
                            };
                            queries.push(AttentionQuery::new(shape, prec, layout, kernel));
                            if queries.len() == 8_192 {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
    }
    queries
}

fn checksum(estimates: &[KvAttentionEstimate]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for e in estimates {
        // Quantize to 1e-6 us (picosecond) to verify exact numerical parity while tolerating 0.5 ULP FMA.
        mix(&mut h, (e.estimated_per_layer_us * 1e6).round() as u64);
        mix(&mut h, (e.estimated_total_us * 1e4).round() as u64);
        mix(&mut h, e.kv_bytes_per_layer);
        mix(&mut h, e.attention_flops_per_layer);
        mix(&mut h, e.regime as u64);
        mix(&mut h, e.access_path as u64);
    }
    h
}

fn main() {
    let hw = AttentionHardware::apple_m5_pro_calibrated();
    let queries = build_sweep_grid();
    let mut out = Vec::with_capacity(queries.len());

    // Warmup
    for _ in 0..8 {
        evaluate_attention_sweep(&queries, hw, &mut out).expect("warmup sweep");
    }

    let rounds = 41usize;
    let repeats_per_round = 32usize;
    let mut samples_us = Vec::with_capacity(rounds);
    let mut last_hash = 0u64;
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..repeats_per_round {
            evaluate_attention_sweep(&queries, hw, &mut out).expect("bench sweep");
            std::hint::black_box(&out);
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / (repeats_per_round as f64);
        samples_us.push(elapsed_us);
        last_hash = checksum(&out);
    }
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let median_us = samples_us[rounds / 2];
    println!(
        "{{\"queries\":{},\"median_us\":{:.3},\"checksum\":\"{:016x}\"}}",
        queries.len(),
        median_us,
        last_hash
    );
}
