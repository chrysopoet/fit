//! Integration and cross-crate parity tests for hybrid full-attention vs linear/SSM KV sizing
//! (ADR `chrysopoet/fit/verified-recipe-catalog-and-hybrid-kv`, claim `c2`).

use poet_fit::{CacheType, LayerKind, ModelStructure};
use poet_fit_calc::kv_decode::{
    compare_hybrid_kv_precision, compare_hybrid_kv_quantization, estimate_hybrid_kv_decode,
    estimate_hybrid_kv_sizing, DecodeHardware, HybridLayerSplit, Int8Verdict, KvPrecision,
    KvQuantFormat,
};

fn qwen_hybrid_structure() -> ModelStructure {
    // 40-layer hybrid: 10 full-attention layers (4 KV heads, head_dim = 128) +
    // 30 linear/GDN recurrent layers (conv: 4 * 2048 values @ 2 B = 16,384 B;
    // state: 32 * 128 * 128 FP32 values = 2,097,152 B -> 2,113,536 B/layer).
    let mut layers = Vec::with_capacity(40);
    for idx in 0..40 {
        if (idx + 1) % 4 == 0 {
            layers.push(LayerKind::Attention {
                kv_heads: 4,
                key_length: 128,
                value_length: 128,
                window: None,
            });
        } else {
            layers.push(LayerKind::Recurrent {
                conv_values: 4 * 2_048,
                conv_value_bytes: 2,
                state_values: 32 * 128 * 128,
            });
        }
    }
    ModelStructure {
        architecture: "qwen3_next".into(),
        trained_context: 131_072,
        expert_count: 0,
        license: None,
        chat: None,
        embedding: Some(false),
        cache_types: CacheType::ALL.to_vec(),
        layers: Some(layers),
        vocabulary_size: Some(151_936),
        hidden_size: Some(4_096),
    }
}

#[test]
fn hybrid_kv_sizing_matches_poet_fit_model_structure_zero_bytes_across_all_cache_types() {
    let structure = qwen_hybrid_structure();
    let recurrent_per_layer = (4 * 2_048 * 2) + (32 * 128 * 128 * 4);
    assert_eq!(recurrent_per_layer, 2_113_536);
    assert_eq!(
        structure.recurrent_state_bytes(),
        Some(30 * recurrent_per_layer)
    );

    let split = HybridLayerSplit::hybrid(10, 30, 32, 4, 128, recurrent_per_layer);
    let seq_len = 16_384;
    let sequences = 2;

    let pairs = [
        (CacheType::F16, KvQuantFormat::Fp16),
        (CacheType::Q8_0, KvQuantFormat::Q8_0),
        (CacheType::Q4_0, KvQuantFormat::Q4_0),
        (CacheType::MlxQ8G64, KvQuantFormat::MlxQ8G64),
        (CacheType::MlxQ4G64, KvQuantFormat::MlxQ4G64),
    ];

    for (cache_type, format) in pairs {
        let model_kv_per_token = structure
            .cache_bytes_per_token(cache_type)
            .expect("cache_bytes_per_token");
        let model_recurrent = structure
            .recurrent_state_bytes()
            .expect("recurrent_state_bytes");

        let sizing = estimate_hybrid_kv_sizing(split, seq_len, sequences, format).unwrap();
        assert_eq!(
            sizing.full_attention_kv_bytes_per_seq,
            model_kv_per_token * seq_len,
            "0-byte parity between ModelStructure and HybridKvSizing for {}",
            format.name()
        );
        assert_eq!(
            sizing.recurrent_state_bytes_per_seq,
            model_recurrent,
            "0-byte recurrent parity for {}",
            format.name()
        );
        assert_eq!(
            sizing.total_state_bytes_total,
            (model_kv_per_token * seq_len + model_recurrent) * sequences
        );
    }
}

#[test]
fn hybrid_kv_pinned_golden_values_match_lab_arch_zero_drift() {
    // Pinned reference vector shared verbatim with `lab-arch` tests to assert 0.000 us and 0-byte
    // cross-crate parity.
    let hw = DecodeHardware::apple_m5_pro_calibrated();
    let split = HybridLayerSplit::hybrid(10, 30, 32, 4, 128, 8 << 20);

    let q4 = compare_hybrid_kv_quantization(split, 8_192, 1, KvQuantFormat::Q4_0).unwrap();
    assert_eq!(q4.fp16.full_attention_kv_bytes_total, 167_772_160);
    assert_eq!(q4.fp16.recurrent_state_bytes_total, 251_658_240);
    assert_eq!(q4.quantized.full_attention_kv_bytes_total, 47_185_920);
    assert_eq!(q4.quantized.recurrent_state_bytes_total, 251_658_240);
    assert_eq!(q4.saved_bytes_total, 120_586_240);
    assert!((q4.full_attention_kv_savings_fraction - 0.71875).abs() < 1e-12);
    assert!((q4.net_total_savings_fraction - 0.2875).abs() < 1e-12);
    assert!((q4.theoretical_compression_ceiling_fraction - 0.40).abs() < 1e-12);

    let sub4 =
        compare_hybrid_kv_quantization(split, 8_192, 1, KvQuantFormat::Sub4Bit3BitG64).unwrap();
    assert_eq!(sub4.quantized.full_attention_kv_bytes_total, 36_700_160);
    assert_eq!(sub4.saved_bytes_total, 131_072_000);
    assert!((sub4.full_attention_kv_savings_fraction - 0.78125).abs() < 1e-12);
    assert!((sub4.net_total_savings_fraction - 0.3125).abs() < 1e-12);

    let fp16_dec = estimate_hybrid_kv_decode(split, 32_768, KvPrecision::Fp16, hw).unwrap();
    let cmp = compare_hybrid_kv_precision(split, 32_768, hw).unwrap();
    assert_eq!(fp16_dec.full_attention_kv_bytes, 671_088_640);
    assert_eq!(fp16_dec.recurrent_state_bytes, 251_658_240);
    assert_eq!(fp16_dec.total_state_bytes, 922_746_880);
    assert_eq!(fp16_dec.linear_state_traffic_bytes_total, 503_316_480);
    let expected_linear_us =
        (((16u64 << 20) as f64) / (hw.dram_bandwidth_gbps * 1e3) + hw.launch_overhead_us) * 30.0;
    assert!((fp16_dec.linear_total_us - expected_linear_us).abs() < 1e-12);
    assert_eq!(cmp.fp16.estimated_total_us, fp16_dec.estimated_total_us);
    // At GQA 8:1 (32/4), scalar online-softmax hits the compute ridge, so INT8 is CapacityWinOnly.
    assert_eq!(cmp.verdict, Int8Verdict::CapacityWinOnly);
    assert!(cmp.net_speedup_vs_fp16 < 1.0);
    assert!(cmp.net_state_bytes_ratio > cmp.full_attention_kv_bytes_ratio);

    // At GQA 4:1 (16/4), INT8 speeds up full-attention layers, yielding LatencyAndCapacityWin.
    let gqa4_hybrid = HybridLayerSplit::hybrid(10, 30, 16, 4, 128, 8 << 20);
    let cmp_gqa4 = compare_hybrid_kv_precision(gqa4_hybrid, 32_768, hw).unwrap();
    assert_eq!(cmp_gqa4.verdict, Int8Verdict::LatencyAndCapacityWin);
    assert!(cmp_gqa4.net_speedup_vs_fp16 > 1.0);
}
