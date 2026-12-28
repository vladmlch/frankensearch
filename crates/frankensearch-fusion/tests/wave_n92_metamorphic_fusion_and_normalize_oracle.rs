//! Wave N.9.2 Permanent Property-Based / Metamorphic & Survivor-Killing Oracle (Frankensearch Fusion)
//! Targets Wave N.8 survivor clusters in normalize.rs and fusion invariants.

use frankensearch_fusion::normalize::{
    min_max_normalize, normalize_scores, normalize_scores_with_method, nqc_cv, z_score_normalize,
    NormalizationMethod, NqcDenseWeight,
};

fn lcg_next(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let bits = ((*state >> 33) as u32) as f32 / (u32::MAX as f32);
    bits * 200.0 - 100.0
}

/// Property 1: min_max_normalize is invariant under any positive affine transform x -> a*x + b (a > 0),
/// strictly bounded in [0.0, 1.0], and preserves strict rank ordering across 64 deterministic trials.
#[test]
fn wave_n92_property_min_max_positive_affine_invariance_and_bounds() {
    let mut seed = 0x5EED_9201u64;
    for trial in 0..64 {
        let len = 3 + (trial % 15);
        let raw: Vec<f32> = (0..len).map(|_| lcg_next(&mut seed)).collect();
        let min_v = raw.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if (max_v - min_v).abs() < 1e-4 {
            continue;
        }

        let norm_raw = normalize_scores(&raw);
        let a = 3.5f32;
        let b = -42.25f32;
        let transformed: Vec<f32> = raw.iter().map(|&x| a * x + b).collect();
        let norm_trans = normalize_scores(&transformed);

        assert_eq!(norm_raw.len(), raw.len());
        for i in 0..len {
            assert!(
                norm_raw[i].is_finite() && (0.0..=1.0).contains(&norm_raw[i]),
                "min_max score out of [0,1]: {}",
                norm_raw[i]
            );
            assert!(
                (norm_raw[i] - norm_trans[i]).abs() < 1e-4,
                "positive affine invariance violated at trial {trial} idx {i}: {} vs {}",
                norm_raw[i],
                norm_trans[i]
            );
        }
        // Strict rank ordering preservation
        for i in 0..len {
            for j in 0..len {
                if raw[i] > raw[j] + 1e-3 {
                    assert!(norm_raw[i] > norm_raw[j]);
                }
            }
        }
    }
}

/// Property 2: Constant, single-element, and empty vectors never produce NaN or Inf
/// under both MinMax and ZScore normalization.
#[test]
fn wave_n92_property_degenerate_score_vectors_never_nan_or_inf() {
    let cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![0.0],
        vec![42.0],
        vec![-7.5, -7.5, -7.5, -7.5],
        vec![0.0, 0.0, 0.0],
    ];
    for case in &cases {
        for method in [NormalizationMethod::MinMax, NormalizationMethod::ZScore] {
            let out = normalize_scores_with_method(case, method);
            assert_eq!(out.len(), case.len());
            for &v in &out {
                assert!(v.is_finite(), "non-finite output {v} for {:?} on {:?}", method, case);
            }
        }
    }

    // Direct in-place checks
    let mut v = vec![10.0, 20.0, 30.0];
    min_max_normalize(&mut v);
    assert!((v[0] - 0.0).abs() < 1e-6);
    assert!((v[1] - 0.5).abs() < 1e-6);
    assert!((v[2] - 1.0).abs() < 1e-6);

    let mut z = vec![10.0, 20.0, 30.0];
    z_score_normalize(&mut z);
    assert!(z[0] < z[1] && z[1] < z[2]);
    assert!(z.iter().all(|x| x.is_finite()));
}

/// Property 3: NQC coefficient of variation & dense weight monotonicity / bounds.
#[test]
fn wave_n92_property_nqc_cv_and_dense_weight_invariants() {
    // Constant positive vector has zero CV; peaked vector has higher CV than flat vector.
    let flat = [10.0, 10.0, 10.0, 10.0];
    let peaked = [100.0, 1.0, 1.0, 1.0];
    let cv_flat = nqc_cv(&flat);
    let cv_peaked = nqc_cv(&peaked);
    assert!(cv_flat.is_finite() && cv_flat >= 0.0 && cv_flat < 1e-5);
    assert!(cv_peaked.is_finite() && cv_peaked > cv_flat);

    // Positive scaling invariance of CV: nqc_cv(k * s) == nqc_cv(s) for k > 0
    let scaled: Vec<f32> = peaked.iter().map(|&x| x * 7.25).collect();
    let cv_scaled = nqc_cv(&scaled);
    assert!((cv_peaked - cv_scaled).abs() < 1e-4);

    // RollingNqcWindow & NqcDenseWeight bounds
    let samples: Vec<f32> = (1..=10).map(|i| i as f32 * 0.1).collect();
    let sketch: NqcDenseWeight = NqcDenseWeight::from_sample(&samples);
    assert_eq!(sketch.len(), 10);
    let p_low = sketch.percentile(0.15);
    let p_high = sketch.percentile(0.95);
    assert!((0.0..=1.0).contains(&p_low));
    assert!((0.0..=1.0).contains(&p_high));
    assert!(p_high >= p_low);
    let w_low = sketch.dense_weight(0.15, 0.7, 0.2);
    let w_high = sketch.dense_weight(0.95, 0.7, 0.2);
    assert!(w_low.is_finite() && w_high.is_finite());
    assert!(w_low >= 0.2 && w_high >= 0.2);
}
