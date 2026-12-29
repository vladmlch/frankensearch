//! Wave N.9.3 Frankensearch Fusion Survivor & Metamorphic Oracles (W4 / N93-A06-002).
//!
//! Uses only verified public APIs from `frankensearch_core` and `frankensearch_fusion`.
//! Targets RRF fusion boundaries, tie-breaking determinism, two-tier blend dominance,
//! normalization affine invariance / degenerate safety, NQC window invariants, and
//! calibration monotonicity / probability bounds.

use frankensearch_core::{ScoreSource, ScoredResult, VectorHit};
use frankensearch_fusion::blend::{blend_two_tier, kendall_tau};
use frankensearch_fusion::calibration::{
    IsotonicRegression, PlattScaling, ScoreCalibrator, TemperatureScaling,
};
use frankensearch_fusion::normalize::{
    min_max_normalize, normalize_scores, normalize_scores_with_method, nqc_cv, z_score_normalize,
    NormalizationMethod, NqcDenseWeight, NqcCvSampler,
};
use frankensearch_fusion::rrf::{rrf_fuse, RrfConfig};

fn lex(id: &str, score: f32) -> ScoredResult {
    ScoredResult {
        doc_id: id.into(),
        score,
        source: ScoreSource::Lexical,
        index: None,
        fast_score: None,
        quality_score: None,
        lexical_score: Some(score),
        rerank_score: None,
        explanation: None,
        metadata: None,
    }
}

fn vhit(id: &str, score: f32, idx: u32) -> VectorHit {
    VectorHit {
        index: idx,
        score,
        doc_id: id.into(),
    }
}

#[test]
fn wave_n93_fusion_rrf_formula_offset_limit_and_determinism() {
    let cfg = RrfConfig { k: 60.0, ..RrfConfig::default() };
    let l = vec![lex("a", 9.0), lex("b", 6.0), lex("c", 3.0)];
    let v = vec![vhit("c", 0.95, 2), vhit("b", 0.70, 1), vhit("a", 0.40, 0)];

    // Empty and limit=0 boundaries.
    assert!(rrf_fuse(&[], &[], 10, 0, &cfg).is_empty());
    assert!(rrf_fuse(&l, &v, 0, 0, &cfg).is_empty());

    // Exact analytical scores:
    // b: 1/61 + 1/61 = 2/61
    // a: 1/60 + 1/62
    // c: 1/62 + 1/60 (exact tie with a)
    let fused = rrf_fuse(&l, &v, 10, 0, &cfg);
    assert_eq!(fused.len(), 3);
    let exp_ac = 1.0_f64 / 61.0 + 1.0_f64 / 63.0;
    let exp_b = 2.0_f64 / 62.0;
    // By AM-HM inequality, 1/60 + 1/62 > 2/61, so "a" and "c" outrank "b".
    assert_eq!(fused[0].doc_id, "a");
    assert_eq!(fused[1].doc_id, "c");
    assert_eq!(fused[2].doc_id, "b");
    assert!((fused[0].rrf_score - exp_ac).abs() < 1e-6);
    assert!((fused[1].rrf_score - exp_ac).abs() < 1e-6);
    assert!((fused[2].rrf_score - exp_b).abs() < 1e-6);

    // Offset and limit slicing consistency.
    let page = rrf_fuse(&l, &v, 1, 1, &cfg);
    assert_eq!(page.len(), 1);
    assert_eq!(page[0].doc_id, fused[1].doc_id);
    assert!((page[0].rrf_score - fused[1].rrf_score).abs() < 1e-6);

    // Offset past end returns empty.
    assert!(rrf_fuse(&l, &v, 10, 10, &cfg).is_empty());

    // Determinism across repeated invocations.
    let repeat = rrf_fuse(&l, &v, 10, 0, &cfg);
    assert_eq!(
        fused.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>(),
        repeat.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>()
    );
}

#[test]
fn wave_n93_fusion_blend_endpoints_and_kendall_tau_symmetry() {
    let cfg = RrfConfig { k: 60.0, ..RrfConfig::default() };
    let l = vec![lex("d1", 10.0), lex("d2", 5.0), lex("d3", 1.0)];
    let v = vec![vhit("d1", 0.9, 0), vhit("d2", 0.5, 1), vhit("d3", 0.1, 2)];
    let _fused_check = rrf_fuse(&l, &v, 10, 0, &cfg);
    let fast = v.clone();
    let quality = vec![vhit("d3", 0.99, 2), vhit("d2", 0.50, 1), vhit("d1", 0.01, 0)];

    // Endpoint dominance.
    let b0 = blend_two_tier(&fast, &quality, 0.0);
    let b1 = blend_two_tier(&fast, &quality, 1.0);
    assert_eq!(b0[0].doc_id, "d1");
    assert_eq!(b1[0].doc_id, "d3");

    // Empty inputs never panic.
    assert!(blend_two_tier(&[], &[], 0.5).is_empty());

    // Kendall tau identity, reversal, and symmetry.
    let a = vec![vhit("d1", 4.0, 0), vhit("d2", 3.0, 1), vhit("d3", 2.0, 2), vhit("d4", 1.0, 3)];
    let b = vec![vhit("d2", 4.0, 1), vhit("d1", 3.0, 0), vhit("d4", 2.0, 3), vhit("d3", 1.0, 2)];
    let rev = vec![vhit("d4", 4.0, 3), vhit("d3", 3.0, 2), vhit("d2", 2.0, 1), vhit("d1", 1.0, 0)];
    assert!((kendall_tau(&a, &a).unwrap() - 1.0).abs() < 1e-12);
    assert!((kendall_tau(&a, &rev).unwrap() + 1.0).abs() < 1e-12);
    assert!((kendall_tau(&a, &b).unwrap() - kendall_tau(&b, &a).unwrap()).abs() < 1e-12);
}

#[test]
fn wave_n93_fusion_normalization_affine_and_degenerate_invariants() {
    let raw = [1.0_f32, 3.0, 5.0, 9.0];
    let mut mm = raw;
    min_max_normalize(&mut mm);
    let exp_mm = [0.0_f32, 0.25, 0.5, 1.0];
    for (got, exp) in mm.iter().zip(exp_mm.iter()) {
        assert!((got - exp).abs() < 1e-6);
    }

    // Positive affine invariance y = 4x - 11.
    let transformed: Vec<f32> = raw.iter().map(|&x| 4.0 * x - 11.0).collect();
    let mm_t = normalize_scores(&transformed);
    let mut z_raw = raw;
    z_score_normalize(&mut z_raw);
    let mut z_t = transformed.clone();
    z_score_normalize(&mut z_t);
    for i in 0..raw.len() {
        assert!((mm[i] - mm_t[i]).abs() < 1e-5);
        assert!((z_raw[i] - z_t[i]).abs() < 1e-5);
        assert!(mm_t[i].is_finite() && (0.0..=1.0).contains(&mm_t[i]));
        assert!(z_t[i].is_finite());
    }

    // Constant, singleton, empty vectors stay finite under both methods.
    for case in [vec![], vec![5.0], vec![-3.0, -3.0, -3.0], vec![0.0, 0.0]] {
        for method in [NormalizationMethod::MinMax, NormalizationMethod::ZScore] {
            let out = normalize_scores_with_method(&case, method);
            assert_eq!(out.len(), case.len());
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }

    // NQC coefficient of variation & dense-weight monotonicity.
    let flat = [4.0_f32, 4.0, 4.0, 4.0];
    let peaked = [40.0_f32, 1.0, 1.0, 1.0];
    let cv_flat = nqc_cv(&flat);
    let cv_peaked = nqc_cv(&peaked);
    let cv_scaled = nqc_cv(&[120.0_f32, 3.0, 3.0, 3.0]);
    assert!(cv_flat.is_finite() && cv_flat >= 0.0 && cv_flat < 1e-5);
    assert!(cv_peaked > cv_flat);
    assert!((cv_peaked - cv_scaled).abs() < 1e-4);

    let mut win = NqcCvSampler::new(16);
    for i in 1..=12 {
        win.observe(i as f32 * 0.25);
    }
    let sketch: NqcDenseWeight = win.sketch(5);
    assert_eq!(sketch.len(), 12);
    assert!(sketch.percentile(0.9) >= sketch.percentile(0.1));
    let w_lo = sketch.dense_weight(0.1, 0.7, 0.2);
    let w_hi = sketch.dense_weight(0.9, 0.7, 0.2);
    assert!(w_lo.is_finite() && w_hi.is_finite() && w_lo >= 0.2 && w_hi >= 0.2);
}

#[test]
fn wave_n93_fusion_calibration_bounds_and_non_decreasing_invariants() {
    let inputs = [-8.0_f64, -2.0, 0.0, 2.0, 8.0];
    let temp = TemperatureScaling::new(1.5);
    let platt = PlattScaling::new(1.0, 0.0);
    let iso = IsotonicRegression::fit(&[0.0, 0.3, 0.7, 1.0], &[0.0, 0.0, 1.0, 1.0]);

    let t_probs: Vec<f64> = inputs.iter().map(|&s| temp.calibrate(s)).collect();
    let p_probs: Vec<f64> = inputs.iter().map(|&s| platt.calibrate(s)).collect();
    let i_probs: Vec<f64> = [0.0_f64, 0.3, 0.5, 0.7, 1.0]
        .iter()
        .map(|&s| iso.calibrate(s))
        .collect();

    for series in [&t_probs, &p_probs, &i_probs] {
        assert!(series.iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
        for w in series.windows(2) {
            assert!(w[0] <= w[1], "calibrator must be non-decreasing: {series:?}");
        }
    }
    assert!(iso.calibrate(0.0) <= iso.calibrate(1.0));
}
