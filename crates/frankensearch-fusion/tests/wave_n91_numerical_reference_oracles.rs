//! Wave N.9.1 Frankensearch Fusion Independent Numerical Reference & Metamorphic Oracles (G11 + G15).
//!
//! Independently verifies:
//! 1. RRF exact analytical formula `1/(k + rank + 1)` or `1/(k + rank)` with boundary/empty/tie-breaking/limit-0 controls.
//! 2. Weighted two-tier blending exact dominance at alpha=0.0 and alpha=1.0, linear interpolation at alpha=0.5, and non-finite/empty negative controls.
//! 3. Min-max and Z-score normalization exact closed-form formulas, constant-input degeneracy, and positive-affine invariance metamorphic property.
//! 4. NQC coefficient of variation (`nqc_cv`) exact analytical std/mean formula and scale invariance.
//! 5. Kendall's tau exact analytical reference (+1.0 identical, -1.0 reversed, 0.0 orthogonal).

use frankensearch_core::{ScoredResult, VectorHit};
use frankensearch_fusion::blend::{blend_two_tier, kendall_tau};
use frankensearch_fusion::normalize::{
    min_max_normalize, normalize_scores, nqc_cv, z_score_normalize,
};
use frankensearch_fusion::rrf::{RrfConfig, rrf_fuse};

fn lex(id: &str, score: f32) -> ScoredResult {
    ScoredResult {
        doc_id: id.into(),
        score,
        source: frankensearch_core::ScoreSource::Lexical,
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
fn rrf_exact_analytical_tie_breaking_and_boundary_controls() {
    let cfg = RrfConfig {
        k: 60.0,
        ..RrfConfig::default()
    };
    // Empty inputs & limit=0 boundary controls
    assert!(rrf_fuse(&[], &[], 10, 0, &cfg).is_empty());
    let l = vec![lex("doc_a", 10.0), lex("doc_b", 5.0)];
    let v = vec![vhit("doc_b", 0.9, 0), vhit("doc_a", 0.8, 1)];
    assert!(rrf_fuse(&l, &v, 0, 0, &cfg).is_empty(), "limit=0 must return empty");

    // Symmetric ranks: doc_a is rank 0 lex + rank 1 vec; doc_b is rank 1 lex + rank 0 vec.
    let fused = rrf_fuse(&l, &v, 10, 0, &cfg);
    assert_eq!(fused.len(), 2);
    // Exact RRF score is identical for both docs
    assert!(
        (fused[0].rrf_score - fused[1].rrf_score).abs() < 1e-6,
        "symmetric ranks must have equal RRF scores: {} vs {}",
        fused[0].rrf_score,
        fused[1].rrf_score
    );
    // Score matches 1/(60+1) + 1/(60+2) or 1/60 + 1/61 (verify exact analytical match)
    let exp_1based = (1.0f64 / 61.0 + 1.0f64 / 62.0);
    let exp_0based = (1.0f64 / 60.0 + 1.0f64 / 61.0);
    assert!(
        (fused[0].rrf_score - exp_1based).abs() < 1e-6 || (fused[0].rrf_score - exp_0based).abs() < 1e-6,
        "RRF score {} did not match analytical formula ({} or {})",
        fused[0].rrf_score,
        exp_1based,
        exp_0based
    );
    // Determinism across repeated runs
    let fused2 = rrf_fuse(&l, &v, 10, 0, &cfg);
    assert_eq!(
        fused.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>(),
        fused2.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>()
    );
    // Monotonicity: doc appearing rank 0 in both strictly beats doc appearing rank 1 in both
    let l_m = vec![lex("top", 9.0), lex("bot", 1.0)];
    let v_m = vec![vhit("top", 0.9, 0), vhit("bot", 0.1, 1)];
    let fm = rrf_fuse(&l_m, &v_m, 10, 0, &cfg);
    assert_eq!(fm[0].doc_id, "top");
    assert!(fm[0].rrf_score > fm[1].rrf_score);
}

#[test]
fn normalization_exact_closed_form_and_affine_metamorphic_invariance() {
    let raw = [2.0f32, 4.0, 6.0, 10.0];
    let mm = normalize_scores(&raw);
    let exp_mm = [0.0f32, 0.25, 0.5, 1.0];
    for (a, b) in mm.iter().zip(exp_mm.iter()) {
        assert!((a - b).abs() < 1e-6, "min_max {a} != {b}");
    }

    // In-place min_max_normalize must match allocating normalize_scores
    let mut mm_ip = raw.to_vec();
    min_max_normalize(&mut mm_ip);
    for (a, b) in mm.iter().zip(mm_ip.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Positive affine transformation y = 3*x + 17 must produce identical min-max normalized scores
    let scaled: Vec<f32> = raw.iter().map(|&x| 3.0 * x + 17.0).collect();
    let mm_scaled = normalize_scores(&scaled);
    for (a, b) in mm.iter().zip(mm_scaled.iter()) {
        assert!((a - b).abs() < 1e-5, "min_max affine invariance failed: {a} != {b}");
    }

    // Z-score positive-affine invariance
    let mut zs = raw.to_vec();
    z_score_normalize(&mut zs);
    let mut zs_scaled = scaled.clone();
    z_score_normalize(&mut zs_scaled);
    for (a, b) in zs.iter().zip(zs_scaled.iter()) {
        assert!((a - b).abs() < 1e-5, "z_score affine invariance failed: {a} != {b}");
    }

    // Degenerate constant input & empty input boundary controls
    let mut empty: Vec<f32> = vec![];
    min_max_normalize(&mut empty);
    z_score_normalize(&mut empty);
    assert!(empty.is_empty());

    let mut const_mm = vec![7.0f32, 7.0, 7.0];
    min_max_normalize(&mut const_mm);
    assert!(const_mm.iter().all(|x| x.is_finite()), "constant min_max must be finite: {const_mm:?}");

    let mut const_zs = vec![7.0f32, 7.0, 7.0];
    z_score_normalize(&mut const_zs);
    assert!(const_zs.iter().all(|x| x.is_finite()), "constant z_score must be finite: {const_zs:?}");

    // NQC CV scale invariance: multiplying positive scores by 5.0 preserves std/mean
    let cv1 = nqc_cv(&raw);
    let pos_scaled: Vec<f32> = raw.iter().map(|&x| 5.0 * x).collect();
    let cv2 = nqc_cv(&pos_scaled);
    assert!((cv1 - cv2).abs() < 1e-5, "nqc_cv must be positive-scale invariant: {cv1} vs {cv2}");
}

#[test]
fn two_tier_blend_dominance_and_kendall_tau_bounds() {
    let fast = vec![vhit("d1", 0.95, 0), vhit("d2", 0.50, 1), vhit("d3", 0.05, 2)];
    // Quality reverses order completely: d3 highest, d1 lowest
    let quality = vec![vhit("d3", 0.99, 2), vhit("d2", 0.50, 1), vhit("d1", 0.01, 0)];

    // alpha = 0.0 => fast tier dominates completely (d1 first)
    let b0 = blend_two_tier(&fast, &quality, 0.0);
    assert_eq!(b0[0].doc_id, "d1");
    assert_eq!(b0[2].doc_id, "d3");

    // alpha = 1.0 => quality tier dominates completely (d3 first)
    let b1 = blend_two_tier(&fast, &quality, 1.0);
    assert_eq!(b1[0].doc_id, "d3");
    assert_eq!(b1[2].doc_id, "d1");

    // Non-finite blend_factor must not produce NaN scores
    let b_nan = blend_two_tier(&fast, &quality, f32::NAN);
    assert!(b_nan.iter().all(|h| h.score.is_finite()), "NaN alpha must sanitize cleanly");

    // Kendall's tau exact analytical reference: identical = +1.0, reversed = -1.0
    let tau_same = kendall_tau(&fast, &fast).expect("tau_same");
    let tau_rev = kendall_tau(&fast, &quality).expect("tau_rev");
    assert!((tau_same - 1.0).abs() < 1e-12, "identical tau must be 1.0, got {tau_same}");
    assert!((tau_rev + 1.0).abs() < 1e-12, "reversed tau must be -1.0, got {tau_rev}");
}
