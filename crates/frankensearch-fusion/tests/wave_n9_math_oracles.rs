//! Wave N.9 Independent Mathematical Oracles & Property Tests (A5 + A15).
//!
//! Independently verifies RRF fusion, score normalization, two-tier blending,
//! Kendall's tau, and calibration monotonicity/bounds against analytical formulas
//! and metamorphic invariants (without reusing production helper logic).

use frankensearch_core::{ScoredResult, VectorHit};
use frankensearch_fusion::blend::{blend_two_tier, kendall_tau};
use frankensearch_fusion::calibration::{
    IsotonicRegression, PlattScaling, ScoreCalibrator, TemperatureScaling,
};
use frankensearch_fusion::normalize::{
    NormalizationMethod, min_max_normalize, normalize_scores_with_method, z_score_normalize,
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

fn vec_hit(id: &str, score: f32, idx: u32) -> VectorHit {
    VectorHit {
        index: idx,
        score,
        doc_id: id.into(),
    }
}

#[test]
fn rrf_matches_analytical_formula_and_monotonicity() {
    let cfg = RrfConfig {
        k: 60.0,
        ..RrfConfig::default()
    };
    let lexical = vec![lex("d1", 10.0), lex("d2", 8.0), lex("d3", 5.0)];
    let semantic = vec![vec_hit("d2", 0.95, 0), vec_hit("d1", 0.80, 1), vec_hit("d4", 0.70, 2)];

    let fused = rrf_fuse(&lexical, &semantic, 10, 0, &cfg);
    assert_eq!(fused.len(), 4);

    // Analytical RRF: d1 = 1/61 + 1/62, d2 = 1/62 + 1/61, d3 = 1/63, d4 = 1/63.
    let expected_top = 1.0_f64 / 61.0 + 1.0_f64 / 62.0;
    let expected_single = 1.0_f64 / 63.0;

    for hit in &fused {
        match hit.doc_id.as_str() {
            "d1" | "d2" => assert!(
                (hit.rrf_score - expected_top).abs() < 1e-6,
                "doc {} expected {} got {}",
                hit.doc_id,
                expected_top,
                hit.rrf_score
            ),
            "d3" | "d4" => assert!(
                (hit.rrf_score - expected_single).abs() < 1e-6,
                "doc {} expected {} got {}",
                hit.doc_id,
                expected_single,
                hit.rrf_score
            ),
            other => panic!("unexpected doc_id {other}"),
        }
    }

    // Strict non-increasing sort invariant.
    for w in fused.windows(2) {
        assert!(w[0].rrf_score >= w[1].rrf_score);
    }
    // Top-2 must be {d1, d2} strictly above {d3, d4}.
    assert!(fused[1].rrf_score > fused[2].rrf_score);
}

#[test]
fn rrf_empty_inputs_and_offset_limit_contract() {
    let cfg = RrfConfig::default();
    assert!(rrf_fuse(&[], &[], 10, 0, &cfg).is_empty());

    let lexical = vec![lex("a", 5.0), lex("b", 4.0), lex("c", 3.0), lex("d", 2.0)];
    let full = rrf_fuse(&lexical, &[], 10, 0, &cfg);
    assert_eq!(full.len(), 4);

    let page = rrf_fuse(&lexical, &[], 2, 1, &cfg);
    assert_eq!(page.len(), 2);
    assert_eq!(page[0].doc_id, full[1].doc_id);
    assert_eq!(page[1].doc_id, full[2].doc_id);

    // Offset past end returns empty without panic.
    assert!(rrf_fuse(&lexical, &[], 5, 10, &cfg).is_empty());
}

#[test]
fn rrf_metamorphic_improving_rank_never_decreases_score() {
    let cfg = RrfConfig {
        k: 60.0,
        ..RrfConfig::default()
    };
    let lex_a = vec![lex("x", 10.0), lex("y", 5.0), lex("z", 1.0)];
    let sem_a = vec![vec_hit("x", 0.9, 0), vec_hit("y", 0.8, 1), vec_hit("z", 0.7, 2)];
    let fused_a = rrf_fuse(&lex_a, &sem_a, 10, 0, &cfg);
    let score_z_a = fused_a.iter().find(|h| h.doc_id == "z").unwrap().rrf_score;

    // Promote z to rank 0 in semantic.
    let sem_b = vec![vec_hit("z", 0.99, 2), vec_hit("x", 0.9, 0), vec_hit("y", 0.8, 1)];
    let fused_b = rrf_fuse(&lex_a, &sem_b, 10, 0, &cfg);
    let score_z_b = fused_b.iter().find(|h| h.doc_id == "z").unwrap().rrf_score;
    assert!(score_z_b > score_z_a);
}

#[test]
fn minmax_normalization_exact_affine_and_nonfinite_safety() {
    let mut vals = vec![-10.0_f32, 0.0, 10.0, 30.0];
    min_max_normalize(&mut vals);
    let expected = [0.0_f32, 0.25, 0.5, 1.0];
    for (a, b) in vals.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-6, "got {a}, expected {b}");
    }

    // Constant vector must produce finite bounded values in [0, 1].
    let mut constant = vec![42.0_f32; 5];
    min_max_normalize(&mut constant);
    assert!(constant.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

    // Non-finite values must never panic and must sanitize outputs.
    let mut dirty = vec![f32::NAN, 1.0, f32::INFINITY, -5.0, f32::NEG_INFINITY];
    min_max_normalize(&mut dirty);
    assert!(dirty.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
}

#[test]
fn zscore_and_method_normalization_properties() {
    let mut vals = vec![2.0_f32, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    z_score_normalize(&mut vals);
    assert!(vals.iter().all(|v| v.is_finite()));
    // Monotonic order preserved: first <= middle <= last.
    assert!(vals[0] <= vals[1] && vals[1] <= vals[7]);

    // Scale-and-shift invariance of min-max normalization on positive affine transforms.
    let base = vec![1.0_f32, 3.0, 7.0, 15.0];
    let transformed: Vec<f32> = base.iter().map(|x| 3.5 * x + 100.0).collect();
    let n1 = normalize_scores_with_method(&base, NormalizationMethod::MinMax);
    let n2 = normalize_scores_with_method(&transformed, NormalizationMethod::MinMax);
    for (a, b) in n1.iter().zip(n2.iter()) {
        assert!((a - b).abs() < 1e-5, "affine invariance violated: {a} vs {b}");
    }
}

#[test]
fn two_tier_blend_endpoints_and_kendall_tau_identities() {
    let fast = vec![
        vec_hit("d1", 1.0, 0),
        vec_hit("d2", 0.5, 1),
        vec_hit("d3", 0.0, 2),
    ];
    let quality = vec![
        vec_hit("d3", 1.0, 2),
        vec_hit("d2", 0.5, 1),
        vec_hit("d1", 0.0, 0),
    ];

    // alpha = 0.0 => pure fast ordering (d1 > d2 > d3)
    let pure_fast = blend_two_tier(&fast, &quality, 0.0);
    assert_eq!(pure_fast[0].doc_id, "d1");
    assert_eq!(pure_fast[2].doc_id, "d3");

    // alpha = 1.0 => pure quality ordering (d3 > d2 > d1)
    let pure_quality = blend_two_tier(&fast, &quality, 1.0);
    assert_eq!(pure_quality[0].doc_id, "d3");
    assert_eq!(pure_quality[2].doc_id, "d1");

    // Kendall tau of identical rankings is +1.0; exact reversal is -1.0.
    let tau_same = kendall_tau(&fast, &fast).expect("tau defined");
    let tau_rev = kendall_tau(&fast, &quality).expect("tau defined");
    assert!((tau_same - 1.0).abs() < 1e-9, "got {tau_same}");
    assert!((tau_rev + 1.0).abs() < 1e-9, "got {tau_rev}");
}

#[test]
fn calibrators_enforce_probability_bounds_and_monotonicity() {
    let platt = PlattScaling::new(2.0, -0.5);
    let temp = TemperatureScaling::new(1.5);
    let iso = IsotonicRegression::new(vec![0.0, 0.5, 1.0], vec![0.1, 0.6, 0.95]);

    let grid = [-10.0_f64, -1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 5.0];
    for cal in [&platt as &dyn ScoreCalibrator, &temp, &iso] {
        let mut prev = -1.0_f64;
        for &x in &grid {
            let y = cal.calibrate(x);
            assert!(y.is_finite() && (0.0..=1.0).contains(&y), "{}({x}) = {y}", cal.name());
            assert!(y + 1e-6 >= prev, "{} non-monotonic at {x}: {prev} -> {y}", cal.name());
            prev = y;
        }
        // NaN input must never panic and must return a bounded finite value.
        let nan_out = cal.calibrate(f64::NAN);
        assert!(nan_out.is_finite() && (0.0..=1.0).contains(&nan_out));
    }
}
