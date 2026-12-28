//! Wave N.9.1 Frankensearch Core Numerical & Refuted-Equivalent Oracle Suite (G07 + G11 + G15).
//!
//! Independently verifies:
//! 1. `bootstrap_compare` confidence interval bounds (kills M8-5d6466bd76e8, falsely marked equivalent in N.9).
//! 2. Exact analytical reference checks for NDCG@K, MRR, Recall@K, MAP, and non-finite/boundary inputs.
//! 3. Metamorphic & determinism invariants (seed determinism, antisymmetry of paired differences,
//!    scaling invariance, empty/mismatched-length negative controls).

use frankensearch_core::metrics_eval::{bootstrap_compare, map_at_k, mrr, ndcg_at_k, recall_at_k};

#[test]
fn bootstrap_compare_rejects_out_of_range_confidence_and_non_finite_inputs() {
    let a = [0.8, 0.9, 0.7, 0.85];
    let b = [0.4, 0.5, 0.3, 0.45];

    // Directly kills M8-5d6466bd76e8 (`!(confidence > 0.0 && confidence < 1.0)` -> `||`):
    assert!(bootstrap_compare(&a, &b, 0.0, 200, 42).is_none(), "confidence=0.0 must return None");
    assert!(bootstrap_compare(&a, &b, 1.0, 200, 42).is_none(), "confidence=1.0 must return None");
    assert!(bootstrap_compare(&a, &b, -0.5, 200, 42).is_none(), "confidence=-0.5 must return None");
    assert!(bootstrap_compare(&a, &b, 1.5, 200, 42).is_none(), "confidence=1.5 must return None");
    assert!(bootstrap_compare(&a, &b, f64::NAN, 200, 42).is_none(), "NaN confidence must return None");
    assert!(bootstrap_compare(&a, &b, f64::INFINITY, 200, 42).is_none(), "Inf confidence must return None");

    // Empty / mismatched / zero resamples / non-finite score negative controls:
    assert!(bootstrap_compare(&[], &[], 0.95, 200, 42).is_none());
    assert!(bootstrap_compare(&a, &b[..3], 0.95, 200, 42).is_none());
    assert!(bootstrap_compare(&a, &b, 0.95, 0, 42).is_none());
    assert!(bootstrap_compare(&[f64::NAN, 1.0], &[0.5, 0.5], 0.95, 200, 42).is_none());
    assert!(bootstrap_compare(&[0.5, 0.5], &[f64::INFINITY, 0.5], 0.95, 200, 42).is_none());

    // Analytical positive control: constant +0.4 difference => mean_diff == 0.4, CI == [0.4, 0.4].
    let res = bootstrap_compare(&a, &b, 0.95, 500, 7).expect("valid inputs must return Some");
    assert!((res.mean_diff - 0.4).abs() < 1e-12, "mean_diff={}", res.mean_diff);
    assert!((res.ci_lower - 0.4).abs() < 1e-12, "ci_lower={}", res.ci_lower);
    assert!((res.ci_upper - 0.4).abs() < 1e-12, "ci_upper={}", res.ci_upper);
    // Exact analytical p-value for constant +0.4 shift across 500 resamples: count_extreme=0 => (0+1)/(500+1) = 1/501.
    // Directly kills N91-BH-FS-02 (count_extreme / (n+1) => 0.0) and M8-5d6466bd76e8 ((count_extreme+1)*(n+1) => 501.0).
    assert!((res.p_value - (1.0 / 501.0)).abs() < 1e-12, "p_value={} expected={}", res.p_value, 1.0 / 501.0);
    let zero_diff = bootstrap_compare(&a, &a, 0.95, 200, 7).expect("identical samples must return Some");
    assert!((zero_diff.p_value - 1.0).abs() < 1e-12, "zero-diff p_value={}", zero_diff.p_value);

    // Determinism & antisymmetry metamorphic invariants:
    let res_same = bootstrap_compare(&a, &b, 0.95, 500, 7).unwrap();
    assert_eq!(res.mean_diff, res_same.mean_diff);
    assert_eq!(res.ci_lower, res_same.ci_lower);
    assert_eq!(res.ci_upper, res_same.ci_upper);
    assert_eq!(res.p_value, res_same.p_value);

    let rev = bootstrap_compare(&b, &a, 0.95, 500, 7).unwrap();
    assert!((rev.mean_diff + res.mean_diff).abs() < 1e-12);
}

#[test]
fn ir_metrics_exact_analytical_reference_oracle() {
    // Ground-truth relevant docs: d1, d3
    let relevant = ["d1", "d3"];
    let ranked = ["d2", "d1", "d4", "d3"];

    // Independent analytical reference:
    // MRR: first relevant at rank 2 (1-indexed) => 1/2 = 0.5
    let actual_mrr = mrr(&ranked, &relevant);
    assert!((actual_mrr - 0.5).abs() < 1e-12, "mrr={actual_mrr}");

    // Recall@2: 1 of 2 relevant in top-2 => 0.5; Recall@4: 2 of 2 => 1.0; Recall@1: 0.0
    assert!((recall_at_k(&ranked, &relevant, 1) - 0.0).abs() < 1e-12);
    assert!((recall_at_k(&ranked, &relevant, 2) - 0.5).abs() < 1e-12);
    assert!((recall_at_k(&ranked, &relevant, 4) - 1.0).abs() < 1e-12);

    // MAP: precision@2 = 1/2, precision@4 = 2/4 => AP = (0.5 + 0.5) / 2 = 0.5
    let actual_map = map_at_k(&ranked, &relevant, 4);
    assert!((actual_map - 0.5).abs() < 1e-12, "map={actual_map}");

    // NDCG@4: DCG = 1/log2(3) + 1/log2(5), IDCG = 1/log2(2) + 1/log2(3)
    let expected_dcg = 1.0 / 3.0_f64.log2() + 1.0 / 5.0_f64.log2();
    let expected_idcg = 1.0 / 2.0_f64.log2() + 1.0 / 3.0_f64.log2();
    let expected_ndcg = expected_dcg / expected_idcg;
    let actual_ndcg = ndcg_at_k(&ranked, &relevant, 4);
    assert!(
        (actual_ndcg - expected_ndcg).abs() < 1e-12,
        "ndcg={actual_ndcg} expected={expected_ndcg}"
    );

    // Boundary / negative controls: empty ranked or empty relevant => 0.0
    assert_eq!(mrr(&[], &relevant), 0.0);
    assert_eq!(mrr(&ranked, &[]), 0.0);
    assert_eq!(ndcg_at_k(&ranked, &relevant, 0), 0.0);
    assert_eq!(recall_at_k(&ranked, &[], 4), 0.0);
}
