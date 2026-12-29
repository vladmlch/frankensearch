//! Wave N.9.3 Frankensearch Core Survivor & Metamorphic Oracles (W4 / N93-A06-002).
//!
//! Uses only verified public APIs from `frankensearch_core::metrics_eval`.
//! Targets scoring, normalization, confidence-interval bounds, and rank-metric
//! monotonicity invariants with strict analytical references and negative controls.

use frankensearch_core::metrics_eval::{bootstrap_compare, map_at_k, mrr, ndcg_at_k, recall_at_k};

#[test]
fn wave_n93_core_bootstrap_compare_confidence_boundaries_and_non_finite() {
    let a = [0.9, 0.8, 0.85, 0.75, 0.95];
    let b = [0.4, 0.3, 0.35, 0.25, 0.45];

    // Negative controls: invalid confidence interval bounds and non-finite inputs.
    for bad_conf in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            bootstrap_compare(&a, &b, bad_conf, 250, 19).is_none(),
            "confidence={bad_conf} must be rejected"
        );
    }
    assert!(bootstrap_compare(&[], &[], 0.95, 250, 19).is_none());
    assert!(bootstrap_compare(&a, &b[..4], 0.95, 250, 19).is_none());
    assert!(bootstrap_compare(&a, &b, 0.95, 0, 19).is_none());
    assert!(bootstrap_compare(&[f64::NAN, 0.5], &[0.1, 0.2], 0.95, 250, 19).is_none());
    assert!(bootstrap_compare(&[0.5, 0.6], &[f64::INFINITY, 0.2], 0.95, 250, 19).is_none());

    // Analytical reference: constant delta +0.5 => mean_diff == ci_lower == ci_upper == 0.5.
    let res = bootstrap_compare(&a, &b, 0.95, 400, 19).expect("valid inputs must succeed");
    assert!((res.mean_diff - 0.5).abs() < 1e-12);
    assert!((res.ci_lower - 0.5).abs() < 1e-12);
    assert!((res.ci_upper - 0.5).abs() < 1e-12);
    assert!(res.p_value.is_finite() && (0.0..=1.0).contains(&res.p_value));

    // Metamorphic antisymmetry: swapping (a, b) negates mean_diff and swaps/negates CI.
    let rev = bootstrap_compare(&b, &a, 0.95, 400, 19).expect("reversed inputs must succeed");
    assert!((rev.mean_diff + res.mean_diff).abs() < 1e-12);
    assert!((rev.ci_lower + res.ci_upper).abs() < 1e-12);
    assert!((rev.ci_upper + res.ci_lower).abs() < 1e-12);

    // Seed determinism.
    let again = bootstrap_compare(&a, &b, 0.95, 400, 19).expect("deterministic replay");
    assert_eq!(res.mean_diff, again.mean_diff);
    assert_eq!(res.ci_lower, again.ci_lower);
    assert_eq!(res.ci_upper, again.ci_upper);
    assert_eq!(res.p_value, again.p_value);
}

#[test]
fn wave_n93_core_ir_metrics_monotonicity_and_exact_oracles() {
    let relevant = ["r1", "r2"];
    let best = ["r1", "r2", "x1", "x2"];
    let mid = ["x1", "r1", "x2", "r2"];
    let worst = ["x1", "x2", "r1", "r2"];

    // Exact analytical values for best ordering.
    assert!((mrr(&best, &relevant) - 1.0).abs() < 1e-12);
    assert!((map_at_k(&best, &relevant, best.len()) - 1.0).abs() < 1e-12);
    assert!((ndcg_at_k(&best, &relevant, 2) - 1.0).abs() < 1e-12);
    assert!((ndcg_at_k(&best, &relevant, 4) - 1.0).abs() < 1e-12);
    assert!((recall_at_k(&best, &relevant, 1) - 0.5).abs() < 1e-12);
    assert!((recall_at_k(&best, &relevant, 2) - 1.0).abs() < 1e-12);

    // Strict rank-degradation monotonicity: best > mid > worst.
    assert!(mrr(&best, &relevant) > mrr(&mid, &relevant));
    assert!(mrr(&mid, &relevant) > mrr(&worst, &relevant));
    assert!(map_at_k(&best, &relevant, best.len()) > map_at_k(&mid, &relevant, mid.len()));
    assert!(map_at_k(&mid, &relevant, mid.len()) > map_at_k(&worst, &relevant, worst.len()));
    assert!(ndcg_at_k(&best, &relevant, 4) > ndcg_at_k(&mid, &relevant, 4));
    assert!(ndcg_at_k(&mid, &relevant, 4) > ndcg_at_k(&worst, &relevant, 4));

    // Exact recall plateau & k=0 boundary.
    assert_eq!(recall_at_k(&mid, &relevant, 0), 0.0);
    assert_eq!(recall_at_k(&mid, &relevant, 1), 0.0);
    assert!((recall_at_k(&mid, &relevant, 2) - 0.5).abs() < 1e-12);
    assert!((recall_at_k(&mid, &relevant, 3) - 0.5).abs() < 1e-12);
    assert!((recall_at_k(&mid, &relevant, 4) - 1.0).abs() < 1e-12);

    // Empty negative controls.
    assert_eq!(mrr(&[], &relevant), 0.0);
    assert_eq!(mrr(&best, &[]), 0.0);
    assert_eq!(map_at_k(&[], &relevant, 10), 0.0);
    assert_eq!(map_at_k(&best, &[], 10), 0.0);
    assert_eq!(ndcg_at_k(&best, &relevant, 0), 0.0);
    assert_eq!(ndcg_at_k(&[], &relevant, 4), 0.0);
    assert_eq!(recall_at_k(&[], &relevant, 4), 0.0);
    assert_eq!(recall_at_k(&best, &[], 4), 0.0);
}
