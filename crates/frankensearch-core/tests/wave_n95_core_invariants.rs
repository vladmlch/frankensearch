//! Wave N.9.5 WP-FS-01: Core Ranking Metrics & Bootstrap Determinism Oracles.
use frankensearch_core::metrics_eval::{bootstrap_compare, map_at_k, mrr, ndcg_at_k, recall_at_k};

#[test]
fn wp_fs_01_bootstrap_compare_seed_determinism_and_antisymmetry() {
    let a = [0.92, 0.85, 0.88, 0.79, 0.94, 0.81];
    let b = [0.42, 0.51, 0.38, 0.45, 0.49, 0.40];
    let r1 = bootstrap_compare(&a, &b, 0.95, 500, 42).expect("valid bootstrap");
    let r2 = bootstrap_compare(&a, &b, 0.95, 500, 42).expect("reproducible bootstrap");
    assert!((r1.mean_diff - r2.mean_diff).abs() < 1e-12);
    assert!((r1.ci_lower - r2.ci_lower).abs() < 1e-12);
    assert!((r1.ci_upper - r2.ci_upper).abs() < 1e-12);
    assert!(r1.ci_lower <= r1.mean_diff && r1.mean_diff <= r1.ci_upper);

    let rev = bootstrap_compare(&b, &a, 0.95, 500, 42).expect("reversed bootstrap");
    assert!((r1.mean_diff + rev.mean_diff).abs() < 1e-12);
    assert!(r1.mean_diff > 0.35);
}

#[test]
fn wp_fs_01_rank_metrics_exact_bounds_and_monotonicity() {
    let rel = ["d1", "d3"];
    let best = ["d1", "d3", "d2", "d4"];
    let worse = ["d2", "d4", "d1", "d3"];
    let ndcg_best = ndcg_at_k(&best, &rel, 4);
    let ndcg_worse = ndcg_at_k(&worse, &rel, 4);
    assert!((ndcg_best - 1.0).abs() < 1e-12);
    assert!(ndcg_worse > 0.0 && ndcg_worse < ndcg_best);
    assert!((mrr(&best, &rel) - 1.0).abs() < 1e-12);
    assert!((mrr(&worse, &rel) - (1.0 / 3.0)).abs() < 1e-12);
    assert!((recall_at_k(&best, &rel, 2) - 1.0).abs() < 1e-12);
    assert!((recall_at_k(&worse, &rel, 2) - 0.0).abs() < 1e-12);
    assert!(map_at_k(&best, &rel, 4) > map_at_k(&worse, &rel, 4));
}
