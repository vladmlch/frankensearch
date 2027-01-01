//! Wave N.9.5 WP-FS-03: RRF Fusion & Normalization Metamorphic Oracles.
use frankensearch_core::{ScoreSource, ScoredResult, VectorHit};
use frankensearch_fusion::normalize::{min_max_normalize, normalize_scores};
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

fn sem(id: &str, score: f32, idx: u32) -> VectorHit {
    VectorHit { index: idx, score, doc_id: id.into() }
}

#[test]
fn wp_fs_03_rrf_fuse_determinism_and_dual_signal_dominance() {
    let lexical = vec![lex("doc-b", 9.0), lex("doc-a", 8.0), lex("doc-c", 4.0)];
    let semantic = vec![sem("doc-a", 0.95, 0), sem("doc-c", 0.80, 1)];
    let cfg = RrfConfig::default();
    let fused1 = rrf_fuse(&lexical, &semantic, 3, 0, &cfg);
    let fused2 = rrf_fuse(&lexical, &semantic, 3, 0, &cfg);
    assert_eq!(fused1.len(), 3);
    assert_eq!(fused1[0].doc_id, "doc-a");
    for (x, y) in fused1.iter().zip(fused2.iter()) {
        assert_eq!(x.doc_id, y.doc_id);
        assert!((x.rrf_score - y.rrf_score).abs() < 1e-12);
    }
}

#[test]
fn wp_fs_03_min_max_normalize_affine_invariance_and_bounds() {
    let mut n1 = [2.0_f32, 6.0, 10.0];
    let mut n2 = [2.0_f32 * 3.0 + 5.0, 6.0 * 3.0 + 5.0, 10.0 * 3.0 + 5.0];
    min_max_normalize(&mut n1);
    min_max_normalize(&mut n2);
    for (a, b) in n1.iter().zip(n2.iter()) {
        assert!((a - b).abs() < 1e-5);
        assert!(*a >= 0.0 && *a <= 1.0);
    }
    let flat = normalize_scores(&[5.0_f32, 5.0, 5.0]);
    assert!(flat.iter().all(|v| v.is_finite()));
}
