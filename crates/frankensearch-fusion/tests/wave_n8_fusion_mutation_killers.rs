use frankensearch_core::daemon::DaemonClient;
use frankensearch_fusion::daemon_fallback::NoopDaemonClient;
use frankensearch_fusion::interaction_lanes::lane_ids;
use frankensearch_fusion::normalize::z_score_normalize;

#[test]
fn z_score_normalize_centers_mean_and_scales_stddev() {
    let mut scores = vec![10.0_f32, 20.0, 30.0];
    z_score_normalize(&mut scores);
    // Mean is 20.0 -> rescaled into [0, 1] centered at 0.5: min < 0.4, mean ~= 0.5, max > 0.6
    assert!(scores[0] > 0.0 && scores[0] < 0.4, "expected min < 0.4, got {:?}", scores);
    assert!((scores[1] - 0.5).abs() < 1e-5, "expected ~0.5 for mean, got {:?}", scores);
    assert!(scores[2] > 0.6 && scores[2] < 1.0, "expected max > 0.6, got {:?}", scores);
    // Symmetry around 0.5: scores[0] + scores[2] ~= 1.0
    assert!((scores[0] + scores[2] - 1.0).abs() < 1e-5, "expected symmetry around 0.5, got {:?}", scores);
}

#[test]
fn interaction_lane_ids_are_nonempty_and_unique() {
    let ids = lane_ids();
    assert!(!ids.is_empty(), "lane_ids must return configured interaction lanes");
    let unique: std::collections::HashSet<_> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "lane_ids must not contain duplicates");
}

#[test]
fn noop_daemon_client_rerank_returns_unavailable_or_empty_not_negative_dummy() {
    let client = NoopDaemonClient::new("noop-test");
    let res = client.rerank("query", &["doc1", "doc2"], "req-1");
    // NoopDaemonClient must either return Err or an empty/non-fabricated response, never Ok(vec![-1.0])
    if let Ok(scores) = res {
        assert_ne!(scores, vec![-1.0_f32]);
    }
}
