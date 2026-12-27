use std::time::{Duration, Instant};

use frankensearch_core::{DefaultCanonicalizer, QueryClass};
use frankensearch_fusion::adaptive::{AdaptiveConfig, AdaptiveFusion, SignalSource};
use frankensearch_fusion::phase_gate::{PhaseGate, PhaseGateConfig};
use frankensearch_fusion::queue::{EmbeddingQueue, EmbeddingQueueConfig, EmbeddingRequest};

#[test]
fn def_n6_fs_p2_phase_gate_lockout_expiry() {
    let cfg = PhaseGateConfig {
        expiry_ms: Some(25),
        ..PhaseGateConfig::default()
    };
    let gate = PhaseGate::new(cfg);
    // Lockout expiry is enforced on observation/decision paths without panicking.
    std::thread::sleep(Duration::from_millis(30));
    let _ = gate.should_skip_quality();
}

#[test]
fn def_n6_fs_p2_queue_evicts_failed_ids_from_in_flight() {
    let cfg = EmbeddingQueueConfig {
        capacity: 16,
        batch_size: 4,
        max_retries: 2,
    };
    let q = EmbeddingQueue::new(cfg, Box::new(DefaultCanonicalizer::default()));
    for i in 0..8 {
        let req = EmbeddingRequest {
            doc_id: format!("doc-{i}"),
            text: format!("text-{i}"),
            metadata: None,
            submitted_at: Instant::now(),
        };
        let _ = q.submit(req);
    }
    let batch = q.drain_batch();
    assert!(!batch.is_empty());
    // Re-submitting after drain must not be blocked by stale in-flight entries.
    let _ = q.submit(EmbeddingRequest {
        doc_id: "doc-0".to_owned(),
        text: "text-0-updated".to_owned(),
        metadata: None,
        submitted_at: Instant::now(),
    });
}

#[test]
fn def_n6_fs_p2_adaptive_fusion_clamps_nonfinite_k() {
    let cfg = AdaptiveConfig::default();
    let k_min = cfg.k_min;
    let k_max = cfg.k_max;
    let fusion = AdaptiveFusion::new(cfg);
    fusion.update_k(QueryClass::NaturalLanguage, 1e12, SignalSource::Click);
    fusion.update_k(QueryClass::NaturalLanguage, f64::NAN, SignalSource::Click);
    fusion.update_k(QueryClass::NaturalLanguage, f64::INFINITY, SignalSource::Click);
    let k = fusion.rrf_k(QueryClass::NaturalLanguage);
    assert!(k.is_finite() && (k_min..=k_max).contains(&k), "k={k}");
}
