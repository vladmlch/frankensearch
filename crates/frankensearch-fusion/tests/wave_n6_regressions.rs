use std::thread;
use std::time::{Duration, Instant};
use frankensearch_core::{DefaultCanonicalizer, QueryClass};
use frankensearch_fusion::adaptive::{AdaptiveConfig, AdaptiveFusion, SignalSource};
use frankensearch_fusion::phase_gate::{PhaseGate, PhaseGateConfig, PhaseObservation};
use frankensearch_fusion::queue::{EmbeddingQueue, EmbeddingQueueConfig, EmbeddingRequest, JobOutcome};

#[test]
fn def_n6_fs_p2_phase_gate_lockout_expiry() {
    let mut cfg = PhaseGateConfig::default();
    cfg.expiry_ms = Some(25);
    cfg.alpha = 0.5;
    cfg.min_delta = 0.01;
    let mut gate = PhaseGate::new(cfg);

    let bad_obs = PhaseObservation {
        fast_score: 0.98,
        quality_score: 0.05,
        user_signal: Some(false),
    };
    for _ in 0..200 {
        gate.update(&bad_obs);
        if gate.should_skip_quality() {
            break;
        }
    }
    assert!(
        gate.should_skip_quality(),
        "PhaseGate must enter skip-quality lockout after strongly negative observations"
    );

    thread::sleep(Duration::from_millis(45));
    assert!(
        !gate.should_skip_quality(),
        "PhaseGate lockout must expire after expiry_ms elapses"
    );
}

#[test]
fn def_n6_fs_p2_queue_evicts_failed_ids_from_in_flight() {
    let cfg = EmbeddingQueueConfig {
        batch_size: 2,
        capacity: 2,
        max_retries: 2,
        ..EmbeddingQueueConfig::default()
    };
    let q = EmbeddingQueue::new(cfg, Box::new(DefaultCanonicalizer::default()));
    let r0 = q.submit(EmbeddingRequest {
        doc_id: "doc-0".to_string(),
        text: "text-0".to_string(),
        metadata: None,
        submitted_at: Instant::now(),
    }).unwrap();
    assert_eq!(r0, JobOutcome::Succeeded, "initial doc-0 submit must succeed");

    let batch = q.drain_batch();
    let job0 = batch.into_iter().find(|j| j.doc_id == "doc-0").expect("doc-0 must be drained");

    let mut last_outcome = JobOutcome::Retryable;
    let mut current_job = job0;
    for _ in 0..=4 {
        last_outcome = q.requeue(current_job);
        if last_outcome == JobOutcome::Failed {
            break;
        }
        let next = q.drain_batch();
        current_job = next.into_iter().find(|j| j.doc_id == "doc-0").expect("requeued doc-0 must drain");
    }
    assert_eq!(last_outcome, JobOutcome::Failed, "doc-0 must reach terminal Failed after max_retries");

    let resub = q.submit(EmbeddingRequest {
        doc_id: "doc-0".to_string(),
        text: "text-0-updated".to_string(),
        metadata: None,
        submitted_at: Instant::now(),
    }).unwrap();
    assert_eq!(resub, JobOutcome::Succeeded, "failed doc-0 must be evicted from in_flight and accept re-submit");
    let drained_again = q.drain_batch();
    assert!(
        drained_again.iter().any(|j| j.doc_id == "doc-0" && j.canonical_text.contains("text-0-updated")),
        "re-submitted doc-0 must be drained with updated text"
    );
}

#[test]
fn def_n6_fs_p2_adaptive_fusion_clamps_nonfinite_k() {
    let cfg = AdaptiveConfig::default();
    let k_min = cfg.k_min;
    let k_max = cfg.k_max;
    let af = AdaptiveFusion::new(cfg);

    let baseline = af.rrf_k(QueryClass::NaturalLanguage);
    assert!(baseline.is_finite() && (k_min..=k_max).contains(&baseline));

    for bad in [f64::NAN, 1e12, -1e12, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        af.update_k(QueryClass::NaturalLanguage, bad, SignalSource::NdcgEval);
        let k = af.rrf_k(QueryClass::NaturalLanguage);
        assert!(
            k.is_finite() && (k_min..=k_max).contains(&k),
            "after update_k({bad}), k={k} must stay finite within [{k_min}, {k_max}]"
        );
    }
}
