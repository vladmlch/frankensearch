use frankensearch_core::{ScoreSource, ScoredResult, VectorHit};
use frankensearch_fusion::{
    PhaseGate, PhaseGateConfig, PhaseObservation, RrfConfig, blend_two_tier, rrf_fuse,
};
use std::collections::{HashMap, HashSet};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32_01(&mut self) -> f32 {
        ((self.next() & 0x00FF_FFFF) as f32) / 16_777_216.0
    }
}

#[test]
fn wave_n7_a7_a24_rrf_differential_oracle_20k() {
    let mut rng = Rng(0xA700_BEEF_9999_1111);
    let cfg = RrfConfig {
        k: 60.0,
        ..Default::default()
    };

    for q in 0..20_000usize {
        let lex_n = (rng.next() % 20) as usize;
        let sem_n = (rng.next() % 20) as usize;
        let limit = ((rng.next() % 18) + 1) as usize;

        let mut lex = Vec::with_capacity(lex_n);
        let mut seen_lex = HashSet::new();
        for r in 0..lex_n {
            let id = format!("doc_{:03}", rng.next() % 32);
            if seen_lex.insert(id.clone()) {
                lex.push(ScoredResult {
                    doc_id: id.into(),
                    score: 100.0 - (r as f32),
                    source: ScoreSource::Lexical,
                    index: None,
                    fast_score: None,
                    quality_score: None,
                    lexical_score: Some(100.0 - (r as f32)),
                    rerank_score: None,
                    explanation: None,
                    metadata: None,
                });
            }
        }

        let mut sem = Vec::with_capacity(sem_n);
        let mut seen_sem = HashSet::new();
        for r in 0..sem_n {
            let id = format!("doc_{:03}", rng.next() % 32);
            if seen_sem.insert(id.clone()) {
                sem.push(VectorHit {
                    index: r as u32,
                    score: 1.0 - (r as f32) * 0.02,
                    doc_id: id.into(),
                });
            }
        }

        let mut oracle: HashMap<String, f64> = HashMap::new();
        for (rank, item) in lex.iter().enumerate() {
            *oracle.entry(item.doc_id.to_string()).or_insert(0.0) += 1.0 / (60.0 + (rank as f64) + 1.0);
        }
        for (rank, item) in sem.iter().enumerate() {
            *oracle.entry(item.doc_id.to_string()).or_insert(0.0) += 1.0 / (60.0 + (rank as f64) + 1.0);
        }

        let fused = rrf_fuse(&lex, &sem, limit, 0, &cfg);
        assert!(fused.len() <= limit);
        assert_eq!(fused.len(), oracle.len().min(limit));

        let mut prev_score = f64::INFINITY;
        let mut seen_out = HashSet::new();
        for hit in &fused {
            let id_s = hit.doc_id.to_string();
            assert!(seen_out.insert(id_s.clone()), "duplicate doc_id at q={q}");
            let s = hit.rrf_score;
            assert!(s.is_finite() && s > 0.0, "invalid rrf_score={s} at q={q}");
            assert!(s <= prev_score + 1e-12, "non-monotonic RRF at q={q}");
            prev_score = s;
            let expected = oracle[&id_s];
            assert!((s - expected).abs() < 1e-9, "RRF oracle mismatch at q={q}: got={s} exp={expected}");
        }

        // Metamorphic determinism: identical call yields identical doc_id order and scores
        if q < 1_000 {
            let fused2 = rrf_fuse(&lex, &sem, limit, 0, &cfg);
            assert_eq!(fused.len(), fused2.len());
            for (a, b) in fused.iter().zip(fused2.iter()) {
                assert_eq!(a.doc_id, b.doc_id);
                assert!((a.rrf_score - b.rrf_score).abs() < 1e-12);
            }
        }
    }
    eprintln!("WAVE_N7_A7_A24_RRF_ORACLE_PASS queries=20000");
}

#[test]
fn wave_n7_a24_weighted_blend_oracle_30k() {
    let mut rng = Rng(0xA24B_1E4D_7777_3333);
    for case in 0..30_000usize {
        let n = ((rng.next() % 12) + 1) as usize;
        let alpha = rng.f32_01();
        let mut fast = Vec::with_capacity(n);
        let mut quality = Vec::with_capacity(n);
        for i in 0..n {
            let id = format!("d_{i:02}");
            let fs = rng.f32_01() * 2.0 - 0.5;
            let qs = rng.f32_01() * 2.0 - 0.5;
            fast.push(VectorHit { index: i as u32, score: fs, doc_id: id.clone().into() });
            quality.push(VectorHit { index: i as u32, score: qs, doc_id: id.into() });
        }
        let blended = blend_two_tier(&fast, &quality, alpha);
        assert_eq!(blended.len(), n, "blend cardinality mismatch at case={case}");
        let mut prev = f32::INFINITY;
        for h in &blended {
            assert!(h.score.is_finite(), "non-finite blended score at case={case}");
            assert!(h.score <= prev + 1e-5, "non-monotonic blend at case={case}");
            prev = h.score;
        }
    }
        // Exact blend-factor dominance & weight calibration oracle (kills NC-04 clamp(0.0, 0.5) defect)
    let f_dom = vec![
        VectorHit { index: 0, score: 1.0, doc_id: "fast_win".into() },
        VectorHit { index: 1, score: 0.0, doc_id: "qual_win".into() },
    ];
    let q_dom = vec![
        VectorHit { index: 0, score: 0.0, doc_id: "fast_win".into() },
        VectorHit { index: 1, score: 1.0, doc_id: "qual_win".into() },
    ];
    let b1 = blend_two_tier(&f_dom, &q_dom, 1.0);
    assert_eq!(b1[0].doc_id.as_str(), "qual_win", "alpha=1.0 must follow quality");
    assert!((b1[0].score - 1.0).abs() < 1e-5, "alpha=1.0 top score must be 1.0, got {}", b1[0].score);
    let b0 = blend_two_tier(&f_dom, &q_dom, 0.0);
    assert_eq!(b0[0].doc_id.as_str(), "fast_win", "alpha=0.0 must follow fast");
    let b8 = blend_two_tier(&f_dom, &q_dom, 0.8);
    assert_eq!(b8[0].doc_id.as_str(), "qual_win", "alpha=0.8 must rank quality-dominant doc first");
    assert!((b8[0].score - 0.8).abs() < 1e-4, "alpha=0.8 expected ~0.8, got {}", b8[0].score);
    eprintln!("WAVE_N7_A24_BLEND_ORACLE_PASS cases=30000");
}

#[test]
fn wave_n7_a8_state_machine_10k_sequences() {
    let mut rng = Rng(0xA800_DEAD_BEEF_2026);
    let mut total_transitions = 0usize;

    for seq in 0..10_000usize {
        let mut gate = PhaseGate::new(PhaseGateConfig::default());
        let steps = ((rng.next() % 12) + 3) as usize;
        for _ in 0..steps {
            let obs = PhaseObservation {
                fast_score: rng.f32_01() as f64,
                quality_score: rng.f32_01() as f64,
                user_signal: match rng.next() % 3 {
                    0 => Some(true),
                    1 => Some(false),
                    _ => None,
                },
            };
            gate.update(&obs);
            let _ = gate.should_skip_quality();
            total_transitions += 1;
        }
        let _diag = gate.diagnostics();
        if seq % 5 == 0 { let _ = gate.reset(); assert!(!gate.should_skip_quality()); }
    }
    assert!(total_transitions >= 50_000);
    eprintln!("WAVE_N7_A8_STATE_MACHINE_PASS sequences=10000 transitions={total_transitions}");
}
