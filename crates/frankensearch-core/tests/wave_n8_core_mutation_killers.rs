//! Wave N.8 permanent mutation-killing behavioral test suite for frankensearch-core.

use frankensearch_core::daemon::apply_jitter;
use frankensearch_core::fingerprint::{DocumentFingerprint, DEFAULT_SEMANTIC_CHANGE_THRESHOLD};
use frankensearch_core::query_class::QueryClass;
use frankensearch_core::simd::scale_f32_in_place;
use std::time::Duration;

#[test]
fn n8_document_fingerprint_needs_reembedding_boundaries() {
    let a = DocumentFingerprint::compute("The quick brown fox jumps over the lazy dog in Rust.");
    let same = DocumentFingerprint::compute("The quick brown fox jumps over the lazy dog in Rust.");
    assert!(!a.needs_reembedding(&same, DEFAULT_SEMANTIC_CHANGE_THRESHOLD));

    let much_longer = DocumentFingerprint::compute(
        "The quick brown fox jumps over the lazy dog in Rust. Plus a substantial amount of completely new technical content describing inverted indexes, WAL durability, and RRF fusion."
    );
    assert!(
        a.needs_reembedding(&much_longer, DEFAULT_SEMANTIC_CHANGE_THRESHOLD),
        "length ratio > 20% must require re-embedding"
    );

    let different = DocumentFingerprint::compute("Completely unrelated quantum mechanics treatise 9876543210.");
    assert!(
        a.needs_reembedding(&different, DEFAULT_SEMANTIC_CHANGE_THRESHOLD),
        "semantically distinct text must require re-embedding"
    );
}

#[test]
fn n8_scale_f32_in_place_exact_with_simd_and_scalar_tail() {
    // 11 elements exercises both 8-lane AVX2 loop and 3-element scalar tail.
    let mut vals: Vec<f32> = (1..=11).map(|i| i as f32).collect();
    scale_f32_in_place(&mut vals, 2.5);
    for (idx, &v) in vals.iter().enumerate() {
        let expected = ((idx + 1) as f32) * 2.5;
        assert!(
            (v - expected).abs() < 1e-5,
            "index {idx}: expected {expected}, got {v}"
        );
    }
    let mut empty: Vec<f32> = Vec::new();
    scale_f32_in_place(&mut empty, 3.0);
    assert!(empty.is_empty());
}

#[test]
fn n8_query_class_ascii_identifier_vs_natural_language() {
    assert_eq!(QueryClass::classify("frankensearch_core::QueryClass"), QueryClass::Identifier);
    assert_eq!(QueryClass::classify("error_code_404"), QueryClass::Identifier);
    assert_ne!(QueryClass::classify("how does hybrid search rank documents"), QueryClass::Identifier);
}

#[test]
fn n8_apply_jitter_zero_and_bounded() {
    let base = Duration::from_millis(1000);
    assert_eq!(apply_jitter(base, 0.0), base);
    assert_eq!(apply_jitter(base, -0.5), base);
    let jittered = apply_jitter(base, 0.25);
    assert!(
        jittered >= Duration::from_millis(750) && jittered <= Duration::from_millis(1250),
        "jittered duration {jittered:?} out of [750ms, 1250ms]"
    );
}
