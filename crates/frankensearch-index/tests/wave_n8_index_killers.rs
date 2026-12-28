//! Permanent Wave N.8 behavioral regression tests for `frankensearch-index`.
//!
//! Locks down:
//! - `M8-SEM-FS-04`: `ScalarQuantizer::fit` all-non-finite dimension guard (no NaN/Inf mins or scales)
//! - `M8-SEM-FS-02`: FSVI header CRC32 integrity verification rejects corrupted header bytes
//! - `M8-SEM-FS-03`: WAL batch dedup preserves last-wins semantics for repeated `doc_id`
//! - `M8-d62d444b1308`: `InMemoryVectorIndex::iter_doc_ids` returns exact inserted doc IDs in order

use frankensearch_index::{InMemoryVectorIndex, ScalarQuantizer, VectorIndex};

#[test]
fn scalar_quantizer_fit_guards_all_non_finite_dimensions() {
    // Dimension 0 is all non-finite (NaN / +Inf / -Inf); Dimension 1 is finite [-1.0, 3.0].
    let v1 = [f32::NAN, -1.0_f32];
    let v2 = [f32::INFINITY, 1.0_f32];
    let v3 = [f32::NEG_INFINITY, 3.0_f32];
    let refs: Vec<&[f32]> = vec![&v1, &v2, &v3];

    let q = ScalarQuantizer::fit(&refs);
    // Kills M8-SEM-FS-04: all-non-finite dimension must clamp to finite min=0.0 and scale=0.0
    assert!(q.mins()[0].is_finite(), "dim 0 min must be finite: {}", q.mins()[0]);
    assert!(q.scales()[0].is_finite(), "dim 0 scale must be finite: {}", q.scales()[0]);
    assert_eq!(q.mins()[0], 0.0);
    assert_eq!(q.scales()[0], 0.0);

    // Finite dimension retains calibrated range
    assert!((q.mins()[1] - (-1.0)).abs() < 1e-6);
    assert!((q.scales()[1] - (4.0 / 255.0)).abs() < 1e-6);

    let encoded = q.quantize(&[0.5, 1.0]);
    let decoded = q.dequantize(&encoded);
    assert!(decoded[0].is_finite() && decoded[1].is_finite());
    assert!((decoded[1] - 1.0).abs() < 0.02);
}

#[test]
fn in_memory_vector_index_iter_doc_ids_returns_exact_live_ids() {
    let idx = InMemoryVectorIndex::from_vectors(
        vec![
            "doc-alpha".to_string(),
            "doc-beta".to_string(),
            "doc-gamma".to_string(),
        ],
        vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ],
        3,
    )
    .unwrap();

    // Kills M8-d62d444b1308 (iter_doc_ids FnValue -> empty iterator)
    let ids: Vec<&str> = idx.iter_doc_ids().collect();
    assert_eq!(ids, vec!["doc-alpha", "doc-beta", "doc-gamma"]);
}

#[test]
fn fsvi_wal_append_batch_last_wins_and_header_crc_rejects_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let idx_path = tmp.path().join("wave_n8_test.fsvi");

    let mut writer = VectorIndex::create(&idx_path, "test-model", 3).unwrap();
    writer.write_record("doc-base", &[1.0, 0.0, 0.0]).unwrap();
    writer.finish().unwrap();

    // 1. WAL batch dedup must be last-wins (kills M8-SEM-FS-03)
    let mut index = VectorIndex::open(&idx_path).unwrap();
    index
        .append_batch(&[
            ("doc-dup".to_string(), vec![1.0_f32, 0.0, 0.0]),
            ("doc-dup".to_string(), vec![0.0_f32, 1.0, 0.0]),
        ])
        .unwrap();

    let hits = index.search_top_k(&[0.0, 1.0, 0.0], 2, None).unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].doc_id, "doc-dup");
    assert!(
        hits[0].score > 0.9,
        "last-wins WAL vector [0,1,0] must match query [0,1,0], got score {}",
        hits[0].score
    );

    // 2. Corrupting an FSVI header byte must fail CRC32 validation (kills M8-SEM-FS-02)
    drop(index);
    let mut raw = std::fs::read(&idx_path).unwrap();
    assert!(raw.len() > 24);
    raw[12] ^= 0xFF;
    let corrupt_path = tmp.path().join("wave_n8_corrupt.fsvi");
    std::fs::write(&corrupt_path, &raw).unwrap();
    assert!(
        VectorIndex::open(&corrupt_path).is_err(),
        "corrupted FSVI header must be rejected by CRC32 verification"
    );
}
