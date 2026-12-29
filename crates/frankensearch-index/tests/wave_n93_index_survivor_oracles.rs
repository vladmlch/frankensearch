//! Wave N.9.3 Frankensearch-Index Survivor & Metamorphic Oracles (W1 Round 9 fix).
//!
//! Uses only verified public APIs from `frankensearch_index`.
//! Finishes `VectorIndexWriter` before opening `VectorIndex` for `record_count` and
//! `search_top_k`, and treats `ScalarQuantizer::fit` as infallible.

use frankensearch_index::{
    dot_product_f32_f32, Quantization, ScalarQuantizer, VectorIndex, VectorIndexWriter,
};
use std::collections::HashMap;
use tempfile::TempDir;

fn ref_dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn ref_cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let dot = ref_dot_f64(a, b);
    let na = ref_dot_f64(a, a).sqrt();
    let nb = ref_dot_f64(b, b).sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

fn normalize_unit(v: &[f32]) -> Vec<f32> {
    let norm = ref_dot_f64(v, v).sqrt() as f32;
    assert!(norm > 0.0, "vector norm must be positive");
    v.iter().map(|&x| x / norm).collect()
}

#[test]
fn wave_n93_index_dot_product_and_scalar_quantizer_invariants() {
    let a = normalize_unit(&[1.0_f32, 2.0, -3.0, 4.0]);
    let b = normalize_unit(&[-2.0_f32, 1.5, 0.5, 3.0]);
    let c = normalize_unit(&[0.25_f32, -0.75, 2.5, -1.0]);

    // Symmetry and f64 analytical parity.
    let ab = dot_product_f32_f32(&a, &b).expect("dot a,b");
    let ba = dot_product_f32_f32(&b, &a).expect("dot b,a");
    let ref_ab = ref_dot_f64(&a, &b) as f32;
    assert!((ab - ba).abs() < 1e-6, "dot product must be symmetric");
    assert!((ab - ref_ab).abs() < 1e-5, "dot product mismatch: got={ab} exp={ref_ab}");

    // Unit self-dot equals 1.0.
    let aa = dot_product_f32_f32(&a, &a).expect("dot a,a");
    assert!((aa - 1.0).abs() < 1e-5, "unit vector self-dot must be ~1.0: got={aa}");

    // ScalarQuantizer::fit returns ScalarQuantizer directly (not Result).
    let refs: Vec<&[f32]> = vec![&a, &b, &c];
    let sq = ScalarQuantizer::fit(&refs);
    let max_err = sq.max_error_per_dim();
    assert_eq!(max_err.len(), 4);

    let qa = sq.quantize(&a);
    let dqa = sq.dequantize(&qa);
    for d in 0..4 {
        let err = (a[d] - dqa[d]).abs();
        assert!(
            err.is_finite() && err <= max_err[d] + 1e-5,
            "dim {d} error {err} exceeded bound {}",
            max_err[d]
        );
    }
    let cos_q = sq.cosine_similarity_quantized(&qa, &b);
    let cos_ref = ref_cosine_f64(&a, &b) as f32;
    let bound = sq.cosine_error_bound();
    assert!(
        cos_q.is_finite() && (cos_q - cos_ref).abs() <= bound + 0.05,
        "quantized cosine {cos_q} drifted from ref {cos_ref} (bound={bound})"
    );
}

#[test]
fn wave_n93_index_fsvi_finish_open_record_count_and_topk_oracle() {
    let tmp = TempDir::new().expect("tempdir");
    let path = tmp.path().join("wave_n93_oracle.fsvi");

    let mut oracle: HashMap<String, Vec<f32>> = HashMap::new();
    let docs = [
        ("doc-1", normalize_unit(&[1.0_f32, 0.0, 0.0, 0.0])),
        ("doc-2", normalize_unit(&[0.0_f32, 1.0, 0.0, 0.0])),
        ("doc-3", normalize_unit(&[0.0_f32, 0.0, 1.0, 0.0])),
        ("doc-4", normalize_unit(&[0.7_f32, 0.7, 0.0, 0.0])),
    ];

    // Write via VectorIndexWriter and finish before opening VectorIndex for reads.
    {
        let mut writer = VectorIndex::create_with_revision(
            &path,
            "wave-n93-model",
            "rev-1",
            4,
            Quantization::F32,
        )
        .expect("create FSVI writer");
        for (id, vec) in &docs {
            writer.write_record(id, vec).expect("write_record");
            oracle.insert((*id).to_string(), vec.clone());
        }
        writer.finish().expect("finish FSVI writer");
    }

    // Read-only open verifies persisted record_count and exact top-k ordering.
    {
        let index = VectorIndex::open_read_only(&path).expect("open_read_only");
        assert_eq!(index.record_count(), oracle.len());

        let query = normalize_unit(&[0.95_f32, 0.30, 0.0, 0.0]);
        let hits = index
            .search_top_k(&query, 4, None)
            .expect("search_top_k on VectorIndex");
        let mut expected: Vec<(String, f64)> = oracle
            .iter()
            .map(|(id, v)| (id.clone(), ref_dot_f64(v, &query)))
            .collect();
        expected.sort_by(|x, y| y.1.total_cmp(&x.1));
        assert_eq!(hits.len(), expected.len());
        for (hit, (exp_id, exp_score)) in hits.iter().zip(expected.iter()) {
            assert_eq!(&hit.doc_id, exp_id, "top-k rank mismatch");
            assert!(
                (f64::from(hit.score) - exp_score).abs() < 1e-5,
                "score mismatch for {exp_id}: got={} exp={exp_score}",
                hit.score
            );
        }

        // Top-1 exact orthogonal query.
        let top1 = index
            .search_top_k(&[0.0_f32, 0.0, 1.0, 0.0], 1, None)
            .expect("top-1 search");
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].doc_id, "doc-3");
        assert!((top1[0].score - 1.0).abs() < 1e-5);
    }

    // Mutable reopen: WAL append, append_batch (last-wins), soft_delete, reopen persistence.
    let doc5 = normalize_unit(&[0.0_f32, 0.0, 0.0, 1.0]);
    {
        let mut index = VectorIndex::open(&path).expect("open mutable VectorIndex");
        assert_eq!(index.record_count(), 4);
        index.append("doc-5", &doc5).expect("append");
        index
            .append_batch(&[
                ("doc-dup".to_string(), vec![1.0_f32, 0.0, 0.0, 0.0]),
                ("doc-dup".to_string(), vec![0.0_f32, 1.0, 0.0, 0.0]),
            ])
            .expect("append_batch");
        let deleted = index.soft_delete("doc-1").expect("soft_delete");
        assert!(deleted, "doc-1 must be soft-deleted");
    }

    {
        let index = VectorIndex::open(&path).expect("reopen after WAL mutations");
        let hits = index
            .search_top_k(&[0.0_f32, 1.0, 0.0, 0.0], 10, None)
            .expect("search after reopen");
        assert!(
            hits.iter().all(|h| h.doc_id != "doc-1"),
            "soft-deleted doc-1 must remain excluded after reopen"
        );
        let dup_hits: Vec<_> = hits.iter().filter(|h| h.doc_id == "doc-dup").collect();
        assert_eq!(dup_hits.len(), 1, "last-wins doc-dup must appear once");
        assert!(
            (dup_hits[0].score - 1.0).abs() < 1e-5,
            "last-wins doc-dup must match [0,1,0,0] with score ~1.0, got {}",
            dup_hits[0].score
        );
        let q4 = index
            .search_top_k(&[0.0_f32, 0.0, 0.0, 1.0], 1, None)
            .expect("search doc-5");
        assert_eq!(q4[0].doc_id, "doc-5");
        assert!((q4[0].score - 1.0).abs() < 1e-5);
    }
}

#[test]
fn wave_n93_index_empty_writer_and_corrupt_header_rejection() {
    let tmp = TempDir::new().expect("tempdir");
    let empty_path = tmp.path().join("empty.fsvi");
    {
        let writer = VectorIndex::create_with_revision(
            &empty_path,
            "wave-n93-empty",
            "rev-1",
            4,
            Quantization::F32,
        )
        .expect("create empty writer");
        writer.finish().expect("finish empty writer");
    }
    let idx = VectorIndex::open(&empty_path).expect("open empty index");
    assert_eq!(idx.record_count(), 0);
    let hits = idx
        .search_top_k(&[1.0_f32, 0.0, 0.0, 0.0], 5, None)
        .expect("search empty index");
    assert!(hits.is_empty());
    drop(idx);

    let mut raw = std::fs::read(&empty_path).expect("read empty fsvi");
    assert!(raw.len() > 24);
    raw[12] ^= 0xFF;
    let corrupt_path = tmp.path().join("corrupt.fsvi");
    std::fs::write(&corrupt_path, &raw).expect("write corrupt fsvi");
    assert!(
        VectorIndex::open(&corrupt_path).is_err(),
        "corrupted FSVI header must fail integrity check"
    );
}
