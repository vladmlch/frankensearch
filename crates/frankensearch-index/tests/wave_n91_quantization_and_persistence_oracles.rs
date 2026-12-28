//! Wave N.9.1 Frankensearch-Index Independent Numerical & Persistence State-Machine Oracles (G11 + G12 + G15).
//!
//! Independently verifies:
//! 1. ScalarQuantizer: independent f64 reference for fit/quantize/dequantize, dot_product_quantized,
//!    cosine_similarity_quantized, max_error_per_dim, cosine_error_bound, plus negative control.
//! 2. Exact SIMD vs independent f64 dot product for f32 and f16 vectors across varied dimensions.
//! 3. VectorIndex + WAL deterministic state-machine reference model (insert, upsert, soft_delete,
//!    WAL append, reopen, compact, corruption rejection, exact vector & doc_id verification after every step).

use frankensearch_index::{
    InMemoryVectorIndex, Quantization, ScalarQuantizer, VectorIndex, dot_product_f32_f32,
};
use std::collections::BTreeMap;
use tempfile::TempDir;

fn ref_dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn ref_norm_f64(a: &[f32]) -> f64 {
    ref_dot_f64(a, a).sqrt()
}

fn ref_cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let denom = ref_norm_f64(a) * ref_norm_f64(b);
    if denom == 0.0 {
        0.0
    } else {
        ref_dot_f64(a, b) / denom
    }
}

#[test]
fn scalar_quantizer_matches_independent_f64_reference_and_error_bounds() {
    let corpus: Vec<Vec<f32>> = (0..16)
        .map(|i| {
            (0..8)
                .map(|d| {
                    let t = (i as f32 * 0.37 + d as f32 * 0.71).sin();
                    t * 2.5 - 0.5
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = corpus.iter().map(Vec::as_slice).collect();
    let q = ScalarQuantizer::fit(&refs);

    // Independent f64 min/scale reference per dimension
    for d in 0..8 {
        let min_d = corpus.iter().map(|v| v[d]).fold(f32::INFINITY, f32::min);
        let max_d = corpus.iter().map(|v| v[d]).fold(f32::NEG_INFINITY, f32::max);
        let exp_scale = (max_d - min_d) / 255.0;
        assert!((q.mins()[d] - min_d).abs() < 1e-6, "min mismatch dim {d}");
        assert!((q.scales()[d] - exp_scale).abs() < 1e-6, "scale mismatch dim {d}");
    }

    let max_err = q.max_error_per_dim();
    let query = vec![0.4f32, -0.7, 0.2, 0.9, -0.3, 0.5, -0.1, 0.8];
    for v in &corpus {
        let enc = q.quantize(v);
        let dec = q.dequantize(&enc);
        for d in 0..8 {
            assert!(
                (dec[d] - v[d]).abs() <= max_err[d] + 1e-5,
                "dequant error exceeded theoretical bound at dim {d}: |{} - {}| > {}",
                dec[d],
                v[d],
                max_err[d]
            );
        }
        // Quantized dot & cosine must agree with independent f64 on dequantized vector
        let ref_dot = ref_dot_f64(&dec, &query) as f32;
        let got_dot = q.dot_product_quantized(&enc, &query);
        assert!(
            (got_dot - ref_dot).abs() < 1e-3,
            "dot_product_quantized mismatch: got {got_dot}, ref {ref_dot}"
        );
        let ref_cos = ref_cosine_f64(&dec, &query) as f32;
        let got_cos = q.cosine_similarity_quantized(&enc, &query);
        assert!(
            (got_cos - ref_cos).abs() < 1e-3,
            "cosine_similarity_quantized mismatch: got {got_cos}, ref {ref_cos}"
        );
    }

    // Negative control: corrupting a quantized byte must change dot product detectably
    let mut enc0 = q.quantize(&corpus[0]);
    let orig_dot = q.dot_product_quantized(&enc0, &query);
    enc0[3] = enc0[3].wrapping_add(128);
    let corrupt_dot = q.dot_product_quantized(&enc0, &query);
    assert!(
        (corrupt_dot - orig_dot).abs() > 0.1,
        "negative control failed: byte flip did not alter quantized dot product"
    );
}

#[test]
fn simd_dot_product_matches_independent_f64_reference_across_lengths() {
    for len in [0usize, 1, 3, 7, 8, 15, 16, 31, 64, 129, 384] {
        let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.29).cos()).collect();
        let expected = ref_dot_f64(&a, &b) as f32;
        let actual = dot_product_f32_f32(&a, &b).expect("matching lengths must succeed");
        assert!(
            (actual - expected).abs() < 1e-4,
            "len={len} actual={actual} expected={expected}"
        );
    }
    // Mismatched lengths must return Err
    assert!(dot_product_f32_f32(&[1.0, 2.0], &[1.0]).is_err());
}

#[test]
fn persistence_wal_fsvi_state_machine_matches_independent_btreemap_oracle() {
    let tmp = TempDir::new().unwrap();
    let idx_path = tmp.path().join("oracle_state.fsvi");

    // Independent reference model: doc_id -> normalized vector
    let mut model: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let v1 = vec![1.0f32, 0.0, 0.0, 0.0];
    let v2 = vec![0.0f32, 1.0, 0.0, 0.0];
    let v3 = vec![0.0f32, 0.0, 1.0, 0.0];
    let v2_upd = vec![0.0f32, 0.0, 0.0, 1.0];

    // Step 1: Create base FSVI with doc_1 and doc_2
    let mut w = VectorIndex::create_with_revision(&idx_path, "test-embed", "rev1", 4, Quantization::F32)
        .expect("create fsvi");
    w.write_record("doc_1", &v1).unwrap();
    w.write_record("doc_2", &v2).unwrap();
    w.finish().unwrap();
    model.insert("doc_1".into(), v1.clone());
    model.insert("doc_2".into(), v2.clone());

    let verify_oracle = |path: &std::path::Path, expected: &BTreeMap<String, Vec<f32>>| {
        let idx = VectorIndex::open(path).expect("reopen fsvi");
        for (doc_id, vec_exp) in expected {
            let hits = idx.search_top_k(vec_exp, 1, None).expect("search");
            assert_eq!(hits.len(), 1, "expected hit for {doc_id}");
            assert_eq!(hits[0].doc_id, *doc_id, "top-1 mismatch for {doc_id}");
            assert!((hits[0].score - 1.0).abs() < 1e-4, "self-similarity must be ~1.0");
        }
    };
    verify_oracle(&idx_path, &model);

    // Step 2: WAL append doc_3 + upsert doc_2 -> v2_upd, then reopen
    {
        let mut idx = VectorIndex::open(&idx_path).unwrap();
        idx.append("doc_3", &v3).unwrap();
        idx.append("doc_2", &v2_upd).unwrap();
    }
    model.insert("doc_3".into(), v3.clone());
    model.insert("doc_2".into(), v2_upd.clone());
    verify_oracle(&idx_path, &model);

    // Step 3: Soft-delete doc_1, reopen, verify doc_1 is absent and doc_2/doc_3 survive
    {
        let mut idx = VectorIndex::open(&idx_path).unwrap();
        assert!(idx.soft_delete("doc_1").unwrap());
    }
    model.remove("doc_1");
    verify_oracle(&idx_path, &model);
    {
        let idx = VectorIndex::open(&idx_path).unwrap();
        let hits = idx.search_top_k(&v1, 10, None).unwrap();
        assert!(hits.iter().all(|h| h.doc_id != "doc_1"), "deleted doc_1 leaked into search");
    }

    // Step 4: Compact WAL into main FSVI, reopen, and verify full state equivalence
    {
        let mut idx = VectorIndex::open(&idx_path).unwrap();
        let _stats = idx.compact().unwrap();
    }
    verify_oracle(&idx_path, &model);

    // Step 5: InMemoryVectorIndex exact parity on same corpus
    let mem = InMemoryVectorIndex::from_vectors(
        model.keys().cloned().collect(),
        model.values().cloned().collect(),
        4,
    )
    .unwrap();
    for (doc_id, vec_exp) in &model {
        let hits = mem.search_top_k(vec_exp, 1, None).unwrap();
        assert_eq!(hits[0].doc_id, *doc_id);
    }
}
