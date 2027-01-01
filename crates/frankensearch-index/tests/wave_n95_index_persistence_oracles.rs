//! Wave N.9.5 WP-FS-02: Vector Index Persistence, Dot Product & Quantization Oracles.
use frankensearch_index::{dot_product_f32_f32, Quantization, ScalarQuantizer, VectorIndex};
use tempfile::TempDir;

#[test]
fn wp_fs_02_fsvi_roundtrip_and_topk_ordering() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().join("wp_fs_02.fsvi");
    let mut writer = VectorIndex::create_with_revision(
        &path,
        "wp-fs-02-embedder",
        "v1",
        4,
        Quantization::F32,
    )
    .expect("create fsvi");
    writer.write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0]).expect("w1");
    writer.write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0]).expect("w2");
    writer.write_record("doc-gamma", &[0.6, 0.8, 0.0, 0.0]).expect("w3");
    writer.finish().expect("finish");

    let index = VectorIndex::open(&path).expect("open");
    assert_eq!(index.record_count(), 3);
    assert_eq!(index.dimension(), 4);
    let hits = index.search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None).expect("search");
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].doc_id, "doc-alpha");
    assert_eq!(hits[1].doc_id, "doc-gamma");
    assert!(hits[0].score > hits[1].score);
}

#[test]
fn wp_fs_02_dot_product_and_scalar_quantizer_invariants() {
    let a = [0.25_f32, -0.5, 0.75, 1.0];
    let b = [1.0_f32, 0.5, -0.25, 0.5];
    let dot = dot_product_f32_f32(&a, &b).expect("dot");
    let expected = 0.25 * 1.0 + (-0.5) * 0.5 + 0.75 * (-0.25) + 1.0 * 0.5;
    assert!((dot - expected).abs() < 1e-6);

    let samples: Vec<&[f32]> = vec![&a, &b];
    let sq = ScalarQuantizer::fit(&samples);
    let q = sq.quantize(&a);
    let recon = sq.dequantize(&q);
    assert_eq!(recon.len(), 4);
    for (orig, r) in a.iter().zip(recon.iter()) {
        assert!((orig - r).abs() < 0.05, "quantization drift too large: {orig} vs {r}");
    }
}
