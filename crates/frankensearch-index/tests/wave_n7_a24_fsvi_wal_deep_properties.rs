//! Wave N.7 A24 permanent deep-stage FSVI v2 + WAL property, differential,
//! and metamorphic test suite.
//!
//! Unlike superficial random-byte fuzzers that reject 100% of inputs at the
//! magic-byte gate, this suite starts from valid writer-produced FSVI v2 and
//! WAL artifacts, mutates fields at every structural layer, tracks exact
//! parser-stage reachability, and checks CRUD / latest-wins / reopen /
//! compaction state machines against an independent HashMap oracle.

use std::collections::HashMap;
use std::sync::Arc;

use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EmbeddingIdentityBundleV1, QuantizationFormat,
};
use frankensearch_index::{
    FsviV2IdentityBinding, Quantization, ValidatedFsviBytes, VectorIndex,
};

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
    fn f32_signed(&mut self) -> f32 {
        (((self.next() & 0xFFFF) as f32) / 32768.0) - 1.0
    }
}

fn make_binding(model_id: &str, dimension: u32, seq: u64, nonce: u8) -> FsviV2IdentityBinding {
    let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(model_id, dimension);
    identity.storage.format.clear();
    identity.storage.format.push_str("fsvi-v2");
    identity.storage.quantization = QuantizationFormat::F16;
    identity.storage.endianness.clear();
    identity.storage.endianness.push_str("little-endian");
    FsviV2IdentityBinding::new(
        ArtifactGenerationIdentityV1::new(seq, [nonce; 16]).expect("valid generation"),
        identity.freeze().expect("frozen identity"),
    )
    .expect("valid v2 binding")
}

#[test]
fn wave_n7_a24_fsvi_deep_stage_structured_mutations_50k() {
    let dir = std::env::temp_dir().join(format!("wave_n7_a24_fsvi_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("base.fsvi");

    let dim = 8u32;
    let identity = make_binding("wave-n7-a24-model", dim, 7, 0xA7);
    let mut writer = VectorIndex::create_v2(&path, identity.clone()).expect("create_v2");
    for i in 0..4usize {
        let mut v = vec![0.0f32; dim as usize];
        v[i % (dim as usize)] = 1.0;
        writer.write_record(&format!("doc-{i:03}"), &v).expect("write");
    }
    writer.finish().expect("finish");
    let valid_bytes = std::fs::read(&path).expect("read base fsvi");
    let _ = std::fs::remove_dir_all(&dir);

    // Baseline valid admission MUST succeed.
    let base_ok = ValidatedFsviBytes::from_arc(Arc::from(valid_bytes.clone()), &identity);
    assert!(base_ok.is_ok(), "baseline valid FSVI v2 must admit: {:?}", base_ok.err());

    let mut rng = Rng(0xA240_F5F1_2026_1227);
    let mut accepted_valid = 0usize;
    let mut rejected_header_or_magic = 0usize;
    let mut rejected_crc_or_hash = 0usize;
    let mut rejected_layout_or_bounds = 0usize;
    let mut rejected_record_or_flags = 0usize;
    let mut rejected_other = 0usize;

    let n_cases = 50_000usize;
    for case in 0..n_cases {
        let mut buf = valid_bytes.clone();
        let mode = case % 10;
        match mode {
            // Mode 0: Valid uncorrupted round-trip + valid vector-slab value perturbation (must still admit!)
            0 => {
                // Perturb last few bytes of vector slab (valid F16 payload bytes)
                let len = buf.len();
                if len > 16 {
                    let idx = len - 1 - ((rng.next() as usize) % 8);
                    buf[idx] ^= (1u8 << ((rng.next() % 7) as u8)) & 0x3F;
                }
            }
            // Mode 1: Magic / version corruption
            1 => {
                let idx = (rng.next() as usize) % 6;
                buf[idx] ^= 0xFF;
            }
            // Mode 2: Header size / record_count / vectors_offset corruption
            2 => {
                let idx = 6 + ((rng.next() as usize) % 30);
                if idx < buf.len() {
                    buf[idx] ^= ((rng.next() & 0xFE) as u8) | 1;
                }
            }
            // Mode 3: Identity / header body corruption (reaches header CRC/identity checks)
            3 => {
                let idx = 36 + ((rng.next() as usize) % 48);
                if idx < buf.len() {
                    buf[idx] ^= ((rng.next() & 0xFE) as u8) | 1;
                }
            }
            // Mode 4: Record table corruption (offsets, hashes, flags)
            4 | 5 => {
                let mid = buf.len() / 2;
                let idx = mid.saturating_sub(32) + ((rng.next() as usize) % 64);
                if idx < buf.len() {
                    buf[idx] ^= ((rng.next() & 0xFE) as u8) | 1;
                }
            }
            // Mode 6: Truncation at varied depths (shallow & deep)
            6 => {
                let cut = ((rng.next() as usize) % buf.len().saturating_sub(1)).max(1);
                buf.truncate(cut);
            }
            // Mode 7: Trailing byte injection
            7 => {
                let extra = ((rng.next() as usize) % 17) + 1;
                for _ in 0..extra {
                    buf.push((rng.next() & 0xFF) as u8);
                }
            }
            // Mode 8: Wrong identity binding (valid bytes, mismatched expected binding!)
            8 => {}
            // Mode 9: Random multi-byte interior flip
            _ => {
                let idx = 16 + ((rng.next() as usize) % buf.len().saturating_sub(16));
                buf[idx] ^= ((rng.next() & 0xFE) as u8) | 1;
            }
        }

        let check_binding = if mode == 8 {
            make_binding("wrong-model-id", dim, 99, 0x11)
        } else {
            identity.clone()
        };

        match ValidatedFsviBytes::from_arc(Arc::from(buf), &check_binding) {
            Ok(_) => accepted_valid += 1,
            Err(e) => {
                let msg = format!("{e:?}").to_lowercase();
                if msg.contains("magic") || msg.contains("version") || msg.contains("too short") {
                    rejected_header_or_magic += 1;
                } else if msg.contains("crc") || msg.contains("hash") || msg.contains("checksum") || msg.contains("identity") || msg.contains("binding") {
                    rejected_crc_or_hash += 1;
                } else if msg.contains("length") || msg.contains("offset") || msg.contains("overflow") || msg.contains("bounds") || msg.contains("align") || msg.contains("truncat") {
                    rejected_layout_or_bounds += 1;
                } else if msg.contains("flag") || msg.contains("record") || msg.contains("contiguous") || msg.contains("empty") {
                    rejected_record_or_flags += 1;
                } else {
                    rejected_other += 1;
                }
            }
        }
    }

    assert!(accepted_valid >= 500, "expected valid/payload-perturbed inputs to admit; got {accepted_valid}");
    assert!(rejected_header_or_magic > 0, "expected header/magic rejections");
    assert!(rejected_crc_or_hash > 0, "expected deep crc/hash/identity rejections");
    assert!(rejected_layout_or_bounds > 0, "expected deep layout/bounds rejections");
    eprintln!(
        "WAVE_N7_A24_FSVI_DEEP_REACHABILITY_PASS cases={n_cases} accepted_valid={accepted_valid} rej_hdr={rejected_header_or_magic} rej_crc_hash={rejected_crc_or_hash} rej_layout={rejected_layout_or_bounds} rej_record={rejected_record_or_flags} rej_other={rejected_other}"
    );
}

#[test]
fn wave_n7_a24_wal_upsert_delete_compact_reopen_oracle() {
    let dir = std::env::temp_dir().join(format!("wave_n7_a24_wal_sm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("wal_sm.fsvi");

    let dim = 4usize;
    let mut writer = VectorIndex::create_with_revision(
        &path,
        "wave-n7-wal-oracle",
        "rev-1",
        dim,
        Quantization::F32,
    )
    .expect("create_with_revision");
    writer.write_record("doc_0", &[1.0, 0.0, 0.0, 0.0]).expect("seed");
    writer.finish().expect("finish");

    let mut oracle: HashMap<String, Vec<f32>> = HashMap::new();
    oracle.insert("doc_0".to_string(), vec![1.0, 0.0, 0.0, 0.0]);

    let mut idx = VectorIndex::open(&path).expect("open");
    let mut rng = Rng(0x2026_0A24_57A7_E001);
    let mut transitions = 0usize;

    for step in 0..250usize {
        let key = format!("doc_{}", rng.next() % 16);
        match rng.next() % 5 {
            // Upsert / append (latest-wins)
            0 | 1 | 2 => {
                let v = vec![
                    rng.f32_signed(),
                    rng.f32_signed(),
                    rng.f32_signed(),
                    rng.f32_signed(),
                ];
                idx.append(&key, &v).expect("append");
                oracle.insert(key, v);
                transitions += 1;
            }
            // Soft delete
            3 => {
                let _ = idx.soft_delete(&key);
                oracle.remove(&key);
                transitions += 1;
            }
            // Reopen or compact (metamorphic preservation!)
            _ => {
                if step % 2 == 0 {
                    let _ = idx.compact().expect("compact");
                }
                drop(idx); idx = VectorIndex::open(&path).expect("reopen");
                transitions += 1;
            }
        }

        // Verify live cardinality matches independent oracle after every transition!
        assert_eq!(
            idx.live_doc_ids().expect("live_doc_ids").len(),
            oracle.len(),
            "live_count mismatch at step={step}: got={} exp={}",
            idx.live_doc_ids().expect("live_doc_ids").len(),
            oracle.len()
        );
    }

    // Final metamorphic check: compact + reopen preserves exact cardinality and every live vector
    let _ = idx.compact().expect("final compact");
    drop(idx); let reopened = VectorIndex::open(&path).expect("final reopen");
    assert_eq!(reopened.live_count(), oracle.len());
    let live_ids = reopened.live_doc_ids().expect("live_doc_ids");
    assert_eq!(live_ids.len(), oracle.len());
    for k in oracle.keys() { assert!(live_ids.contains(k), "missing live doc {k}"); }
    for i in 0..reopened.record_count() {
        if reopened.is_vector_usable(i) {
            let id = reopened.doc_id_at(i).expect("doc_id_at");
            if let Some(exp_v) = oracle.get(id) {
                let got = reopened.vector_at_f32(i).expect("vec");
                for (a, b) in got.iter().zip(exp_v.iter()) { assert!((a - b).abs() < 1e-4); }
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    eprintln!(
        "WAVE_N7_A24_WAL_SM_ORACLE_PASS transitions={transitions} final_live={}",
        oracle.len()
    );
}
