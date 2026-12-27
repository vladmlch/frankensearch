use std::sync::Arc;
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EmbeddingIdentityBundleV1, QuantizationFormat,
};
use frankensearch_index::{FsviV2IdentityBinding, ValidatedFsviBytes};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn wave_n7_a5_fsvi_binary_fuzz_25k() {
    let mut rng = Rng(0xF5F1_2026_CAFE_0001);
    let mut identity = EmbeddingIdentityBundleV1::explicit_test_model("model-n7", 8);
    identity.storage.format.clear();
    identity.storage.format.push_str("fsvi-v2");
    identity.storage.quantization = QuantizationFormat::F16;
    identity.storage.endianness.clear();
    identity.storage.endianness.push_str("little-endian");
    let expected = FsviV2IdentityBinding::new(
        ArtifactGenerationIdentityV1::new(1, [0xA5; 16]).expect("valid gen"),
        identity.freeze().expect("valid frozen"),
    )
    .expect("valid binding");

    let mut rejected = 0usize;
    let mut accepted = 0usize;
    let mut panics = 0usize;

    for i in 0..25_000usize {
        let len = match i % 5 {
            0 => (rng.next() % 16) as usize,
            1 => (rng.next() % 128) as usize,
            2 => (rng.next() % 512) as usize,
            3 => 64 + (rng.next() % 64) as usize,
            _ => (rng.next() % 2048) as usize,
        };
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = (rng.next() & 0xFF) as u8;
        }
        if i % 2 == 0 && buf.len() >= 6 {
            buf[0..4].copy_from_slice(b"FSVI");
            buf[4] = (rng.next() % 4) as u8;
            buf[5] = 0;
        }
        let arc: Arc<[u8]> = Arc::from(buf);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ValidatedFsviBytes::from_arc(arc, &expected)
        }));
        match res {
            Err(_) => panics += 1,
            Ok(Ok(_)) => accepted += 1,
            Ok(Err(_)) => rejected += 1,
        }
    }
    assert_eq!(panics, 0, "FSVI binary parser panicked on fuzzed input");
    assert_eq!(rejected + accepted, 25_000);
    eprintln!("WAVE_N7_A5_FSVI_FUZZ_PASS cases=25000 rejected={rejected} accepted={accepted} panics={panics}");
}
