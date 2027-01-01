//! Wave N.9.5 WP-FS-05: Rerank Token Truncation & Constants Oracles.
use frankensearch_rerank::{ids_to_truncated_i64, DEFAULT_MAX_LENGTH, DEFAULT_MODEL_NAME};

#[test]
fn wp_fs_05_ids_to_truncated_i64_exact_boundaries_and_u32_max() {
    assert_eq!(DEFAULT_MAX_LENGTH, 512);
    assert!(!DEFAULT_MODEL_NAME.is_empty());

    let ids = [0_u32, 42, u32::MAX, 7, 9];
    assert_eq!(ids_to_truncated_i64(&ids, 0), Vec::<i64>::new());
    assert_eq!(ids_to_truncated_i64(&ids, 3), vec![0_i64, 42, i64::from(u32::MAX)]);
    assert_eq!(
        ids_to_truncated_i64(&ids, 5),
        vec![0_i64, 42, i64::from(u32::MAX), 7, 9]
    );
    assert_eq!(
        ids_to_truncated_i64(&ids, 100),
        vec![0_i64, 42, i64::from(u32::MAX), 7, 9]
    );
}
