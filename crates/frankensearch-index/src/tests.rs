#![allow(clippy::wildcard_imports)]

pub use std::fs::{self, OpenOptions};
pub use std::io::Write;
pub use std::path::{Path, PathBuf};
pub use std::sync::Arc;
pub use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub use frankensearch_core::SearchError;
pub use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EmbeddingArtifactIdentityV1, EmbeddingSpaceKindV1,
    QuantizationFormat,
};
pub use sha2::{Digest, Sha256};

pub use super::*;

mod unit_and_locks;
mod v1_roundtrip_vacuum;
mod v2_admission_publication;
mod v2_owner_snapshot;
mod wal_compaction;

pub fn temp_index_path(name: &str) -> PathBuf {
    static NEXT_FIXTURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let serial = NEXT_FIXTURE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let directory = std::env::temp_dir().join(format!(
        "frankensearch-index-{name}-{}-{now}-{serial}",
        std::process::id(),
    ));
    fs::create_dir(&directory).expect("create private index fixture directory");
    directory.join("index.fsvi")
}

#[cfg(target_os = "macos")]
static APFS_IMAGE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "macos")]
static SHARED_NOATIME_APFS: std::sync::Mutex<Option<std::sync::Weak<ApfsImageMount>>> =
    std::sync::Mutex::new(None);

#[cfg(target_os = "macos")]
fn apfs_image_lock() -> std::sync::MutexGuard<'static, ()> {
    APFS_IMAGE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

#[cfg(target_os = "macos")]
fn shared_noatime_apfs_lock()
-> std::sync::MutexGuard<'static, Option<std::sync::Weak<ApfsImageMount>>> {
    SHARED_NOATIME_APFS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

#[cfg(target_os = "macos")]
pub struct ApfsImageMount {
    root: PathBuf,
    image_path: PathBuf,
    mount_point: PathBuf,
    device_path: Option<PathBuf>,
    attach_attempted: bool,
}

#[cfg(target_os = "macos")]
impl ApfsImageMount {
    pub fn attach(name: &str, mount_options: Option<&str>) -> Self {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_APFS_FIXTURE: AtomicU64 = AtomicU64::new(0);

        let serial = NEXT_APFS_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "frankensearch-darwin-apfs-{name}-{}-{now}-{serial}",
            std::process::id()
        ));
        let image_path = root.join("fixture.sparseimage");
        let mount_point = root.join("mount");
        let mut mount = Self {
            root,
            image_path,
            mount_point,
            device_path: None,
            attach_attempted: false,
        };
        let _serialization = apfs_image_lock();
        fs::create_dir(&mount.root).expect("create APFS image fixture directory");
        fs::create_dir(&mount.mount_point).expect("create APFS image mount point");

        let volume_name = format!("FsNoatime{serial}");
        let create_output = Command::new("hdiutil")
            .args([
                "create",
                "-size",
                "64m",
                "-fs",
                "Case-sensitive APFS",
                "-type",
                "SPARSE",
                "-volname",
            ])
            .arg(&volume_name)
            .arg("-quiet")
            .arg(&mount.image_path)
            .output()
            .expect("run hdiutil create");
        assert_command_success(&create_output, "hdiutil create APFS image");

        let attach_output = Command::new("hdiutil")
            .args(["attach", "-nomount", "-nobrowse"])
            .arg(&mount.image_path)
            .output()
            .expect("run hdiutil attach");
        mount.attach_attempted = true;
        assert_command_success(&attach_output, "hdiutil attach APFS image");
        let attach_stdout = String::from_utf8_lossy(&attach_output.stdout);
        let device_path = attach_stdout
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .rfind(|field| field.starts_with("/dev/disk"))
            .map(PathBuf::from)
            .expect("hdiutil attach output must include the APFS volume device");
        let mount_output = Command::new("/sbin/mount")
            .arg("-o")
            .arg(mount_options.unwrap_or("owners"))
            .args(["-t", "apfs"])
            .arg(&device_path)
            .arg(&mount.mount_point)
            .output()
            .expect("mount attached APFS volume");
        mount.device_path = Some(device_path);
        assert_command_success(&mount_output, "mount APFS volume");

        mount
    }

    pub fn path(&self) -> &Path {
        &self.mount_point
    }
}

#[cfg(target_os = "macos")]
impl Drop for ApfsImageMount {
    fn drop(&mut self) {
        use std::process::Command;

        let _serialization = apfs_image_lock();
        let detach_target = self.device_path.as_ref().unwrap_or(&self.mount_point);
        let mut detached = !self.attach_attempted;
        if self.attach_attempted {
            detached = Command::new("hdiutil")
                .arg("detach")
                .arg(detach_target)
                .output()
                .is_ok_and(|output| output.status.success());
            if !detached {
                detached = Command::new("hdiutil")
                    .args(["detach", "-force"])
                    .arg(detach_target)
                    .output()
                    .is_ok_and(|output| output.status.success());
            }
        }
        if !detached {
            eprintln!(
                "hdiutil detach {} failed; removing only the unmounted image fixture",
                detach_target.display()
            );
        }
        let _ = fs::remove_file(&self.image_path);
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[cfg(target_os = "macos")]
fn assert_command_success(output: &std::process::Output, action: &str) {
    assert!(
        output.status.success(),
        "{action} failed: status {:?}; stdout {}; stderr {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "macos")]
pub fn path_has_noatime(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    rustix::fs::fstatfs(&file)
        .is_ok_and(|stat| (i64::from(stat.f_flags) & i64::from(libc::MNT_NOATIME)) != 0)
}

#[cfg(target_os = "macos")]
fn shared_noatime_apfs_mount() -> Arc<ApfsImageMount> {
    let mut shared = shared_noatime_apfs_lock();
    if let Some(existing) = shared.as_ref().and_then(std::sync::Weak::upgrade) {
        return existing;
    }
    let mount = Arc::new(ApfsImageMount::attach(
        "shared-owners-noatime",
        Some("owners,noatime"),
    ));
    *shared = Some(Arc::downgrade(&mount));
    mount
}

pub struct StrictAdmissionTestDir {
    path: PathBuf,
    #[cfg(target_os = "macos")]
    _mount: Option<Arc<ApfsImageMount>>,
}

impl StrictAdmissionTestDir {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for StrictAdmissionTestDir {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl std::ops::Deref for StrictAdmissionTestDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl Drop for StrictAdmissionTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn strict_admission_test_directory(label: &str) -> StrictAdmissionTestDir {
    static NEXT_DIRECTORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    let serial = NEXT_DIRECTORY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    #[cfg(target_os = "macos")]
    let (base, mount) = if path_has_noatime(&std::env::temp_dir()) {
        (std::env::temp_dir(), None)
    } else {
        let mount = shared_noatime_apfs_mount();
        (mount.path().to_path_buf(), Some(mount))
    };
    #[cfg(not(target_os = "macos"))]
    let base = std::env::temp_dir();
    let path = base.join(format!(
        "frankensearch-strict-admission-{label}-{}-{now}-{serial}",
        std::process::id()
    ));
    fs::create_dir(&path).expect("create strict-admission fixture directory");
    StrictAdmissionTestDir {
        path,
        #[cfg(target_os = "macos")]
        _mount: mount,
    }
}

pub fn sample_vector(base: f32, dim: usize) -> Vec<f32> {
    vec![base; dim]
}

pub fn fsvi_v2_binding(
    model_id: &str,
    dimension: u32,
    quantization: Quantization,
    sequence: u64,
    nonce_byte: u8,
) -> FsviV2IdentityBinding {
    let mut identity =
        frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
            model_id, dimension,
        );
    identity.storage.format = "fsvi-v2".to_owned();
    identity.storage.quantization = match quantization {
        Quantization::F32 => QuantizationFormat::F32,
        Quantization::F16 => QuantizationFormat::F16,
    };
    identity.storage.endianness = "little-endian".to_owned();
    let generation = ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16])
        .expect("valid test generation");
    FsviV2IdentityBinding::new(
        generation,
        identity.freeze().expect("valid frozen test identity"),
    )
    .expect("valid FSVI v2 binding")
}

pub fn semantic_fsvi_v2_binding(
    model_id: &str,
    dimension: u32,
    sequence: u64,
    nonce_byte: u8,
) -> FsviV2IdentityBinding {
    let mut identity =
        frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
            model_id, dimension,
        );
    identity.space.kind = EmbeddingSpaceKindV1::Semantic;
    identity.space.hash_control = None;
    identity.space.artifact_manifest_fingerprint = "1".repeat(64);
    identity.space.artifacts = vec![
        EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: "2".repeat(64),
            size: 20,
        },
        EmbeddingArtifactIdentityV1 {
            role: "tokenizer".to_owned(),
            sha256: "3".repeat(64),
            size: 10,
        },
    ];
    identity.space.tokenizer_fingerprint = "3".repeat(64);
    identity.space.vocabulary_fingerprint = "4".repeat(64);
    identity.space.model_config_fingerprint = "5".repeat(64);
    identity.producer.space_fingerprint = identity.space.fingerprint();
    identity.storage.format = "fsvi-v2".to_owned();
    identity.storage.quantization = QuantizationFormat::F16;
    identity.storage.endianness = "little-endian".to_owned();
    let generation = ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16])
        .expect("valid semantic test generation");
    FsviV2IdentityBinding::new(
        generation,
        identity.freeze().expect("valid semantic test identity"),
    )
    .expect("valid semantic FSVI v2 binding")
}

pub fn fsvi_v2_binding_with_input_variant(
    model_id: &str,
    dimension: u32,
    sequence: u64,
    nonce_byte: u8,
    chunking: &str,
) -> FsviV2IdentityBinding {
    let mut identity =
        frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
            model_id, dimension,
        );
    identity.input.chunking = chunking.to_owned();
    identity.space.input_contract_fingerprint = identity.input.fingerprint();
    identity.producer.space_fingerprint = identity.space.fingerprint();
    identity.storage.format = "fsvi-v2".to_owned();
    identity.storage.quantization = QuantizationFormat::F16;
    identity.storage.endianness = "little-endian".to_owned();
    FsviV2IdentityBinding::new(
        ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16])
            .expect("valid variant generation"),
        identity.freeze().expect("valid variant frozen identity"),
    )
    .expect("valid variant FSVI v2 binding")
}

pub fn refresh_v2_header_crc(bytes: &mut [u8]) {
    let header_size = usize::try_from(u32::from_le_bytes(
        bytes[6..10].try_into().expect("header-size field"),
    ))
    .expect("header size fits usize");
    let crc_offset = header_size.checked_sub(4).expect("CRC offset");
    let crc = crc32(&bytes[..crc_offset]);
    bytes[crc_offset..header_size].copy_from_slice(&crc.to_le_bytes());
}

pub fn assert_inspection_corrupted(path: &Path) {
    assert!(
        matches!(
            VectorIndex::inspect(path),
            Err(SearchError::IndexCorrupted { .. })
        ),
        "expected typed inspection to reject corrupted bytes at {}",
        path.display()
    );
}

pub fn admit_owned_v2_fixture(
    path: &Path,
    binding: &FsviV2IdentityBinding,
) -> Result<ValidatedFsviBytes, FsviAdmissionError> {
    let bytes = fs::read(path).map_err(SearchError::Io)?;
    ValidatedFsviBytes::from_arc(Arc::<[u8]>::from(bytes), binding)
}

pub fn assert_owned_admission_corrupted(path: &Path, binding: &FsviV2IdentityBinding) {
    assert!(
        matches!(
            admit_owned_v2_fixture(path, binding),
            Err(FsviAdmissionError::Index(
                SearchError::IndexCorrupted { .. }
            ))
        ),
        "expected admitted open to reject corrupted bytes at {}",
        path.display()
    );
}

pub fn assert_snapshot_rejection<T: std::fmt::Debug>(
    result: Result<T, FsviAdmissionError>,
    expected_reason: FsviSnapshotRejectionReason,
) {
    match result {
        Err(FsviAdmissionError::SnapshotRejected(rejected)) => {
            assert_eq!(rejected.reason, expected_reason);
            assert!(!rejected.detail.is_empty());
        }
        other => panic!("expected snapshot rejection {expected_reason:?}, observed {other:?}"),
    }
}

pub fn directory_entry_names(path: &Path) -> Vec<std::ffi::OsString> {
    let mut names: Vec<_> = fs::read_dir(path)
        .expect("read private fixture directory")
        .map(|entry| entry.expect("read fixture entry").file_name())
        .collect();
    names.sort_unstable();
    names
}

pub fn write_v2_fixture(
    name: &str,
    binding: FsviV2IdentityBinding,
) -> (PathBuf, FsviV2IdentityBinding) {
    let path = temp_index_path(name);
    let expected = binding.clone();
    let mut writer = VectorIndex::create_v2(&path, binding).expect("create v2 writer");
    writer
        .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
        .expect("write beta");
    writer
        .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
        .expect("write alpha");
    writer.finish().expect("finish v2 fixture");
    (path, expected)
}
