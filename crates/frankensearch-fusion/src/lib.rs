// Raised for the trait solver: proving Send for the nested async blocks here
// overflows the default limit on newer rustc. Not a defect in the code.
#![recursion_limit = "512"]

//! RRF fusion, score blending, and two-tier progressive search for frankensearch.
//!
//! This crate provides:
//! - **RRF**: Reciprocal Rank Fusion (K=60) with 4-level tie-breaking.
//! - **Blending**: Two-tier score blending (0.7 quality / 0.3 fast).
//! - **`TwoTierSearcher`**: Progressive iterator orchestrator yielding `SearchPhase` results.
//! - **Query classification**: Adaptive candidate budgets per query class.
//! - **Score calibration**: Platt/isotonic/temperature scaling for raw scores.
//! - **Circuit breaker**: Quality-tier health monitoring with automatic skip.
//! - **Phase gate**: Anytime-valid sequential testing for phase transition decisions.
//! - **Feedback**: Implicit relevance feedback with exponentially-decaying boost map.

pub mod adaptive;
#[cfg(feature = "bench-internals")]
pub mod bench_support;
pub mod blend;
pub mod cache;
pub mod calibration;
pub mod circuit_breaker;
pub mod conformal;
pub mod daemon_fallback;
pub mod federated;
pub mod feedback;
pub mod generation_publication;
#[cfg(feature = "graph")]
pub mod graph_rank;
pub mod hubness;
pub mod incremental;
pub mod interaction_lanes;
pub mod interaction_oracles;
pub mod mmr;
pub mod normalize;
pub mod ope;
pub mod phase_gate;
pub mod prf;
pub mod queue;
pub mod refresh;
pub mod rrf;
pub mod searcher;
pub mod smooth;
pub mod sync_searcher;

pub use adaptive::{
    AdaptiveConfig, AdaptiveFusion, AdaptiveSnapshot, BlendPosterior, EvidenceEvent, KPosterior,
    SignalSource,
};
pub use blend::{
    blend_two_tier, blend_two_tier_aligned, blend_two_tier_aligned_unique, blend_two_tier_weighted,
    build_borrowed_rank_map, compute_rank_changes, compute_rank_changes_with_maps, kendall_tau,
    kendall_tau_with_refined_rank,
};
pub use cache::{
    IndexCache, IndexSentinel, IndexStaleness, SENTINEL_FILENAME, SENTINEL_VERSION,
    SentinelFileDetector, StalenessDetector,
};
pub use calibration::{
    CalibratorConfig, Identity, IsotonicRegression, PlattScaling, ScoreCalibrator,
    TemperatureScaling, compute_brier_score, compute_ece,
};
pub use circuit_breaker::{
    CircuitBreaker, CircuitBreakerConfig, CircuitMetrics, QualityAdmission, QualityOutcome,
    QualityProbePermit,
};
pub use conformal::{
    AdaptiveConformalState, AdaptiveConformalUpdate, ConformalSearchCalibration,
    MondrianConformalCalibration,
};
pub use daemon_fallback::{
    AssumedDaemonClient, AssumedDaemonEmbeddingBatchV1, DaemonFallbackEmbedder,
    DaemonFallbackReranker, DaemonTrustLevelV1, NoopDaemonClient, PinnedDaemonVerifierV1,
};
pub use federated::{
    FederatedConfig, FederatedCoverage, FederatedFusion, FederatedHit, FederatedResponse,
    FederatedSearcher, FederatedShardError,
};
pub use feedback::{FeedbackCollector, FeedbackConfig, FeedbackSignal, SignalWeights};
pub use generation_publication::{
    GenerationActivationV1, GenerationCandidateV1, GenerationPublicationErrorV1,
    GenerationPublicationResultV1, GenerationPublisherV1,
};
#[cfg(feature = "graph")]
pub use graph_rank::GraphRanker;
pub use hubness::{HubnessConfig, apply_hubness_penalty, compute_query_hubness};
pub use incremental::{IncrementalConfig, IncrementalSearcher, SearchPlan, SearchStrategy};
pub use interaction_lanes::{
    CalibratorChoice, CorpusSlice, ExpectedPhase, FeatureToggles, FixtureQuery, InteractionLane,
    QuerySlice, RiskLevel, derive_query_seed, fixture_queries, lane_by_id, lane_catalog, lane_ids,
    lanes_at_risk, queries_for_lane,
};
pub use interaction_oracles::{
    InvariantCategory, InvariantGroup, LaneOracleMapping, LaneOracleTemplate, LaneTestReport,
    OracleDescriptor, OracleOutcome, OracleRequirements, OracleVerdict, RequiredFeature,
    all_oracles, compute_lane_oracle_mappings, lane_oracle_templates, oracle_applicable,
    oracle_template_for_lane, oracles_for_lane,
};
pub use mmr::{MmrConfig, mmr_rerank};
pub use normalize::{
    AdaptiveNqcDenseWeight, NormalizationMethod, NqcCvSampler, NqcDenseWeight, min_max_normalize,
    normalize_in_place, normalize_scores, normalize_scores_with_method, nqc_cv, z_score_normalize,
};
pub use ope::{
    LoggedObservation, OpeConfig, OpeResult, dr_estimate, effective_sample_size, ips_estimate,
};
pub use phase_gate::{PhaseDecision, PhaseGate, PhaseGateConfig, PhaseObservation};
pub use prf::{PrfConfig, prf_expand};
pub use queue::{
    EmbeddingJob, EmbeddingQueue, EmbeddingQueueConfig, EmbeddingRequest, JobOutcome, QueueMetrics,
};
pub use refresh::{RefreshMetrics, RefreshMetricsSnapshot, RefreshWorker, RefreshWorkerConfig};
pub use rrf::{
    RrfConfig, candidate_count, fuse_by_strategy, fuse_by_strategy_for_vector_lane,
    pool_minmax_fuse, pool_minmax_fuse_merge, rrf_fuse, rrf_fuse_for_vector_lane,
    rrf_fuse_with_graph,
};
pub use searcher::TwoTierSearcher;
pub use smooth::{SmoothConfig, neighbor_smooth, neighbor_smooth_ranked};
#[cfg(feature = "quill")]
pub use sync_searcher::QuillSyncLexicalSearch;
pub use sync_searcher::{SyncLexicalSearch, SyncSearchIterator, SyncTwoTierSearcher};

#[cfg(test)]
pub(crate) mod strict_admission_test_support {
    use std::fs;
    use std::path::{Path, PathBuf};
    #[cfg(target_os = "macos")]
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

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
    struct ApfsImageMount {
        root: PathBuf,
        image_path: PathBuf,
        mount_point: PathBuf,
        device_path: Option<PathBuf>,
        attach_attempted: bool,
    }

    #[cfg(target_os = "macos")]
    impl ApfsImageMount {
        fn attach(name: &str) -> Self {
            use std::process::Command;
            use std::sync::atomic::{AtomicU64, Ordering};

            static NEXT_APFS_FIXTURE: AtomicU64 = AtomicU64::new(0);

            let serial = NEXT_APFS_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "frankensearch-fusion-darwin-apfs-{name}-{}-{now}-{serial}",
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

            let volume_name = format!("FsFusionNoatime{serial}");
            let create_output = Command::new("hdiutil")
                .args([
                    "create",
                    "-size",
                    "512m",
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
                .args(["-o", "owners,noatime", "-t", "apfs"])
                .arg(&device_path)
                .arg(&mount.mount_point)
                .output()
                .expect("mount attached APFS volume");
            mount.device_path = Some(device_path);
            assert_command_success(&mount_output, "mount APFS volume");
            mount
        }

        fn path(&self) -> &Path {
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
    fn shared_noatime_apfs_mount() -> Arc<ApfsImageMount> {
        let mut shared = SHARED_NOATIME_APFS
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(existing) = shared.as_ref().and_then(std::sync::Weak::upgrade) {
            return existing;
        }
        let mount = Arc::new(ApfsImageMount::attach("shared-owners-noatime"));
        *shared = Some(Arc::downgrade(&mount));
        mount
    }

    pub struct StrictAdmissionTestDir {
        path: PathBuf,
        #[cfg(target_os = "macos")]
        _mount: Arc<ApfsImageMount>,
    }

    impl StrictAdmissionTestDir {
        pub fn path(&self) -> &Path {
            &self.path
        }

        pub fn canonicalize(mut self) -> std::io::Result<Self> {
            self.path = self.path.canonicalize()?;
            Ok(self)
        }
    }

    impl AsRef<Path> for StrictAdmissionTestDir {
        fn as_ref(&self) -> &Path {
            &self.path
        }
    }

    impl AsRef<std::ffi::OsStr> for StrictAdmissionTestDir {
        fn as_ref(&self) -> &std::ffi::OsStr {
            self.path.as_os_str()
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
        let (base, mount) = {
            let mount = shared_noatime_apfs_mount();
            (mount.path().to_path_buf(), mount)
        };
        #[cfg(not(target_os = "macos"))]
        let base = std::env::temp_dir();
        let path = base.join(format!(
            "frankensearch-fusion-strict-admission-{label}-{}-{now}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create strict-admission fixture directory");
        StrictAdmissionTestDir {
            path,
            #[cfg(target_os = "macos")]
            _mount: mount,
        }
    }
}
