//! Quality-tier circuit breaker for the two-tier search pipeline.
//!
//! When the quality tier (Phase 2) is consistently slow, failing, or not
//! improving results, the circuit breaker trips and subsequent queries skip
//! Phase 2 entirely, returning only Phase 1 (fast) results.
//!
//! # State Machine
//!
//! ```text
//!   Closed ──(failure_threshold consecutive failures)──> Open
//!   Open ──(half_open_interval elapsed)──> HalfOpen
//!   HalfOpen ──(reset_threshold consecutive successes)──> Closed
//!   HalfOpen ──(any failure)──> Open
//! ```
//!
//! # Failure Conditions
//!
//! Any of these counts as a quality-tier failure:
//! 1. Quality tier exceeds `latency_threshold_ms`.
//! 2. Quality tier returns an error.
//! 3. Kendall tau improvement < `improvement_threshold` (quality didn't help).
//!
//! # Performance
//!
//! The circuit breaker adds a short synchronous state-machine critical section
//! per query (never held across quality work). When open, it saves ~128ms per
//! query by skipping quality-tier embedding.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use frankensearch_core::decision_plane::{
    EvidenceEventType, EvidenceRecord, PipelineAction, PipelineState, ReasonCode, Severity,
};

// ─── Configuration ──────────────────────────────────────────────────────────

/// Configuration for the quality-tier circuit breaker.
///
/// All thresholds are configurable to allow tuning for different workloads.
/// The defaults are conservative: 5 consecutive failures before tripping,
/// 30-second cooldown, 3 successes to reset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    /// Whether the circuit breaker is enabled. When disabled, quality tier
    /// is always attempted (unless `fast_only` is set in `TwoTierConfig`).
    /// Default: `true`.
    pub enabled: bool,

    /// Number of consecutive failures required to trip the circuit breaker.
    /// Default: 5.
    pub failure_threshold: u32,

    /// Quality-tier latency (ms) above which a query counts as "slow".
    /// Default: 500.
    pub latency_threshold_ms: u64,

    /// Minimum normalized rank displacement for quality tier to count as "useful".
    /// The searcher supplies `(1 - Kendall tau) / 2`, not raw correlation.
    /// This is a ranking-change proxy, not a measured relevance improvement.
    /// Default: 0.05.
    pub improvement_threshold: f64,

    /// Milliseconds to wait before transitioning from `Open` to `HalfOpen`.
    /// Default: 30,000 (30 seconds).
    pub half_open_interval_ms: u64,

    /// Number of consecutive successes in `HalfOpen` state to fully close
    /// the circuit breaker.
    /// Default: 3.
    pub reset_threshold: u32,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            failure_threshold: 5,
            latency_threshold_ms: 500,
            improvement_threshold: 0.05,
            half_open_interval_ms: 30_000,
            reset_threshold: 3,
        }
    }
}

// ─── State ──────────────────────────────────────────────────────────────────

/// Internal circuit breaker state, stored as an atomic u8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum CircuitState {
    /// Normal: quality tier is attempted for every query.
    Closed = 0,
    /// Tripped: quality tier is skipped.
    Open = 1,
    /// Testing: quality tier is tried on the next query to probe recovery.
    HalfOpen = 2,
}

impl CircuitState {
    const fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Open,
            2 => Self::HalfOpen,
            _ => Self::Closed,
        }
    }
}

// ─── Metrics ────────────────────────────────────────────────────────────────

/// Observable metrics from the circuit breaker.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CircuitMetrics {
    /// Total number of times the circuit breaker has tripped (Closed → Open).
    pub trips: u64,
    /// Total number of times the circuit breaker has reset (`HalfOpen` → `Closed`).
    pub resets: u64,
    /// Total number of queries where quality tier was skipped due to open circuit.
    pub queries_skipped: u64,
    /// Total number of probe queries attempted in `HalfOpen` state.
    pub probes_attempted: u64,
    /// Total number of probe queries that succeeded.
    pub probes_succeeded: u64,
}

// ─── Outcome ────────────────────────────────────────────────────────────────

/// Result of a quality-tier attempt, used to feed the circuit breaker.
#[derive(Debug)]
pub enum QualityOutcome {
    /// Quality tier completed successfully within latency budget,
    /// and produced meaningful rank improvement.
    Success {
        /// Latency of the quality tier in milliseconds.
        latency_ms: u64,
        /// Normalized rank displacement over fast-only results, `(1 - tau) / 2`.
        tau_improvement: f64,
    },
    /// Quality tier completed but was too slow.
    Slow {
        /// Actual latency in milliseconds.
        latency_ms: u64,
    },
    /// Quality tier completed but didn't improve rankings.
    NotUseful {
        /// Normalized rank displacement (below threshold).
        tau_improvement: f64,
    },
    /// Quality tier returned an error.
    Error,
}

// ─── Quality admission ─────────────────────────────────────────────────────

/// Owned admission to run quality-tier work for one query.
///
/// In the normal `Closed` state this is only a token threaded back into
/// [`QualityAdmission::record_outcome`]. In `HalfOpen` it owns the single
/// epoch-bound probe slot: dropping it without recording an outcome releases
/// the slot, while completing it validates the epoch before touching breaker
/// state so a stale probe cannot acknowledge or reopen a newer epoch.
pub struct QualityAdmission<'a> {
    breaker: &'a CircuitBreaker,
    probe: Option<QualityProbePermit<'a>>,
}

impl QualityAdmission<'_> {
    /// Whether this admission owns a `HalfOpen` probe slot.
    #[must_use]
    pub fn is_probe(&self) -> bool {
        self.probe.is_some()
    }

    /// Record the terminal outcome for this admission, consuming the token.
    #[must_use]
    pub fn record_outcome(self, outcome: &QualityOutcome) -> Vec<EvidenceRecord> {
        match self.probe {
            Some(permit) => permit.record_outcome(outcome),
            None => self.breaker.record_outcome(outcome),
        }
    }
}

impl std::fmt::Debug for QualityAdmission<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QualityAdmission")
            .field("is_probe", &self.is_probe())
            .finish_non_exhaustive()
    }
}

/// RAII owner of the single probe slot for one `HalfOpen` epoch.
///
/// The permit is not `Clone` or `Copy`. If quality work is cancelled or its
/// future is dropped before an outcome is recorded, [`Drop`] releases the
/// slot without manufacturing either a success or a failure.
pub struct QualityProbePermit<'a> {
    breaker: &'a CircuitBreaker,
    epoch: u64,
}

impl QualityProbePermit<'_> {
    /// Epoch this permit belongs to. Exposed for diagnostics and regression
    /// tests; callers must not use it as a correctness token of their own.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Record the outcome of the owned probe, consuming the permit.
    #[must_use]
    pub fn record_outcome(self, outcome: &QualityOutcome) -> Vec<EvidenceRecord> {
        self.breaker.record_probe_outcome(self.epoch, outcome)
    }
}

impl Drop for QualityProbePermit<'_> {
    fn drop(&mut self) {
        self.breaker.release_probe(self.epoch);
    }
}

impl std::fmt::Debug for QualityProbePermit<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QualityProbePermit")
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

// ─── Circuit Breaker ────────────────────────────────────────────────────────

/// Quality-tier circuit breaker with atomic state transitions.
///
/// Thread-safe: state reads are atomic, while the short mutation critical
/// sections are serialized so probe ownership and success accounting cannot
/// diverge. Multiple search threads can acquire quality admissions and record
/// outcomes concurrently.
///
/// # Evidence Records
///
/// Every state transition emits an [`EvidenceRecord`] via the returned
/// `Vec<EvidenceRecord>`. The caller is responsible for forwarding these
/// to the evidence ledger or tracing subscriber.
pub struct CircuitBreaker {
    config: CircuitBreakerConfig,
    /// Packed state: bits 0..1 are `CircuitState`, bit 2 is the `HalfOpen`
    /// probe-occupied flag, and the remaining high bits are a monotonically
    /// increasing epoch. Keeping the probe bit and epoch in one atomic makes
    /// admission and epoch invalidation indivisible.
    state: AtomicU64,
    /// Serializes the short state-machine critical sections so probe slot
    /// release, probe success accounting, and epoch invalidation cannot
    /// interleave. It is never held across quality-tier work.
    state_mutex: Mutex<()>,
    /// Consecutive failure count.
    consecutive_failures: AtomicU32,
    /// Consecutive success count (used in `HalfOpen` state).
    consecutive_successes: AtomicU32,
    /// Timestamp (ms since epoch-ish) when the circuit was last tripped.
    last_trip_time_ms: AtomicU64,
    /// Reference instant for computing elapsed time.
    epoch: Instant,
    /// Trip count (for metrics).
    trip_count: AtomicU64,
    /// Reset count (for metrics).
    reset_count: AtomicU64,
    /// Queries skipped count.
    skip_count: AtomicU64,
    /// Probes attempted.
    probe_count: AtomicU64,
    /// Probes succeeded.
    probe_success_count: AtomicU64,
}

impl CircuitBreaker {
    /// Creates a new circuit breaker with the given configuration.
    #[must_use]
    pub fn new(config: CircuitBreakerConfig) -> Self {
        Self {
            config,
            state: AtomicU64::new(Self::pack_state(CircuitState::Closed, 0, false)),
            state_mutex: Mutex::new(()),
            consecutive_failures: AtomicU32::new(0),
            consecutive_successes: AtomicU32::new(0),
            last_trip_time_ms: AtomicU64::new(0),
            epoch: Instant::now(),
            trip_count: AtomicU64::new(0),
            reset_count: AtomicU64::new(0),
            skip_count: AtomicU64::new(0),
            probe_count: AtomicU64::new(0),
            probe_success_count: AtomicU64::new(0),
        }
    }

    /// Creates a circuit breaker with default configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(CircuitBreakerConfig::default())
    }

    /// Acquire owned admission for quality-tier work.
    ///
    /// Returns `None` when the circuit is open or when another `HalfOpen`
    /// probe is already in flight. A `Closed` admission is unowned; a
    /// `HalfOpen` admission carries the single epoch-bound RAII probe permit.
    /// Acquire this only after all non-breaker quality eligibility checks have
    /// passed, because the permit is what reserves scarce probe capacity.
    ///
    /// The probe-occupied bit, state, and epoch are one atomic word. Winning
    /// the `Open → HalfOpen` transition and taking the first probe slot is
    /// therefore indivisible, and any later state transition invalidates the
    /// permit's epoch without a separate flag that could drift.
    pub fn acquire_quality_admission(&self) -> (Option<QualityAdmission<'_>>, Vec<EvidenceRecord>) {
        if !self.config.enabled {
            return (Some(self.closed_admission()), Vec::new());
        }

        let _state_guard = self.lock_state();
        loop {
            let packed = self.state.load(Ordering::Acquire);
            let (state, epoch, probe_occupied) = Self::unpack_state(packed);
            match state {
                CircuitState::Closed => {
                    return (Some(self.closed_admission()), Vec::new());
                }
                CircuitState::Open => {
                    let elapsed_ms = self.elapsed_ms();
                    let trip_time = self.last_trip_time_ms.load(Ordering::Acquire);
                    if elapsed_ms.saturating_sub(trip_time) < self.config.half_open_interval_ms {
                        self.skip_count.fetch_add(1, Ordering::Relaxed);
                        return (None, Vec::new());
                    }

                    let probe_epoch = Self::next_epoch(epoch);
                    let desired = Self::pack_state(CircuitState::HalfOpen, probe_epoch, true);
                    if self
                        .state
                        .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        continue;
                    }
                    self.consecutive_successes.store(0, Ordering::Release);
                    self.probe_count.fetch_add(1, Ordering::Relaxed);

                    let evidence = EvidenceRecord::new(
                        EvidenceEventType::Transition,
                        ReasonCode::DECISION_PROBE_SENT,
                        "Circuit breaker half-open interval elapsed; sending probe query",
                        Severity::Info,
                        PipelineState::Probing,
                        "circuit_breaker",
                    )
                    .with_action(PipelineAction::ProbeQuality);

                    return (Some(self.probe_admission(probe_epoch)), vec![evidence]);
                }
                CircuitState::HalfOpen => {
                    if probe_occupied {
                        self.skip_count.fetch_add(1, Ordering::Relaxed);
                        return (None, Vec::new());
                    }
                    let desired = Self::pack_state(CircuitState::HalfOpen, epoch, true);
                    if self
                        .state
                        .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        continue;
                    }
                    self.probe_count.fetch_add(1, Ordering::Relaxed);
                    return (Some(self.probe_admission(epoch)), Vec::new());
                }
            }
        }
    }

    /// Record the outcome of ordinary quality work admitted while `Closed`.
    ///
    /// `HalfOpen` outcomes are accepted only through an epoch-bound
    /// [`QualityAdmission`]. Calling this method directly in `HalfOpen` or
    /// `Open` is deliberately a no-op: an unowned outcome cannot prove which
    /// probe epoch it belongs to and must never reset or reopen the circuit.
    ///
    /// Returns evidence records for any state transitions.
    pub fn record_outcome(&self, outcome: &QualityOutcome) -> Vec<EvidenceRecord> {
        if !self.config.enabled || self.current_state() != CircuitState::Closed {
            return Vec::new();
        }

        if self.outcome_is_failure(outcome) {
            let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
            if failures >= self.config.failure_threshold {
                return self.trip();
            }
        } else {
            // Reset failure count on success
            self.consecutive_failures.store(0, Ordering::Release);
        }
        Vec::new()
    }

    /// Get the current state of the circuit breaker.
    #[must_use]
    pub fn pipeline_state(&self) -> PipelineState {
        match self.current_state() {
            CircuitState::Closed => PipelineState::Nominal,
            CircuitState::Open => PipelineState::CircuitOpen,
            CircuitState::HalfOpen => PipelineState::Probing,
        }
    }

    /// Whether the circuit is currently open (quality tier should be skipped).
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.current_state() == CircuitState::Open
    }

    /// Whether the circuit is in half-open (probing) state.
    #[must_use]
    pub fn is_half_open(&self) -> bool {
        self.current_state() == CircuitState::HalfOpen
    }

    /// Whether the circuit is closed (normal operation).
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.current_state() == CircuitState::Closed
    }

    /// Snapshot of observable circuit breaker metrics.
    #[must_use]
    pub fn metrics(&self) -> CircuitMetrics {
        CircuitMetrics {
            trips: self.trip_count.load(Ordering::Relaxed),
            resets: self.reset_count.load(Ordering::Relaxed),
            queries_skipped: self.skip_count.load(Ordering::Relaxed),
            probes_attempted: self.probe_count.load(Ordering::Relaxed),
            probes_succeeded: self.probe_success_count.load(Ordering::Relaxed),
        }
    }

    /// Current configuration.
    #[must_use]
    pub const fn config(&self) -> &CircuitBreakerConfig {
        &self.config
    }

    /// Manually trip the circuit breaker (for testing or operator override).
    ///
    /// Unconditionally transitions to Open regardless of current state,
    /// invalidating every outstanding probe permit. Returns evidence records
    /// for the state transition.
    pub fn force_open(&self) -> Vec<EvidenceRecord> {
        {
            let _state_guard = self.lock_state();
            self.transition_state_locked(CircuitState::Open);
            self.last_trip_time_ms
                .store(self.elapsed_ms(), Ordering::Release);
            self.consecutive_failures.store(0, Ordering::Release);
            self.trip_count.fetch_add(1, Ordering::Relaxed);
        }

        let evidence = EvidenceRecord::new(
            EvidenceEventType::Transition,
            ReasonCode::CIRCUIT_OPEN_FAILURES,
            "Circuit breaker force-opened by operator",
            Severity::Warn,
            PipelineState::CircuitOpen,
            "circuit_breaker",
        )
        .with_action(PipelineAction::OpenCircuit);

        tracing::warn!("circuit breaker force-opened");
        vec![evidence]
    }

    /// Manually reset the circuit breaker (for testing or operator override).
    ///
    /// Unconditionally transitions to Closed regardless of current state,
    /// invalidating every outstanding probe permit. Returns evidence records
    /// for the state transition.
    pub fn force_close(&self) -> Vec<EvidenceRecord> {
        {
            let _state_guard = self.lock_state();
            self.transition_state_locked(CircuitState::Closed);
            self.consecutive_failures.store(0, Ordering::Release);
            self.consecutive_successes.store(0, Ordering::Release);
            self.reset_count.fetch_add(1, Ordering::Relaxed);
        }

        let evidence = EvidenceRecord::new(
            EvidenceEventType::Transition,
            ReasonCode::CIRCUIT_CLOSE_RECOVERY,
            "Circuit breaker force-closed by operator",
            Severity::Info,
            PipelineState::Nominal,
            "circuit_breaker",
        )
        .with_action(PipelineAction::CloseCircuit);

        tracing::info!("circuit breaker force-closed");
        vec![evidence]
    }

    // ─── Internal ───────────────────────────────────────────────────

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ()> {
        self.state_mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    const STATE_MASK: u64 = 0b11;
    const PROBE_OCCUPIED: u64 = 0b100;
    const EPOCH_SHIFT: u32 = 3;

    const fn pack_state(state: CircuitState, epoch: u64, probe_occupied: bool) -> u64 {
        (epoch << Self::EPOCH_SHIFT)
            | state as u64
            | if probe_occupied {
                Self::PROBE_OCCUPIED
            } else {
                0
            }
    }

    const fn unpack_state(packed: u64) -> (CircuitState, u64, bool) {
        (
            CircuitState::from_u64(packed & Self::STATE_MASK),
            packed >> Self::EPOCH_SHIFT,
            (packed & Self::PROBE_OCCUPIED) != 0,
        )
    }

    const fn next_epoch(epoch: u64) -> u64 {
        epoch.wrapping_add(1)
    }

    fn closed_admission(&self) -> QualityAdmission<'_> {
        QualityAdmission {
            breaker: self,
            probe: None,
        }
    }

    fn probe_admission(&self, epoch: u64) -> QualityAdmission<'_> {
        QualityAdmission {
            breaker: self,
            probe: Some(QualityProbePermit {
                breaker: self,
                epoch,
            }),
        }
    }

    fn current_state(&self) -> CircuitState {
        Self::unpack_state(self.state.load(Ordering::Acquire)).0
    }

    #[allow(clippy::cast_possible_truncation)] // u128→u64: uptime >584M years would truncate
    fn elapsed_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    fn outcome_is_failure(&self, outcome: &QualityOutcome) -> bool {
        match outcome {
            QualityOutcome::Success {
                latency_ms,
                tau_improvement,
            } => {
                *latency_ms > self.config.latency_threshold_ms
                    // NaN tau_improvement or NaN improvement_threshold → treat as
                    // failure (we cannot confirm quality tier was useful).
                    || !tau_improvement.is_finite()
                    || *tau_improvement < self.config.improvement_threshold
            }
            QualityOutcome::Slow { .. }
            | QualityOutcome::NotUseful { .. }
            | QualityOutcome::Error => true,
        }
    }

    fn transition_state_locked(&self, target: CircuitState) {
        loop {
            let packed = self.state.load(Ordering::Acquire);
            let (_, epoch, _) = Self::unpack_state(packed);
            let desired = Self::pack_state(target, Self::next_epoch(epoch), false);
            if self
                .state
                .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
        }
    }

    #[allow(dead_code)]
    fn transition_state(&self, target: CircuitState) {
        let _state_guard = self.lock_state();
        self.transition_state_locked(target);
    }

    fn release_probe(&self, probe_epoch: u64) {
        let _state_guard = self.lock_state();
        loop {
            let packed = self.state.load(Ordering::Acquire);
            let (state, epoch, occupied) = Self::unpack_state(packed);
            if state != CircuitState::HalfOpen || epoch != probe_epoch || !occupied {
                return;
            }
            let desired = Self::pack_state(CircuitState::HalfOpen, epoch, false);
            if self
                .state
                .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
        }
    }

    fn record_probe_outcome(
        &self,
        probe_epoch: u64,
        outcome: &QualityOutcome,
    ) -> Vec<EvidenceRecord> {
        if !self.config.enabled {
            return Vec::new();
        }
        let is_failure = self.outcome_is_failure(outcome);

        let _state_guard = self.lock_state();
        loop {
            let packed = self.state.load(Ordering::Acquire);
            let (state, epoch, occupied) = Self::unpack_state(packed);
            if state != CircuitState::HalfOpen || epoch != probe_epoch || !occupied {
                // Stale or unowned completion: the epoch is the only thing
                // that can prove this outcome belongs to the live probe.
                return Vec::new();
            }

            if is_failure {
                let desired = Self::pack_state(CircuitState::Open, Self::next_epoch(epoch), false);
                if self
                    .state
                    .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                self.last_trip_time_ms
                    .store(self.elapsed_ms(), Ordering::Release);
                self.consecutive_failures.store(0, Ordering::Release);
                self.consecutive_successes.store(0, Ordering::Release);

                let evidence = EvidenceRecord::new(
                    EvidenceEventType::Transition,
                    ReasonCode::DECISION_PROBE_FAILURE,
                    "Probe query failed; circuit breaker re-opened",
                    Severity::Warn,
                    PipelineState::CircuitOpen,
                    "circuit_breaker",
                )
                .with_action(PipelineAction::OpenCircuit);

                return vec![evidence];
            }

            let successes = self
                .consecutive_successes
                .load(Ordering::Acquire)
                .saturating_add(1);
            let should_reset = successes >= self.config.reset_threshold;
            let desired = if should_reset {
                Self::pack_state(CircuitState::Closed, Self::next_epoch(epoch), false)
            } else {
                Self::pack_state(CircuitState::HalfOpen, epoch, false)
            };
            if self
                .state
                .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }

            self.probe_success_count.fetch_add(1, Ordering::Relaxed);
            if should_reset {
                self.consecutive_failures.store(0, Ordering::Release);
                self.consecutive_successes.store(0, Ordering::Release);
                self.reset_count.fetch_add(1, Ordering::Relaxed);

                let evidence = EvidenceRecord::new(
                    EvidenceEventType::Transition,
                    ReasonCode::CIRCUIT_CLOSE_RECOVERY,
                    format!(
                        "Quality tier recovered after {} consecutive successful probes; circuit breaker reset",
                        self.config.reset_threshold,
                    ),
                    Severity::Info,
                    PipelineState::Nominal,
                    "circuit_breaker",
                )
                .with_action(PipelineAction::CloseCircuit);

                tracing::info!("circuit breaker reset: quality tier re-enabled");
                return vec![evidence];
            }

            self.consecutive_successes
                .store(successes, Ordering::Release);
            return Vec::new();
        }
    }

    fn trip(&self) -> Vec<EvidenceRecord> {
        let _state_guard = self.lock_state();
        loop {
            let packed = self.state.load(Ordering::Acquire);
            let (state, epoch, _) = Self::unpack_state(packed);
            if state != CircuitState::Closed {
                return Vec::new();
            }
            let desired = Self::pack_state(CircuitState::Open, Self::next_epoch(epoch), false);
            if self
                .state
                .compare_exchange(packed, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            self.last_trip_time_ms
                .store(self.elapsed_ms(), Ordering::Release);
            self.consecutive_failures.store(0, Ordering::Release);
            self.trip_count.fetch_add(1, Ordering::Relaxed);

            let evidence = EvidenceRecord::new(
                EvidenceEventType::Transition,
                ReasonCode::CIRCUIT_OPEN_FAILURES,
                format!(
                    "Quality tier failed {} consecutive times; circuit breaker tripped",
                    self.config.failure_threshold,
                ),
                Severity::Warn,
                PipelineState::CircuitOpen,
                "circuit_breaker",
            )
            .with_action(PipelineAction::OpenCircuit);

            tracing::warn!(
                failures = self.config.failure_threshold,
                "circuit breaker tripped: quality tier disabled"
            );

            return vec![evidence];
        }
    }
}

impl std::fmt::Debug for CircuitBreaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CircuitBreaker")
            .field("state", &self.current_state())
            .field(
                "consecutive_failures",
                &self.consecutive_failures.load(Ordering::Relaxed),
            )
            .field(
                "consecutive_successes",
                &self.consecutive_successes.load(Ordering::Relaxed),
            )
            .field("trips", &self.trip_count.load(Ordering::Relaxed))
            .field("resets", &self.reset_count.load(Ordering::Relaxed))
            .field("queries_skipped", &self.skip_count.load(Ordering::Relaxed))
            .field(
                "probes_attempted",
                &self.probe_count.load(Ordering::Relaxed),
            )
            .field(
                "probes_succeeded",
                &self.probe_success_count.load(Ordering::Relaxed),
            )
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            enabled: true,
            failure_threshold: 3,
            latency_threshold_ms: 200,
            improvement_threshold: 0.05,
            half_open_interval_ms: 50, // Short for testing
            reset_threshold: 2,
        }
    }

    fn acquire_quality(
        cb: &CircuitBreaker,
    ) -> (bool, Option<QualityAdmission<'_>>, Vec<EvidenceRecord>) {
        let (admission, evidence) = cb.acquire_quality_admission();
        (admission.is_none(), admission, evidence)
    }

    // ─── Initial State ──────────────────────────────────────────────

    #[test]
    fn initial_state_is_closed() {
        let cb = CircuitBreaker::new(test_config());
        assert!(cb.is_closed());
        assert!(!cb.is_open());
        assert!(!cb.is_half_open());
        assert_eq!(cb.pipeline_state(), PipelineState::Nominal);
    }

    #[test]
    fn closed_does_not_skip_quality() {
        let cb = CircuitBreaker::new(test_config());
        let (skip, admission, evidence) = acquire_quality(&cb);
        assert!(!skip);
        assert!(admission.is_some());
        assert!(evidence.is_empty());
    }

    // ─── Tripping ───────────────────────────────────────────────────

    #[test]
    fn trips_after_consecutive_failures() {
        let cb = CircuitBreaker::new(test_config());

        // Record failures below threshold
        for _ in 0..2 {
            let evidence = cb.record_outcome(&QualityOutcome::Error);
            assert!(evidence.is_empty());
            assert!(cb.is_closed());
        }

        // Third failure trips the breaker
        let evidence = cb.record_outcome(&QualityOutcome::Error);
        assert!(!evidence.is_empty());
        assert!(cb.is_open());
        assert_eq!(cb.pipeline_state(), PipelineState::CircuitOpen);
        assert_eq!(
            evidence[0].reason_code.as_str(),
            "circuit.open.consecutive_failures"
        );
    }

    #[test]
    fn success_resets_failure_count() {
        let cb = CircuitBreaker::new(test_config());

        // Two failures
        cb.record_outcome(&QualityOutcome::Error);
        cb.record_outcome(&QualityOutcome::Error);

        // One success resets the counter
        cb.record_outcome(&QualityOutcome::Success {
            latency_ms: 100,
            tau_improvement: 0.1,
        });

        // Two more failures shouldn't trip (counter was reset)
        cb.record_outcome(&QualityOutcome::Error);
        cb.record_outcome(&QualityOutcome::Error);
        assert!(cb.is_closed());

        // Third failure after reset trips
        let evidence = cb.record_outcome(&QualityOutcome::Error);
        assert!(!evidence.is_empty());
        assert!(cb.is_open());
    }

    #[test]
    fn slow_latency_counts_as_failure() {
        let cb = CircuitBreaker::new(test_config());

        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Slow { latency_ms: 300 });
        }
        assert!(cb.is_open());
    }

    #[test]
    fn low_tau_improvement_counts_as_failure() {
        let cb = CircuitBreaker::new(test_config());

        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::NotUseful {
                tau_improvement: 0.01,
            });
        }
        assert!(cb.is_open());
    }

    #[test]
    fn success_with_high_latency_counts_as_failure() {
        let cb = CircuitBreaker::new(test_config());

        // Success outcome but latency exceeds threshold
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Success {
                latency_ms: 300, // > 200ms threshold
                tau_improvement: 0.2,
            });
        }
        assert!(cb.is_open());
    }

    #[test]
    fn success_with_low_tau_counts_as_failure() {
        let cb = CircuitBreaker::new(test_config());

        // Success outcome but tau below threshold
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Success {
                latency_ms: 100,
                tau_improvement: 0.01, // < 0.05 threshold
            });
        }
        assert!(cb.is_open());
    }

    // ─── Open State ─────────────────────────────────────────────────

    #[test]
    fn open_skips_quality() {
        let cb = CircuitBreaker::new(test_config());

        // Trip the breaker
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        assert!(cb.is_open());

        // Should skip quality
        let (skip, admission, _) = acquire_quality(&cb);
        assert!(skip);
        assert!(admission.is_none());
    }

    // ─── Half-Open Transition ───────────────────────────────────────

    #[test]
    fn transitions_to_half_open_after_interval() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10, // Very short for testing
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Trip the breaker
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        assert!(cb.is_open());

        // Wait for the half-open interval
        std::thread::sleep(std::time::Duration::from_millis(20));

        // Should transition to half-open
        let (skip, admission, evidence) = acquire_quality(&cb);
        assert!(!skip);
        assert!(admission.as_ref().is_some_and(QualityAdmission::is_probe));
        assert!(cb.is_half_open());
        assert!(!evidence.is_empty());
        assert_eq!(evidence[0].pipeline_state, PipelineState::Probing);
    }

    // ─── Half-Open Recovery ─────────────────────────────────────────

    #[test]
    fn half_open_recovers_after_successes() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            reset_threshold: 2,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Trip the breaker
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }

        // Wait and transition to half-open
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (skip, first, _) = acquire_quality(&cb);
        assert!(!skip);
        assert!(cb.is_half_open());

        // First success releases the probe slot without closing the circuit.
        let first = first.expect("first probe admission");
        let evidence = first.record_outcome(&QualityOutcome::Success {
            latency_ms: 100,
            tau_improvement: 0.1,
        });
        assert!(evidence.is_empty()); // Not enough successes yet
        assert!(cb.is_half_open());

        // The next success is a separately admitted probe in the same epoch.
        let (skip, second, _) = acquire_quality(&cb);
        assert!(!skip);
        let second = second.expect("second probe admission");
        let evidence = second.record_outcome(&QualityOutcome::Success {
            latency_ms: 100,
            tau_improvement: 0.1,
        });
        assert!(!evidence.is_empty());
        assert!(cb.is_closed());
        assert_eq!(evidence[0].reason_code.as_str(), "circuit.close.recovery");
    }

    #[test]
    fn half_open_failure_reopens_circuit() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Trip the breaker
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }

        // Wait and transition to half-open
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, admission, _) = acquire_quality(&cb);
        assert!(cb.is_half_open());

        // Failure in half-open → back to open
        let evidence = admission
            .expect("probe admission")
            .record_outcome(&QualityOutcome::Error);
        assert!(cb.is_open());
        assert!(!evidence.is_empty());
        assert_eq!(evidence[0].reason_code.as_str(), "decision.probe.failure");
    }

    // ─── Disabled ───────────────────────────────────────────────────

    #[test]
    fn disabled_never_skips() {
        let config = CircuitBreakerConfig {
            enabled: false,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Record many failures
        for _ in 0..10 {
            let evidence = cb.record_outcome(&QualityOutcome::Error);
            assert!(evidence.is_empty());
        }

        let (skip, admission, _) = acquire_quality(&cb);
        assert!(!skip);
        assert!(admission.is_some());
    }

    // ─── Metrics ────────────────────────────────────────────────────

    #[test]
    fn metrics_track_trips_and_skips() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Initial metrics
        let m = cb.metrics();
        assert_eq!(m.trips, 0);
        assert_eq!(m.queries_skipped, 0);

        // Trip the breaker
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        assert_eq!(cb.metrics().trips, 1);

        // Skip some queries
        let _ = acquire_quality(&cb);
        let _ = acquire_quality(&cb);
        assert_eq!(cb.metrics().queries_skipped, 2);
    }

    #[test]
    fn metrics_track_probes() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            reset_threshold: 2,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Trip
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }

        // Wait and probe
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, admission, _) = acquire_quality(&cb);
        assert_eq!(cb.metrics().probes_attempted, 1);

        // Successful probe
        let _ = admission
            .expect("probe admission")
            .record_outcome(&QualityOutcome::Success {
                latency_ms: 100,
                tau_improvement: 0.1,
            });
        assert_eq!(cb.metrics().probes_succeeded, 1);
    }

    #[test]
    fn metrics_track_resets() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            reset_threshold: 1,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Trip and recover
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }

        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, admission, _) = acquire_quality(&cb);
        let _ = admission
            .expect("probe admission")
            .record_outcome(&QualityOutcome::Success {
                latency_ms: 100,
                tau_improvement: 0.1,
            });

        assert_eq!(cb.metrics().resets, 1);
        assert_eq!(cb.metrics().trips, 1);
    }

    // ─── Force Operations ───────────────────────────────────────────

    #[test]
    fn force_open_trips_immediately() {
        let cb = CircuitBreaker::new(test_config());
        assert!(cb.is_closed());

        let evidence = cb.force_open();
        assert!(cb.is_open());
        assert!(!evidence.is_empty());
    }

    #[test]
    fn force_close_resets_immediately() {
        let cb = CircuitBreaker::new(test_config());

        // Trip first
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        assert!(cb.is_open());

        let evidence = cb.force_close();
        assert!(cb.is_closed());
        assert!(!evidence.is_empty());
    }

    // ─── Edge Cases ─────────────────────────────────────────────────

    #[test]
    fn default_config_values() {
        let config = CircuitBreakerConfig::default();
        assert!(config.enabled);
        assert_eq!(config.failure_threshold, 5);
        assert_eq!(config.latency_threshold_ms, 500);
        assert!((config.improvement_threshold - 0.05).abs() < f64::EPSILON);
        assert_eq!(config.half_open_interval_ms, 30_000);
        assert_eq!(config.reset_threshold, 3);
    }

    #[test]
    fn config_serde_roundtrip() {
        let config = test_config();
        let json = serde_json::to_string(&config).unwrap();
        let decoded: CircuitBreakerConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, config);
    }

    #[test]
    fn metrics_serde_roundtrip() {
        let metrics = CircuitMetrics {
            trips: 3,
            resets: 1,
            queries_skipped: 42,
            probes_attempted: 4,
            probes_succeeded: 2,
        };
        let json = serde_json::to_string(&metrics).unwrap();
        let decoded: CircuitMetrics = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.trips, metrics.trips);
        assert_eq!(decoded.resets, metrics.resets);
        assert_eq!(decoded.queries_skipped, metrics.queries_skipped);
    }

    #[test]
    fn debug_format() {
        let cb = CircuitBreaker::new(test_config());
        let debug = format!("{cb:?}");
        assert!(debug.contains("CircuitBreaker"));
        assert!(debug.contains("Closed"));
    }

    // ─── Full Lifecycle ─────────────────────────────────────────────

    #[test]
    fn full_lifecycle_closed_open_halfopen_closed() {
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            half_open_interval_ms: 10,
            reset_threshold: 1,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Phase 1: Closed
        assert!(cb.is_closed());
        let (skip, _, _) = acquire_quality(&cb);
        assert!(!skip);

        // Phase 2: Trip → Open
        cb.record_outcome(&QualityOutcome::Error);
        cb.record_outcome(&QualityOutcome::Error);
        assert!(cb.is_open());

        // Phase 3: Skip queries while open
        let (skip, admission, _) = acquire_quality(&cb);
        assert!(skip);
        assert!(admission.is_none());

        // Phase 4: Wait → HalfOpen
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (skip, admission, _) = acquire_quality(&cb);
        assert!(!skip);
        assert!(cb.is_half_open());

        // Phase 5: Probe succeeds → Closed
        let _ = admission
            .expect("probe admission")
            .record_outcome(&QualityOutcome::Success {
                latency_ms: 50,
                tau_improvement: 0.2,
            });
        assert!(cb.is_closed());

        // Verify metrics tell the full story
        let m = cb.metrics();
        assert_eq!(m.trips, 1);
        assert_eq!(m.resets, 1);
        assert_eq!(m.queries_skipped, 1);
        assert_eq!(m.probes_attempted, 1);
        assert_eq!(m.probes_succeeded, 1);
    }

    // ─── bd-3gmt tests begin ───

    #[test]
    fn config_debug_clone() {
        let config = test_config();
        let cloned = config.clone();
        assert_eq!(config, cloned);
        let dbg = format!("{config:?}");
        assert!(dbg.contains("CircuitBreakerConfig"));
        assert!(dbg.contains("failure_threshold"));
    }

    #[test]
    fn circuit_metrics_debug_clone_default() {
        let m = CircuitMetrics::default();
        assert_eq!(m.trips, 0);
        assert_eq!(m.resets, 0);
        assert_eq!(m.queries_skipped, 0);
        assert_eq!(m.probes_attempted, 0);
        assert_eq!(m.probes_succeeded, 0);

        let cloned = m.clone();
        assert_eq!(cloned.trips, 0);

        let dbg = format!("{m:?}");
        assert!(dbg.contains("CircuitMetrics"));
    }

    #[test]
    fn quality_outcome_debug() {
        let outcomes = vec![
            QualityOutcome::Success {
                latency_ms: 100,
                tau_improvement: 0.1,
            },
            QualityOutcome::Slow { latency_ms: 500 },
            QualityOutcome::NotUseful {
                tau_improvement: 0.01,
            },
            QualityOutcome::Error,
        ];
        for o in &outcomes {
            let dbg = format!("{o:?}");
            assert!(!dbg.is_empty());
        }
    }

    #[test]
    fn with_defaults_constructor() {
        let cb = CircuitBreaker::with_defaults();
        assert!(cb.is_closed());
        assert_eq!(cb.config().failure_threshold, 5);
        assert_eq!(cb.config().latency_threshold_ms, 500);
        assert_eq!(cb.config().half_open_interval_ms, 30_000);
        assert_eq!(cb.config().reset_threshold, 3);
    }

    #[test]
    fn config_accessor() {
        let config = test_config();
        let cb = CircuitBreaker::new(config.clone());
        assert_eq!(cb.config().failure_threshold, config.failure_threshold);
        assert_eq!(
            cb.config().latency_threshold_ms,
            config.latency_threshold_ms
        );
        assert!(cb.config().enabled);
    }

    #[test]
    fn force_close_when_already_closed() {
        let cb = CircuitBreaker::new(test_config());
        assert!(cb.is_closed());
        let evidence = cb.force_close();
        assert!(cb.is_closed());
        // Still emits evidence (reset transition)
        assert!(!evidence.is_empty());
    }

    #[test]
    fn force_open_when_already_open() {
        let cb = CircuitBreaker::new(test_config());
        cb.force_open();
        assert!(cb.is_open());
        let evidence = cb.force_open();
        assert!(cb.is_open());
        // Still emits evidence
        assert!(!evidence.is_empty());
        assert_eq!(cb.metrics().trips, 2);
    }

    #[test]
    fn multiple_trip_reset_cycles() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            reset_threshold: 1,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        for cycle in 0..3u64 {
            // Trip
            for _ in 0..3 {
                cb.record_outcome(&QualityOutcome::Error);
            }
            assert!(cb.is_open());

            // Wait and recover
            std::thread::sleep(std::time::Duration::from_millis(20));
            let (_, admission, _) = acquire_quality(&cb);
            assert!(cb.is_half_open());
            let _ = admission
                .expect("probe admission")
                .record_outcome(&QualityOutcome::Success {
                    latency_ms: 50,
                    tau_improvement: 0.2,
                });
            assert!(cb.is_closed());

            assert_eq!(cb.metrics().trips, cycle + 1);
            assert_eq!(cb.metrics().resets, cycle + 1);
        }
    }

    #[test]
    fn record_outcome_in_open_state() {
        let cb = CircuitBreaker::new(test_config());

        // Trip the breaker
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        assert!(cb.is_open());

        // Recording outcome while open is a no-op (defensive path)
        let evidence = cb.record_outcome(&QualityOutcome::Success {
            latency_ms: 50,
            tau_improvement: 0.5,
        });
        assert!(evidence.is_empty());
        assert!(cb.is_open()); // Still open
    }

    #[test]
    fn pipeline_state_all_variants() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Closed -> Nominal
        assert_eq!(cb.pipeline_state(), PipelineState::Nominal);

        // Trip -> CircuitOpen
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        assert_eq!(cb.pipeline_state(), PipelineState::CircuitOpen);

        // Wait -> HalfOpen -> Probing
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, _admission, _) = acquire_quality(&cb);
        assert_eq!(cb.pipeline_state(), PipelineState::Probing);
    }

    #[test]
    fn half_open_admits_one_probe_and_dropped_permit_releases_slot() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        // Trip and transition to half-open.
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (skip, first, evidence) = acquire_quality(&cb);
        assert!(!skip);
        assert!(first.as_ref().is_some_and(QualityAdmission::is_probe));
        assert!(!evidence.is_empty());

        // A concurrent query cannot pile onto the live HalfOpen probe.
        let (skip, concurrent, evidence) = acquire_quality(&cb);
        assert!(skip);
        assert!(concurrent.is_none());
        assert!(evidence.is_empty());

        // Dropping the future/query before it records an outcome releases the
        // slot without manufacturing either a success or a failure.
        drop(first);
        let (skip, replacement, _) = acquire_quality(&cb);
        assert!(!skip);
        assert!(replacement.as_ref().is_some_and(QualityAdmission::is_probe));
        let metrics = cb.metrics();
        assert_eq!(metrics.probes_attempted, 2);
        assert_eq!(metrics.probes_succeeded, 0);
        assert!(cb.is_half_open());
    }

    #[test]
    fn half_open_probe_admission_is_single_flight_across_threads() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            ..test_config()
        };
        let cb = std::sync::Arc::new(CircuitBreaker::new(config));
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));

        const THREADS: usize = 8;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let cb = std::sync::Arc::clone(&cb);
            let barrier = std::sync::Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let (admission, _) = cb.acquire_quality_admission();
                let admitted = admission.is_some();
                // Keep any winning permit occupied until every contender has
                // made its admission decision.
                barrier.wait();
                admitted
            }));
        }

        let winners = handles
            .into_iter()
            .map(|handle| usize::from(handle.join().expect("admission thread")))
            .sum::<usize>();
        assert_eq!(winners, 1);
        let metrics = cb.metrics();
        assert_eq!(metrics.probes_attempted, 1);
        assert_eq!(metrics.queries_skipped, (THREADS - 1) as u64);
        assert!(cb.is_half_open());
    }

    #[test]
    fn stale_epoch_probe_outcomes_cannot_acknowledge_or_reopen_new_epoch() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            reset_threshold: 1,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);

        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));

        // Hold a permit across an operator state transition. The transition
        // advances the epoch, making this completed-later probe stale.
        let (_, stale_success, _) = acquire_quality(&cb);
        let stale_success = stale_success.expect("old-epoch admission");

        cb.force_open();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, live, _) = acquire_quality(&cb);
        let live = live.expect("new-epoch probe admission");

        let evidence = stale_success.record_outcome(&QualityOutcome::Success {
            latency_ms: 50,
            tau_improvement: 0.5,
        });
        assert!(evidence.is_empty());
        assert!(cb.is_half_open());
        assert_eq!(cb.metrics().probes_succeeded, 0);
        assert_eq!(cb.metrics().resets, 0);

        // The live permit remains valid after the stale write is ignored.
        let evidence = live.record_outcome(&QualityOutcome::Success {
            latency_ms: 50,
            tau_improvement: 0.5,
        });
        assert!(!evidence.is_empty());
        assert!(cb.is_closed());
        assert_eq!(cb.metrics().resets, 1);

        // A stale failure from an invalidated probe must not reopen a newer
        // epoch either.
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, stale_failure, _) = acquire_quality(&cb);
        let stale_failure = stale_failure.expect("old failing-epoch admission");
        cb.force_open();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, live_failure_probe, _) = acquire_quality(&cb);
        assert!(live_failure_probe.is_some());
        let evidence = stale_failure.record_outcome(&QualityOutcome::Error);
        assert!(evidence.is_empty());
        assert!(cb.is_half_open());
    }

    #[test]
    fn unowned_halfopen_completion_is_ignored() {
        let config = CircuitBreakerConfig {
            half_open_interval_ms: 10,
            reset_threshold: 1,
            ..test_config()
        };
        let cb = CircuitBreaker::new(config);
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (_, admission, _) = acquire_quality(&cb);
        assert!(admission.is_some());

        let evidence = cb.record_outcome(&QualityOutcome::Success {
            latency_ms: 50,
            tau_improvement: 0.5,
        });
        assert!(evidence.is_empty());
        assert!(cb.is_half_open());
        assert_eq!(cb.metrics().probes_succeeded, 0);
    }

    #[test]
    fn debug_format_shows_open_state() {
        let cb = CircuitBreaker::new(test_config());
        for _ in 0..3 {
            cb.record_outcome(&QualityOutcome::Error);
        }
        let dbg = format!("{cb:?}");
        assert!(dbg.contains("Open"));
        assert!(dbg.contains("trips"));
    }

    #[test]
    fn metrics_serde_all_fields() {
        let metrics = CircuitMetrics {
            trips: 10,
            resets: 5,
            queries_skipped: 100,
            probes_attempted: 8,
            probes_succeeded: 5,
        };
        let json = serde_json::to_string(&metrics).unwrap();
        let decoded: CircuitMetrics = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.trips, 10);
        assert_eq!(decoded.resets, 5);
        assert_eq!(decoded.queries_skipped, 100);
        assert_eq!(decoded.probes_attempted, 8);
        assert_eq!(decoded.probes_succeeded, 5);
    }

    // ─── bd-3gmt tests end ───
}
