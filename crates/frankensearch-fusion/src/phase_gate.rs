//! Sequential testing phase gate using e-processes (anytime-valid).
//!
//! An e-process accumulates evidence over queries and can be checked at **any**
//! time without multiple-testing correction. When the running e-value crosses
//! `1/alpha`, the decision is statistically guaranteed (Ville's inequality).
//!
//! # Integration
//!
//! The phase gate sits alongside `TwoTierSearcher`:
//! - Before quality embedding: check `gate.decision()`.
//! - If `SkipQuality`: skip Phase 2 entirely.
//! - After each query: `gate.update(observation)`.
//! - If `AlwaysRefine`: always run Phase 2.
//!
//! # References
//!
//! - Ramdas et al. (2020) "Admissible Anytime-Valid Sequential Testing"
//! - Grünwald et al. (2019) "Safe Testing"

use serde::{Deserialize, Serialize};

use frankensearch_core::decision_plane::{
    EvidenceEventType, EvidenceRecord, PipelineAction, PipelineState, ReasonCode, Severity,
};

/// Fixed betting stake. Because the normalized payoff is bounded to `[-1, 1]`,
/// every per-step e-factor lies in `[0.5, 1.5]`; no upward or downward clamp is
/// part of the statistical construction.
const BETTING_STAKE: f64 = 0.5;
/// Weight of the bounded score-sign payoff in the combined payoff.
const SCORE_PAYOFF_WEIGHT: f64 = 0.75;
/// Weight of the bounded user-engagement payoff in the combined payoff.
const USER_PAYOFF_WEIGHT: f64 = 0.25;

// ─── Decision ─────────────────────────────────────────────────────────────────

/// Phase transition decision reached by accumulated evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhaseDecision {
    /// Evidence: fast tier is sufficient, quality tier adds negligible value.
    SkipQuality,
    /// Evidence: quality tier materially improves results.
    AlwaysRefine,
}

// ─── Observation ──────────────────────────────────────────────────────────────

/// Per-query observation fed into the e-process.
#[derive(Debug, Clone)]
pub struct PhaseObservation {
    /// Best score from fast tier only.
    pub fast_score: f64,
    /// Best score from quality tier (after blend/rerank).
    pub quality_score: f64,
    /// Whether the user interacted with a quality-promoted result.
    /// `None` if no feedback is available (e.g. batch mode).
    pub user_signal: Option<bool>,
}

// ─── Configuration ────────────────────────────────────────────────────────────

/// Configuration for the sequential testing phase gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseGateConfig {
    /// Family-wise significance level for the two-sided gate. Each arm is
    /// thresholded at `alpha/2`, so a simultaneous no-effect null controls the
    /// probability of *either* anytime decision at `alpha` by the union bound.
    /// Default: 0.05 (95% confidence).
    pub alpha: f64,
    /// Maximum queries in one evidence-collection epoch. Reaching this cap does
    /// **not** force a majority-vote decision (that would not be anytime-valid);
    /// it closes the epoch undecided unless an e-process threshold was crossed.
    /// Default: 500.
    pub timeout_queries: u64,
    /// Minimum score delta considered meaningful. Observations with
    /// `|quality_score - fast_score|` below this are treated as ties.
    /// Default: 0.01.
    pub min_delta: f64,
    /// Whether the gate is enabled. When disabled, no decision is ever
    /// reached and the searcher always refines.
    /// Default: true.
    pub enabled: bool,
    /// Time-based expiry in milliseconds. If set, the accumulated evidence and
    /// any permanent decision will be reset if no updates occur within this window,
    /// allowing recovery from transient quality-tier lockouts.
    pub expiry_ms: Option<u64>,
}

impl Default for PhaseGateConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            timeout_queries: 500,
            min_delta: 0.01,
            enabled: true,
            expiry_ms: Some(1000 * 60 * 60), // 1 hour default expiry
        }
    }
}

// ─── Phase Gate ──────────────────────────────────────────────────────────────

/// Anytime-valid sequential testing gate for phase transition decisions.
///
/// # Statistical contract
///
/// At step `t` the observation is `X_t = (delta_t, U_t)`, where
/// `delta_t = quality_score - fast_score` must be finite, `U_t = 1` for
/// `Some(true)` user engagement, `U_t = -1` for `Some(false)`, and `U_t = 0`
/// when no feedback exists. The filtration is `F_t = sigma(X_1, ..., X_t)`
/// with `F_0` trivial; the law of each observation may otherwise adapt to the
/// past. The score component is the exactly odd, bounded transform
/// `q_t = sign(delta_t) * tanh(abs(delta_t))` outside the configured symmetric
/// tie dead-zone and zero inside it. The combined normalized payoff is
///
/// ```text
/// z_t = 0.75 q_t + 0.25 U_t,   z_t in [-1, 1].
/// ```
///
/// The refine arm tests the composite null `H0_refine`:
/// `E[z_t | F_{t-1}] <= 0` almost surely for every `t`. The skip arm tests
/// `H0_skip`: `E[-z_t | F_{t-1}] <= 0` almost surely for every `t`. In
/// particular, the canonical no-effect null — conditional sign-exchangeability
/// of `delta_t` about zero plus uninformative, sign-symmetric user engagement —
/// has `E[z_t | F_{t-1}] = 0` and belongs to both nulls. Adaptation and
/// correlation between the score and feedback components do not affect this
/// implication because expectation is linear and each component is centered
/// under that canonical null.
///
/// With fixed stake `lambda = 0.5`, the per-step factors are
/// `e_refine,t = 1 + lambda z_t` and `e_skip,t = 1 - lambda z_t`. Both are
/// strictly positive and lie in `[0.5, 1.5]` without clamping. By construction
/// `E[e_arm,t | F_{t-1}] <= 1` under that arm's null for every step and every
/// past history, so each product `E_arm,t = prod_s e_arm,s` is a non-negative
/// supermartingale (an e-process). Ville's inequality therefore controls the
/// probability that an arm ever rejects its null. Each arm uses level
/// `alpha/2` (threshold `2/alpha`); under the simultaneous no-effect point the
/// union bound controls either false phase decision at family-wise level
/// `alpha` under arbitrary optional stopping.
///
/// The legacy [`Self::e_value`] accessor is the refine arm. The skip arm is
/// exposed separately through [`PhaseGateDiagnostics`]; `1 / e_value` is never
/// used as a decision statistic. Reaching `timeout_queries` closes the current
/// epoch undecided rather than forcing a statistically invalid majority-vote
/// decision. Manual or expiry resets start a new evidence epoch; the alpha
/// guarantee above applies within each uninterrupted epoch, and callers that
/// intentionally chain epochs must allocate alpha across them.
///
/// Thread-safety: this struct is **not** `Sync`. The `TwoTierSearcher` should
/// hold it behind a `Mutex` or update it from a single thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseGate {
    config: PhaseGateConfig,
    /// Running refine-arm e-value (product of per-query refine e-factors).
    /// Starts at 1.0 (no evidence). This field retains the historical
    /// `e_value` name for API and diagnostics compatibility.
    e_value: f64,
    /// Running skip-arm e-value. It is *not* derived as `1 / e_value`; doing so
    /// would not be an e-process. Older serialized gates predate this field and
    /// deserialize it as the neutral value 1.0.
    #[serde(default = "neutral_e_value")]
    skip_e_value: f64,
    /// Current decision, if any.
    decision: Option<PhaseDecision>,
    /// Number of observations since last reset.
    observations: u64,
    /// Running count of observations where quality was better.
    quality_wins: u64,
    /// Running count of observations where fast was better (or tied).
    fast_wins: u64,
    /// Whether the fixed-size evidence epoch closed without a decision.
    #[serde(default)]
    evidence_closed: bool,
    /// Timestamp of the last observation, used for expiry.
    #[serde(skip)]
    last_updated: Option<std::time::Instant>,
}

impl PhaseGate {
    /// Create a new phase gate with the given configuration.
    #[must_use]
    pub fn new(config: PhaseGateConfig) -> Self {
        Self {
            config,
            e_value: 1.0,
            skip_e_value: 1.0,
            decision: None,
            observations: 0,
            quality_wins: 0,
            fast_wins: 0,
            evidence_closed: false,
            last_updated: None,
        }
    }

    /// Create a new phase gate with default configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(PhaseGateConfig::default())
    }

    /// The current decision, if any.
    ///
    /// Returns `None` when evidence is insufficient or if the gate has expired.
    /// The caller should default to always refining when `None`.
    #[must_use]
    pub fn decision(&self) -> Option<PhaseDecision> {
        if self.is_expired() {
            None
        } else {
            self.decision
        }
    }

    /// Whether the gate recommends skipping the quality tier.
    #[must_use]
    pub fn should_skip_quality(&self) -> bool {
        self.decision() == Some(PhaseDecision::SkipQuality)
    }

    /// Returns `true` if the gate has expired due to lack of updates.
    fn is_expired(&self) -> bool {
        if let (Some(expiry), Some(last)) = (self.config.expiry_ms, self.last_updated) {
            u64::try_from(last.elapsed().as_millis()).unwrap_or(u64::MAX) > expiry
        } else {
            false
        }
    }

    /// Update the gate with a new observation.
    ///
    /// Returns evidence records for a decision or for closure of an evidence
    /// epoch. Non-finite score deltas are outside the documented observation
    /// space and are rejected without being counted as an observation.
    pub fn update(&mut self, obs: &PhaseObservation) -> Vec<EvidenceRecord> {
        let mut evidence = Vec::new();
        if self.is_expired() {
            evidence.extend(self.reset());
        }

        if !self.config.enabled || self.decision.is_some() || self.evidence_closed {
            return evidence;
        }

        let delta = obs.quality_score - obs.fast_score;
        if !delta.is_finite() {
            return evidence;
        }
        self.last_updated = Some(std::time::Instant::now());
        self.observations += 1;

        let refine_factor = self.compute_e_factor(delta, obs.user_signal);
        let skip_factor = self.compute_skip_e_factor(delta, obs.user_signal);
        self.e_value *= refine_factor;
        self.skip_e_value *= skip_factor;

        // Track win counts for diagnostics. These counts are descriptive only;
        // they are never a decision statistic.
        let min_delta = sanitize_min_delta(self.config.min_delta);
        if delta > min_delta {
            self.quality_wins += 1;
        } else {
            self.fast_wins += 1;
        }

        // Union-bound calibration: each of the two one-sided e-processes is
        // assigned alpha/2, so the simultaneous no-effect point controls either
        // anytime decision at the configured family-wise alpha.
        let threshold = 2.0 / sanitize_alpha(self.config.alpha);

        if self.e_value >= threshold {
            self.decision = Some(PhaseDecision::AlwaysRefine);
            evidence.push(self.make_decision_evidence(PhaseDecision::AlwaysRefine));
            return evidence;
        }

        if self.skip_e_value >= threshold {
            self.decision = Some(PhaseDecision::SkipQuality);
            evidence.push(self.make_decision_evidence(PhaseDecision::SkipQuality));
            return evidence;
        }

        if self.observations >= self.config.timeout_queries {
            self.evidence_closed = true;
            evidence.push(self.make_timeout_evidence());
            return evidence;
        }

        evidence
    }

    /// Reset the gate, clearing accumulated evidence and decision.
    ///
    /// Call this after index rebuilds or significant distribution shifts.
    pub fn reset(&mut self) -> Vec<EvidenceRecord> {
        let had_decision = self.decision.is_some();
        self.e_value = 1.0;
        self.skip_e_value = 1.0;
        self.decision = None;
        self.observations = 0;
        self.quality_wins = 0;
        self.fast_wins = 0;
        self.evidence_closed = false;

        if had_decision {
            vec![
                EvidenceRecord::new(
                    EvidenceEventType::Transition,
                    ReasonCode::DECISION_REFINE_NOMINAL,
                    "Phase gate reset; returning to undecided state",
                    Severity::Info,
                    PipelineState::Nominal,
                    "phase_gate",
                )
                .with_action(PipelineAction::Refine),
            ]
        } else {
            Vec::new()
        }
    }

    /// Current running refine-arm e-value.
    ///
    /// This accessor retains the historical singular name. It is not used in
    /// reciprocal form for `SkipQuality`; the independent skip arm is available
    /// through [`Self::skip_e_value`].
    #[must_use]
    pub const fn e_value(&self) -> f64 {
        self.e_value
    }

    /// Current running skip-arm e-value.
    #[must_use]
    pub const fn skip_e_value(&self) -> f64 {
        self.skip_e_value
    }

    /// Number of observations since last reset.
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Snapshot of gate diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> PhaseGateDiagnostics {
        PhaseGateDiagnostics {
            e_value: self.e_value,
            skip_e_value: self.skip_e_value,
            decision: self.decision,
            observations: self.observations,
            quality_wins: self.quality_wins,
            fast_wins: self.fast_wins,
            threshold: 2.0 / sanitize_alpha(self.config.alpha),
        }
    }

    /// Current configuration.
    #[must_use]
    pub const fn config(&self) -> &PhaseGateConfig {
        &self.config
    }

    // ─── Internal ─────────────────────────────────────────────────────

    /// Compute the bounded payoff for one observation.
    ///
    /// The score component is exactly odd in `delta`: the magnitude transform is
    /// computed once and the sign is applied afterwards, so symmetric positive
    /// and negative score deltas cancel exactly rather than merely up to libm
    /// rounding. The user component is separately bounded and centered at zero
    /// when positive and negative engagement are exchangeable. The weighted sum
    /// is confined to `[-1, 1]`.
    fn compute_payoff(&self, delta: f64, user_signal: Option<bool>) -> f64 {
        if !delta.is_finite() {
            return 0.0;
        }
        let min_delta = sanitize_min_delta(self.config.min_delta);
        let magnitude = delta.abs();
        let score_payoff = if magnitude < min_delta {
            0.0
        } else {
            let positive = magnitude.tanh();
            if delta.is_sign_negative() {
                -positive
            } else {
                positive
            }
        };
        let user_payoff = match user_signal {
            Some(true) => 1.0,
            Some(false) => -1.0,
            None => 0.0,
        };
        (SCORE_PAYOFF_WEIGHT * score_payoff + USER_PAYOFF_WEIGHT * user_payoff).clamp(-1.0, 1.0)
    }

    /// Refine-arm per-step e-factor `1 + lambda z_t` for the documented bounded
    /// payoff. It is strictly inside `[0.5, 1.5]`; no artificial clamp is used.
    fn compute_e_factor(&self, delta: f64, user_signal: Option<bool>) -> f64 {
        1.0 + BETTING_STAKE * self.compute_payoff(delta, user_signal)
    }

    /// Skip-arm per-step e-factor `1 + lambda (-z_t)`. This is a separate valid
    /// betting factor for the opposite one-sided null, never the reciprocal of
    /// the refine arm's accumulated e-value.
    fn compute_skip_e_factor(&self, delta: f64, user_signal: Option<bool>) -> f64 {
        1.0 - BETTING_STAKE * self.compute_payoff(delta, user_signal)
    }

    fn make_decision_evidence(&self, decision: PhaseDecision) -> EvidenceRecord {
        let (reason_code, description, state, action) = match decision {
            PhaseDecision::SkipQuality => (
                ReasonCode::DECISION_SKIP_HIGH_LOSS,
                format!(
                    "Phase gate decided: skip quality (skip_e_value={:.4}, refine_e_value={:.4}, obs={}, \
                     fast_wins={}, quality_wins={})",
                    self.skip_e_value,
                    self.e_value,
                    self.observations,
                    self.fast_wins,
                    self.quality_wins,
                ),
                PipelineState::DegradedQuality,
                PipelineAction::SkipRefinement,
            ),
            PhaseDecision::AlwaysRefine => (
                ReasonCode::DECISION_REFINE_NOMINAL,
                format!(
                    "Phase gate decided: always refine (refine_e_value={:.4}, skip_e_value={:.4}, obs={}, \
                     quality_wins={}, fast_wins={})",
                    self.e_value,
                    self.skip_e_value,
                    self.observations,
                    self.quality_wins,
                    self.fast_wins,
                ),
                PipelineState::Nominal,
                PipelineAction::Refine,
            ),
        };

        EvidenceRecord::new(
            EvidenceEventType::Decision,
            reason_code,
            description,
            Severity::Info,
            state,
            "phase_gate",
        )
        .with_action(action)
    }

    fn make_timeout_evidence(&self) -> EvidenceRecord {
        EvidenceRecord::new(
            EvidenceEventType::Transition,
            ReasonCode::TESTING_CONTINUE,
            format!(
                "Phase gate evidence epoch closed after {} queries without an e-process \
                 decision; remaining undecided and defaulting to refinement \
                 (refine_e_value={:.4}, skip_e_value={:.4}, quality_wins={}, fast_wins={})",
                self.observations,
                self.e_value,
                self.skip_e_value,
                self.quality_wins,
                self.fast_wins,
            ),
            Severity::Info,
            PipelineState::Nominal,
            "phase_gate",
        )
        .with_action(PipelineAction::Refine)
    }
}

/// Diagnostic snapshot of the phase gate state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseGateDiagnostics {
    /// Current running refine-arm e-value.
    pub e_value: f64,
    /// Current running skip-arm e-value. Older serialized diagnostics predate
    /// this field and deserialize it as the neutral value 1.0.
    #[serde(default = "neutral_e_value")]
    pub skip_e_value: f64,
    /// Current decision, if reached.
    pub decision: Option<PhaseDecision>,
    /// Total observations since last reset.
    pub observations: u64,
    /// Observations where quality tier won.
    pub quality_wins: u64,
    /// Observations where fast tier won (or tied).
    pub fast_wins: u64,
    /// Per-arm decision threshold (`2/alpha` because each arm receives alpha/2).
    pub threshold: f64,
}

const fn neutral_e_value() -> f64 {
    1.0
}

// ─── Sanitization Helpers ────────────────────────────────────────────────────

/// Sanitize alpha to a valid significance level in `(0, 1)`.
/// Returns the default 0.05 for non-finite, zero, negative, or >= 1.0 values.
fn sanitize_alpha(alpha: f64) -> f64 {
    if alpha.is_finite() && alpha > 0.0 && alpha < 1.0 {
        alpha
    } else {
        0.05
    }
}

/// Sanitize `min_delta` to a non-negative finite value.
/// Returns 0.0 for NaN, negative, or infinite values (any positive delta is a win).
fn sanitize_min_delta(min_delta: f64) -> f64 {
    if min_delta.is_finite() && min_delta >= 0.0 {
        min_delta
    } else {
        0.0
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> PhaseGateConfig {
        PhaseGateConfig {
            alpha: 0.05,
            timeout_queries: 100,
            min_delta: 0.01,
            enabled: true,
            expiry_ms: None,
        }
    }

    fn quality_better_obs(delta: f64) -> PhaseObservation {
        PhaseObservation {
            fast_score: 0.5,
            quality_score: 0.5 + delta,
            user_signal: None,
        }
    }

    fn fast_better_obs(delta: f64) -> PhaseObservation {
        PhaseObservation {
            fast_score: 0.5 + delta,
            quality_score: 0.5,
            user_signal: None,
        }
    }

    fn tied_obs() -> PhaseObservation {
        PhaseObservation {
            fast_score: 0.5,
            quality_score: 0.5,
            user_signal: None,
        }
    }

    // ─── Initial State ──────────────────────────────────────────────

    #[test]
    fn initial_state_undecided() {
        let gate = PhaseGate::with_defaults();
        assert!(gate.decision().is_none());
        assert!(!gate.should_skip_quality());
        assert!((gate.e_value() - 1.0).abs() < f64::EPSILON);
        assert_eq!(gate.observations(), 0);
    }

    #[test]
    fn default_config_values() {
        let config = PhaseGateConfig::default();
        assert!((config.alpha - 0.05).abs() < f64::EPSILON);
        assert_eq!(config.timeout_queries, 500);
        assert!((config.min_delta - 0.01).abs() < f64::EPSILON);
        assert!(config.enabled);
    }

    // ─── Quality Wins → AlwaysRefine ────────────────────────────────

    #[test]
    fn consistent_quality_wins_decides_always_refine() {
        let mut gate = PhaseGate::new(test_config());

        // Feed many observations where quality is consistently better.
        for _ in 0..50 {
            let evidence = gate.update(&quality_better_obs(0.3));
            if gate.decision().is_some() {
                assert_eq!(gate.decision(), Some(PhaseDecision::AlwaysRefine));
                assert!(!evidence.is_empty());
                return;
            }
        }

        // If we get here with no decision, the e-value should at least be > 1.
        assert!(gate.e_value() > 1.0);
    }

    // ─── Fast Wins → SkipQuality ─────────────────────────────────────

    #[test]
    fn consistent_fast_wins_decides_skip_quality() {
        let mut gate = PhaseGate::new(test_config());

        for _ in 0..50 {
            let evidence = gate.update(&fast_better_obs(0.3));
            if gate.decision().is_some() {
                assert_eq!(gate.decision(), Some(PhaseDecision::SkipQuality));
                assert!(gate.should_skip_quality());
                assert!(!evidence.is_empty());
                return;
            }
        }

        // E-value should be < 1 (evidence against quality).
        assert!(gate.e_value() < 1.0);
    }

    // ─── Ties → No Decision ────────────────────────────────────────

    #[test]
    fn ties_produce_no_evidence() {
        let mut gate = PhaseGate::new(test_config());

        for _ in 0..20 {
            let evidence = gate.update(&tied_obs());
            assert!(evidence.is_empty());
        }

        assert!(gate.decision().is_none());
        assert!((gate.e_value() - 1.0).abs() < f64::EPSILON);
    }

    // ─── User Signal Amplification ──────────────────────────────────

    #[test]
    fn user_positive_signal_amplifies_quality_evidence() {
        let mut gate_with_signal = PhaseGate::new(test_config());
        let mut gate_without = PhaseGate::new(test_config());

        let obs_with = PhaseObservation {
            fast_score: 0.5,
            quality_score: 0.6,
            user_signal: Some(true),
        };
        let obs_without = PhaseObservation {
            fast_score: 0.5,
            quality_score: 0.6,
            user_signal: None,
        };

        gate_with_signal.update(&obs_with);
        gate_without.update(&obs_without);

        // With positive user signal, e-value should be higher.
        assert!(gate_with_signal.e_value() > gate_without.e_value());
    }

    #[test]
    fn user_negative_signal_dampens_evidence() {
        let mut gate_with_signal = PhaseGate::new(test_config());
        let mut gate_without = PhaseGate::new(test_config());

        let obs_with = PhaseObservation {
            fast_score: 0.5,
            quality_score: 0.6,
            user_signal: Some(false),
        };
        let obs_without = PhaseObservation {
            fast_score: 0.5,
            quality_score: 0.6,
            user_signal: None,
        };

        gate_with_signal.update(&obs_with);
        gate_without.update(&obs_without);

        // With negative signal, e-value should be lower.
        assert!(gate_with_signal.e_value() < gate_without.e_value());
    }

    // ─── Timeout / Epoch Closure ────────────────────────────────────

    #[test]
    fn timeout_closes_epoch_without_forcing_decision() {
        let config = PhaseGateConfig {
            timeout_queries: 5,
            ..test_config()
        };
        let mut gate = PhaseGate::new(config);

        let mut evidence = Vec::new();
        for i in 0..5 {
            evidence = if i % 2 == 0 {
                gate.update(&quality_better_obs(0.02))
            } else {
                gate.update(&fast_better_obs(0.02))
            };
        }

        // A majority vote at a fixed timeout is not an e-process decision, so
        // the epoch closes transparently while the gate remains undecided.
        assert!(gate.decision().is_none());
        assert!(!gate.should_skip_quality());
        assert!(gate.evidence_closed);
        assert_eq!(evidence.len(), 1);
        assert_eq!(evidence[0].event_type, EvidenceEventType::Transition);
        assert!(
            evidence[0]
                .reason_human
                .contains("without an e-process decision")
        );
    }

    #[test]
    fn timeout_does_not_use_quality_majority() {
        let config = PhaseGateConfig {
            timeout_queries: 5,
            min_delta: 0.001,
            ..test_config()
        };
        let mut gate = PhaseGate::new(config);

        // 3 quality wins, 2 fast wins: still nowhere near the alpha/2 e-value
        // threshold, so the majority must not become a decision.
        gate.update(&quality_better_obs(0.1));
        gate.update(&fast_better_obs(0.1));
        gate.update(&quality_better_obs(0.1));
        gate.update(&quality_better_obs(0.1));
        gate.update(&fast_better_obs(0.1));

        assert!(gate.decision().is_none());
        assert!(gate.evidence_closed);
        assert_eq!(gate.diagnostics().quality_wins, 3);
        assert_eq!(gate.diagnostics().fast_wins, 2);
    }

    #[test]
    fn timeout_does_not_use_fast_majority() {
        let config = PhaseGateConfig {
            timeout_queries: 5,
            min_delta: 0.001,
            ..test_config()
        };
        let mut gate = PhaseGate::new(config);

        // 2 quality wins, 3 fast wins.
        gate.update(&fast_better_obs(0.1));
        gate.update(&quality_better_obs(0.1));
        gate.update(&fast_better_obs(0.1));
        gate.update(&fast_better_obs(0.1));
        gate.update(&quality_better_obs(0.1));

        assert!(gate.decision().is_none());
        assert!(gate.evidence_closed);
        assert!(!gate.should_skip_quality());
        assert_eq!(gate.diagnostics().quality_wins, 2);
        assert_eq!(gate.diagnostics().fast_wins, 3);
    }

    #[test]
    fn closed_epoch_ignores_further_observations_until_reset() {
        let config = PhaseGateConfig {
            timeout_queries: 2,
            ..test_config()
        };
        let mut gate = PhaseGate::new(config);

        gate.update(&tied_obs());
        gate.update(&tied_obs());
        assert!(gate.evidence_closed);
        assert_eq!(gate.observations(), 2);

        gate.update(&quality_better_obs(0.9));
        assert_eq!(gate.observations(), 2);
        assert!((gate.e_value() - 1.0).abs() < f64::EPSILON);

        let _ = gate.reset();
        gate.update(&quality_better_obs(0.9));
        assert_eq!(gate.observations(), 1);
        assert!(gate.e_value() > 1.0);
    }

    // ─── Reset ──────────────────────────────────────────────────────

    #[test]
    fn reset_clears_decision_and_evidence() {
        let mut gate = PhaseGate::new(test_config());

        // Reach a decision.
        for _ in 0..50 {
            gate.update(&quality_better_obs(0.5));
            if gate.decision().is_some() {
                break;
            }
        }
        assert!(gate.decision().is_some());

        // Reset.
        let evidence = gate.reset();
        assert!(!evidence.is_empty());
        assert!(gate.decision().is_none());
        assert!((gate.e_value() - 1.0).abs() < f64::EPSILON);
        assert_eq!(gate.observations(), 0);
    }

    #[test]
    fn reset_without_decision_produces_no_evidence() {
        let mut gate = PhaseGate::new(test_config());
        gate.update(&quality_better_obs(0.1));

        let evidence = gate.reset();
        assert!(evidence.is_empty());
    }

    // ─── Disabled Gate ──────────────────────────────────────────────

    #[test]
    fn disabled_gate_never_decides() {
        let config = PhaseGateConfig {
            enabled: false,
            ..test_config()
        };
        let mut gate = PhaseGate::new(config);

        for _ in 0..100 {
            let evidence = gate.update(&quality_better_obs(0.9));
            assert!(evidence.is_empty());
        }
        assert!(gate.decision().is_none());
    }

    // ─── No Updates After Decision ──────────────────────────────────

    #[test]
    fn no_updates_after_decision() {
        let mut gate = PhaseGate::new(test_config());

        // Reach a decision.
        for _ in 0..50 {
            gate.update(&quality_better_obs(0.5));
            if gate.decision().is_some() {
                break;
            }
        }
        let decision = gate.decision();
        assert!(decision.is_some());

        let e_val = gate.e_value();
        let obs = gate.observations();

        // Further updates should be no-ops.
        let evidence = gate.update(&fast_better_obs(0.9));
        assert!(evidence.is_empty());
        assert!((gate.e_value() - e_val).abs() < f64::EPSILON);
        assert_eq!(gate.observations(), obs);
    }

    // ─── Diagnostics ────────────────────────────────────────────────

    #[test]
    fn diagnostics_reflect_state() {
        let mut gate = PhaseGate::new(test_config());

        gate.update(&quality_better_obs(0.2));
        gate.update(&fast_better_obs(0.2));

        let diag = gate.diagnostics();
        assert_eq!(diag.observations, 2);
        assert_eq!(diag.quality_wins, 1);
        assert_eq!(diag.fast_wins, 1);
        assert!(diag.decision.is_none());
        assert!((diag.threshold - 40.0).abs() < f64::EPSILON); // 2/0.05 (alpha/2 per arm)
    }

    // ─── Evidence Records ───────────────────────────────────────────

    #[test]
    fn decision_evidence_has_correct_fields() {
        let mut gate = PhaseGate::new(test_config());

        for _ in 0..50 {
            let evidence = gate.update(&quality_better_obs(0.5));
            if !evidence.is_empty() {
                let record = &evidence[0];
                assert_eq!(record.event_type, EvidenceEventType::Decision);
                assert_eq!(record.pipeline_state, PipelineState::Nominal);
                assert!(record.reason_human.contains("always refine"));
                return;
            }
        }

        panic!("Expected decision within 50 observations");
    }

    // ─── E-value Monotonicity ───────────────────────────────────────

    #[test]
    fn e_value_increases_with_consistent_quality_wins() {
        let mut gate = PhaseGate::new(test_config());
        let mut prev = gate.e_value();

        for _ in 0..5 {
            gate.update(&quality_better_obs(0.2));
            let curr = gate.e_value();
            assert!(curr >= prev, "e-value should increase: {curr} < {prev}");
            prev = curr;
            if gate.decision().is_some() {
                break;
            }
        }
    }

    #[test]
    fn e_value_decreases_with_consistent_fast_wins() {
        let mut gate = PhaseGate::new(test_config());
        let mut prev = gate.e_value();

        for _ in 0..5 {
            gate.update(&fast_better_obs(0.2));
            let curr = gate.e_value();
            assert!(curr <= prev, "e-value should decrease: {curr} > {prev}");
            prev = curr;
            if gate.decision().is_some() {
                break;
            }
        }
    }

    // ─── Serde ──────────────────────────────────────────────────────

    #[test]
    fn config_serde_roundtrip() {
        let config = test_config();
        let json = serde_json::to_string(&config).unwrap();
        let decoded: PhaseGateConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, config);
    }

    #[test]
    fn gate_serde_roundtrip() {
        let mut gate = PhaseGate::new(test_config());
        gate.update(&quality_better_obs(0.3));
        gate.update(&fast_better_obs(0.1));

        let json = serde_json::to_string(&gate).unwrap();
        let decoded: PhaseGate = serde_json::from_str(&json).unwrap();

        assert!((decoded.e_value() - gate.e_value()).abs() < 1e-10);
        assert_eq!(decoded.observations(), gate.observations());
        assert_eq!(decoded.decision(), gate.decision());
    }

    #[test]
    fn diagnostics_serde_roundtrip() {
        let gate = PhaseGate::new(test_config());
        let diag = gate.diagnostics();
        let json = serde_json::to_string(&diag).unwrap();
        let decoded: PhaseGateDiagnostics = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.observations, diag.observations);
    }

    // ─── Bounded E-factors ──────────────────────────────────────────

    #[test]
    fn extreme_observations_stay_within_betting_bounds() {
        let mut gate = PhaseGate::new(test_config());

        // Even an unbounded score margin is compressed by the bounded tanh
        // payoff. One step cannot exceed the natural betting factor 1.5.
        let obs = PhaseObservation {
            fast_score: 0.0,
            quality_score: 100.0,
            user_signal: Some(true),
        };
        gate.update(&obs);

        assert!(gate.e_value().is_finite());
        assert!(gate.e_value() <= 1.0 + BETTING_STAKE);
        assert!(gate.skip_e_value() >= 1.0 - BETTING_STAKE);
    }

    // ─── FS-062 Statistical Validity ───────────────────────────────

    #[test]
    fn payoff_is_exactly_odd_and_bounded_across_domain() {
        let gate = PhaseGate::new(test_config());
        let magnitudes = [
            0.0,
            0.009,
            0.01,
            0.010_000_000_1,
            0.1,
            0.5,
            1.0,
            10.0,
            1.0e100,
            1.0e300,
        ];

        for magnitude in magnitudes {
            for user_signal in [None, Some(true), Some(false)] {
                let positive = gate.compute_payoff(magnitude, user_signal);
                let negative_user = user_signal.map(|value| !value);
                let negative = gate.compute_payoff(-magnitude, negative_user);
                assert!(
                    (-1.0..=1.0).contains(&positive),
                    "payoff out of bounds for magnitude {magnitude}"
                );
                assert!(
                    (positive + negative).abs() <= 1e-15,
                    "payoff not exactly odd at magnitude {magnitude}: {positive} vs {negative}"
                );
            }
        }
    }

    #[test]
    fn per_step_e_variables_are_positive_and_centered_under_symmetric_null_grid() {
        let gate = PhaseGate::new(test_config());
        let magnitudes = [
            0.0,
            0.005,
            0.01,
            0.010_000_000_1,
            0.05,
            0.25,
            1.0,
            3.0,
            100.0,
            1.0e300,
        ];

        for magnitude in magnitudes {
            // Canonical symmetric null: positive and negative score deltas are
            // exchangeable and positive/negative engagement are exchangeable.
            // Average over the four sign combinations. Independence is not
            // needed for centering because the factor is linear in z.
            let mut refine_total = 0.0;
            let mut skip_total = 0.0;
            for delta in [magnitude, -magnitude] {
                for user_signal in [Some(true), Some(false)] {
                    let refine = gate.compute_e_factor(delta, user_signal);
                    let skip = gate.compute_skip_e_factor(delta, user_signal);
                    assert!(refine > 0.0);
                    assert!(skip > 0.0);
                    assert!((0.5..=1.5).contains(&refine));
                    assert!((0.5..=1.5).contains(&skip));
                    refine_total += refine;
                    skip_total += skip;
                }
            }
            let refine_mean = refine_total / 4.0;
            let skip_mean = skip_total / 4.0;
            assert!(
                refine_mean <= 1.0 + 1e-15,
                "refine conditional mean {refine_mean} exceeds 1 at |delta|={magnitude}"
            );
            assert!(
                skip_mean <= 1.0 + 1e-15,
                "skip conditional mean {skip_mean} exceeds 1 at |delta|={magnitude}"
            );
            assert!((refine_mean - 1.0).abs() <= 1e-15);
            assert!((skip_mean - 1.0).abs() <= 1e-15);
        }

        for magnitude in magnitudes {
            // No user feedback is the centered zero-user-engagement case.
            let refine_mean = gate
                .compute_e_factor(magnitude, None)
                .midpoint(gate.compute_e_factor(-magnitude, None));
            let skip_mean = gate
                .compute_skip_e_factor(magnitude, None)
                .midpoint(gate.compute_skip_e_factor(-magnitude, None));
            assert!(refine_mean <= 1.0 + 1e-15);
            assert!(skip_mean <= 1.0 + 1e-15);
            assert!((refine_mean - 1.0).abs() <= 1e-15);
            assert!((skip_mean - 1.0).abs() <= 1e-15);
        }
    }

    #[test]
    fn skip_arm_is_an_independent_process_not_reciprocal() {
        let mut gate = PhaseGate::new(test_config());
        gate.update(&PhaseObservation {
            fast_score: 0.5,
            quality_score: 1.0,
            user_signal: Some(true),
        });

        assert!(gate.e_value() > 1.0);
        assert!(gate.skip_e_value() < 1.0);
        let reciprocal = 1.0 / gate.e_value();
        assert!(
            (gate.skip_e_value() - reciprocal).abs() > 1e-12,
            "skip arm must not be implemented as 1/E_refine"
        );

        let diag = gate.diagnostics();
        assert!((diag.e_value - gate.e_value()).abs() < f64::EPSILON);
        assert!((diag.skip_e_value - gate.skip_e_value()).abs() < f64::EPSILON);
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_bool(&mut self) -> bool {
            (self.next_u64() & 1) != 0
        }
    }

    #[test]
    fn optional_stopping_monte_carlo_controls_familywise_false_decisions() {
        // Use a deliberately liberal alpha so threshold crossings are observable
        // in a deterministic, fast simulation. The implementation allocates
        // alpha/2 to each arm; the union-bound family-wise budget remains alpha.
        let alpha = 0.5;
        let trials = 1_000;
        let horizon = 2_000;
        let mut false_decisions = 0_u64;
        let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);

        for _trial in 0..trials {
            let mut gate = PhaseGate::new(PhaseGateConfig {
                alpha,
                timeout_queries: horizon + 1,
                min_delta: 0.01,
                enabled: true,
                expiry_ms: None,
            });

            for _step in 0..horizon {
                // Magnitude selection is adaptive through the gate's observed
                // past, while the sign remains conditionally exchangeable. User
                // engagement is independently sign-symmetric. This is inside the
                // documented filtration-conditioned canonical null.
                let magnitude = if gate.quality_wins > gate.fast_wins {
                    0.05
                } else {
                    2.0
                };
                let delta = if rng.next_bool() {
                    magnitude
                } else {
                    -magnitude
                };
                let user_signal = Some(rng.next_bool());
                let _ = gate.update(&PhaseObservation {
                    fast_score: 0.5,
                    quality_score: 0.5 + delta,
                    user_signal,
                });

                if gate.decision().is_some() {
                    false_decisions += 1;
                    break;
                }
            }
        }

        let empirical_rate = false_decisions as f64 / f64::from(trials);
        assert!(
            empirical_rate <= alpha,
            "anytime false-decision rate {empirical_rate} exceeds alpha {alpha} \
             ({false_decisions}/{trials})"
        );
    }

    #[test]
    fn optional_stopping_monte_carlo_produces_no_deterministic_seed_failure() {
        // A second deterministic seed guards against accidentally tuning the
        // first simulation to one lucky stream. This uses a smaller trial count
        // but the same family-wise alpha and adaptive null-generating process.
        let alpha = 0.5;
        let trials = 250;
        let horizon = 1_000;
        let mut false_decisions = 0_u64;
        let mut rng = XorShift64(0x243f_6a88_85a3_08d3);

        for _trial in 0..trials {
            let mut gate = PhaseGate::new(PhaseGateConfig {
                alpha,
                timeout_queries: horizon + 1,
                min_delta: 0.01,
                enabled: true,
                expiry_ms: None,
            });
            for _step in 0..horizon {
                let magnitude = if (gate.observations() % 3) == 0 {
                    1.0
                } else {
                    0.2
                };
                let delta = if rng.next_bool() {
                    magnitude
                } else {
                    -magnitude
                };
                let _ = gate.update(&PhaseObservation {
                    fast_score: 0.0,
                    quality_score: delta,
                    user_signal: Some(rng.next_bool()),
                });
                if gate.decision().is_some() {
                    false_decisions += 1;
                    break;
                }
            }
        }

        let empirical_rate = false_decisions as f64 / f64::from(trials);
        assert!(
            empirical_rate <= alpha,
            "second-seed false-decision rate {empirical_rate} exceeds alpha {alpha}"
        );
    }

    // ─── bd-f3la tests begin ───

    #[test]
    fn phase_decision_serde_roundtrip() {
        for decision in [PhaseDecision::SkipQuality, PhaseDecision::AlwaysRefine] {
            let json = serde_json::to_string(&decision).unwrap();
            let back: PhaseDecision = serde_json::from_str(&json).unwrap();
            assert_eq!(decision, back);
        }
    }

    #[test]
    fn phase_observation_debug_format() {
        let obs = PhaseObservation {
            fast_score: 0.8,
            quality_score: 0.9,
            user_signal: Some(true),
        };
        let debug = format!("{obs:?}");
        assert!(debug.contains("PhaseObservation"));
        assert!(debug.contains("0.8"));
        assert!(debug.contains("0.9"));
    }

    #[test]
    fn should_skip_quality_false_for_always_refine() {
        let mut gate = PhaseGate::new(test_config());

        // Drive to AlwaysRefine decision.
        for _ in 0..50 {
            gate.update(&quality_better_obs(0.5));
            if gate.decision() == Some(PhaseDecision::AlwaysRefine) {
                assert!(
                    !gate.should_skip_quality(),
                    "AlwaysRefine should NOT skip quality"
                );
                return;
            }
        }
        panic!("Expected AlwaysRefine within 50 observations");
    }

    #[test]
    fn config_accessor_matches_construction() {
        let config = PhaseGateConfig {
            alpha: 0.10,
            timeout_queries: 200,
            min_delta: 0.05,
            enabled: true,
            expiry_ms: None,
        };
        let gate = PhaseGate::new(config.clone());
        assert_eq!(*gate.config(), config);
    }

    #[test]
    fn phase_gate_debug_format() {
        let gate = PhaseGate::with_defaults();
        let debug = format!("{gate:?}");
        assert!(debug.contains("PhaseGate"));
        assert!(debug.contains("e_value"));
    }

    #[test]
    fn timeout_evidence_message_contains_stats() {
        let config = PhaseGateConfig {
            timeout_queries: 3,
            min_delta: 0.001,
            ..test_config()
        };
        let mut gate = PhaseGate::new(config);

        gate.update(&quality_better_obs(0.1));
        gate.update(&quality_better_obs(0.1));
        let evidence = gate.update(&quality_better_obs(0.1));

        // If decision was reached before timeout, skip this check.
        if gate.observations() >= 3 && !evidence.is_empty() {
            let record = &evidence[0];
            // Timeout evidence should contain stats in the message.
            let msg = &record.reason_human;
            assert!(
                msg.contains("quality_wins") || msg.contains("always refine"),
                "expected stats or decision in message: {msg}"
            );
        }
    }

    #[test]
    fn reset_evidence_has_transition_event_type() {
        let mut gate = PhaseGate::new(test_config());

        // Reach a decision first.
        for _ in 0..50 {
            gate.update(&quality_better_obs(0.5));
            if gate.decision().is_some() {
                break;
            }
        }
        assert!(gate.decision().is_some());

        let evidence = gate.reset();
        assert_eq!(evidence.len(), 1);
        assert_eq!(evidence[0].event_type, EvidenceEventType::Transition);
        assert_eq!(evidence[0].severity, Severity::Info);
    }

    #[test]
    fn small_negative_delta_counted_as_fast_win() {
        let mut gate = PhaseGate::new(PhaseGateConfig {
            min_delta: 0.1,
            ..test_config()
        });

        // Delta = -0.05, abs(delta) < min_delta → counted as fast win (tie goes to fast).
        let obs = PhaseObservation {
            fast_score: 0.55,
            quality_score: 0.50,
            user_signal: None,
        };
        gate.update(&obs);

        let diag = gate.diagnostics();
        assert_eq!(diag.fast_wins, 1);
        assert_eq!(diag.quality_wins, 0);
        // E-value should stay at 1.0 (tie).
        assert!((diag.e_value - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn observations_counter_increments_per_update() {
        let mut gate = PhaseGate::new(test_config());
        assert_eq!(gate.observations(), 0);

        gate.update(&quality_better_obs(0.1));
        assert_eq!(gate.observations(), 1);

        gate.update(&fast_better_obs(0.1));
        assert_eq!(gate.observations(), 2);

        gate.update(&tied_obs());
        assert_eq!(gate.observations(), 3);
    }

    #[test]
    fn quality_wins_fast_wins_accurate_counting() {
        let mut gate = PhaseGate::new(test_config());

        gate.update(&quality_better_obs(0.2)); // quality wins
        gate.update(&fast_better_obs(0.2)); // fast wins
        gate.update(&tied_obs()); // tie → fast wins
        gate.update(&quality_better_obs(0.3)); // quality wins

        let diag = gate.diagnostics();
        assert_eq!(diag.quality_wins, 2);
        assert_eq!(diag.fast_wins, 2); // 1 explicit + 1 tie
    }

    // ─── bd-f3la tests end ───
}

#[cfg(test)]
mod n93_phase_gate_tests {
    use super::*;

    #[test]
    fn n93_sanitize_alpha_enforces_open_unit_interval() {
        assert!((sanitize_alpha(0.0) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(-0.0) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(-0.1) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(1.0) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(1.5) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(f64::NAN) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(f64::INFINITY) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(f64::NEG_INFINITY) - 0.05).abs() < 1e-12);
        assert!((sanitize_alpha(0.01) - 0.01).abs() < 1e-12);
        assert!((sanitize_alpha(0.99) - 0.99).abs() < 1e-12);
    }

    #[test]
    fn n93_sanitize_min_delta_allows_zero_and_rejects_negative_or_non_finite() {
        assert_eq!(sanitize_min_delta(0.0), 0.0);
        assert_eq!(sanitize_min_delta(-0.001), 0.0);
        assert_eq!(sanitize_min_delta(f64::NAN), 0.0);
        assert_eq!(sanitize_min_delta(f64::INFINITY), 0.0);
        assert!((sanitize_min_delta(0.25) - 0.25).abs() < 1e-12);
    }
}
