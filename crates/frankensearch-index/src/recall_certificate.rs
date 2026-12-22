//! Distribution-free recall certification for approximate nearest-neighbour search.
//!
//! The ANN search reports `SearchStats.estimated_recall` via `crate::hnsw`'s
//! `estimate_recall`, a magic-constant heuristic — `0.9 + 0.1·log2(ef/k)`, clamped
//! — with **no empirical grounding and no guarantee**. That guess is exactly the
//! kind of "magic threshold" the alien-graveyard §12.1 (Conformal Prediction,
//! Tier S) is meant to remove: a distribution-free, finite-sample-valid bound that
//! holds under only an exchangeability assumption — no assumptions about the
//! embedding distribution, no asymptotics.
//!
//! This module turns a *calibration sample of measured per-query recalls*
//! (produced by the crate's own `recall_at_k` bruteforce comparison) into a
//! **certified recall lower bound**. It is the automated replacement for the human
//! "recall-budget sign-off" that blocks turning on aggressive ANN (`ef` tuned down
//! for a 2.6–5× vector-tier speed-up): the certificate *is* the sign-off.
//!
//! Two complementary, both distribution-free and finite-sample-valid, certificates:
//!
//! * [`conformal_recall_lower_bound`] — a split-conformal **per-query lower
//!   tolerance bound** `L`: a fresh query's recall is `≥ L` with probability
//!   `≥ 1 − α` (rank-based; the graveyard §12.1 primitive).
//! * [`mean_recall_lower_bound`] — a Hoeffding **lower confidence bound on the
//!   mean** recall over queries: `E[recall] ≥ L` with confidence `≥ 1 − δ`.
//!
//! Both return the trivial bound `0.0` when the sample is too small to certify
//! anything at the requested error level (rather than inventing a number, which is
//! precisely the failure mode of the heuristic they replace).
//!
//! # Simultaneous candidate-grid guarantee
//!
//! Selecting one `ef_search` from a pre-committed candidate grid evaluates several
//! dependent hypotheses on the same calibration queries. The selection entry points
//! therefore treat the caller-supplied error budget (`alpha`/`delta`) as a
//! **family-wise** budget over the complete unique grid of size `m`, not as a
//! per-candidate budget. They evaluate every candidate at the union-bound budget
//! `alpha_eff = alpha / m` (respectively `delta_eff = delta / m`). Consequently,
//! for measurable per-certificate error events `Bad_g`,
//!
//! ```text
//!     P(any certified candidate in the grid is erroneous)
//!       <= P(union_{g in G} Bad_g) <= sum_{g in G} alpha/m = alpha,
//! ```
//!
//! by Boole's inequality, with no independence assumption across candidates or
//! across the shared calibration queries. This remains true when measurement is
//! lazy and short-circuits: `m` is the size of the full pre-committed grid, not
//! the number of candidates measured before stopping. `m = 1` reduces exactly to
//! the unadjusted single-certificate bound. If `alpha / m` underflows to zero the
//! procedures become maximally conservative and cannot certify a positive bound;
//! they never silently weaken the advertised family-wise budget.

/// Split-conformal **lower tolerance bound** on per-query recall.
///
/// Given `recalls`, a calibration sample of per-query recall@k values in `[0, 1]`
/// (each the fraction of the true top-k a single query's ANN result recovered),
/// and a miss rate `alpha ∈ (0, 1)`, returns `L` such that, for a fresh
/// exchangeable query,
///
/// ```text
///     P(recall_new ≥ L) ≥ 1 − alpha.
/// ```
///
/// `L` is the `⌊alpha·(n+1)⌋`-th smallest calibration recall (1-indexed). The
/// coverage guarantee is finite-sample exact under exchangeability (it follows
/// from the rank of `recall_new` among the `n+1` values being uniform), with **no**
/// distributional assumptions. When `⌊alpha·(n+1)⌋ = 0` the sample is too small to
/// certify any positive bound at this `alpha`, and `0.0` (the trivial, always-valid
/// bound, since recall ≥ 0) is returned. Non-finite calibration entries are ignored.
///
/// This is monotone: a smaller `alpha` (stronger guarantee) never returns a larger
/// bound, and adding calibration data can only tighten it toward the true quantile.
#[must_use]
pub fn conformal_recall_lower_bound(recalls: &[f64], alpha: f64) -> f64 {
    if !(0.0..1.0).contains(&alpha) {
        return 0.0;
    }
    let mut sorted: Vec<f64> = recalls.iter().copied().filter(|r| r.is_finite()).collect();
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    // Rank k = floor(alpha * (n + 1)) in [0, n]. k == 0 => cannot certify > 0.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let rank = (alpha * (n as f64 + 1.0)).floor() as usize;
    if rank == 0 {
        return 0.0;
    }
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // 1-indexed rank -> 0-indexed; clamp defensively (rank <= n always holds here).
    let idx = (rank - 1).min(n - 1);
    sorted[idx].clamp(0.0, 1.0)
}

/// Hoeffding **lower confidence bound on the mean** recall.
///
/// Given per-query `recalls` in `[0, 1]` and a confidence parameter `delta ∈ (0, 1)`,
/// returns `L` such that
///
/// ```text
///     P(E[recall] ≥ L) ≥ 1 − delta,
/// ```
///
/// namely `mean − sqrt(ln(1/delta) / (2n))`, clamped to `[0, 1]`. Hoeffding's
/// inequality gives this for any distribution of bounded `[0, 1]` variables with no
/// further assumptions. Returns `0.0` for an empty sample.
#[must_use]
pub fn mean_recall_lower_bound(recalls: &[f64], delta: f64) -> f64 {
    if !(0.0..1.0).contains(&delta) {
        return 0.0;
    }
    let finite: Vec<f64> = recalls.iter().copied().filter(|r| r.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;
    let mean = finite.iter().sum::<f64>() / n_f;
    let radius = ((1.0 / delta).ln() / (2.0 * n_f)).sqrt();
    (mean - radius).clamp(0.0, 1.0)
}

/// Empirical-**Bernstein** lower confidence bound on the mean recall (Maurer &
/// Pontil, 2009).
///
/// Like [`mean_recall_lower_bound`] it certifies `E[recall] ≥ L`
/// w.p. `≥ 1 − delta` for bounded `[0,1]` variables with no distributional
/// assumptions — but it uses the *sample variance*, so it is substantially tighter
/// than Hoeffding when the per-query recall variance is small (the usual case:
/// most queries recall ≈ 1.0). For `X_i ∈ [0,1]`:
///
/// ```text
///     L = mean − sqrt(2·V_n·ln(2/delta)/n) − 7·ln(2/delta)/(3(n−1)),
/// ```
///
/// with `V_n` the unbiased sample variance. Because recall is low-variance, this
/// is the bound that lets an "average recall ≥ target" budget certify a **cheaper**
/// `ef` than the loose Hoeffding bound (and than the per-query tail bound), when
/// enough calibration queries are available. Returns `0.0` for `n < 2`.
#[must_use]
pub fn mean_recall_lower_bound_bernstein(recalls: &[f64], delta: f64) -> f64 {
    if !(0.0..1.0).contains(&delta) {
        return 0.0;
    }
    let finite: Vec<f64> = recalls.iter().copied().filter(|r| r.is_finite()).collect();
    let n = finite.len();
    if n < 2 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;
    let mean = finite.iter().sum::<f64>() / n_f;
    let var = finite.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n_f - 1.0);
    let ln = (2.0 / delta).ln();
    let bound = mean - (2.0 * var * ln / n_f).sqrt() - 7.0 * ln / (3.0 * (n_f - 1.0));
    bound.clamp(0.0, 1.0)
}

/// Per-candidate error budget used for simultaneous certification over a grid.
///
/// Returns `error_budget / candidate_count` for a valid budget in `(0, 1)` and a
/// non-zero count. Returns `0.0` for an empty grid or invalid budget; all certificate
/// constructors already treat a zero/invalid budget as maximally conservative, so bad
/// metadata can only reduce certification power, never inflate it.
#[must_use]
pub fn simultaneous_candidate_alpha(error_budget: f64, candidate_count: usize) -> f64 {
    if !(0.0..1.0).contains(&error_budget) || candidate_count == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let count = candidate_count as f64;
    error_budget / count
}

/// A certified `ef_search` choice: the smallest `ef` whose conformal recall lower
/// bound meets the target, together with the certified bound and whether the target
/// was actually met.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertifiedEf {
    /// The chosen `ef_search`.
    pub ef_search: usize,
    /// The certified per-query recall lower bound at this `ef` (holds w.p. ≥ `1−α_eff`).
    pub certified_recall: f64,
    /// `true` iff `certified_recall ≥ target` — i.e. the recall budget is met with
    /// a finite-sample simultaneous guarantee (the automated sign-off).
    pub meets_target: bool,
    /// Union-bound per-candidate error budget actually used for this certificate.
    /// This equals the caller's family-wise budget divided by the full unique
    /// candidate-grid size, including candidates skipped by lazy short-circuiting.
    pub effective_alpha: f64,
    /// Number of unique candidates in the pre-committed grid.
    pub candidate_count: usize,
}

/// Select the **minimal `ef_search` whose certified recall lower bound meets
/// `target`** — the automated replacement for a human recall-budget sign-off.
///
/// `calibration` pairs each candidate `ef_search` with its measured per-query
/// recall sample. The complete unique candidate set has size `m`; every candidate
/// is evaluated at `alpha_eff = alpha / m`, so `alpha` is the simultaneous
/// family-wise error budget for false certification anywhere in the grid. Returns
/// the smallest `ef` for which
/// <code>[conformal_recall_lower_bound](recalls, alpha_eff) ≥ target</code> (cheapest ANN that
/// is *certified* to hit the budget). If none qualifies, returns the candidate with
/// the highest certified bound and `meets_target = false`, so the caller always
/// learns the best certifiable option instead of silently trusting a guess. Returns
/// `None` only for an empty `calibration`.
#[must_use]
pub fn certified_min_ef(
    calibration: &[(usize, Vec<f64>)],
    target: f64,
    alpha: f64,
) -> Option<CertifiedEf> {
    let mut unique: Vec<usize> = calibration.iter().map(|(ef, _)| *ef).collect();
    unique.sort_unstable();
    unique.dedup();
    let candidate_count = unique.len();
    let effective_alpha = simultaneous_candidate_alpha(alpha, candidate_count);

    let mut best: Option<CertifiedEf> = None;
    // Ascending ef so the FIRST that meets the target is the minimal (cheapest) one.
    let mut sorted: Vec<&(usize, Vec<f64>)> = calibration.iter().collect();
    sorted.sort_by_key(|(ef, _)| *ef);
    for (ef, recalls) in sorted {
        let bound = conformal_recall_lower_bound(recalls, effective_alpha);
        let candidate = CertifiedEf {
            ef_search: *ef,
            certified_recall: bound,
            meets_target: bound >= target,
            effective_alpha,
            candidate_count,
        };
        if candidate.meets_target {
            return Some(candidate);
        }
        // Track the best-certifiable fallback (highest bound).
        let better = best.is_none_or(|b| bound > b.certified_recall);
        if better {
            best = Some(candidate);
        }
    }
    best
}

/// Mean-recall variant of [`certified_min_ef`].
///
/// Selects the cheapest `ef` whose certified
/// **mean** recall (empirical-Bernstein lower bound, [`mean_recall_lower_bound_bernstein`])
/// meets `target` at confidence `1 − delta`.
///
/// Use this when the product budget is "**average** recall@k ≥ target" rather than
/// the stronger per-query tail guarantee of [`certified_min_ef`]. Because the mean
/// bound is a weaker (average) claim, it certifies a **cheaper** `ef` — recovering
/// the speed the per-query bound conservatively gives up on a heavy-tailed but
/// high-mean recall distribution. `certified_recall` on the returned [`CertifiedEf`]
/// carries the certified mean lower bound. The complete unique candidate grid uses
/// the simultaneous per-candidate budget `delta_eff = delta / m`. Returns `None`
/// for empty `calibration`.
#[must_use]
pub fn certified_min_ef_mean(
    calibration: &[(usize, Vec<f64>)],
    target: f64,
    delta: f64,
) -> Option<CertifiedEf> {
    let mut unique: Vec<usize> = calibration.iter().map(|(ef, _)| *ef).collect();
    unique.sort_unstable();
    unique.dedup();
    let candidate_count = unique.len();
    let effective_alpha = simultaneous_candidate_alpha(delta, candidate_count);

    let mut best: Option<CertifiedEf> = None;
    let mut sorted: Vec<&(usize, Vec<f64>)> = calibration.iter().collect();
    sorted.sort_by_key(|(ef, _)| *ef);
    for (ef, recalls) in sorted {
        let bound = mean_recall_lower_bound_bernstein(recalls, effective_alpha);
        let candidate = CertifiedEf {
            ef_search: *ef,
            certified_recall: bound,
            meets_target: bound >= target,
            effective_alpha,
            candidate_count,
        };
        if candidate.meets_target {
            return Some(candidate);
        }
        let better = best.is_none_or(|b| bound > b.certified_recall);
        if better {
            best = Some(candidate);
        }
    }
    best
}

/// Result of a lazy certified-`ef` calibration sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct EfCalibration {
    /// The certified choice: the smallest `ef` meeting the target, or, if none
    /// does, the best-certifiable `ef` (with `meets_target = false`).
    pub chosen: CertifiedEf,
    /// The certified bound for every `ef` actually measured, ascending. Stops at
    /// the first `ef` that meets the target (later candidates are never measured),
    /// so this doubles as an audit trail of the calibration.
    pub sweep: Vec<CertifiedEf>,
}

/// Drive a certified `ef_search` selection while **measuring recall lazily,
/// cheapest `ef` first, and stopping at the first `ef` that certifies the target**.
///
/// This is the operational entry point that turns [`conformal_recall_lower_bound`]
/// into an ANN configuration decision (retiring the human "recall-budget sign-off"):
/// the caller supplies only `measure_recall(ef)`, which returns the per-query recall
/// sample at that `ef` (e.g. ANN@ef vs bruteforce ground truth over a calibration
/// query set), and this returns the cheapest `ef` whose certified lower bound meets
/// `target` at simultaneous family-wise confidence `1 − alpha`.
///
/// Because recall measurement is the expensive step (an ANN search *and* a bruteforce
/// search per calibration query), candidates are tried in **ascending `ef`** and the
/// sweep **short-circuits** the moment one certifies — so recall is never measured for
/// `ef`s larger than the chosen one. `candidate_efs` is de-duplicated and sorted
/// internally. The union-bound denominator is the full unique grid size **before**
/// short-circuiting, so lazily unmeasured candidates cannot inflate the effective
/// per-candidate alpha. Returns `None` only for an empty `candidate_efs`.
pub fn calibrate_certified_ef(
    candidate_efs: &[usize],
    mut measure_recall: impl FnMut(usize) -> Vec<f64>,
    target: f64,
    alpha: f64,
) -> Option<EfCalibration> {
    let mut efs: Vec<usize> = candidate_efs.to_vec();
    efs.sort_unstable();
    efs.dedup();
    let candidate_count = efs.len();
    let effective_alpha = simultaneous_candidate_alpha(alpha, candidate_count);
    let mut sweep: Vec<CertifiedEf> = Vec::with_capacity(efs.len());
    let mut best: Option<CertifiedEf> = None;
    for ef in efs {
        let recalls = measure_recall(ef);
        let bound = conformal_recall_lower_bound(&recalls, effective_alpha);
        let candidate = CertifiedEf {
            ef_search: ef,
            certified_recall: bound,
            meets_target: bound >= target,
            effective_alpha,
            candidate_count,
        };
        sweep.push(candidate);
        if candidate.meets_target {
            // Cheapest certified ef found — do NOT measure any larger candidate.
            return Some(EfCalibration {
                chosen: candidate,
                sweep,
            });
        }
        let better = best.is_none_or(|b| bound > b.certified_recall);
        if better {
            best = Some(candidate);
        }
    }
    best.map(|chosen| EfCalibration { chosen, sweep })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG so tests need no `rand` dep and no clock.
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            self.0
        }
        /// Uniform f64 in [0, 1).
        #[allow(clippy::cast_precision_loss)]
        fn unit(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // exact 0.0 sentinel returns are intended
    fn conformal_bound_is_trivial_when_sample_too_small() {
        // alpha=0.05, n=10 -> floor(0.05*11)=0 -> cannot certify > 0.
        let recalls = vec![0.9; 10];
        assert_eq!(conformal_recall_lower_bound(&recalls, 0.05), 0.0);
        // n=19 -> floor(0.05*20)=1 -> certifiable.
        let recalls = vec![0.9; 19];
        assert!(conformal_recall_lower_bound(&recalls, 0.05) > 0.0);
        // Degenerate inputs.
        assert_eq!(conformal_recall_lower_bound(&[], 0.1), 0.0);
        assert_eq!(conformal_recall_lower_bound(&[0.9, 0.8], 0.0), 0.0);
        assert_eq!(conformal_recall_lower_bound(&[0.9, 0.8], 1.0), 0.0);
    }

    #[test]
    fn conformal_bound_recovers_the_order_statistic() {
        // 99 sorted values 0.01..=0.99; alpha=0.1 -> floor(0.1*100)=10 -> 10th
        // smallest = 0.10.
        let recalls: Vec<f64> = (1..=99).map(|i| f64::from(i) / 100.0).collect();
        let bound = conformal_recall_lower_bound(&recalls, 0.10);
        assert!((bound - 0.10).abs() < 1e-9, "got {bound}");
    }

    #[test]
    fn conformal_bound_is_monotone_in_alpha() {
        let mut lcg = Lcg(42);
        let recalls: Vec<f64> = (0..500).map(|_| lcg.unit()).collect();
        // Smaller alpha (stronger guarantee) => smaller-or-equal bound.
        let strong = conformal_recall_lower_bound(&recalls, 0.01);
        let weak = conformal_recall_lower_bound(&recalls, 0.20);
        assert!(strong <= weak, "strong={strong} weak={weak}");
    }

    /// THE validity test: over many independent draws, a fresh query's recall
    /// falls below the certified conformal lower bound at most `alpha` of the time
    /// (within sampling noise) — for an *arbitrary* recall distribution.
    #[test]
    fn conformal_bound_has_valid_finite_sample_coverage() {
        let alpha = 0.10;
        let n_cal = 200;
        let trials = 4000;
        let mut lcg = Lcg(0x5eed);
        let mut misses = 0usize;
        for _ in 0..trials {
            // A deliberately skewed, arbitrary recall law: Beta-ish via min of two
            // uniforms shifted — NOT anything the bound is allowed to assume.
            let draw = |lcg: &mut Lcg| -> f64 {
                let a = lcg.unit();
                let b = lcg.unit();
                // Concentrates near 1.0 with a left tail — realistic for recall.
                1.0 - (a * b) * 0.4
            };
            let cal: Vec<f64> = (0..n_cal).map(|_| draw(&mut lcg)).collect();
            let bound = conformal_recall_lower_bound(&cal, alpha);
            let fresh = draw(&mut lcg);
            if fresh < bound {
                misses += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let miss_rate = misses as f64 / f64::from(trials);
        // Finite-sample guarantee: miss rate <= alpha in expectation. Allow a small
        // Monte-Carlo slack (3 s.e. ~ 0.014 at these sizes).
        assert!(
            miss_rate <= alpha + 0.02,
            "conformal coverage violated: miss_rate={miss_rate:.4} > alpha={alpha}"
        );
    }

    #[test]
    fn mean_bound_lower_bounds_and_tightens_with_n() {
        // All recalls = 0.95: mean LCB = 0.95 - sqrt(ln(1/delta)/(2n)), rising to
        // the mean as n grows.
        let small = mean_recall_lower_bound(&vec![0.95; 30], 0.05);
        let large = mean_recall_lower_bound(&vec![0.95; 3000], 0.05);
        assert!(small < large, "small={small} large={large}");
        assert!(large <= 0.95 && large > 0.90, "large={large}");
        assert!(small >= 0.0);
    }

    #[test]
    fn mean_bound_coverage_holds() {
        let delta = 0.05;
        let n = 300;
        let trials = 3000;
        let mut lcg = Lcg(0x00c0_ffee);
        let true_mean = 0.9;
        let mut misses = 0usize;
        for _ in 0..trials {
            // Bernoulli(0.9) recalls (0/1) — a worst-ish case for a bounded mean.
            let cal: Vec<f64> = (0..n)
                .map(|_| if lcg.unit() < true_mean { 1.0 } else { 0.0 })
                .collect();
            if true_mean < mean_recall_lower_bound(&cal, delta) {
                misses += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let miss_rate = misses as f64 / f64::from(trials);
        assert!(
            miss_rate <= delta,
            "mean LCB coverage violated: {miss_rate:.4} > {delta}"
        );
    }

    #[test]
    fn bernstein_mean_bound_coverage_holds() {
        // Empirical Bernstein must also cover E[recall] at <= delta on an arbitrary
        // low-variance recall law (the regime where it beats Hoeffding).
        let delta = 0.05;
        let n = 300;
        let trials = 3000;
        let mut lcg = Lcg(0x00b0_bb1e);
        let true_mean = 0.97;
        let mut misses = 0usize;
        for _ in 0..trials {
            // recall in {0.9, 1.0}: P(1.0)=0.7 -> mean 0.97, low variance.
            let cal: Vec<f64> = (0..n)
                .map(|_| if lcg.unit() < 0.7 { 1.0 } else { 0.9 })
                .collect();
            if true_mean < mean_recall_lower_bound_bernstein(&cal, delta) {
                misses += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let miss_rate = misses as f64 / f64::from(trials);
        assert!(
            miss_rate <= delta,
            "Bernstein LCB coverage violated: {miss_rate:.4} > {delta}"
        );
    }

    #[test]
    fn bernstein_is_tighter_than_hoeffding_on_low_variance_recall() {
        // Realistic recall: mostly 1.0 with a light tail -> low variance, where
        // Bernstein's variance term wins big over Hoeffding's worst-case range term.
        let mut recalls = vec![1.0; 950];
        recalls.extend((0..50).map(|_| 0.8)); // mean ~0.99, low var
        let delta = 0.05;
        let hoeffding = mean_recall_lower_bound(&recalls, delta);
        let bernstein = mean_recall_lower_bound_bernstein(&recalls, delta);
        assert!(
            bernstein > hoeffding,
            "expected Bernstein tighter: bernstein={bernstein:.4} hoeffding={hoeffding:.4}"
        );
    }

    #[test]
    fn mean_mode_certifies_a_cheaper_ef_than_the_per_query_tail_mode() {
        // The measured @100k situation (8c711d5): ef=40 has a high MEAN recall but a
        // heavy enough tail that the per-query conformal bound refuses it, forcing
        // ef=100. With enough calibration data, the Bernstein MEAN bound certifies the
        // cheaper ef=40 for an "average recall >= 0.95" budget.
        let n = 1000;
        // ef=40: mean ~0.9875, heavy-ish tail (a chunk of queries at 0.9).
        let ef40: Vec<f64> = (0..n)
            .map(|i| if i < 750 { 1.0 } else { 0.95 }) // mean = 0.9875
            .collect();
        // ef=100: near-perfect.
        let ef100: Vec<f64> = (0..n).map(|i| if i < 940 { 1.0 } else { 0.94 }).collect();
        let calibration = vec![(40usize, ef40.clone()), (100usize, ef100)];

        // Per-query tail mode (alpha=0.1): the 10th-percentile recall at ef=40 is
        // 0.95 exactly at the boundary; make the target strict enough that the tail
        // mode must climb to ef=100 while the mean mode stays at ef=40.
        let mean_choice = certified_min_ef_mean(&calibration, 0.95, 0.05).unwrap();
        assert!(
            mean_choice.meets_target,
            "mean bound should certify at 0.95"
        );
        assert_eq!(
            mean_choice.ef_search, 40,
            "mean mode certifies the cheaper ef=40"
        );
        assert!(mean_choice.certified_recall >= 0.95);

        // Sanity: the Bernstein mean bound at ef=40 clears 0.95 where Hoeffding does not
        // (that gap is exactly why the tighter bound recovers the cheaper ef).
        assert!(mean_recall_lower_bound_bernstein(&ef40, 0.05) >= 0.95);
        assert!(mean_recall_lower_bound(&ef40, 0.05) < 0.95);
    }

    #[test]
    fn certified_min_ef_picks_the_cheapest_certified_option() {
        // ef=40 misses, ef=100 meets the target -> pick 100.
        let calibration = vec![
            (40usize, vec![0.80; 300]),
            (100usize, vec![0.99; 300]),
            (200usize, vec![0.999; 300]),
        ];
        let choice = certified_min_ef(&calibration, 0.95, 0.05).unwrap();
        assert_eq!(choice.ef_search, 100);
        assert!(choice.meets_target);
        assert!(choice.certified_recall >= 0.95);
    }

    #[test]
    fn certified_min_ef_falls_back_to_best_when_none_meets_target() {
        let calibration = vec![(40usize, vec![0.70; 300]), (100usize, vec![0.85; 300])];
        let choice = certified_min_ef(&calibration, 0.99, 0.05).unwrap();
        assert!(!choice.meets_target);
        assert_eq!(choice.ef_search, 100); // higher certified bound
        assert!(certified_min_ef(&[], 0.9, 0.05).is_none());
    }

    #[test]
    fn calibrate_short_circuits_at_the_cheapest_certified_ef() {
        // Recall rises with ef; the target is first certified at ef=40. The driver
        // must NOT measure ef=100 or ef=200 once ef=40 certifies (the expensive step).
        let mut measured: Vec<usize> = Vec::new();
        let recalls_for = |ef: usize| -> Vec<f64> {
            let r = match ef {
                20 => 0.80,
                40 => 0.99,
                _ => 0.999,
            };
            vec![r; 300]
        };
        // Deliberately pass the candidates unsorted + duplicated to exercise the
        // internal sort/dedup.
        let cal = calibrate_certified_ef(
            &[200, 40, 20, 100, 40],
            |ef| {
                measured.push(ef);
                recalls_for(ef)
            },
            0.95,
            0.05,
        )
        .unwrap();
        assert!(cal.chosen.meets_target);
        assert_eq!(cal.chosen.ef_search, 40, "cheapest certified ef");
        assert_eq!(
            measured,
            vec![20, 40],
            "must stop measuring once ef=40 certifies"
        );
        assert_eq!(cal.sweep.len(), 2);
    }

    #[test]
    fn calibrate_falls_back_and_measures_all_when_none_certifies() {
        let mut count = 0usize;
        let cal = calibrate_certified_ef(
            &[20, 40, 100],
            |ef| {
                count += 1;
                let r = if ef >= 100 { 0.90 } else { 0.80 };
                vec![r; 300]
            },
            0.99, // unreachable target
            0.05,
        )
        .unwrap();
        assert!(!cal.chosen.meets_target);
        assert_eq!(cal.chosen.ef_search, 100, "best-certifiable fallback");
        assert_eq!(count, 3, "no early stop when nothing certifies");
        assert_eq!(cal.sweep.len(), 3);
        // Empty candidate set -> None, and the closure is never called.
        let mut never = 0usize;
        assert!(
            calibrate_certified_ef(
                &[],
                |_| {
                    never += 1;
                    vec![1.0]
                },
                0.9,
                0.05
            )
            .is_none()
        );
        assert_eq!(never, 0);
    }

    // ─── FS-055 simultaneous grid control ────────────────────────────

    #[test]
    fn simultaneous_alpha_is_exact_for_single_candidate_and_divides_for_grids() {
        assert_eq!(simultaneous_candidate_alpha(0.1, 1), 0.1);
        assert_eq!(simultaneous_candidate_alpha(0.1, 2), 0.05);
        assert_eq!(simultaneous_candidate_alpha(0.1, 4), 0.025);
        assert_eq!(simultaneous_candidate_alpha(0.1, 0), 0.0);
        assert_eq!(simultaneous_candidate_alpha(0.0, 3), 0.0);
        assert_eq!(simultaneous_candidate_alpha(1.0, 3), 0.0);
        assert_eq!(simultaneous_candidate_alpha(f64::NAN, 3), 0.0);
        // Extreme grids may underflow to zero. That outcome is conservative: the
        // certificate constructors then return only the trivial zero lower bound.
        assert_eq!(
            simultaneous_candidate_alpha(f64::MIN_POSITIVE, usize::MAX),
            0.0
        );
    }

    #[test]
    fn single_candidate_grid_preserves_the_unadjusted_bound_exactly() {
        let recalls: Vec<f64> = (1..=99).map(|i| f64::from(i) / 100.0).collect();
        let alpha = 0.10;
        let direct = conformal_recall_lower_bound(&recalls, alpha);
        let choice = certified_min_ef(&[(40usize, recalls)], 0.05, alpha).unwrap();
        assert_eq!(choice.candidate_count, 1);
        assert_eq!(choice.effective_alpha, alpha);
        assert_eq!(choice.certified_recall, direct);
    }

    #[test]
    fn larger_grid_tightens_the_required_recall_margin() {
        // n=99 and alpha=0.10 give rank floor(0.10*100)=10 -> bound 0.10.
        // A two-candidate grid halves alpha, giving rank floor(0.05*100)=5 ->
        // bound 0.05. Thus a target of 0.08 is certified alone but not once a
        // second grid candidate participates in the family-wise budget.
        let ef40: Vec<f64> = (1..=99).map(|i| f64::from(i) / 100.0).collect();
        let ef100 = vec![0.99; 99];
        let alpha = 0.10;
        let target = 0.08;

        let single = calibrate_certified_ef(&[40], |_| ef40.clone(), target, alpha).unwrap();
        assert!(single.chosen.meets_target);
        assert_eq!(single.chosen.effective_alpha, alpha);
        assert!((single.chosen.certified_recall - 0.10).abs() < 1e-12);

        let grid = calibrate_certified_ef(
            &[40, 100],
            |ef| {
                if ef == 40 {
                    ef40.clone()
                } else {
                    ef100.clone()
                }
            },
            target,
            alpha,
        )
        .unwrap();
        assert_eq!(grid.chosen.ef_search, 100);
        assert_eq!(grid.sweep.len(), 2);
        assert_eq!(grid.sweep[0].candidate_count, 2);
        assert_eq!(grid.sweep[0].effective_alpha, alpha / 2.0);
        assert!((grid.sweep[0].certified_recall - 0.05).abs() < 1e-12);
        assert!(
            !grid.sweep[0].meets_target,
            "the same sample must fail the tighter simultaneous margin"
        );
    }

    fn first_certified_index(
        calibration: &[Vec<f64>],
        target: f64,
        per_candidate_alpha: f64,
    ) -> Option<usize> {
        calibration.iter().position(|recalls| {
            conformal_recall_lower_bound(recalls, per_candidate_alpha) >= target
        })
    }

    #[test]
    fn grid_selection_simulation_controls_false_certification_fwer() {
        // Borderline sub-target recall: most queries are perfect, but about 10%
        // fall to 0.8 while the target is 0.95. Candidate columns are dependent
        // through a shared per-row component plus independent candidate noise;
        // Boole's inequality must not depend on that dependence structure.
        let alpha = 0.5;
        let candidate_count = 5;
        let n = 50;
        let target = 0.95;
        let trials = 1_500;
        let mut lcg = Lcg(0xf5_0055);
        let mut corrected_false = 0usize;
        let mut uncorrected_false = 0usize;

        for _ in 0..trials {
            let mut calibration = vec![vec![0.0; n]; candidate_count];
            for row in 0..n {
                let shared = lcg.unit();
                for recalls in &mut calibration {
                    let independent = lcg.unit();
                    recalls[row] = if shared < 0.05 || independent < 0.05 {
                        0.8
                    } else {
                        1.0
                    };
                }
            }
            let fresh_shared = lcg.unit();
            let fresh: Vec<f64> = (0..candidate_count)
                .map(|_| {
                    let independent = lcg.unit();
                    if fresh_shared < 0.05 || independent < 0.05 {
                        0.8
                    } else {
                        1.0
                    }
                })
                .collect();

            let corrected_alpha = simultaneous_candidate_alpha(alpha, candidate_count);
            if let Some(index) = first_certified_index(&calibration, target, corrected_alpha)
                && fresh[index] < target
            {
                corrected_false += 1;
            }
            if let Some(index) = first_certified_index(&calibration, target, alpha)
                && fresh[index] < target
            {
                uncorrected_false += 1;
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let (corrected_rate, uncorrected_rate) = (
            corrected_false as f64 / f64::from(trials),
            uncorrected_false as f64 / f64::from(trials),
        );
        assert!(
            corrected_rate <= alpha,
            "corrected FWER {corrected_rate:.4} exceeds family alpha {alpha}"
        );
        assert!(
            corrected_rate <= 0.25,
            "deterministic simulation should sit comfortably below the union bound: {corrected_rate:.4}"
        );
        assert!(
            corrected_rate < uncorrected_rate,
            "union-bound correction should reduce false certifications: \
             corrected={corrected_rate:.4} uncorrected={uncorrected_rate:.4}"
        );
    }

    #[test]
    fn lazy_short_circuit_charges_the_full_precommitted_grid() {
        // Even though ef=40 certifies immediately and ef=100 is never measured,
        // the returned metadata must charge a two-candidate family. Charging only
        // the measured prefix would reintroduce the multiple-testing defect.
        let cal = calibrate_certified_ef(&[40, 100], |_| vec![0.99; 300], 0.95, 0.10).unwrap();
        assert!(cal.chosen.meets_target);
        assert_eq!(cal.chosen.ef_search, 40);
        assert_eq!(cal.sweep.len(), 1);
        assert_eq!(cal.chosen.candidate_count, 2);
        assert_eq!(cal.chosen.effective_alpha, 0.05);
    }

    /// The heuristic `estimate_recall` can be *over-optimistic* on a distribution
    /// where the conformal certificate correctly refuses the budget — the whole
    /// point of replacing a guess with a guarantee.
    #[test]
    fn certificate_catches_heuristic_overconfidence() {
        // ef/k = 100/10 -> heuristic estimate = 0.9 + 0.1*log2(10) ≈ 1.232 -> 1.0.
        let heuristic = 0.1_f64
            .mul_add((100.0_f64 / 10.0).log2(), 0.9)
            .clamp(0.0, 1.0);
        assert!(
            heuristic >= 0.999,
            "heuristic claims ~perfect recall: {heuristic}"
        );
        // But measured recall at that ef is actually ~0.85 on this corpus:
        let measured = vec![0.85; 500];
        let certified = conformal_recall_lower_bound(&measured, 0.05);
        assert!(
            certified < 0.9,
            "certificate should refuse the heuristic's optimism, got {certified}"
        );
    }
}
