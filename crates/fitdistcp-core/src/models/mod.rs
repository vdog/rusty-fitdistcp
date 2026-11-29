//! Distribution models and their derivatives (§3, §4.1).
//!
//! Phase 1 targets ten models (see §3). This module defines the derivative
//! interface used by the DMGS expansion; concrete models are implemented in a
//! later work item.
//!
//! # Analytic-first / numerical-fallback design (§4.1)
//!
//! The DMGS expansion needs, for each model:
//!
//! - the log-likelihood itself,
//! - the score (first derivatives),
//! - the observed information (second derivatives / Hessian),
//! - third derivatives (for the bias correction),
//! - model-specific mixed derivatives `∂²ℓ/∂θ_i∂y_a` for the Haar-prior term.
//!
//! The [`Derivatives`] trait exposes all of these. Every derivative method has a
//! **default implementation** that computes the quantity by finite differences
//! from [`Derivatives::loglik`] (see [`numerical`]). A model therefore only has
//! to implement [`Derivatives::loglik`] and [`Derivatives::n_params`] to obtain a
//! complete, correct set of derivatives; it can then **override** any individual
//! method with an analytic implementation where the reference package has one.
//!
//! This makes the analytic-vs-numerical switch *per method and per model*, and
//! directly testable: the tests below check that the numerical defaults agree
//! with a known analytic Gaussian case, and that overriding a method changes the
//! result.
//!
//! [`AnalyticDerivatives`] additionally provides an explicit, per-model
//! selection mechanism ([`DerivativeMode`]) for callers that want to force one
//! path or the other (e.g. to benchmark, or to validate an analytic
//! implementation against the numerical fallback).

pub mod extended;
pub mod numerical;

// # W17 finding: Rayon does not help these reductions
//
// The per-observation work in `loglik`/`score`/`hessian` is a handful of flops
// (a few `powf`/`ln` at most), so the reduction is **memory-bound and
// low-arithmetic-intensity**. The W17 benchmark sweep measured a Rayon-parallel
// reduction at every sample size from 100 to 10 000 and found it **1–3 orders of
// magnitude slower** than the sequential loop (e.g. `norm/score` at n = 1 000:
// 974 ns sequential vs 1.10 ms parallel), because Rayon's per-chunk scheduling
// and synchronization cost dwarfs the tiny per-item work. The crossover is
// therefore above any realistic sample size, so the helpers below are
// **sequential**. The genuine W17 wins in this area are the **fused single-pass**
// reductions (computing `Σy` and `Σy²` together instead of in two passes), which
// are kept.

/// Sum of `f(y_i)` over `y` (W17).
///
/// Sequential: see the module note above for why Rayon is not used here.
pub(crate) fn par_sum<F>(y: &[f64], f: F) -> f64
where
    F: Fn(f64) -> f64,
{
    y.iter().map(|&yi| f(yi)).sum()
}

/// Reduction of `f(y_i)` into a 2-tuple (W17). Sequential; see [`PARALLEL_MIN_N`].
pub(crate) fn par_reduce2<F>(y: &[f64], f: F) -> (f64, f64)
where
    F: Fn(f64) -> (f64, f64),
{
    y.iter()
        .map(|&yi| f(yi))
        .fold((0.0, 0.0), |(a1, a2), (b1, b2)| (a1 + b1, a2 + b2))
}

/// Reduction of `f(y_i)` into a 3-tuple (W17). Sequential; see [`PARALLEL_MIN_N`].
pub(crate) fn par_reduce3<F>(y: &[f64], f: F) -> (f64, f64, f64)
where
    F: Fn(f64) -> (f64, f64, f64),
{
    y.iter()
        .map(|&yi| f(yi))
        .fold((0.0, 0.0, 0.0), |(a1, a2, a3), (b1, b2, b3)| {
            (a1 + b1, a2 + b2, a3 + b3)
        })
}

/// Reduction of `f(y_i)` into a 4-tuple (W17). Sequential; see [`PARALLEL_MIN_N`].
pub(crate) fn par_reduce4<F>(y: &[f64], f: F) -> (f64, f64, f64, f64)
where
    F: Fn(f64) -> (f64, f64, f64, f64),
{
    y.iter().map(|&yi| f(yi)).fold(
        (0.0, 0.0, 0.0, 0.0),
        |(a1, a2, a3, a4), (b1, b2, b3, b4)| (a1 + b1, a2 + b2, a3 + b3, a4 + b4),
    )
}

/// Fill `out[i] = f(y[i])` (W17). Sequential; see [`PARALLEL_MIN_N`].
pub(crate) fn par_fill<F>(out: &mut [f64], y: &[f64], f: F)
where
    F: Fn(f64) -> f64,
{
    for (o, &yi) in out.iter_mut().zip(y.iter()) {
        *o = f(yi);
    }
}

/// Sample mean of `x` (Phase 3, Issue 3).
///
/// Used by the `setics`-style initial-condition heuristics (the reference
/// `mean(x)`). Returns `0.0` for an empty slice.
pub(crate) fn sample_mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Sample standard deviation with the `n-1` denominator (R's `sd`, NumPy's
/// `std(x, ddof=1)`), used by the `setics`-style heuristics (Phase 3, Issue 3).
///
/// Returns `0.0` for fewer than two observations (the reference `sd` would be
/// `NA`; the fit is undefined there anyway and the caller's small-n guard
/// handles it).
pub(crate) fn sample_std_ddof1(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = x.iter().sum::<f64>() / nf;
    let ss: f64 = x.iter().map(|&xi| (xi - mean) * (xi - mean)).sum();
    (ss / (nf - 1.0)).sqrt()
}

/// Centered sum of squares of a predictor, `sum((t_i - mean(t))^2)`.
///
/// Returns `0.0` for empty, non-finite, or exactly constant input, so it can be
/// used directly as a full-rank check for a single-predictor design. Positive
/// overflow remains `f64::INFINITY`: overflowing squares indicate a very large
/// nonzero spread, not a constant predictor.
pub(crate) fn centered_sum_of_squares(t: &[f64]) -> f64 {
    if t.is_empty() || !t.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    if t.iter().all(|&v| v == t[0]) {
        return 0.0;
    }
    let mean = sample_mean(t);
    let ss: f64 = t.iter().map(|&ti| (ti - mean) * (ti - mean)).sum();
    if ss.is_nan() {
        0.0
    } else {
        ss
    }
}

/// Whether `y` lies exactly on a straight line in `t` (zero residual SS).
///
/// This is deliberately an exact zero test: near-linear records are left to the
/// numerical sampler's second-layer failure handling. Length mismatches and
/// non-finite inputs return `false`; callers validate those separately.
pub(crate) fn exactly_linear_in(t: &[f64], y: &[f64]) -> bool {
    if t.len() != y.len() || t.len() < 2 || !t.iter().chain(y.iter()).all(|v| v.is_finite()) {
        return false;
    }
    let Some(j) = t.iter().position(|&v| v != t[0]) else {
        return false;
    };
    // Compare in exact rational arithmetic. A floating-point least-squares fit
    // can round a genuinely exact line into a nonzero residual SS, especially
    // when the predictor mean is not exactly representable.
    let tr: Vec<num_rational::BigRational> = t
        .iter()
        .map(|&v| num_rational::BigRational::from_float(v).unwrap())
        .collect();
    let yr: Vec<num_rational::BigRational> = y
        .iter()
        .map(|&v| num_rational::BigRational::from_float(v).unwrap())
        .collect();
    let slope = (yr[j].clone() - yr[0].clone()) / (tr[j].clone() - tr[0].clone());
    let intercept = yr[0].clone() - slope.clone() * tr[0].clone();
    tr.iter().zip(yr.iter()).all(|(ti, yi)| {
        let expected = intercept.clone() + slope.clone() * ti.clone();
        yi == &expected
    })
}

/// Relative scale floor for the GEV degenerate-fit guard (Issue 2 re-check,
/// item B1).
///
/// The GEV (and its `_p1`/`_p12` variants) has a **spurious** log-likelihood
/// maximum as `scale -> 0` with `shape -> +inf` and `loc -> min(y)`: the density
/// concentrates on the sample minimum and the log-likelihood grows without
/// bound. The reference `optim` does not find this point, but the Rust
/// multi-start BFGS/Nelder-Mead can, producing huge finite CP quantiles (up to
/// `2e13` in the hail-region corpus) instead of a meaningful fit.
///
/// The guard is **relative**, not absolute: a scale is rejected only when it is
/// smaller than `GEV_SCALE_FLOOR_REL` times the data spread. This keeps
/// legitimate small-scale fits (e.g. a tightly clustered record) while rejecting
/// the vanishing-scale degeneracy. The spread is
/// `max(sd(y), |mean(y)|, 1)` so the floor is well-defined for a constant or
/// near-zero record (where `sd(y) == 0`).
///
/// # Threshold calibration (item B1)
///
/// The threshold was calibrated against the synthetic hail-region corpus
/// ([`crates/fitdistcp-core/tests/hail_region_divergence.rs`]) and the canonical
/// degenerate records:
///
/// - **Legitimate fits** have `scale / spread >= 0.126` (the smallest observed
///   over the corpus and the golden fixtures; a real GEV scale is of the same
///   order as the data spread).
/// - **Degenerate fits** reach `scale / spread` down to `~1e-5` (e.g. a tight
///   cluster with one outlier gives `~1e-4`; a near-constant record gives
///   `~1.6e-5`).
///
/// `1e-3` sits an order of magnitude below the smallest legitimate relative
/// scale and an order of magnitude above the largest degenerate one, so it
/// cleanly separates the two regimes. (An earlier `1e-6` floor was too loose: it
/// did not reject the `~1e-4` tight-cluster degeneracy.)
pub(crate) const GEV_SCALE_FLOOR_REL: f64 = 1e-3;

/// Runaway-location bound for the GEV degenerate-fit guard (Issue 2 re-check,
/// item B1).
///
/// The `scale -> 0` spurious maximum has a second face: on a **constant** record
/// the optimizer can run the location off to `±inf` (e.g. `loc ~ -4.3e6`,
/// `scale ~ 1.2e7` for a constant record), which is the same degeneracy viewed
/// through the location. A legitimate GEV location is of the same order as the
/// data (`|loc| / spread <= ~1`); we reject `|loc| / spread > 1e3`, which is far
/// above any legitimate fit yet catches the runaway.
pub(crate) const GEV_LOCATION_RUNAWAY_REL: f64 = 1e3;

/// The data spread `max(sd(y), |mean(y)|, 1)` used by the GEV degenerate-fit
/// guard.
///
/// The `max(.., 1)` keeps the spread positive for a constant or near-zero
/// record (where `sd(y) == 0`), so the relative thresholds are well-defined.
pub(crate) fn gev_data_spread(y: &[f64]) -> f64 {
    let sd = sample_std_ddof1(y);
    let mean_abs = sample_mean(y).abs();
    sd.max(mean_abs).max(1.0)
}

/// Near-−1 shape margin for the DMGS `revert2ml` guard (Issue 2 re-check,
/// item C1).
///
/// The DMGS CP expansion divides by `n · fhat`, where `fhat` is the MLE density
/// at the CP quantile. For a GPD shape approaching −1 from above the density is
/// nearly non-integrable and `fhat` collapses, so the CP correction blows up:
/// the CP quantiles leave the support `y < -scale/shape` and the monotone guard
/// flattens the curve far above the data (the reported `n = 20` case: `19.8` vs
/// the reference `2.06`). The reference `qgpd_k1_cp` reverts only at
/// `|shape| >= 1`, but its `optim` never lands in the narrow `(-1, -0.98)` band;
/// the Rust multi-start does, so the guard must be widened to cover it.
///
/// The revert fires when `shape <= -1 + GPD_NEAR_MINUS_ONE_DELTA`, i.e.
/// `shape <= -0.98`.
///
/// # Threshold calibration (item C1)
///
/// Calibrated against the reference `qgpd_k1_cp` on `n = 20` records:
///
/// - **Blow-up onset.** Holding the scale at a fitted `n = 20` value and sweeping
///   the shape, the raw DMGS CP quantile first exceeds the support bound
///   `-scale/shape` at `shape ≈ -0.9835` (CP/ML ratio `1.81`) and goes `NaN` at
///   `shape ≈ -0.988`. The blow-up band is therefore `(-0.988, -0.9835)`.
/// - **Legitimate fits.** Over 3000 `n = 20` bounded datasets the reference MLE
///   shape is **never** in `(-0.99, -0.95)`: it either lands `<= -1` (reverts,
///   2718/3000) or well above `-0.95` (only 4 in `(-0.95, -0.90)`; the closest
///   to −1 from above is `-0.027`). A `-0.98` threshold therefore has large
///   headroom and does not over-trigger on legitimate fits.
///
/// `delta = 0.02` (`shape <= -0.98`) sits just above the blow-up onset
/// (`-0.9835`) and far below the nearest legitimate reference shape (`-0.95`).
pub(crate) const GPD_NEAR_MINUS_ONE_DELTA: f64 = 0.02;

/// Near-−1 shape margin for the **GEV** DMGS `revert2ml` guard (Issue #4).
///
/// The GEV has the same DMGS `1/fhat` blow-up as the GPD as `shape -> -1+`, but
/// the onset is **record-dependent** and reaches further from −1 than the GPD's
/// tight `(-0.988, -0.9835)` band. On the 9 non-finite hail regions (short
/// records, `n = 3–8`) the raw DMGS CP `q99` first leaves the support
/// `loc - scale/shape` at shapes between `-0.900` and `-0.9755`, and goes `NaN`
/// at the fitted shapes `-0.9669` and `-0.9767` — both **above** the GPD's
/// `-0.98` threshold, which is why the GPD delta alone leaves 2 residuals.
///
/// # Threshold calibration (Issue #4)
///
/// - **Blow-up onset.** Sweeping the shape at the fitted `(loc, scale)` over the
///   affected records and a 4000-record short-record corpus, the onset ranges
///   `[-0.9755, -0.900]`; the two residuals that survive `-0.98` are at
///   `-0.9669` and `-0.9767`.
/// - **Legitimate fits.** Over 20 000 short (`n = 3–8`) records the reference
///   `optim` shape is **never** in `(-1, -0.90)` except twice (`-0.9342`,
///   `-0.9140`); 8537/20000 land `<= -1` (revert). The nearest legitimate
///   reference shape above −1 is `-0.9140`.
/// - **Choice.** `delta = 0.04` (`shape <= -0.96`) is the smallest value that
///   drives the hail-corpus non-finite count to **0** (measured: `0.02` → 2,
///   `0.03` → 1, `0.04` → 0), and it sits well below the nearest legitimate
///   reference shape (`-0.9140`), leaving headroom. Only 14 of 1859 corpus fits
///   fall in `(-1, -0.96]`, all near-−1 (the reference never lands there).
///
/// The GEV delta is deliberately **wider** than the GPD delta; the two are kept
/// separate so the GPD calibration (item C1) is not disturbed.
pub(crate) const GEV_NEAR_MINUS_ONE_DELTA: f64 = 0.04;

/// Whether a **GPD** shape is in the near-−1 DMGS blow-up band (Issue 2
/// re-check, item C1).
///
/// Returns `true` when `shape <= -1 + GPD_NEAR_MINUS_ONE_DELTA` (i.e.
/// `shape <= -0.98`). Used by the GPD `revert2ml` guard. The GEV uses the wider
/// [`gev_near_minus_one_shape`] (Issue #4).
pub(crate) fn near_minus_one_shape(shape: f64) -> bool {
    shape <= -1.0 + GPD_NEAR_MINUS_ONE_DELTA
}

/// Whether a **GEV** shape is in the near-−1 DMGS blow-up band (Issue #4).
///
/// Returns `true` when `shape <= -1 + GEV_NEAR_MINUS_ONE_DELTA` (i.e.
/// `shape <= -0.96`). Used by the `GenExtreme`, `GenExtremeP1`, and
/// `GenExtremeP12` `revert2ml` guards. See [`GEV_NEAR_MINUS_ONE_DELTA`] for the
/// calibration.
pub(crate) fn gev_near_minus_one_shape(shape: f64) -> bool {
    shape <= -1.0 + GEV_NEAR_MINUS_ONE_DELTA
}

/// Whether a GEV `(loc, scale)` pair is in the degenerate region **relative to
/// the data** (Issue 2 re-check, item B1).
///
/// Returns `true` when the fit is **valid** (not degenerate):
///
/// - `scale > GEV_SCALE_FLOOR_REL * spread(y)` (the vanishing-scale guard), and
/// - `|loc| <= GEV_LOCATION_RUNAWAY_REL * spread(y)` (the runaway-location
///   guard).
///
/// See [`GEV_SCALE_FLOOR_REL`] and [`GEV_LOCATION_RUNAWAY_REL`] for the
/// calibration. This is the shared predicate used by
/// [`crate::models::GenExtreme::valid_params_for`] and the `_p1`/`_p12`
/// variants.
pub(crate) fn gev_scale_and_location_ok(loc: f64, scale: f64, y: &[f64]) -> bool {
    let spread = gev_data_spread(y);
    scale.is_finite()
        && scale > GEV_SCALE_FLOOR_REL * spread
        && loc.is_finite()
        && loc.abs() <= GEV_LOCATION_RUNAWAY_REL * spread
}

// --- Phase 1 distribution models (§3) -------------------------------------
//
// Ten models, split by integration path:
//
// | Module            | Model            | Path     |
// |-------------------|------------------|----------|
// | `norm`            | Normal           | Analytic |
// | `norm_p1`         | Normal + pred.   | Analytic |
// | `genextreme`      | GEV              | DMGS     |
// | `genextreme_p1`   | GEV + pred.      | DMGS     |
// | `genpareto`       | GPD              | DMGS     |
// | `gumbel`          | Gumbel           | DMGS     |
// | `lnorm`           | Log-normal       | Analytic |
// | `weibull`         | Weibull          | DMGS     |
// | `gamma`           | Gamma            | DMGS     |
// | `expon`           | Exponential      | Analytic |
pub mod cauchy_p1;
pub mod exp_p1;
pub mod expon;
pub mod frechet_p2k1;
pub mod gamma;
pub mod genextreme;
pub mod genextreme_p1;
pub mod genextreme_p12;
pub mod genpareto;
pub mod gev_p123;
pub mod gev_p1k3;
pub mod gev_p1n;
pub mod gumbel;
pub mod gumbel_p1;
pub mod lnorm;
pub mod lnorm_p1;
pub mod logis_p1;
pub mod lst_p1k3;
pub mod norm;
pub mod norm_p1;
pub mod norm_p12;
pub(crate) mod p1_common;
pub mod pareto_p1k2;
pub mod weibull;
pub mod weibull_p2;

pub use cauchy_p1::CauchyP1;
pub use exp_p1::ExpP1;
pub use expon::Exponential;
pub use extended::{
    Cauchy, FrechetK1, GevK3, GnormK3, HalfNormal, InvGamma, InvGauss, LnormDmgs, Logistic, LstK3,
    NormDmgs, ParetoK2, Uniform,
};
pub use frechet_p2k1::FrechetP2K1;
pub use gamma::{Gamma, GammaScale};
pub use genextreme::GenExtreme;
pub use genextreme_p1::GenExtremeP1;
pub use genextreme_p12::GenExtremeP12;
pub use genpareto::GenPareto;
pub use gev_p123::GenExtremeP123;
pub use gev_p1k3::GevP1K3;
pub use gev_p1n::GenExtremeP1N;
pub use gumbel::Gumbel;
pub use gumbel_p1::GumbelP1;
pub use lnorm::LogNormal;
pub use lnorm_p1::LnormP1;
pub use logis_p1::LogisP1;
pub use lst_p1k3::LstP1K3;
pub use norm::Normal;
pub use norm_p1::NormalP1;
pub use norm_p12::NormalP12;
pub use pareto_p1k2::ParetoP1K2;
pub use weibull::Weibull;
pub use weibull_p2::WeibullP2;

pub use numerical::{
    numerical_hessian, numerical_mixed_derivatives, numerical_score, numerical_third_derivatives,
    FiniteDiffConfig,
};

/// Analytic-first derivative provider for a model's log-likelihood (§4.1).
///
/// Implementors must provide [`Derivatives::loglik`] and
/// [`Derivatives::n_params`]. The derivative methods default to the numerical
/// finite-difference fallback in [`numerical`]; override any of them to supply
/// an analytic derivative.
///
/// # Contract
///
/// - `params` has length [`Derivatives::n_params`].
/// - `y` is the observed data.
/// - [`Derivatives::score`] returns `n_params` values.
/// - [`Derivatives::hessian`] returns a row-major `n_params × n_params` matrix.
/// - [`Derivatives::third_derivatives`] returns the flattened
///   `n_params × n_params × n_params` tensor in row-major order.
/// - [`Derivatives::mixed_derivatives`] returns a row-major
///   `n_params × y.len()` matrix.
pub trait Derivatives {
    /// The log-likelihood `ℓ(θ; y)` of the model.
    ///
    /// This is the single required primitive: the default derivative methods
    /// below are all computed from it by finite differences.
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64;

    /// Number of model parameters `p`.
    ///
    /// Used to size the derivative outputs and to validate inputs.
    fn n_params(&self) -> usize;

    /// Finite-difference configuration used by the numerical fallback.
    ///
    /// Defaults to [`FiniteDiffConfig::default`]; override to tune the step for
    /// a model with parameters on unusual scales.
    fn fd_config(&self) -> FiniteDiffConfig {
        FiniteDiffConfig::default()
    }

    /// `setics`-style initial-condition heuristic (Phase 3, Issue 3).
    ///
    /// Mirrors the reference package's per-model `*_setics` helpers (e.g.
    /// `gev_setics`, `gpd_k1_setics`, `weibull_setics`): given the observed data
    /// `y` and the caller's `init`, return a **data-driven** starting point that
    /// puts the optimizer on the right scale (std-based scale, moment-based
    /// shape). The reference uses this to seed `optim`; the Rust multi-start
    /// strategy uses it as an additional start alongside the caller's `init`.
    ///
    /// The default returns `init` unchanged (no heuristic), which is correct for
    /// models whose natural start is already the caller's `init` (e.g. the
    /// closed-form models). Models with a scale/shape ridge override this.
    ///
    /// The returned vector must have length [`Derivatives::n_params`].
    fn setics(&self, _y: &[f64], init: &[f64]) -> Vec<f64> {
        init.to_vec()
    }

    /// Whether the MLE fit needs the **multi-start + Nelder–Mead polish**
    /// strategy (Issue 2 re-check, item F1).
    ///
    /// The Phase 3 (Issue 3) robust optimiser in
    /// [`crate::mle::fit_with_config`] evaluates several starts and, per start,
    /// runs BFGS + two Newton–Raphson refinements + a gradient-free Nelder–Mead
    /// polish. That is essential for the models with a **scale/shape ridge** and
    /// spurious stationary points (GEV, GPD, Gumbel, Weibull, Gamma, and the
    /// `_p1`/`_p12` variants), where the hand-rolled BFGS can otherwise stop at a
    /// worse fit than the reference `optim`/`scipy` multi-start.
    ///
    /// It is **wasted work** for models with a well-conditioned, closed-form
    /// likelihood (Normal, Log-normal, Exponential, and the Normal `_p1`
    /// regression): a single BFGS run reaches the unique optimum, so the extra
    /// starts, the second Newton run, and the Nelder–Mead polish only add cost.
    /// On analytic `norm` at `n = 100` the unconditional pipeline was ~8× slower
    /// than the single-start path (the item-F regression).
    ///
    /// # Default: `true` (preserve the Phase 3 behaviour)
    ///
    /// The default is `true` so that **every existing and future model keeps the
    /// robust multi-start path unless it explicitly opts out**. This is the safe
    /// direction for a public-API addition: a model that forgets to override it
    /// stays correct (just slower), and the Phase 3 short-record fix cannot be
    /// regressed by omission. Only the closed-form models override it to `false`.
    ///
    /// When `false`, [`crate::mle::fit_with_config`] runs a single BFGS from the
    /// caller's `init` with one Newton–Raphson fallback (the pre-Phase-3 path)
    /// and skips the `setics` start, the second Newton run, and the Nelder–Mead
    /// polish.
    fn needs_multistart(&self) -> bool {
        true
    }

    /// Whether `params` is in the model's **valid** parameter region (Phase 3,
    /// Issue 3).
    ///
    /// The multi-start strategy evaluates several starts and keeps the best
    /// log-likelihood. Some models have a **degenerate** region where the
    /// log-likelihood is spuriously high (e.g. the GEV with `scale -> 0` and
    /// `shape -> +inf`, where the density concentrates on the sample minimum).
    /// The reference guards against this with `*_checkmle` shape bounds (e.g.
    /// `gev_checkmle(minxi = -1, maxxi = 1)`); the Rust multi-start uses this
    /// predicate to reject such candidates so a degenerate point cannot win.
    ///
    /// This data-independent form is retained for callers that only have the
    /// parameters. The multi-start selection path uses
    /// [`Derivatives::valid_params_for`], which also receives the data so a
    /// **relative** guard (e.g. the GEV scale floor, item B1) can be applied.
    ///
    /// The default returns `true` (no constraint). Models with a degenerate
    /// region override this.
    fn valid_params(&self, _params: &[f64]) -> bool {
        true
    }

    /// Whether `params` is valid **for the dataset `y`** (Issue 2 re-check,
    /// item B1).
    ///
    /// This is the data-aware counterpart of [`Derivatives::valid_params`] and
    /// is the predicate the multi-start selection path
    /// ([`crate::mle::fit_with_config`]) applies to every candidate. The default
    /// delegates to [`Derivatives::valid_params`], so models that only need a
    /// data-independent guard are unaffected.
    ///
    /// Models whose degeneracy is characterised by a parameter vanishing
    /// **relative to the data scale** (the GEV `scale -> 0` spurious maximum)
    /// override this to add a relative floor; see
    /// [`crate::models::gev_scale_floor`].
    fn valid_params_for(&self, params: &[f64], _y: &[f64]) -> bool {
        self.valid_params(params)
    }

    /// Log-likelihood first derivatives (score) w.r.t. each parameter.
    ///
    /// Returns one value per parameter. Defaults to the central-difference
    /// fallback [`numerical_score`].
    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let cfg = self.fd_config();
        numerical_score(&|p: &[f64]| self.loglik(p, y), params, &cfg)
    }

    /// Log-likelihood second derivatives (observed information / Hessian).
    ///
    /// Returns a row-major `n_params × n_params` matrix flattened into a `Vec`.
    /// Defaults to the central-difference fallback [`numerical_hessian`].
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let cfg = self.fd_config();
        numerical_hessian(&|p: &[f64]| self.loglik(p, y), params, &cfg)
    }

    /// Log-likelihood third derivatives, used for the DMGS bias correction.
    ///
    /// Returns the flattened `n_params × n_params × n_params` tensor in
    /// row-major order. Defaults to the central-difference fallback
    /// [`numerical_third_derivatives`].
    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64>
    where
        Self: Sync,
    {
        let cfg = self.fd_config();
        numerical_third_derivatives(&|p: &[f64]| self.loglik(p, y), params, &cfg)
    }

    /// Model-specific mixed derivatives `∂²ℓ/∂θ_i∂y_a` for the Haar-prior term.
    ///
    /// Returns a row-major `n_params × y.len()` matrix flattened into a `Vec`.
    /// Defaults to the central-difference fallback
    /// [`numerical_mixed_derivatives`].
    fn mixed_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64>
    where
        Self: Sync,
    {
        let cfg = self.fd_config();
        numerical_mixed_derivatives(&|p: &[f64], yy: &[f64]| self.loglik(p, yy), params, y, &cfg)
    }
}

/// Which derivative path to use for a model (§4.1).
///
/// The default is [`DerivativeMode::Auto`], which uses the model's own
/// implementations (analytic where overridden, numerical otherwise). The other
/// variants force a single path and are primarily useful for testing and
/// benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DerivativeMode {
    /// Use the model's own methods: analytic where overridden, numerical
    /// fallback otherwise. This is the production default.
    #[default]
    Auto,
    /// Force the numerical finite-difference fallback for every derivative,
    /// ignoring any analytic overrides. Useful to validate an analytic
    /// implementation against the fallback.
    Numerical,
    /// Force the model's own (presumed analytic) methods for every derivative.
    /// Useful to benchmark the analytic path in isolation.
    Analytic,
}

/// Adapter that selects the analytic or numerical derivative path per model.
///
/// Wraps any [`Derivatives`] model and a [`DerivativeMode`], and exposes the
/// same derivative surface. This is the mechanism that makes the
/// analytic-vs-numerical switch explicit, per-model, and testable:
///
/// ```ignore
/// let model = MyModel::new();
/// let auto = AnalyticDerivatives::new(model, DerivativeMode::Auto);
/// let num  = AnalyticDerivatives::new(model, DerivativeMode::Numerical);
/// // `auto.score(..)` uses analytic overrides; `num.score(..)` always uses FD.
/// ```
#[derive(Debug, Clone, Copy)]
pub struct AnalyticDerivatives<M> {
    model: M,
    mode: DerivativeMode,
}

impl<M: Derivatives> AnalyticDerivatives<M> {
    /// Wrap `model` with the given derivative-selection `mode`.
    pub fn new(model: M, mode: DerivativeMode) -> Self {
        Self { model, mode }
    }

    /// The wrapped model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// The active derivative-selection mode.
    pub fn mode(&self) -> DerivativeMode {
        self.mode
    }

    /// Log-likelihood, delegated to the wrapped model (mode-independent).
    pub fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        self.model.loglik(params, y)
    }

    /// Number of parameters, delegated to the wrapped model.
    pub fn n_params(&self) -> usize {
        self.model.n_params()
    }

    /// Score under the selected mode.
    pub fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        match self.mode {
            DerivativeMode::Auto | DerivativeMode::Analytic => self.model.score(params, y),
            DerivativeMode::Numerical => {
                let cfg = self.model.fd_config();
                numerical_score(&|p: &[f64]| self.model.loglik(p, y), params, &cfg)
            }
        }
    }

    /// Hessian under the selected mode.
    pub fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        match self.mode {
            DerivativeMode::Auto | DerivativeMode::Analytic => self.model.hessian(params, y),
            DerivativeMode::Numerical => {
                let cfg = self.model.fd_config();
                numerical_hessian(&|p: &[f64]| self.model.loglik(p, y), params, &cfg)
            }
        }
    }

    /// Third derivatives under the selected mode.
    pub fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64>
    where
        M: Sync,
    {
        match self.mode {
            DerivativeMode::Auto | DerivativeMode::Analytic => {
                self.model.third_derivatives(params, y)
            }
            DerivativeMode::Numerical => {
                let cfg = self.model.fd_config();
                numerical_third_derivatives(&|p: &[f64]| self.model.loglik(p, y), params, &cfg)
            }
        }
    }

    /// Mixed derivatives under the selected mode.
    pub fn mixed_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64>
    where
        M: Sync,
    {
        match self.mode {
            DerivativeMode::Auto | DerivativeMode::Analytic => {
                self.model.mixed_derivatives(params, y)
            }
            DerivativeMode::Numerical => {
                let cfg = self.model.fd_config();
                numerical_mixed_derivatives(
                    &|p: &[f64], yy: &[f64]| self.model.loglik(p, yy),
                    params,
                    y,
                    &cfg,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §7.2 golden tolerance: `|a - b| <= atol + rtol * |b|`.
    const RTOL: f64 = 1e-8;
    const ATOL: f64 = 1e-10;

    /// Finite differences are not exact; the fallback is validated against a
    /// documented looser tolerance than the §7.2 golden policy (see
    /// [`numerical`]).
    const FD_RTOL: f64 = 1e-6;
    const FD_ATOL: f64 = 1e-8;

    fn assert_close_fd(actual: f64, expected: f64, what: &str) {
        let tol = FD_ATOL + FD_RTOL * expected.abs();
        assert!(
            (actual - expected).abs() <= tol,
            "{what}: actual = {actual:.17e}, expected = {expected:.17e}, \
             |diff| = {:.3e} > tol = {:.3e}",
            (actual - expected).abs(),
            tol
        );
    }

    /// A Gaussian model that implements **only** `loglik` + `n_params`, so all
    /// derivatives come from the numerical fallback defaults.
    struct GaussianNumerical;

    impl Derivatives for GaussianNumerical {
        fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
            let mu = params[0];
            let sigma = params[1];
            let n = y.len() as f64;
            let ss: f64 = y.iter().map(|&yi| (yi - mu).powi(2)).sum();
            -n * sigma.ln()
                - ss / (2.0 * sigma * sigma)
                - 0.5 * n * (2.0 * std::f64::consts::PI).ln()
        }

        fn n_params(&self) -> usize {
            2
        }
    }

    /// The same Gaussian model, but with **analytic** score and Hessian
    /// overrides (third derivatives and mixed derivatives still fall back).
    struct GaussianAnalytic;

    impl Derivatives for GaussianAnalytic {
        fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
            GaussianNumerical.loglik(params, y)
        }

        fn n_params(&self) -> usize {
            2
        }

        fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
            let mu = params[0];
            let sigma = params[1];
            let n = y.len() as f64;
            let s1: f64 = y.iter().map(|&yi| yi - mu).sum();
            let ss: f64 = y.iter().map(|&yi| (yi - mu).powi(2)).sum();
            vec![
                s1 / (sigma * sigma),
                -n / sigma + ss / (sigma * sigma * sigma),
            ]
        }

        fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
            let mu = params[0];
            let sigma = params[1];
            let n = y.len() as f64;
            let s1: f64 = y.iter().map(|&yi| yi - mu).sum();
            let ss: f64 = y.iter().map(|&yi| (yi - mu).powi(2)).sum();
            let s2 = sigma * sigma;
            let s3 = s2 * sigma;
            let s4 = s2 * s2;
            vec![
                -n / s2,
                -2.0 * s1 / s3,
                -2.0 * s1 / s3,
                n / s2 - 3.0 * ss / s4,
            ]
        }
    }

    fn sample() -> Vec<f64> {
        vec![0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8]
    }

    fn analytic_score(mu: f64, sigma: f64, y: &[f64]) -> Vec<f64> {
        let n = y.len() as f64;
        let s1: f64 = y.iter().map(|&yi| yi - mu).sum();
        let ss: f64 = y.iter().map(|&yi| (yi - mu).powi(2)).sum();
        vec![
            s1 / (sigma * sigma),
            -n / sigma + ss / (sigma * sigma * sigma),
        ]
    }

    fn analytic_hessian(mu: f64, sigma: f64, y: &[f64]) -> Vec<f64> {
        let n = y.len() as f64;
        let s1: f64 = y.iter().map(|&yi| yi - mu).sum();
        let ss: f64 = y.iter().map(|&yi| (yi - mu).powi(2)).sum();
        let s2 = sigma * sigma;
        let s3 = s2 * sigma;
        let s4 = s2 * s2;
        vec![
            -n / s2,
            -2.0 * s1 / s3,
            -2.0 * s1 / s3,
            n / s2 - 3.0 * ss / s4,
        ]
    }

    #[test]
    fn default_score_matches_analytic_gaussian() {
        let y = sample();
        let params = [0.4, 1.3];
        let got = GaussianNumerical.score(&params, &y);
        let want = analytic_score(params[0], params[1], &y);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_close_fd(*g, *w, &format!("default score[{i}]"));
        }
    }

    #[test]
    fn default_hessian_matches_analytic_gaussian() {
        let y = sample();
        let params = [0.4, 1.3];
        let got = GaussianNumerical.hessian(&params, &y);
        let want = analytic_hessian(params[0], params[1], &y);
        for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_close_fd(*g, *w, &format!("default hessian[{idx}]"));
        }
    }

    #[test]
    fn default_third_derivatives_are_finite_and_symmetric() {
        let y = sample();
        let params = [0.4, 1.3];
        let got = GaussianNumerical.third_derivatives(&params, &y);
        assert_eq!(got.len(), 8);
        assert!(got.iter().all(|v| v.is_finite()));
        // Symmetry under permutation of indices for n = 2.
        assert_close_fd(got[1], got[2], "third symmetry (0,0,1)=(0,1,0)");
        assert_close_fd(got[1], got[4], "third symmetry (0,0,1)=(1,0,0)");
        assert_close_fd(got[3], got[5], "third symmetry (0,1,1)=(1,0,1)");
        assert_close_fd(got[3], got[6], "third symmetry (0,1,1)=(1,1,0)");
    }

    #[test]
    fn default_mixed_derivatives_have_expected_shape() {
        let y = sample();
        let params = [0.4, 1.3];
        let got = GaussianNumerical.mixed_derivatives(&params, &y);
        assert_eq!(got.len(), 2 * y.len());
        assert!(got.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn analytic_override_agrees_with_numerical_fallback() {
        // The analytic score/Hessian must agree with the numerical fallback
        // within the finite-difference tolerance — this is the core
        // analytic-vs-numerical consistency check.
        let y = sample();
        let params = [0.4, 1.3];
        let num = GaussianNumerical.score(&params, &y);
        let ana = GaussianAnalytic.score(&params, &y);
        for (i, (n, a)) in num.iter().zip(ana.iter()).enumerate() {
            assert_close_fd(*a, *n, &format!("score analytic vs numerical [{i}]"));
        }
        let num_h = GaussianNumerical.hessian(&params, &y);
        let ana_h = GaussianAnalytic.hessian(&params, &y);
        for (i, (n, a)) in num_h.iter().zip(ana_h.iter()).enumerate() {
            assert_close_fd(*a, *n, &format!("hessian analytic vs numerical [{i}]"));
        }
    }

    #[test]
    fn analytic_override_is_exact_under_golden_tolerance() {
        // The analytic path should hit the §7.2 golden tolerance exactly.
        let y = sample();
        let params = [0.4, 1.3];
        let got = GaussianAnalytic.score(&params, &y);
        let want = analytic_score(params[0], params[1], &y);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let tol = ATOL + RTOL * w.abs();
            assert!(
                (g - w).abs() <= tol,
                "analytic score[{i}] not exact: {g} vs {w}"
            );
        }
    }

    #[test]
    fn mode_numerical_forces_fallback_even_with_analytic_overrides() {
        let y = sample();
        let params = [0.4, 1.3];
        let wrapped = AnalyticDerivatives::new(GaussianAnalytic, DerivativeMode::Numerical);
        let got = wrapped.score(&params, &y);
        let want = analytic_score(params[0], params[1], &y);
        // Forced numerical must still agree with the analytic reference within
        // the finite-difference tolerance.
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_close_fd(*g, *w, &format!("forced-numerical score[{i}]"));
        }
    }

    #[test]
    fn mode_analytic_uses_model_overrides() {
        let y = sample();
        let params = [0.4, 1.3];
        let wrapped = AnalyticDerivatives::new(GaussianAnalytic, DerivativeMode::Analytic);
        let got = wrapped.score(&params, &y);
        let want = analytic_score(params[0], params[1], &y);
        // Analytic mode must be exact under the golden tolerance.
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let tol = ATOL + RTOL * w.abs();
            assert!(
                (g - w).abs() <= tol,
                "analytic-mode score[{i}] not exact: {g} vs {w}"
            );
        }
    }

    #[test]
    fn mode_auto_uses_overrides_where_present() {
        let y = sample();
        let params = [0.4, 1.3];
        let wrapped = AnalyticDerivatives::new(GaussianAnalytic, DerivativeMode::Auto);
        assert_eq!(wrapped.mode(), DerivativeMode::Auto);
        assert_eq!(wrapped.n_params(), 2);
        // Auto delegates to the model's own (analytic) score.
        let got = wrapped.score(&params, &y);
        let want = analytic_score(params[0], params[1], &y);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let tol = ATOL + RTOL * w.abs();
            assert!(
                (g - w).abs() <= tol,
                "auto-mode score[{i}] not exact: {g} vs {w}"
            );
        }
        // loglik is mode-independent.
        assert_close_fd(
            wrapped.loglik(&params, &y),
            GaussianNumerical.loglik(&params, &y),
            "loglik delegation",
        );
    }

    #[test]
    fn mode_default_is_auto() {
        assert_eq!(DerivativeMode::default(), DerivativeMode::Auto);
    }
}

/// W9: analytic-vs-numerical consistency tests for all ten Phase-1 models.
///
/// Each model's analytic `score`, `hessian`, `third_derivatives`, and
/// `mixed_derivatives` are compared against the numerical finite-difference
/// fallback. The tolerances are documented per derivative order: central
/// differences are `O(h²)` accurate, so first/second derivatives agree to
/// ~`1e-6` relative and third derivatives (which carry `O(ε/h³)` round-off) to
/// ~`1e-3` relative. Models that keep the numerical fallback for a derivative
/// (GEV third/mixed, GEV-p1 all, gamma CDF hooks) trivially agree.
#[cfg(test)]
mod analytic_vs_numerical {
    use super::*;

    /// First/second-derivative tolerance (central differences, `O(h²)`).
    const RTOL12: f64 = 1e-5;
    const ATOL12: f64 = 1e-7;
    /// Third-derivative tolerance (central differences carry `O(ε/h³)`).
    const RTOL3: f64 = 1e-3;
    const ATOL3: f64 = 1e-3;

    fn assert_close(actual: f64, expected: f64, rtol: f64, atol: f64, what: &str) {
        let tol = atol + rtol * expected.abs();
        assert!(
            (actual - expected).abs() <= tol,
            "{what}: actual = {actual:.17e}, expected = {expected:.17e}, \
             |diff| = {:.3e} > tol = {:.3e}",
            (actual - expected).abs(),
            tol
        );
    }

    fn check_model<M: Derivatives + Sync>(m: &M, params: &[f64], y: &[f64], name: &str) {
        let cfg = m.fd_config();
        let ana_s = m.score(params, y);
        let num_s = numerical_score(&|p: &[f64]| m.loglik(p, y), params, &cfg);
        for (i, (a, n)) in ana_s.iter().zip(num_s.iter()).enumerate() {
            assert_close(*a, *n, RTOL12, ATOL12, &format!("{name}.score[{i}]"));
        }
        let ana_h = m.hessian(params, y);
        let num_h = numerical_hessian(&|p: &[f64]| m.loglik(p, y), params, &cfg);
        for (i, (a, n)) in ana_h.iter().zip(num_h.iter()).enumerate() {
            assert_close(*a, *n, RTOL12, ATOL12, &format!("{name}.hessian[{i}]"));
        }
        let ana_t = m.third_derivatives(params, y);
        let num_t = numerical_third_derivatives(&|p: &[f64]| m.loglik(p, y), params, &cfg);
        for (i, (a, n)) in ana_t.iter().zip(num_t.iter()).enumerate() {
            assert_close(*a, *n, RTOL3, ATOL3, &format!("{name}.third[{i}]"));
        }
        let ana_m = m.mixed_derivatives(params, y);
        let num_m =
            numerical_mixed_derivatives(&|p: &[f64], yy: &[f64]| m.loglik(p, yy), params, y, &cfg);
        for (i, (a, n)) in ana_m.iter().zip(num_m.iter()).enumerate() {
            assert_close(*a, *n, RTOL12, ATOL12, &format!("{name}.mixed[{i}]"));
        }
    }

    fn general_sample() -> Vec<f64> {
        vec![
            9.13, 11.42, 8.77, 10.55, 12.31, 9.88, 7.94, 10.02, 11.77, 9.41, 10.93, 8.21, 12.05,
            10.66, 9.02, 11.18, 8.55, 10.34, 9.71, 11.90, 7.63, 10.81, 9.29, 12.44, 8.98, 10.17,
            11.53, 9.60, 10.72, 8.40,
        ]
    }

    fn positive_sample() -> Vec<f64> {
        vec![
            0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55, 0.33, 2.91, 1.02, 0.69,
            3.77, 1.34, 0.51, 2.18, 0.88, 1.96, 0.27, 3.45, 1.21, 0.74, 2.63, 1.08, 0.46, 4.31,
            1.72, 0.93,
        ]
    }

    #[test]
    fn norm_analytic_matches_numerical() {
        check_model(&Normal, &[10.0, 2.0], &general_sample(), "norm");
    }

    #[test]
    fn expon_analytic_matches_numerical() {
        check_model(&Exponential, &[0.8], &positive_sample(), "expon");
    }

    #[test]
    fn lnorm_analytic_matches_numerical() {
        check_model(&LogNormal, &[0.0, 1.0], &positive_sample(), "lnorm");
    }

    #[test]
    fn gumbel_analytic_matches_numerical() {
        check_model(&Gumbel, &[10.0, 2.0], &general_sample(), "gumbel");
    }

    #[test]
    fn weibull_analytic_matches_numerical() {
        check_model(&Weibull, &[1.4, 1.1], &positive_sample(), "weibull");
    }

    #[test]
    fn gamma_analytic_matches_numerical() {
        check_model(&Gamma, &[2.0, 1.3], &positive_sample(), "gamma");
    }

    #[test]
    fn gamma_scale_analytic_matches_numerical() {
        // Phase 5 (Issue 5): the reference (shape, scale) gamma model. The
        // analytic score/Hessian/third derivatives must agree with the
        // numerical fallback of its own log-likelihood.
        check_model(&GammaScale, &[2.0, 1.3], &positive_sample(), "gamma_scale");
    }

    #[test]
    fn genextreme_analytic_matches_numerical() {
        // shape != 0 so the analytic score/Hessian are used.
        check_model(
            &GenExtreme,
            &[10.0, 2.0, 0.2],
            &general_sample(),
            "genextreme",
        );
    }

    #[test]
    fn genpareto_analytic_matches_numerical() {
        // shape != 0 so the analytic forms are used.
        check_model(&GenPareto, &[1.5, 0.3], &positive_sample(), "genpareto");
    }

    #[test]
    fn norm_p1_analytic_matches_numerical() {
        let t: Vec<f64> = (0..30).map(|i| i as f64 / 10.0).collect();
        let t_mean = t.iter().sum::<f64>() / t.len() as f64;
        let m = NormalP1::new(t, t_mean, 1.0);
        check_model(&m, &[10.0, 0.5, 2.0], &general_sample(), "norm_p1");
    }

    #[test]
    fn genextreme_p1_uses_numerical_fallback() {
        // The reference has no complete analytic 4-parameter form, so this model
        // keeps the numerical fallback; the check is trivially satisfied but
        // documents the intent.
        let t: Vec<f64> = (0..30).map(|i| i as f64 / 10.0).collect();
        let t_mean = t.iter().sum::<f64>() / t.len() as f64;
        let m = GenExtremeP1::new(t, t_mean, 1.0);
        check_model(
            &m,
            &[10.0, 0.5, 2.0, 0.1],
            &general_sample(),
            "genextreme_p1",
        );
    }

    #[test]
    fn centered_sum_of_squares_rejects_exactly_constant_decimal_predictor() {
        assert_eq!(centered_sum_of_squares(&[0.1; 10]), 0.0);
    }

    #[test]
    fn centered_sum_of_squares_preserves_positive_overflow_as_variation() {
        assert_eq!(centered_sum_of_squares(&[-1e154, 1e154]), f64::INFINITY);
    }

    #[test]
    fn exactly_linear_in_uses_exact_arithmetic_for_nonrepresentable_mean() {
        let t = [0.0, 0.5, 1.5];
        let y = [1.0, 2.0, 4.0];
        assert!(exactly_linear_in(&t, &y));
    }

    #[test]
    fn genextreme_p12_uses_numerical_fallback() {
        // Phase 6 (Issue 6): the reference's `gev_p12_derivs` helpers are large
        // auto-generated expressions; this model keeps the numerical fallback, so
        // the check is trivially satisfied but documents the intent.
        let t1: Vec<f64> = (0..30).map(|i| i as f64 / 10.0).collect();
        let t2: Vec<f64> = (0..30).map(|i| (i + 11) as f64 / 10.0).collect();
        let t1_mean = t1.iter().sum::<f64>() / t1.len() as f64;
        let t2_mean = t2.iter().sum::<f64>() / t2.len() as f64;
        let m = GenExtremeP12::new(t1, t2, t1_mean, t2_mean, 1.0, 1.0);
        check_model(
            &m,
            &[10.0, 0.5, 0.0, 0.0, 0.1],
            &general_sample(),
            "genextreme_p12",
        );
    }
}
