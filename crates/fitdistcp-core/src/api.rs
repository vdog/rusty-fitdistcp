//! Binding-agnostic shared API surface (§5.1, §5.2, §5.3).
//!
//! These plain Rust structs define the return shapes **once** in the core. Each
//! binding (`fitdistcp-r`, `fitdistcp-py`) is a thin adapter that converts native
//! arrays to contiguous `&[f64]`, calls the core, and maps these structs back to
//! the reference field names. This guarantees identical numerics across R and
//! Python.
//!
//! Field names mirror the design document's §5.1 (R convention) and §5.2
//! (Python convention) so the adapters are a mechanical mapping.

/// Convergence status of an MLE fit (§4.2).
///
/// Non-convergence is reported explicitly rather than silently returning a
/// possibly-invalid fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convergence {
    /// The optimizer met its convergence criteria.
    Converged,
    /// The optimizer exhausted its iteration budget without converging.
    MaxIterationsReached,
    /// The optimizer stalled (parameter change / gradient norm below tolerance
    /// without satisfying the full convergence test).
    Stalled,
    /// The fit failed (e.g. non-finite objective, singular information matrix).
    Failed,
}

impl Convergence {
    /// Convenience predicate: `true` only for [`Convergence::Converged`].
    pub fn is_converged(self) -> bool {
        matches!(self, Convergence::Converged)
    }
}

/// Result of an MLE fit, shared by both bindings (§4.2, §5.1, §5.2).
///
/// Holds the fitted parameters, their standard errors, the information-criterion
/// values, and the convergence/small-n diagnostics. The predictive densities and
/// quantiles produced from the fit live in [`FitResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct MleFit {
    /// Fitted maximum-likelihood parameter estimates (`ml_params`).
    pub ml_params: Vec<f64>,
    /// Standard errors of the MLE estimates (`SEs`).
    pub ml_se: Vec<f64>,
    /// Akaike Information Criterion for the MLE fit (`AIC`).
    pub aic: f64,
    /// Number of observations used in the fit.
    pub n: usize,
    /// Number of estimated parameters (used for AIC/MAIC and exact-match tests).
    pub n_params: usize,
    /// Log-likelihood at the MLE.
    pub loglik: f64,
    /// Convergence status of the optimizer (§4.2).
    pub convergence: Convergence,
    /// `true` when `n` is below the small-n threshold (§4.4); results are flagged
    /// rather than silently degraded.
    pub small_n: bool,
    /// The starting point that produced the winning candidate (Phase 3, Issue 3).
    ///
    /// The multi-start strategy evaluates several starts (the caller's `init`,
    /// the model's `setics` heuristic, and perturbations) and keeps the one with
    /// the best log-likelihood. This field records that winning start so the
    /// choice is diagnosable. It has length `n_params`.
    pub start: Vec<f64>,
}

/// Configuration for posterior sampling (Phase 2).
///
/// `None` on [`PredictionRequest::ru`] preserves the pre-Phase-2 output exactly.
/// `seed` is explicit so every core and binding test is reproducible without a
/// process-global RNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuConfig {
    /// Number of accepted posterior samples / predictive deviates.
    pub nsamples: usize,
    /// Seed for the dependency-free xorshift64* stream.
    pub seed: u64,
}

/// Which optional fitted-model diagnostics to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiagnosticsRequest {
    /// Compute WAIC1/WAIC2.
    pub waic: bool,
    /// Compute leave-one-out ML/CP log-scores.
    pub logscores: bool,
}

/// Full result of a calibrated-prior (CP) prediction, shared by both bindings.
///
/// Mirrors the §5.1/§5.2 return fields: MLE and CP predictive densities and
/// quantiles, MLE and CP parameters, AIC/MAIC, standard errors, and the optional
/// WAIC / log-score diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    /// MLE predictive density evaluated at the prediction points (`ml_pdf`).
    pub ml_pdf: Vec<f64>,
    /// CP (calibrated-prior) predictive density at the prediction points (`cp_pdf`).
    pub cp_pdf: Vec<f64>,
    /// MLE predictive quantiles (`ml_quantiles`).
    pub ml_quantiles: Vec<f64>,
    /// CP predictive quantiles (`cp_quantiles`).
    pub cp_quantiles: Vec<f64>,
    /// MLE parameter estimates (`ml_params`).
    pub ml_params: Vec<f64>,
    /// CP parameter estimates (`cp_params`).
    pub cp_params: Vec<f64>,
    /// Standard errors of the MLE parameter estimates (`SEs`).
    pub ml_se: Vec<f64>,
    /// Standard errors of the CP parameter estimates (`SEs`).
    pub cp_se: Vec<f64>,
    /// Akaike Information Criterion (`AIC`).
    pub aic: f64,
    /// Modified Akaike Information Criterion (`MAIC`).
    pub maic: f64,
    /// The maximized log-likelihood (`ml_value`), reference `ml_value`.
    ///
    /// Phase B amendment: the reference reports `ml_value` as the maximized
    /// log-likelihood directly (e.g. `norm.py`: `ml_value = sum(logpdf(x))`),
    /// not reconstructed from `aic`. The core now carries it explicitly so the
    /// bindings can surface the exact reference value.
    pub loglik: f64,
    /// Optional Watanabe–Akaike Information Criterion (`WAIC`).
    pub waic: Option<f64>,
    /// Optional log-score diagnostics (`logscores`).
    pub log_scores: Option<Vec<f64>>,
    /// MLE predictive mean (`ml_mean`), reference `*_means`.
    pub ml_mean: f64,
    /// CP (calibrated-prior) predictive mean (`cp_mean`), reference `*_means`.
    ///
    /// The reference log-normal API returns the string `"no analytic expression"`
    /// for this field; because the Rust API is numeric, that sentinel is `NaN`.
    /// The exponential value `sum(y) / (n - 1)` is the reference `rh_mean`, not
    /// merely the unbiased ML mean.
    pub cp_mean: f64,
    /// WAIC variant 1, the 3-vector `[lppd, -pwaic1, sum]` (reference
    /// `make_waic`). `None` when WAIC was not requested.
    pub waic1: Option<[f64; 3]>,
    /// WAIC variant 2, the 3-vector `[lppd, -pwaic2, sum]` (reference
    /// `make_waic`). `None` when WAIC was not requested.
    pub waic2: Option<[f64; 3]>,
    /// Leave-one-out MLE out-of-sample log-score (`ml_oos_logscore`).
    /// `None` when log-scores were not requested.
    pub ml_oos_logscore: Option<f64>,
    /// Leave-one-out CP out-of-sample log-score (`cp_oos_logscore`).
    /// `None` when log-scores were not requested.
    pub cp_oos_logscore: Option<f64>,
    /// Convergence status of the underlying MLE fit (§4.2).
    pub convergence: Convergence,
    /// `true` when the sample size is below the small-n threshold (§4.4).
    pub small_n: bool,
    /// The starting point that produced the winning MLE candidate (Phase 3,
    /// Issue 3). Propagated from [`MleFit::start`] for diagnostics.
    pub start: Vec<f64>,
    /// `true` when the CP quantile monotonicity guard fired (Phase A, Issue 4).
    ///
    /// The guard
    /// ([`crate::models::numerical::enforce_monotone_quantiles_for_p`]) is a
    /// **deliberate Rust-only divergence** from the reference: it raises any CP
    /// quantile that would decrease in `p` to the running maximum, restoring the
    /// non-decreasing invariant that the DMGS expansion can violate at small `n`.
    /// It runs along the ascending order of `p`, so `p` may be given in any
    /// order.
    /// This flag lets callers detect that the returned CP quantiles were clamped
    /// rather than produced directly by the expansion. It is `false` for models
    /// that do not apply the guard (e.g. the analytic closed-form models).
    pub cp_monotone_clamped: bool,
    /// `true` when the fit is **degenerate** and the CP output is not
    /// trustworthy (Issue 2 re-check, item B2).
    ///
    /// The GEV has a spurious `scale -> 0` maximum that the multi-start
    /// optimizer can reach on short records. The relative scale floor
    /// ([`crate::models::GenExtreme::valid_params_for`]) rejects such candidates,
    /// but if **every** candidate is rejected the fit falls back to the
    /// caller's-start optimizer result, which may still be degenerate. In that
    /// case the CP quantiles are set to `NaN` (rather than returning huge finite
    /// numbers such as `1e8`/`2e13`) and this flag is set so callers can detect
    /// the invalid fit.
    ///
    /// Issue 18: every other prediction path sets it when a CP quantile or
    /// density is `NaN` (for the predictor GEVs a constant or collinear
    /// predictor, for which the posterior is improper), so a failed predictive
    /// calculation is never returned unflagged. It is `false` for a valid fit.
    ///
    /// # Policy (item B2)
    ///
    /// The chosen policy is **NaN + flag**: a degenerate fit returns `NaN` CP
    /// quantiles (and `NaN` CP density) with `degenerate_fit = true`, matching
    /// the reference's observable behaviour of not returning a huge finite
    /// return level. The MLE parameters are still reported (they are the best
    /// candidate found) so the caller can inspect them; `convergence` reflects
    /// the optimizer status. This is documented in
    /// [`tests/golden/TOLERANCE.md`](../../tests/golden/TOLERANCE.md).
    pub degenerate_fit: bool,
    /// `true` when the record is **outside the regime the reference is
    /// validated for** (Issue #5): the GEV ML shape is `xi >= 1`, or the
    /// non-zero sample size is below [`MIN_SUPPORTED_N`].
    ///
    /// This is a **flag only** — it does **not** change any numeric output.
    /// The CP quantiles, CP density, `revert2ml`, and `degenerate_fit` are
    /// computed exactly as before. The flag lets callers detect that the
    /// returned (possibly huge) CP return level comes from a record the
    /// reference does not claim to support: a GEV with `xi >= 1` has an
    /// extremely heavy tail, so the ML 1-in-100 return level is huge for both
    /// implementations (the reference also reverts to the ML quantile when
    /// `|xi| >= 1`), and records with fewer than [`MIN_SUPPORTED_N`] non-zero
    /// years are not fitted in practice.
    ///
    /// It is also `true` when the monotone guard flattened the **whole** CP
    /// quantile curve of a GEV ([`predict_gev`]) or GPD ([`predict_gpd`]) fit to
    /// one value (Issue 18): that curve says nothing about the return levels.
    ///
    /// When the flag is set the returned levels have no meaning and must not be
    /// used, however plausible or huge they look. It is `false` for every other
    /// model and for records inside the supported regime.
    pub unsupported_record: bool,
    /// Empirical Hazen quantiles of the posterior predictive deviates
    /// (`ru_quantiles`). `None` when posterior sampling was not requested.
    pub ru_quantiles: Option<Vec<f64>>,
    /// Monte-Carlo posterior predictive density (`ru_pdf`).
    pub ru_pdf: Option<Vec<f64>>,
    /// Monte-Carlo posterior predictive CDF (`ru_cdf`).
    pub ru_cdf: Option<Vec<f64>>,
    /// One inverse-CDF predictive deviate per accepted theta sample
    /// (`ru_deviates`).
    pub ru_deviates: Option<Vec<f64>>,
    /// Accepted posterior parameter draws, row-major (`theta_samples`).
    pub theta_samples: Option<Vec<Vec<f64>>>,
    /// Number of posterior samples requested/generated (`ru_nsamples`).
    pub ru_nsamples: Option<usize>,
}

impl FitResult {
    /// Populate the optional WAIC and leave-one-out log-score diagnostics.
    ///
    /// WAIC uses the same normalized observed information, third derivatives,
    /// and log-prior slope as the DMGS expansion. Log-scores use each model's
    /// reference-matching leave-one-out implementation; predictor models subset
    /// and re-center their predictors inside that implementation.
    pub fn with_diagnostics<M>(
        self,
        model: &M,
        req: &PredictionRequest,
        cfg: &DiagnosticsRequest,
    ) -> Self
    where
        M: crate::dmgs::DmgsModel
            + crate::logscores::DiagnosticsLogScores
            + crate::waic::DiagnosticsWaic
            + Clone
            + Sync,
    {
        let init = if self.start.len() == crate::models::Derivatives::n_params(model) {
            self.start.clone()
        } else {
            vec![0.0; crate::models::Derivatives::n_params(model)]
        };
        let params = self.ml_params.clone();
        self.with_diagnostics_at_params(model, req, cfg, &params, &init)
    }

    /// [`with_diagnostics`](Self::with_diagnostics) with explicit parameter and
    /// leave-one-out-refit starting vectors.
    ///
    /// This is needed by models whose public MLE parameter vector differs from
    /// the parameterization used for the DMGS expansion (notably the gamma's
    /// `(shape, rate)` fit versus the reference's `(shape, scale)` expansion).
    pub fn with_diagnostics_at_params<M>(
        mut self,
        model: &M,
        req: &PredictionRequest,
        cfg: &DiagnosticsRequest,
        params: &[f64],
        logscore_init: &[f64],
    ) -> Self
    where
        M: crate::dmgs::DmgsModel
            + crate::logscores::DiagnosticsLogScores
            + crate::waic::DiagnosticsWaic
            + Clone
            + Sync,
    {
        if cfg.waic {
            let integ = crate::dmgs::DmgsIntegrator::new(model.clone());
            let ldd = integ.normalized_ldd(params, &req.y);
            if let Some(lddi) = ldd.try_inverse() {
                let lddd = integ.normalized_lddd(params, &req.y);
                let lambdad = integ.log_prior_slope(params);
                let waic = model.diagnostics_waic(params, &req.y, &lddi, &lddd, &lambdad);
                self.waic1 = Some(waic.waic1);
                self.waic2 = Some(waic.waic2);
            }
        }
        if cfg.logscores {
            let scores = model.diagnostic_logscores(&req.y, logscore_init);
            self.ml_oos_logscore = Some(scores.ml_oos_logscore);
            self.cp_oos_logscore = Some(scores.cp_oos_logscore);
        }
        self
    }
}

/// The minimum number of non-zero years below which a GEV record is flagged
/// [`FitResult::unsupported_record`] (Issue #5).
///
/// Matches the `n >= 8` regime the maintainer's real-data evidence is
/// restricted to ("records of 2-7 points aren't fitted in practice"). The flag
/// is advisory only — it does not change any numeric output.
pub const MIN_SUPPORTED_N: usize = 8;

impl FitResult {
    /// Convenience predicate: `true` only when the underlying fit converged.
    pub fn is_converged(&self) -> bool {
        self.convergence.is_converged()
    }

    /// Add posterior-sampling output when [`PredictionRequest::ru`] is set.
    pub fn with_ru<M: crate::dmgs::sampling::PosteriorDensity + Clone + Sync>(
        mut self,
        model: &M,
        req: &PredictionRequest,
        mle_params: &[f64],
        decenter_location: Option<f64>,
        decenter_scale: Option<f64>,
    ) -> Self {
        add_ru_output(
            &mut self,
            model,
            req,
            mle_params,
            decenter_location,
            decenter_scale,
        );
        self
    }
}

/// The closed-form models whose CP quantiles have an **exact analytic** formula
/// (Phase 1, Issue 1).
///
/// The reference `fitdistcp` package computes the CP predictive quantiles for
/// these three models analytically (a Student-t predictive distribution), not
/// via the DMGS expansion. [`predict_analytic`] dispatches on this enum to the
/// matching [`crate::analytic_cp`] function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyticModel {
    /// Normal: Student-t with `df = n - 1` and the predictive `sg`.
    Norm,
    /// Log-normal: `exp(mu + qt * s1 * sqrt(1 + 1/n))`.
    Lnorm,
    /// Exponential: `sumx * (alpha^(-1/n) - 1)`.
    Expon,
}

fn closed_form_mle<M: crate::models::Derivatives>(
    model: &M,
    y: &[f64],
    init: &[f64],
    params: Vec<f64>,
) -> crate::api::MleFit {
    if params.iter().all(|v| v.is_finite())
        && model.valid_params_for(&params, y)
        && model.loglik(&params, y).is_finite()
    {
        crate::mle::fit_at_params(model, y, params)
    } else {
        crate::mle::fit(model, y, init)
    }
}

/// Fit a closed-form model and build the CP prediction result using the
/// **exact analytic** CP quantiles (Phase 1, Issue 1).
///
/// This is the analytic counterpart of [`predict`]. It mirrors the existing
/// [`predict_gev`] / [`predict_norm_p1`] specializations: it fits the model by
/// MLE, then replaces the DMGS CP quantiles with the reference's exact analytic
/// formula for `norm` / `lnorm` / `expon` (see [`crate::analytic_cp`]).
///
/// The CP **density** (`cp_pdf`) still comes from the DMGS expansion, matching
/// the reference's `dnormsub`/`dexpsub`/`dlnormsub` construction (the
/// reference's analytic CP is a quantile formula; its CP density is the
/// DMGS-corrected density). The means use the reference's analytic values where
/// available (`NaN` for log-normal's documented `"no analytic expression"`).
/// Only the CP **quantiles** are swapped for the exact analytic values, which
/// is the defect Issue 1 fixes.
///
/// `use_dmgs` keeps the DMGS path available for the golden cross-check: when
/// `true`, the CP quantiles are the DMGS values (the pre-Phase-1 behaviour);
/// when `false` (the default for the bindings), the exact analytic values are
/// used.
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `req.y` is empty.
pub fn predict_analytic(
    model: AnalyticModel,
    req: &PredictionRequest,
    init: &[f64],
    use_dmgs: bool,
) -> FitResult {
    use crate::dmgs::DmgsIntegrator;

    // Fit the concrete model. The three closed-form models share the same
    // `FitResult` shape, so we build it once per model and only differ in the
    // CP-quantile source.
    match model {
        AnalyticModel::Norm => {
            let m = crate::models::Normal;
            let n = req.y.len() as f64;
            let mu = req.y.iter().sum::<f64>() / n;
            let constant = req.y.iter().all(|&v| v == req.y[0]);
            let sigma = if constant {
                // A constant sample has no finite normal scale MLE. Due to
                // floating-point summation, the rounded mean need not equal
                // the repeated input exactly, so direct residual evaluation
                // can manufacture a tiny positive scale. Keep the degenerate
                // zero scale so the closed form is rejected instead of being
                // reported as a converged fit.
                0.0
            } else {
                (req.y.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n).sqrt()
            };
            let mle = closed_form_mle(&m, &req.y, init, vec![mu, sigma]);
            let integ = DmgsIntegrator::new(m);
            build_analytic_result(
                &m,
                &mle,
                &integ,
                req,
                use_dmgs,
                crate::analytic_cp::cp_quantiles_norm,
                mle.ml_params[0],
            )
        }
        AnalyticModel::Lnorm => {
            let m = crate::models::LogNormal;
            let n = req.y.len() as f64;
            let mu = req.y.iter().map(|v| v.ln()).sum::<f64>() / n;
            let constant = req.y.iter().all(|&v| v == req.y[0]);
            let sigma = if constant {
                0.0
            } else {
                (req.y
                    .iter()
                    .map(|v| {
                        let d = v.ln() - mu;
                        d * d
                    })
                    .sum::<f64>()
                    / n)
                    .sqrt()
            };
            let mle = closed_form_mle(&m, &req.y, init, vec![mu, sigma]);
            let integ = DmgsIntegrator::new(m);
            build_analytic_result(
                &m,
                &mle,
                &integ,
                req,
                use_dmgs,
                crate::analytic_cp::cp_quantiles_lnorm,
                // Reference `035a_lnorm.R`: `rh_mean = "no analytic expression"`.
                // `NaN` is the numeric Rust/Python representation of that sentinel.
                f64::NAN,
            )
        }
        AnalyticModel::Expon => {
            let m = crate::models::Exponential;
            let rate = req.y.len() as f64 / req.y.iter().sum::<f64>();
            let mle = closed_form_mle(&m, &req.y, init, vec![rate]);
            let integ = DmgsIntegrator::new(m);
            build_analytic_result(
                &m,
                &mle,
                &integ,
                req,
                use_dmgs,
                crate::analytic_cp::cp_quantiles_expon,
                // Reference `010a_exp.R`: `rh_mean = sumx / (nx - 1)`.
                req.y.iter().sum::<f64>() / (req.y.len() as f64 - 1.0),
            )
        }
    }
}

/// Shared body of [`predict_analytic`]: assemble a [`FitResult`] from an MLE fit
/// and a DMGS integrator, swapping in the analytic CP quantiles when
/// `use_dmgs == false`.
fn build_analytic_result<M, F>(
    model: &M,
    mle: &crate::api::MleFit,
    integ: &crate::dmgs::DmgsIntegrator<M>,
    req: &PredictionRequest,
    use_dmgs: bool,
    analytic_q: F,
    cp_mean: f64,
) -> FitResult
where
    M: crate::dmgs::DmgsModel + crate::dmgs::sampling::PosteriorDensity + Copy + Sync,
    F: Fn(&[f64], &[f64], &[f64]) -> Vec<f64>,
{
    use crate::dmgs::DmgsModel;

    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| DmgsModel::pdf(model, xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| DmgsModel::quantile(model, pi, &mle.ml_params))
        .collect();

    // CP density from the DMGS expansion (the reference's analytic CP is a
    // quantile formula; its CP density is the DMGS-corrected density).
    let cp_pdf = integ.cp_pdf(&mle.ml_params, &req.y, &req.x);

    // CP quantiles: exact analytic (Phase 1) or DMGS (cross-check flag).
    let cp_quantiles = if use_dmgs {
        integ.cp_quantiles(&mle.ml_params, &req.y, &req.p)
    } else {
        analytic_q(&mle.ml_params, &req.y, &req.p)
    };

    let maic = mle.loglik - mle.n_params as f64;
    // The analytic predictive means are closed-form (or, for lnorm, have no
    // analytic expression in the reference). Computing them through the DMGS
    // expansion dominated the ppf/rvs runtime without affecting any quantile.
    let ml_mean = model.mean_derivs(&mle.ml_params).0;

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        // The analytic closed-form models do not apply the monotonicity guard.
        cp_monotone_clamped: false,
        // The analytic closed-form models have no degenerate region.
        degenerate_fit: false,
        // Issue #5: the unsupported-record flag is GEV-only.
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(model, req, &mle.ml_params, None, None)
}

/// Hazen plotting-position quantile used by the reference `makeq`.
fn hazen_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 || !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    let lambda = n as f64 * p + 0.5;
    if lambda <= 1.0 {
        return sorted[0];
    }
    if lambda >= n as f64 {
        return sorted[n - 1];
    }
    let a = lambda.floor() as usize;
    let eps = lambda - a as f64;
    (1.0 - eps) * sorted[a - 1] + eps * sorted[a]
}

/// Populate the posterior-sampling fields of a [`FitResult`].
///
/// Predictor models are sampled in their centered coefficients (the
/// parameterization used by `model`) and the returned `theta_samples` rows are
/// then decentered to match the reference's raw-predictor coefficients. The
/// predictive density/CDF/quantiles are evaluated before that reporting
/// transformation.
fn add_ru_output<M: crate::dmgs::sampling::PosteriorDensity + Clone + Sync>(
    result: &mut FitResult,
    model: &M,
    req: &PredictionRequest,
    mle_params: &[f64],
    decenter_location: Option<f64>,
    decenter_scale: Option<f64>,
) {
    let Some(cfg) = req.ru else {
        return;
    };
    let (ru_pdf, ru_cdf, deviates, ru_quantiles, theta_samples) =
        if model.posterior_is_proper(&req.y) {
            let sampler =
                crate::dmgs::sampling::PosteriorSampler::new(model.clone(), cfg.seed, cfg.nsamples);
            let centered = sampler.sample(mle_params, &req.y);
            let ru_pdf = sampler.predictive_pdf(&centered, &req.x);
            let ru_cdf = sampler.predictive_cdf(&centered, &req.x);
            let deviates = sampler.predictive_deviates(&centered);
            let mut sorted = deviates.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let ru_quantiles = req
                .p
                .iter()
                .map(|&pi| hazen_quantile(&sorted, pi))
                .collect::<Vec<_>>();
            let theta_samples = centered
                .into_iter()
                .map(|mut th| {
                    if let Some(mean_t) = decenter_location {
                        th[0] -= th[1] * mean_t;
                    }
                    if let Some(mean_t2) = decenter_scale {
                        th[2] -= th[3] * mean_t2;
                    }
                    th
                })
                .collect::<Vec<_>>();
            (ru_pdf, ru_cdf, deviates, ru_quantiles, theta_samples)
        } else {
            (
                vec![f64::NAN; req.x.len()],
                vec![f64::NAN; req.x.len()],
                vec![f64::NAN; cfg.nsamples],
                vec![f64::NAN; req.p.len()],
                vec![vec![f64::NAN; mle_params.len()]; cfg.nsamples],
            )
        };
    result.ru_pdf = Some(ru_pdf);
    result.ru_cdf = Some(ru_cdf);
    result.ru_deviates = Some(deviates);
    result.ru_quantiles = Some(ru_quantiles);
    result.theta_samples = Some(theta_samples);
    result.ru_nsamples = Some(cfg.nsamples);
}

/// `true` when a CP quantile or density is `NaN` where the matching ML value is
/// finite: the predictive calculation failed (for the predictor GEVs typically
/// a constant or collinear predictor, for which the posterior is improper).
///
/// A `NaN` where the ML value is itself not finite is not a failure of the fit:
/// it is an endpoint query (for example `p = 1` on an unbounded tail, where the
/// ML quantile is infinite and the DMGS correction is undefined).
fn cp_output_has_nan(
    ml_quantiles: &[f64],
    cp_quantiles: &[f64],
    ml_pdf: &[f64],
    cp_pdf: &[f64],
) -> bool {
    let failed = |ml: &[f64], cp: &[f64]| {
        cp.iter()
            .enumerate()
            .any(|(i, v)| v.is_nan() && ml.get(i).is_none_or(|m| m.is_finite()))
    };
    failed(ml_quantiles, cp_quantiles) || failed(ml_pdf, cp_pdf)
}

/// Fit a `gev_p1n` model and apply the reference's `revert2ml` guard.
///
/// The reference `qgev_p1n_cp` reverts the CP density/quantiles to ML when the
/// fitted shape magnitude is at least one.
pub fn predict_gev_p1n(
    model: &crate::models::GenExtremeP1N,
    req: &PredictionRequest,
    init: &[f64],
) -> FitResult {
    let mut r = predict(model.clone(), req, init);
    if model.revert2ml(r.ml_params[model.shape_index()]) {
        r.cp_quantiles = r.ml_quantiles.clone();
        r.cp_pdf = r.ml_pdf.clone();
        r.cp_mean = r.ml_mean;
    }
    // Issue 18: flag a NaN CP output instead of returning it silently.
    r.degenerate_fit = r.degenerate_fit
        || cp_output_has_nan(&r.ml_quantiles, &r.cp_quantiles, &r.ml_pdf, &r.cp_pdf);
    r
}

/// Fit a `gev_p123` model and apply the reference's `revert2ml` guard.
///
/// The reference `qgev_p123_cp` evaluates the shape coefficient path at every
/// observation and reverts the CP density/quantiles to ML whenever any
/// `xi_i = a3 + b3*t3_i` lies outside `(-1, 1)`. The generic DMGS expansion is
/// used only inside the supported regime.
pub fn predict_gev_p123(
    model: &crate::models::GenExtremeP123,
    req: &PredictionRequest,
    init: &[f64],
) -> FitResult {
    let mut r = predict(model.clone(), req, init);
    if model.revert2ml(r.ml_params[4], r.ml_params[5]) {
        r.cp_quantiles = r.ml_quantiles.clone();
        r.cp_pdf = r.ml_pdf.clone();
        r.cp_mean = r.ml_mean;
    }
    // Issue 18: flag a NaN CP output instead of returning it silently.
    r.degenerate_fit = r.degenerate_fit
        || cp_output_has_nan(&r.ml_quantiles, &r.cp_quantiles, &r.ml_pdf, &r.cp_pdf);
    r
}

fn uniform_endpoints(y: &[f64]) -> Option<(f64, f64, f64)> {
    if y.len() < 2 {
        return None;
    }
    let min = y.iter().copied().fold(f64::INFINITY, f64::min);
    let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let range = max - min;
    (range > 0.0 && range.is_finite()).then_some((min, max, range))
}

/// Exact uniform ML and calibrating-prior predictive CDFs.
///
/// This is the reference `punif_formula`: the posterior predictive tail mass
/// extends beyond both endpoint MLEs because the endpoints themselves are
/// uncertain.
pub fn uniform_analytic_cdfs(y: &[f64], x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = y.len() as f64;
    let Some((min, max, range)) = uniform_endpoints(y) else {
        return (vec![f64::NAN; x.len()], vec![f64::NAN; x.len()]);
    };
    let nm1 = n - 1.0;
    let np1 = n + 1.0;
    let mut ml = Vec::with_capacity(x.len());
    let mut cp = Vec::with_capacity(x.len());
    for &v in x {
        if v <= min {
            ml.push(0.0);
            cp.push((range / (max - v)).powf(nm1) / np1);
        } else if v <= max {
            ml.push((v - min) / range);
            cp.push((1.0 + nm1 * (v - min) / range) / np1);
        } else {
            ml.push(1.0);
            cp.push(1.0 - (range / (v - min)).powf(nm1) / np1);
        }
    }
    (ml, cp)
}

/// Analytic minimum/maximum uniform calibrating-prior prediction.
///
/// The uniform endpoint MLE lies on the support boundary, so the generic DMGS
/// expansion is not applicable. This is a direct transcription of the reference
/// `qunif_formula`/`dunif_formula`/`punif_formula` posterior predictive forms.
pub fn predict_uniform(req: &PredictionRequest) -> FitResult {
    let y = &req.y;
    let n = y.len() as f64;
    let endpoints = uniform_endpoints(y);
    let degenerate_fit = endpoints.is_none();
    let (min, max, range) = endpoints.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
    let ml_value = if degenerate_fit {
        f64::NAN
    } else {
        -(y.len() as f64) * range.ln()
    };
    let mean = if degenerate_fit {
        f64::NAN
    } else {
        0.5 * (min + max)
    };
    let ml_quantiles: Vec<f64> = if degenerate_fit {
        vec![f64::NAN; req.p.len()]
    } else {
        req.p.iter().map(|&p| min + p * range).collect()
    };
    let nm1 = n - 1.0;
    let np1 = n + 1.0;
    // Algebraically cancel the endpoint range powers before exponentiating:
    // direct evaluation of range^(n-1) overflows for ordinary large samples
    // even though every posterior predictive quantity is finite.
    let cp_quantiles: Vec<f64> = if degenerate_fit {
        vec![f64::NAN; req.p.len()]
    } else {
        req.p
            .iter()
            .map(|&p| {
                if p <= 1.0 / np1 {
                    max - range / (p * np1).powf(1.0 / nm1)
                } else if p <= n / np1 {
                    min + range * ((p * np1 - 1.0) / nm1)
                } else {
                    min + range / ((1.0 - p) * np1).powf(1.0 / nm1)
                }
            })
            .collect()
    };
    let ml_pdf: Vec<f64> = if degenerate_fit {
        vec![f64::NAN; req.x.len()]
    } else {
        req.x
            .iter()
            .map(|&v| if v < min || v > max { 0.0 } else { 1.0 / range })
            .collect()
    };
    let cp_pdf: Vec<f64> = if degenerate_fit {
        vec![f64::NAN; req.x.len()]
    } else {
        req.x
            .iter()
            .map(|&v| {
                let aa = v.max(max);
                let bb = v.min(min);
                let amb = aa - bb;
                if amb <= 0.0 {
                    0.0
                } else {
                    ((n - 1.0) * range.ln() - n * amb.ln() + ((n - 1.0) / (n + 1.0)).ln()).exp()
                }
            })
            .collect()
    };
    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: vec![min, max],
        cp_params: vec![min, max],
        ml_se: vec![f64::NAN, f64::NAN],
        cp_se: vec![f64::NAN, f64::NAN],
        aic: -2.0 * ml_value + 4.0,
        maic: ml_value - 2.0,
        loglik: ml_value,
        waic: None,
        log_scores: None,
        ml_mean: mean,
        cp_mean: mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: if degenerate_fit {
            Convergence::Failed
        } else {
            Convergence::Converged
        },
        small_n: y.len() < 10,
        start: vec![min, max],
        cp_monotone_clamped: false,
        degenerate_fit,
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
}

/// Fit a model by maximum likelihood and build the full CP prediction result.
///
/// This is the shared-core entry point that ties together the MLE fit
/// ([`crate::mle::fit`]) and the DMGS asymptotic expansion
/// ([`crate::dmgs::DmgsIntegrator`]) to populate every field of [`FitResult`]:
///
/// - `ml_params`, `ml_se`, `aic`, `convergence`, `small_n` come from the MLE fit;
/// - `ml_pdf` / `ml_quantiles` are the MLE predictive density/quantiles;
/// - `cp_pdf` / `cp_quantiles` are the DMGS CP predictive density/quantiles;
/// - `cp_params` / `cp_se` are the CP parameter estimates and standard errors
///   (for the DMGS path these equal the MLE values at this stage — the DMGS
///   expansion corrects the *predictive* distribution, not the point estimates;
///   the reference likewise reports `ml_params` for the CP parameters);
/// - `maic` is the modified AIC `ml_value − n_params` (the reference
///   `make_maic` convention: `maic = [ml_value, −nparams, ml_value − nparams]`,
///   of which we store the sum `ml_value − n_params`).
///
/// `init` is the initial parameter guess for the optimizer, of length
/// `model.n_params()`.
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `req.y` is empty.
pub fn predict<
    M: crate::dmgs::DmgsModel + crate::dmgs::sampling::PosteriorDensity + Clone + Sync,
>(
    model: M,
    req: &PredictionRequest,
    init: &[f64],
) -> FitResult {
    use crate::dmgs::DmgsIntegrator;
    use crate::mle::fit;

    let mle = fit(&model, &req.y, init);
    let integ = DmgsIntegrator::new(model.clone());

    // MLE predictive density and quantiles.
    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| model.pdf(xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| model.quantile(pi, &mle.ml_params))
        .collect();

    // CP predictive density and quantiles via the DMGS expansion, unless the
    // model/reference rejects the expansion at this fit (for example fixed-shape
    // GEVs at or beyond the supported shape regime).
    let revert_cp_to_ml = model.revert_cp_to_ml(&mle.ml_params);
    let (cp_pdf, cp_quantiles) = if revert_cp_to_ml {
        (ml_pdf.clone(), ml_quantiles.clone())
    } else {
        (
            integ.cp_pdf(&mle.ml_params, &req.y, &req.x),
            integ.cp_quantiles(&mle.ml_params, &req.y, &req.p),
        )
    };

    // MAIC: the reference `make_maic` returns [ml_value, -nparams, sum]; we store
    // the sum `ml_value - n_params`.
    let maic = mle.loglik - mle.n_params as f64;

    // A1: MLE and CP predictive means (reference `*_means`).
    let (ml_mean, dmgs_cp_mean) = integ.cp_mean(&mle.ml_params, &req.y);
    let cp_mean = if revert_cp_to_ml {
        ml_mean
    } else {
        dmgs_cp_mean
    };

    // Issue 18: a NaN CP output is flagged instead of returned silently (for
    // the predictor GEVs a constant or collinear predictor).
    let degenerate_fit = cp_output_has_nan(&ml_quantiles, &cp_quantiles, &ml_pdf, &cp_pdf);

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        // The DMGS expansion corrects the predictive distribution, not the point
        // estimates; the reference reports the MLE parameters for the CP model.
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        // The generic DMGS path does not apply the monotonicity guard.
        cp_monotone_clamped: false,
        degenerate_fit,
        // Issue #5: the unsupported-record flag is GEV-only.
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(&model, req, &mle.ml_params, None, None)
}

/// Fit an inverse-gamma model with the reference `qinvgamma_cp` mean convention.
///
/// The reference reports `cp_mean = Inf` whenever means are selected: posterior
/// integration over the inverse-gamma shape makes the predictive mean infinite,
/// even though the MLE mean is finite when `shape > 1`. The generic DMGS mean
/// correction cannot represent that sentinel, so this thin entry point keeps
/// the shared fit/prediction path and applies only the reference mean override.
pub fn predict_invgamma(
    model: crate::models::InvGamma,
    req: &PredictionRequest,
    init: &[f64],
) -> FitResult {
    let mut result = predict(model, req, init);
    result.cp_mean = f64::INFINITY;
    result
}

#[derive(Debug, Clone, Copy)]
struct InvGaussDensityPrior;

impl crate::models::Derivatives for InvGaussDensityPrior {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        crate::models::Derivatives::loglik(&crate::models::InvGauss, params, y)
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        crate::models::Derivatives::setics(&crate::models::InvGauss, y, init)
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        crate::models::Derivatives::valid_params(&crate::models::InvGauss, params)
    }
    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Derivatives::score(&crate::models::InvGauss, params, y)
    }
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Derivatives::hessian(&crate::models::InvGauss, params, y)
    }
    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Derivatives::third_derivatives(&crate::models::InvGauss, params, y)
    }
    fn mixed_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Derivatives::mixed_derivatives(&crate::models::InvGauss, params, y)
    }
}

impl crate::dmgs::DmgsModel for InvGaussDensityPrior {
    fn pdf(&self, x: f64, params: &[f64]) -> f64 {
        <crate::models::InvGauss as crate::dmgs::DmgsModel>::pdf(
            &crate::models::InvGauss,
            x,
            params,
        )
    }
    fn cdf(&self, x: f64, params: &[f64]) -> f64 {
        <crate::models::InvGauss as crate::dmgs::DmgsModel>::cdf(
            &crate::models::InvGauss,
            x,
            params,
        )
    }
    fn quantile(&self, p: f64, params: &[f64]) -> f64 {
        <crate::models::InvGauss as crate::dmgs::DmgsModel>::quantile(
            &crate::models::InvGauss,
            p,
            params,
        )
    }
    fn log_prior_slope(&self, params: &[f64]) -> Vec<f64> {
        // The reference density subroutine (`dinvgausssub`) uses the documented
        // type-1 prior pi(mu, shape) proportional to 1/shape. Its quantile
        // wrapper has the opposite type-1/type-2 slope assignment; `predict`
        // below already evaluates quantiles and means with that wrapper slope.
        vec![0.0, -1.0 / params[1]]
    }
    fn density_first_derivs(&self, params: &[f64], x: f64) -> Vec<f64> {
        <crate::models::InvGauss as crate::dmgs::DmgsModel>::density_first_derivs(
            &crate::models::InvGauss,
            params,
            x,
        )
    }
    fn density_second_derivs(&self, params: &[f64], x: f64) -> Vec<f64> {
        <crate::models::InvGauss as crate::dmgs::DmgsModel>::density_second_derivs(
            &crate::models::InvGauss,
            params,
            x,
        )
    }
}

/// Fit an inverse-Gaussian model with the reference's type-1 prior split.
///
/// `qinvgauss_cp` uses `(-1/mu, -1/shape)` for quantiles and means, while
/// `dinvgausssub` uses `(0, -1/shape)` for predictive densities. The generic
/// single-prior path cannot represent that reference inconsistency, so this
/// entry point recomputes only the density correction with the documented
/// scale-only density prior.
pub fn predict_invgauss(
    model: crate::models::InvGauss,
    req: &PredictionRequest,
    init: &[f64],
) -> FitResult {
    use crate::dmgs::DmgsIntegrator;
    use crate::mle::fit;

    let mut result = predict(model, req, init);
    let mle = fit(&model, &req.y, init);
    result.cp_pdf =
        DmgsIntegrator::new(InvGaussDensityPrior).cp_pdf(&mle.ml_params, &req.y, &req.x);
    result
}

/// Fit a **GEV** model and build the CP prediction result, applying the
/// reference's negative-shape handling (§3, §4.4).
///
/// This is the GEV-specific entry point. It differs from the generic
/// [`predict`] in two ways that the reference `qgev_cp` requires:
///
/// 1. **`revert2ml` guard.** When the fitted shape magnitude reaches 1
///    (`|shape| >= 1`) the DMGS expansion is numerically unreliable, so the
///    reference sets the CP output equal to the MLE output. We reproduce that:
///    `cp_pdf = ml_pdf`, `cp_quantiles = ml_quantiles`, and the returned
///    [`FitResult`] carries `revert2ml = true`.
/// 2. **Quantile-derived CP density.** Otherwise the CP density is derived from
///    the CP quantile function via
///    [`DmgsIntegrator::cp_pdf_quantile_derived`] (the reference's
///    `rh_flat_pdf = -(Δα)/(Δq)`), which is numerically stable for the
///    negative-shape case where the direct density formula is not. The CP
///    quantiles still come from the DMGS expansion.
///
/// # CP quantiles are intentionally **unclamped** (Issue 2 re-check, item A)
///
/// The reference `qgev_cp` computes `ml_max` (the finite upper endpoint for a
/// negative shape) but **never clamps the CP quantiles to it**: `ml_max` is only
/// used to report the bound and to build the quantile-derived density. The
/// reference also applies `fixgevrange` to the **data**, not to the CP
/// quantiles. An earlier Rust revision clamped the CP quantiles to
/// `[ml_min, ml_max]` and to the `fixgevrange` support bound; that biased the
/// upper tail low (e.g. the 1-in-1000 return level came out ~2.77 instead of the
/// reference ~4.29). The clamp has been **removed** so the CP quantiles match
/// the reference. The only post-processing retained is the monotonicity guard
/// (see below), which is a deliberate Rust-only divergence.
///
/// The `small_n` flag is propagated from the MLE fit unchanged (§4.4): the
/// reference flags small samples rather than silently degrading, and the flag
/// flows through this CP path.
///
/// `fdalpha` is the relative step for the quantile-derived density (the
/// reference default is `0.01`).
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `req.y` is empty.
pub fn predict_gev(
    model: crate::models::GenExtreme,
    req: &PredictionRequest,
    init: &[f64],
    fdalpha: f64,
) -> FitResult {
    use crate::dmgs::{DmgsIntegrator, DmgsModel};
    use crate::mle::fit;
    use crate::models::Derivatives;

    let mle = fit(&model, &req.y, init);
    let integ = DmgsIntegrator::new(model);

    // Call the `DmgsModel` trait methods explicitly: `GenExtreme` also has
    // inherent `pdf`/`quantile` methods with a different (scalar-parameter)
    // signature that would otherwise shadow the trait methods.
    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| DmgsModel::pdf(&model, xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| DmgsModel::quantile(&model, pi, &mle.ml_params))
        .collect();

    let shape = mle.ml_params[2];
    let revert2ml = model.revert2ml(shape);

    // Issue 2 re-check (item B2): detect a degenerate fit. The multi-start
    // selection path rejects candidates that fail the relative scale floor
    // (`valid_params_for`), but if **every** candidate is rejected the fit falls
    // back to the caller's-start optimizer result, which may still be
    // degenerate. A degenerate fit is one whose parameters fail the data-aware
    // validity predicate (e.g. a vanishing scale relative to the data spread).
    // In that case the CP output is not trustworthy: we return `NaN` CP
    // quantiles/density (rather than huge finite numbers such as 1e8/2e13) and
    // set `degenerate_fit = true` so callers can detect the invalid fit.
    let degenerate_fit = !model.valid_params_for(&mle.ml_params, &req.y);

    // Issue #5: flag (only) a record outside the regime the reference is
    // validated for — a GEV ML shape `xi >= 1` (extremely heavy tail, so the
    // ML 1-in-100 return level is huge for both implementations) or fewer than
    // `MIN_SUPPORTED_N` non-zero years. This does **not** change any numeric
    // output; it only lets callers detect the unsupported regime.
    let mut unsupported_record = shape >= 1.0 || req.y.len() < MIN_SUPPORTED_N;

    // Tracks whether the CP-quantile monotonicity guard fired (Phase A, Issue 4).
    let mut cp_monotone_clamped = false;
    let (cp_pdf, cp_quantiles) = if degenerate_fit {
        // Item B2 policy: a degenerate fit returns NaN CP output (not a huge
        // finite return level). The MLE parameters are still reported below.
        (vec![f64::NAN; req.x.len()], vec![f64::NAN; req.p.len()])
    } else if revert2ml {
        // Reference: when |shape| >= 1 the CP output reverts to the MLE output.
        (ml_pdf.clone(), ml_quantiles.clone())
    } else {
        // CP quantiles from the DMGS expansion; CP density from the CP quantile
        // function (the reference `rh_flat_pdf`), evaluated at alpha = 1 - p.
        //
        // Issue 2 re-check (item A): the CP quantiles are **intentionally left
        // unclamped**. The reference `qgev_cp` does not clamp `rh_flat_quantiles`
        // to `ml_max`/`ml_min` and does not apply `fixgevrange` to them (it
        // applies `fixgevrange` to the data only). Clamping here biased the
        // upper tail low (1-in-1000: reference ~4.287 vs clamped ~2.769). Do not
        // reintroduce a support clamp on this path; the monotonicity guard below
        // is the only post-processing.
        let cp_q = integ.cp_quantiles(&mle.ml_params, &req.y, &req.p);
        let alpha: Vec<f64> = req.p.iter().map(|&pi| 1.0 - pi).collect();
        let cp_d = integ.cp_pdf_quantile_derived(&mle.ml_params, &req.y, &alpha, fdalpha);

        // Phase A (Issue 4): enforce monotone CP quantiles (non-decreasing in
        // `p`). The DMGS expansion can produce a non-monotone curve at small n
        // (e.g. a negative median or a decreasing 1-in-100 return level). The
        // guard runs along the ascending order of `req.p`, so `p` may be given
        // in any order (descending in the reliability simulation, random in
        // `rvs`). This is a deliberate Rust-only divergence from the reference
        // (which does not clamp); see `enforce_monotone_quantiles_for_p` and
        // `tests/golden/TOLERANCE.md`.
        let (cp_q, clamped) =
            crate::models::numerical::enforce_monotone_quantiles_for_p(&cp_q, &req.p);
        cp_monotone_clamped = clamped;
        // Issue 18: a curve the guard flattened completely is not a usable fit.
        if clamped && crate::models::numerical::clamped_curve_is_flat(&cp_q, &req.p) {
            unsupported_record = true;
        }

        (cp_d, cp_q)
    };

    // A CP output that is non-finite is not a usable predictive fit even when
    // the MLE parameters themselves pass the degeneracy guard. Keep the
    // reference-matching NaN output, but expose the failure explicitly instead
    // of returning an unflagged NaN (Issue #7 item 2).
    // Infinite output can be mathematically valid at an unbounded GEV endpoint
    // (for example the p = 1 quantile is +inf when shape > 0) and must not
    // condemn an otherwise valid fit. NaN output, by contrast, indicates that
    // the predictive calculation failed.
    let degenerate_fit = degenerate_fit
        || cp_quantiles.iter().any(|v| v.is_nan())
        || cp_pdf.iter().any(|v| v.is_nan());

    let maic = mle.loglik - mle.n_params as f64;

    // A1: MLE and CP predictive means (reference `gev_means`). The reference
    // reports `rh_flat_mean = inf` for the GEV (integrating over the shape makes
    // the mean infinite), so `cp_mean` is `+inf`; `ml_mean` is the analytic MLE
    // mean from `gev_means`.
    let (ml_mean, _cp_mean_dmgs) = integ.cp_mean(&mle.ml_params, &req.y);
    let cp_mean = f64::INFINITY;

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        cp_monotone_clamped,
        degenerate_fit,
        unsupported_record,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(&model, req, &mle.ml_params, None, None)
}

/// Fit a **GPD** model and build the CP prediction result, applying the
/// reference's `revert2ml` guard and the non-finite-`lddi` guard (Issue 2,
/// Phase 2).
///
/// This is the GPD-specific entry point, mirroring [`predict_gev`]. It differs
/// from the generic [`predict`] in the reference `qgpd_k1_cp` guards:
///
/// 1. **`revert2ml` guard.** The reference sets
///    `revert2ml = (abs(v2hat) >= 1) || (v2hat > 30)`. When the fitted shape
///    magnitude reaches 1, or the shape exceeds 30, the DMGS expansion is
///    numerically unreliable, so the reference reverts the CP output to the MLE
///    output (`cp_pdf = ml_pdf`, `cp_quantiles = ml_quantiles`). The `v2hat > 30`
///    clause is the Phase 2 addition.
/// 2. **Non-finite `lddi` guard.** When the observed information is singular or
///    non-finite the DMGS expansion cannot be formed; the reference's `solve(ldd)`
///    would fail. Rather than returning `NaN`, we revert the CP output to the MLE
///    output (the same fallback as `revert2ml`), so the caller always gets a
///    finite, meaningful result.
///
/// The `small_n` flag is propagated from the MLE fit unchanged (§4.4).
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `req.y` is empty.
pub fn predict_gpd(
    model: crate::models::GenPareto,
    req: &PredictionRequest,
    init: &[f64],
) -> FitResult {
    use crate::dmgs::{DmgsIntegrator, DmgsModel};
    use crate::mle::fit;

    let mle = fit(&model, &req.y, init);
    let integ = DmgsIntegrator::new(model);

    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| DmgsModel::pdf(&model, xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| DmgsModel::quantile(&model, pi, &mle.ml_params))
        .collect();

    let shape = mle.ml_params[1];
    let revert2ml = model.revert2ml(shape);

    // Compute the DMGS CP output, then fall back to the MLE output when the
    // reference's `revert2ml` guard fires OR the expansion produced a non-finite
    // value (the non-finite-`lddi` guard: `invert` failed, so `cp_quantiles`
    // returned NaN).
    //
    // Tracks whether the CP-quantile monotonicity guard fired (Phase A, Issue 4).
    let mut cp_monotone_clamped = false;
    let mut unsupported_record = false;
    let (cp_pdf, cp_quantiles) = if revert2ml {
        (ml_pdf.clone(), ml_quantiles.clone())
    } else {
        let cp_q = integ.cp_quantiles(&mle.ml_params, &req.y, &req.p);
        let cp_d = integ.cp_pdf(&mle.ml_params, &req.y, &req.x);
        if cp_q.iter().all(|v| v.is_finite()) && cp_d.iter().all(|v| v.is_finite()) {
            // Phase A (Issue 4): enforce monotone CP quantiles (non-decreasing
            // in `p`). The DMGS expansion can produce a non-monotone curve at
            // small n. The guard runs along the ascending order of `req.p`, so
            // `p` may be given in any order. This is a deliberate Rust-only
            // divergence from the reference (which does not clamp); see
            // `enforce_monotone_quantiles_for_p` and
            // `tests/golden/TOLERANCE.md`.
            let (cp_q, clamped) =
                crate::models::numerical::enforce_monotone_quantiles_for_p(&cp_q, &req.p);
            cp_monotone_clamped = clamped;
            // Issue 18: a curve the guard flattened completely is not a usable
            // fit.
            unsupported_record =
                clamped && crate::models::numerical::clamped_curve_is_flat(&cp_q, &req.p);
            (cp_d, cp_q)
        } else {
            // Non-finite `lddi` (singular/non-finite observed information): the
            // DMGS expansion is undefined, so return the MLE output rather than
            // NaN (Issue 2, Phase 2).
            (ml_pdf.clone(), ml_quantiles.clone())
        }
    };

    let maic = mle.loglik - mle.n_params as f64;

    // A1: MLE and CP predictive means (reference `gpd_k1_means`). The reference
    // reports `rh_flat_mean = inf` for the GPD (integrating over the shape makes
    // the mean infinite), so `cp_mean` is `+inf`; `ml_mean` is the analytic MLE
    // mean from `gpd_k1_means`.
    let (ml_mean, _cp_mean_dmgs) = integ.cp_mean(&mle.ml_params, &req.y);
    let cp_mean = f64::INFINITY;

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        cp_monotone_clamped,
        // The GPD CP path does not detect a degenerate fit (item C handles the
        // GPD near-−1 regime separately).
        degenerate_fit: false,
        // Only the flat-clamped-curve case (Issue 18) flags a GPD record.
        unsupported_record,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(&model, req, &mle.ml_params, None, None)
}

/// Fit a **gamma** model and build the CP prediction result, computing the DMGS
/// expansion in the reference's `(shape, scale)` parameterization (Phase 5,
/// Issue 5).
///
/// The core [`crate::models::Gamma`] model fits in `(shape, rate)` (matching R's
/// `dgamma(rate=)`), but the reference `fitdistcp` computes the DMGS expansion in
/// `(shape, scale)` with `scale = 1/rate`. The DMGS first-order truncation is
/// **not invariant under nonlinear reparameterization**, so computing the
/// expansion in `(shape, rate)` diverges from the reference by ~9% at `n = 30`
/// (the documented Issue 5 root cause).
///
/// This entry point fits in `(shape, rate)` (unchanged), converts
/// `scale = 1/rate` at the boundary, and runs the CP expansion through
/// [`crate::models::GammaScale`] (the reference `(shape, scale)` model). The MLE
/// predictive density/quantiles are identical in either parameterization (they
/// describe the same distribution), so they come from the `(shape, rate)` fit.
///
/// # Panics
///
/// Panics if `init.len() != 2` or if `req.y` is empty.
pub fn predict_gamma(req: &PredictionRequest, init: &[f64]) -> FitResult {
    use crate::dmgs::{DmgsIntegrator, DmgsModel};
    use crate::mle::fit;
    use crate::models::{Gamma, GammaScale};

    // Fit in the core (shape, rate) parameterization.
    let mle = fit(&Gamma, &req.y, init);

    // MLE predictive density and quantiles (identical in either
    // parameterization — same distribution).
    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| DmgsModel::pdf(&Gamma, xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| DmgsModel::quantile(&Gamma, pi, &mle.ml_params))
        .collect();

    // Convert to the reference (shape, scale) parameterization at the boundary
    // and run the DMGS expansion there (Phase 5, Issue 5).
    let shape = mle.ml_params[0];
    let rate = mle.ml_params[1];
    let scale = 1.0 / rate;
    let scale_params = [shape, scale];
    let integ = DmgsIntegrator::new(GammaScale);
    let cp_pdf = integ.cp_pdf(&scale_params, &req.y, &req.x);
    let cp_quantiles = integ.cp_quantiles(&scale_params, &req.y, &req.p);

    let maic = mle.loglik - mle.n_params as f64;
    let (ml_mean, cp_mean) = integ.cp_mean(&scale_params, &req.y);

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        // The gamma CP path does not apply the monotonicity guard.
        cp_monotone_clamped: false,
        // The gamma CP path does not detect a degenerate fit.
        degenerate_fit: false,
        // Issue #5: the unsupported-record flag is GEV-only.
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(&GammaScale, req, &scale_params, None, None)
}

/// Full result of a `norm_p1` (normal-with-predictor) CP prediction.
///
/// The reference `qnorm_p1_cp` uses an **analytic** CP (a Student-t predictive
/// distribution), not the DMGS expansion, so this result carries the analytic
/// fields the reference returns: the OLS `ml_params`, the MLE/CP predictive
/// quantiles/densities/CDFs, the standard errors, and the predictor-specific
/// `predictedparameter`/`adjustedx` vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct NormP1Result {
    /// OLS parameter estimates `[intercept, slope, sigma]` (reference
    /// `norm_p1_mlparams`: `lm` + `sd(residuals)`, `n-1` denominator).
    pub ml_params: Vec<f64>,
    /// MLE predictive quantiles at the prediction point (`ml_quantiles`).
    pub ml_quantiles: Vec<f64>,
    /// CP predictive quantiles at the prediction point (`cp_quantiles`).
    pub cp_quantiles: Vec<f64>,
    /// MLE predictive density at the prediction points (`ml_pdf`).
    pub ml_pdf: Vec<f64>,
    /// CP predictive density at the prediction points (`cp_pdf`).
    pub cp_pdf: Vec<f64>,
    /// MLE predictive CDF at the prediction points (`ml_cdf`).
    pub ml_cdf: Vec<f64>,
    /// CP predictive CDF at the prediction points (`cp_cdf`).
    pub cp_cdf: Vec<f64>,
    /// Standard errors `[SE_a, SE_b, SE_sigma]` from the analytic expected
    /// information (reference `expinfmat`).
    pub standard_errors: Vec<f64>,
    /// Predicted location `a + b·(t_i - mean(t))`, one per observation
    /// (reference `predictedparameter`).
    pub predictedparameter: Vec<f64>,
    /// Generalized residuals `qnorm(pnorm(x_i, mu_i, s), mu0, s)`, one per
    /// observation (reference `adjustedx`).
    pub adjustedx: Vec<f64>,
    /// The maximized log-likelihood (`ml_value`).
    pub ml_value: f64,
    /// The prediction point `muhat0 = a + b·(t0 - mean(t))`.
    pub muhat0: f64,
    /// MLE predictive mean (`ml_mean`). For the normal the predictive mean is
    /// the location `muhat0` (reference `norm.py`: `ml_mean = v1hat`).
    pub ml_mean: f64,
    /// CP predictive mean (`cp_mean`). For the analytic normal CP the
    /// predictive mean is also the location `muhat0` (reference `norm.py`:
    /// `rh_mean = v1hat`).
    pub cp_mean: f64,
    /// WAIC variant 1, the 3-vector `[lppd, -pwaic1, sum]`.
    pub waic1: Option<[f64; 3]>,
    /// WAIC variant 2, the 3-vector `[lppd, -pwaic2, sum]`.
    pub waic2: Option<[f64; 3]>,
    /// Leave-one-out MLE out-of-sample log-score.
    pub ml_oos_logscore: Option<f64>,
    /// Leave-one-out CP out-of-sample log-score.
    pub cp_oos_logscore: Option<f64>,
    /// Posterior-sampling fields, matching [`FitResult`].
    pub ru_quantiles: Option<Vec<f64>>,
    pub ru_pdf: Option<Vec<f64>>,
    pub ru_cdf: Option<Vec<f64>>,
    pub ru_deviates: Option<Vec<f64>>,
    pub theta_samples: Option<Vec<Vec<f64>>>,
    pub ru_nsamples: Option<usize>,
}

impl NormP1Result {
    /// Populate the optional WAIC and leave-one-out log-score diagnostics.
    pub fn with_diagnostics(
        mut self,
        model: &crate::models::NormalP1,
        req: &PredictionRequest,
        cfg: &DiagnosticsRequest,
    ) -> Self {
        if cfg.waic {
            let integ = crate::dmgs::DmgsIntegrator::new(model.clone());
            let ldd = integ.normalized_ldd(&self.ml_params, &req.y);
            if let Some(lddi) = ldd.try_inverse() {
                let lddd = integ.normalized_lddd(&self.ml_params, &req.y);
                let lambdad = integ.log_prior_slope(&self.ml_params);
                let waic = crate::waic::DiagnosticsWaic::diagnostics_waic(
                    model,
                    &self.ml_params,
                    &req.y,
                    &lddi,
                    &lddd,
                    &lambdad,
                );
                self.waic1 = Some(waic.waic1);
                self.waic2 = Some(waic.waic2);
            }
        }
        if cfg.logscores {
            let scores = crate::logscores::DiagnosticsLogScores::diagnostic_logscores(
                model,
                &req.y,
                &self.ml_params,
            );
            self.ml_oos_logscore = Some(scores.ml_oos_logscore);
            self.cp_oos_logscore = Some(scores.cp_oos_logscore);
        }
        self
    }
}

/// Fit a `norm_p1` model and build the **analytic** CP prediction result.
///
/// This reproduces the reference `qnorm_p1_cp` exactly (W14): the reference uses
/// an analytic Student-t predictive distribution, not the DMGS expansion. The
/// steps are:
///
/// 1. `ml_params = norm_p1_mlparams(x, t)` — OLS of `x` on the **centered**
///    predictor with `sigma = sd(residuals)` (`n-1` denominator).
/// 2. `muhat0 = a + b·(t0 - mean(t))` — the prediction point.
/// 3. `ml_quantiles = qnorm(1-α, muhat0, sigma)`.
/// 4. `cp_quantiles = muhat0 + qt(1-α, df=n-2)·sg2` with
///    `sg2 = sigma·√((n-1)/(n-2))·√(1 + 1/n + tresid0²/Σtresid²)`.
/// 5. `ml_pdf`/`ml_cdf` from the normal at `muhat0`; `cp_pdf`/`cp_cdf` from the
///    Student-t at `df = n-2` scaled by `sg2`.
/// 6. `predictedparameter`/`adjustedx` as in the reference `predictordata`.
///
/// `model` carries the raw predictor `t` and the resolved prediction point `t0`.
/// `req.y` is the observed data, `req.x` the density/CDF evaluation points, and
/// `req.p` the probability levels for the quantiles.
///
/// # Panics
///
/// Panics if `req.y` is empty or `req.y.len() < 3` (the analytic CP needs
/// `df = n - 2 > 0`).
pub fn predict_norm_p1(model: &crate::models::NormalP1, req: &PredictionRequest) -> NormP1Result {
    use crate::models::norm::standard_normal_quantile;
    use crate::special::{erfc, student_t_cdf, student_t_pdf, student_t_quantile};

    let y = &req.y;
    let n = y.len();
    assert!(n >= 3, "predict_norm_p1: need n >= 3 for df = n - 2 > 0");
    let nx = n as f64;
    let mean_t = model.mean_t();
    let t0c = model.centered_prediction();

    // 1. OLS ml_params (reference norm_p1_mlparams).
    let ml_params = model.mlparams_ols(y);
    let a = ml_params[0];
    let b = ml_params[1];
    let sigma = ml_params[2];

    // 2. Prediction point.
    let muhat0 = a + b * t0c;

    // tresid = t - mean(t); tresid0 = t0 - mean(t); sx = sum(tresid^2).
    let tresid: Vec<f64> = model.t.iter().map(|&ti| ti - mean_t).collect();
    let sx: f64 = tresid.iter().map(|c| c * c).sum();

    // 3. MLE quantiles.
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| muhat0 + sigma * standard_normal_quantile(pi))
        .collect();

    // 4. CP quantiles (analytic Student-t).
    let sg1 = sigma * ((nx - 1.0) / (nx - 2.0)).sqrt();
    let sg2 = sg1 * (1.0 + 1.0 / nx + t0c * t0c / sx).sqrt();
    let cp_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| muhat0 + student_t_quantile(pi, nx - 2.0) * sg2)
        .collect();

    // 5. Densities and CDFs.
    let normal_pdf = |x: f64| {
        let z = (x - muhat0) / sigma;
        (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
    };
    let normal_cdf = |x: f64| {
        let z = (x - muhat0) / (sigma * std::f64::consts::SQRT_2);
        0.5 * erfc(-z)
    };
    let ml_pdf: Vec<f64> = req.x.iter().map(|&xi| normal_pdf(xi)).collect();
    let ml_cdf: Vec<f64> = req.x.iter().map(|&xi| normal_cdf(xi)).collect();
    let cp_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| (student_t_pdf((xi - muhat0) / sg2, nx - 2.0) / sg2).max(0.0))
        .collect();
    let cp_cdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| student_t_cdf((xi - muhat0) / sg2, nx - 2.0).clamp(0.0, 1.0))
        .collect();

    // 6. Standard errors from the analytic expected information (reference
    // expinfmat = diag(nx/sigma^2, sx/sigma^2, 2nx/sigma^2), inverted).
    let s2 = sigma * sigma;
    let standard_errors = vec![(s2 / nx).sqrt(), (s2 / sx).sqrt(), (s2 / (2.0 * nx)).sqrt()];

    // 7. predictordata: predictedparameter = a + b*tresid; adjustedx =
    // qnorm(pnorm(x_i, mu_i, s), mu0, s).
    let predictedparameter: Vec<f64> = tresid.iter().map(|&c| a + b * c).collect();
    let adjustedx: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &yi)| {
            let mu_i = a + b * tresid[i];
            let px = normal_cdf_at(yi, mu_i, sigma);
            muhat0 + sigma * standard_normal_quantile(px)
        })
        .collect();

    // ml_value = log-likelihood at the OLS params.
    let ml_value: f64 = y
        .iter()
        .enumerate()
        .map(|(i, &yi)| {
            let mu_i = a + b * tresid[i];
            let z = (yi - mu_i) / sigma;
            -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
        })
        .sum();

    let mut result = NormP1Result {
        ml_params: ml_params.clone(),
        ml_quantiles,
        cp_quantiles,
        ml_pdf,
        cp_pdf,
        ml_cdf,
        cp_cdf,
        standard_errors,
        predictedparameter,
        adjustedx,
        ml_value,
        muhat0,
        // A1: for the analytic normal CP the predictive mean is the location
        // `muhat0` for both the MLE and the CP (reference `norm.py`:
        // `ml_mean = v1hat`, `rh_mean = v1hat`).
        ml_mean: muhat0,
        cp_mean: muhat0,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    };

    if let Some(cfg) = req.ru {
        if crate::dmgs::sampling::PosteriorDensity::posterior_is_proper(model, y) {
            let sampler =
                crate::dmgs::sampling::PosteriorSampler::new(model.clone(), cfg.seed, cfg.nsamples);
            let centered = sampler.sample(&ml_params, y);
            result.ru_pdf = Some(sampler.predictive_pdf(&centered, &req.x));
            result.ru_cdf = Some(sampler.predictive_cdf(&centered, &req.x));
            let deviates = sampler.predictive_deviates(&centered);
            let mut sorted = deviates.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            result.ru_quantiles = Some(
                req.p
                    .iter()
                    .map(|&pi| hazen_quantile(&sorted, pi))
                    .collect(),
            );
            result.ru_deviates = Some(deviates);
            result.theta_samples = Some(
                centered
                    .into_iter()
                    .map(|mut th| {
                        th[0] -= th[1] * mean_t;
                        th
                    })
                    .collect(),
            );
        } else {
            result.ru_pdf = Some(vec![f64::NAN; req.x.len()]);
            result.ru_cdf = Some(vec![f64::NAN; req.x.len()]);
            result.ru_quantiles = Some(vec![f64::NAN; req.p.len()]);
            result.ru_deviates = Some(vec![f64::NAN; cfg.nsamples]);
            result.theta_samples = Some(vec![vec![f64::NAN; 3]; cfg.nsamples]);
        }
        result.ru_nsamples = Some(cfg.nsamples);
    }
    result
}

/// Normal CDF at `x` with mean `mu` and sd `sigma` (helper for `predict_norm_p1`).
fn normal_cdf_at(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / (sigma * std::f64::consts::SQRT_2);
    0.5 * crate::special::erfc(-z)
}

/// Fit a `lnorm_p1` model and build the **analytic** CP prediction result.
///
/// The reference `qlnorm_p1_cp` reduces the log-normal predictor problem to the
/// exact normal-linear-model CP on `z = log(x)`, then exponentiates the
/// predictive quantiles. This is analytically exact for the reference's
/// parameter vector, so it is used instead of the generic DMGS expansion.
pub fn predict_lnorm_p1(model: &crate::models::LnormP1, req: &PredictionRequest) -> FitResult {
    use crate::special::student_t_pdf;

    assert!(
        req.y.iter().all(|v| *v > 0.0),
        "predict_lnorm_p1: observations must be positive"
    );
    let z: Vec<f64> = req.y.iter().map(|v| v.ln()).collect();
    let normal_model = crate::models::NormalP1::new(model.t.clone(), model.t0, model.n0);
    let zreq = PredictionRequest {
        y: z.clone(),
        x: Vec::new(),
        p: req.p.clone(),
        t: req.t.clone(),
        t0: req.t0,
        n0: req.n0,
        means: req.means.clone(),
        ru: None,
    };
    let zn = predict_norm_p1(&normal_model, &zreq);

    let sigma = zn.ml_params[2];
    let muhat0 = zn.muhat0;
    let nx = req.y.len() as f64;
    let mean_t = model.mean_t();
    let t0c = model.centered_prediction();
    let sx: f64 = model.t.iter().map(|ti| (ti - mean_t).powi(2)).sum();
    let sg1 = sigma * ((nx - 1.0) / (nx - 2.0)).sqrt();
    let sg2 = sg1 * (1.0 + 1.0 / nx + t0c * t0c / sx).sqrt();
    let df = nx - 2.0;

    let ml_quantiles = zn.ml_quantiles.iter().map(|v| v.exp()).collect();
    let cp_quantiles = zn.cp_quantiles.iter().map(|v| v.exp()).collect();
    let mut ml_pdf = Vec::with_capacity(req.x.len());
    let mut cp_pdf = Vec::with_capacity(req.x.len());
    let normal_const = (2.0 * std::f64::consts::PI).sqrt();
    for &x in &req.x {
        if x <= 0.0 {
            ml_pdf.push(0.0);
            cp_pdf.push(0.0);
        } else {
            let lx = x.ln();
            let zz = (lx - muhat0) / sigma;
            ml_pdf.push((-0.5 * zz * zz).exp() / (sigma * normal_const * x));
            cp_pdf.push((student_t_pdf((lx - muhat0) / sg2, df) / (sg2 * x)).max(0.0));
        }
    }

    // The log-likelihood of the log-normal observations is the normal
    // log-likelihood of z=log(y) minus the Jacobian sum(log(y)).
    let loglik = zn.ml_value - z.iter().sum::<f64>();
    let nparams = 3.0;
    let base = FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: zn.ml_params.clone(),
        cp_params: zn.ml_params.clone(),
        ml_se: zn.standard_errors.clone(),
        cp_se: zn.standard_errors.clone(),
        aic: 2.0 * nparams - 2.0 * loglik,
        maic: loglik - nparams,
        loglik,
        waic: None,
        log_scores: None,
        ml_mean: (muhat0 + 0.5 * sigma * sigma).exp(),
        // The reference returns the string "no analytic expression"; the Rust
        // numeric sentinel for that is NaN.
        cp_mean: f64::NAN,
        waic1: zn.waic1,
        waic2: zn.waic2,
        ml_oos_logscore: zn.ml_oos_logscore,
        cp_oos_logscore: zn.cp_oos_logscore,
        convergence: Convergence::Converged,
        small_n: req.y.len() < MIN_SUPPORTED_N,
        start: zn.ml_params.clone(),
        cp_monotone_clamped: false,
        degenerate_fit: false,
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    };
    base.with_ru(model, req, &zn.ml_params, Some(mean_t), None)
}

/// Fit a **GEV-with-predictor** (`genextreme_p1`) model and build the CP
/// prediction result, applying the reference's negative-shape handling.
///
/// This mirrors [`predict_gev`] for the predictor model: the DMGS expansion is
/// evaluated at the prediction point `t0` (via the model's
/// `centered_prediction`), and the reference's `revert2ml` guard and
/// quantile-derived CP density are applied. The predictor is centered by its
/// mean; the binding resolves `t0` from the user's `t0`/`n0` via `maket0`.
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `req.y` is empty.
pub fn predict_gev_p1(
    model: &crate::models::GenExtremeP1,
    req: &PredictionRequest,
    init: &[f64],
    fdalpha: f64,
) -> FitResult {
    use crate::dmgs::{DmgsIntegrator, DmgsModel};
    use crate::mle::fit;

    let mle = fit(model, &req.y, init);
    let integ = DmgsIntegrator::new(model.clone());

    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| DmgsModel::pdf(model, xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| DmgsModel::quantile(model, pi, &mle.ml_params))
        .collect();

    let shape = mle.ml_params[3];
    let revert2ml = model.revert2ml(shape);

    let (cp_pdf, cp_quantiles) = if revert2ml {
        (ml_pdf.clone(), ml_quantiles.clone())
    } else {
        let cp_q = integ.cp_quantiles(&mle.ml_params, &req.y, &req.p);
        let alpha: Vec<f64> = req.p.iter().map(|&pi| 1.0 - pi).collect();
        let cp_d = integ.cp_pdf_quantile_derived(&mle.ml_params, &req.y, &alpha, fdalpha);
        (cp_d, cp_q)
    };

    let maic = mle.loglik - mle.n_params as f64;

    // A1: MLE and CP predictive means (reference `gev_p1_means`). As for the
    // homogeneous GEV, the reference reports `rh_flat_mean = inf`, so `cp_mean`
    // is `+inf`; `ml_mean` is the analytic MLE mean.
    let (ml_mean, _cp_mean_dmgs) = integ.cp_mean(&mle.ml_params, &req.y);
    let cp_mean = f64::INFINITY;

    let degenerate_fit = cp_output_has_nan(&ml_quantiles, &cp_quantiles, &ml_pdf, &cp_pdf);

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        // The genextreme_p12 CP path does not apply the monotonicity guard.
        cp_monotone_clamped: false,
        // Issue 18: a NaN CP output (e.g. a constant predictor, for which the
        // posterior is improper) is flagged instead of returned silently.
        degenerate_fit,
        // Issue #5: the unsupported-record flag is GEV-only.
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(model, req, &mle.ml_params, Some(model.mean_t()), None)
}

/// Fit a **GEV-with-two-predictors** (`genextreme_p12`) model and build the CP
/// prediction result, applying the reference's negative-shape handling
/// (Phase 6, Issue 6).
///
/// This mirrors [`predict_gev_p1`] for the two-predictor model: the DMGS
/// expansion is evaluated at the prediction points `t01`/`t02` (via the model's
/// `centered_prediction1`/`centered_prediction2`), and the reference's
/// `revert2ml` guard and quantile-derived CP density are applied. The predictors
/// are centered by their means; the binding resolves `t01`/`t02` from the user's
/// `t01`/`t02`/`n01`/`n02` via `maket0`.
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `req.y` is empty.
pub fn predict_gev_p12(
    model: &crate::models::GenExtremeP12,
    req: &PredictionRequest,
    init: &[f64],
    fdalpha: f64,
) -> FitResult {
    use crate::dmgs::{DmgsIntegrator, DmgsModel};
    use crate::mle::fit;

    let mle = fit(model, &req.y, init);
    let integ = DmgsIntegrator::new(model.clone());

    let ml_pdf: Vec<f64> = req
        .x
        .iter()
        .map(|&xi| DmgsModel::pdf(model, xi, &mle.ml_params))
        .collect();
    let ml_quantiles: Vec<f64> = req
        .p
        .iter()
        .map(|&pi| DmgsModel::quantile(model, pi, &mle.ml_params))
        .collect();

    let shape = mle.ml_params[4];
    let revert2ml = model.revert2ml(shape);

    let (cp_pdf, cp_quantiles) = if revert2ml {
        (ml_pdf.clone(), ml_quantiles.clone())
    } else {
        let cp_q = integ.cp_quantiles(&mle.ml_params, &req.y, &req.p);
        let alpha: Vec<f64> = req.p.iter().map(|&pi| 1.0 - pi).collect();
        let cp_d = integ.cp_pdf_quantile_derived(&mle.ml_params, &req.y, &alpha, fdalpha);
        (cp_d, cp_q)
    };

    let maic = mle.loglik - mle.n_params as f64;

    // A1: MLE and CP predictive means (reference `gev_p12_means`). As for the
    // homogeneous GEV, the reference reports `rh_flat_mean = inf`, so `cp_mean`
    // is `+inf`; `ml_mean` is the analytic MLE mean.
    let (ml_mean, _cp_mean_dmgs) = integ.cp_mean(&mle.ml_params, &req.y);
    let cp_mean = f64::INFINITY;

    let degenerate_fit = cp_output_has_nan(&ml_quantiles, &cp_quantiles, &ml_pdf, &cp_pdf);

    FitResult {
        ml_pdf,
        cp_pdf,
        ml_quantiles,
        cp_quantiles,
        ml_params: mle.ml_params.clone(),
        cp_params: mle.ml_params.clone(),
        ml_se: mle.ml_se.clone(),
        cp_se: mle.ml_se.clone(),
        aic: mle.aic,
        maic,
        loglik: mle.loglik,
        waic: None,
        log_scores: None,
        ml_mean,
        cp_mean,
        waic1: None,
        waic2: None,
        ml_oos_logscore: None,
        cp_oos_logscore: None,
        convergence: mle.convergence,
        small_n: mle.small_n,
        start: mle.start.clone(),
        // The genextreme_p1 CP path does not apply the monotonicity guard.
        cp_monotone_clamped: false,
        // Issue 18: a NaN CP output (e.g. a constant predictor, for which the
        // posterior is improper) is flagged instead of returned silently.
        degenerate_fit,
        // Issue #5: the unsupported-record flag is GEV-only.
        unsupported_record: false,
        ru_quantiles: None,
        ru_pdf: None,
        ru_cdf: None,
        ru_deviates: None,
        theta_samples: None,
        ru_nsamples: None,
    }
    .with_ru(
        model,
        req,
        &mle.ml_params,
        Some(model.mean_t1()),
        Some(model.mean_t2()),
    )
}

/// Inputs for a prediction request, shared by both bindings (§5.2).
///
/// Carries the observed data, the prediction grid for densities, the probability
/// levels for quantiles, and the optional predictor handling used by the `_p1`
/// models (`t`, `t0`, `n0`).
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionRequest {
    /// Observed data `y`.
    pub y: Vec<f64>,
    /// Prediction points at which `ml_pdf`/`cp_pdf` are evaluated.
    pub x: Vec<f64>,
    /// Probability levels at which `ml_quantiles`/`cp_quantiles` are evaluated.
    pub p: Vec<f64>,
    /// Optional predictor values `t` (for `norm_p1` / `genextreme_p1`).
    pub t: Option<Vec<f64>>,
    /// Optional predictor origin `t0`.
    pub t0: Option<f64>,
    /// Optional predictor count `n0`.
    pub n0: Option<f64>,
    /// Optional prior means (`means`) for the CP expansion.
    pub means: Option<Vec<f64>>,
    /// Optional posterior-sampling request. `None` is byte-compatible with the
    /// pre-Phase-2 output because every `ru_*` field then remains `None`.
    pub ru: Option<RuConfig>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predict_populates_cp_fields() {
        use crate::models::Normal;
        let y = vec![0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8];
        let req = PredictionRequest {
            y: y.clone(),
            x: vec![-1.0, 0.0, 1.0],
            p: vec![0.25, 0.5, 0.75],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict(Normal, &req, &[0.0, 1.0]);
        assert!(r.is_converged());
        assert_eq!(r.ml_pdf.len(), 3);
        assert_eq!(r.cp_pdf.len(), 3);
        assert_eq!(r.ml_quantiles.len(), 3);
        assert_eq!(r.cp_quantiles.len(), 3);
        assert_eq!(r.ml_params.len(), 2);
        assert_eq!(r.cp_params, r.ml_params);
        assert_eq!(r.cp_se, r.ml_se);
        // MAIC = loglik - n_params. Since aic = 2k - 2*loglik, we have
        // loglik = k - aic/2, so maic = k - aic/2 - k = -aic/2.
        assert!((r.maic - (-r.aic / 2.0)).abs() < 1e-9);
        for v in r.cp_pdf.iter().chain(r.cp_quantiles.iter()) {
            assert!(v.is_finite(), "cp field not finite: {v}");
        }
    }

    #[test]
    fn predict_populates_ml_and_cp_means() {
        // A1: the normal predictive mean is the fitted location `mu` for both
        // the MLE and the CP (reference `norm.py`: ml_mean = rh_mean = v1hat).
        use crate::models::Normal;
        let y = vec![0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8];
        let req = PredictionRequest {
            y: y.clone(),
            x: vec![-1.0, 0.0, 1.0],
            p: vec![0.25, 0.5, 0.75],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict(Normal, &req, &[0.0, 1.0]);
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        assert!((r.ml_mean - mean).abs() < 1e-6, "ml_mean {}", r.ml_mean);
        // The CP mean is the MLE mean plus an O(1/n) DMGS correction.
        assert!((r.cp_mean - mean).abs() < 0.1, "cp_mean {}", r.cp_mean);
        assert!(r.ml_mean.is_finite() && r.cp_mean.is_finite());
    }

    #[test]
    fn predict_gev_reports_infinite_cp_mean() {
        // A1: the reference `gev_means` reports `rh_flat_mean = inf`, so the GEV
        // CP mean is +inf while the MLE mean is finite.
        use crate::models::GenExtreme;
        let y = vec![1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21, 1.95, 1.38];
        let req = PredictionRequest {
            y,
            x: vec![1.0, 1.3, 1.6],
            p: vec![0.25, 0.5, 0.75],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gev(GenExtreme, &req, &[1.4, 0.3, -0.1], 0.01);
        assert!(r.ml_mean.is_finite(), "ml_mean {}", r.ml_mean);
        assert!(
            r.cp_mean.is_infinite() && r.cp_mean > 0.0,
            "cp_mean {}",
            r.cp_mean
        );
    }

    #[test]
    fn ru_output_is_populated_deterministically() {
        use crate::models::Normal;
        let y = vec![
            0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8, 0.4, 1.3,
        ];
        let req = PredictionRequest {
            y,
            x: vec![-1.0, 0.0, 1.0],
            p: vec![0.1, 0.5, 0.9],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: Some(RuConfig {
                nsamples: 200,
                seed: 123,
            }),
        };
        let a = predict(Normal, &req, &[0.0, 1.0]);
        let b = predict(Normal, &req, &[0.0, 1.0]);
        assert_eq!(a.theta_samples, b.theta_samples);
        let th = a.theta_samples.as_ref().expect("theta samples");
        assert_eq!(th.len(), 200);
        assert!(th.iter().all(|row| row.len() == 2));
        assert_eq!(a.ru_pdf.as_ref().unwrap().len(), 3);
        assert_eq!(a.ru_cdf.as_ref().unwrap().len(), 3);
        assert_eq!(a.ru_quantiles.as_ref().unwrap().len(), 3);
        assert_eq!(a.ru_deviates.as_ref().unwrap().len(), 200);
        assert_eq!(a.ru_nsamples, Some(200));
        assert!(a
            .ru_pdf
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0));
        assert!(a
            .ru_cdf
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| (0.0..=1.0).contains(v)));
        assert!(a.ru_quantiles.as_ref().unwrap()[0] <= a.ru_quantiles.as_ref().unwrap()[1]);
        assert!(a.ru_quantiles.as_ref().unwrap()[1] <= a.ru_quantiles.as_ref().unwrap()[2]);
    }

    #[test]
    fn convergence_predicate() {
        assert!(Convergence::Converged.is_converged());
        assert!(!Convergence::Failed.is_converged());
        assert!(!Convergence::MaxIterationsReached.is_converged());
        assert!(!Convergence::Stalled.is_converged());
    }

    #[test]
    fn fit_result_is_converged_delegates() {
        let result = FitResult {
            ml_pdf: vec![1.0],
            cp_pdf: vec![1.0],
            ml_quantiles: vec![0.0],
            cp_quantiles: vec![0.0],
            ml_params: vec![0.0, 1.0],
            cp_params: vec![0.0, 1.0],
            ml_se: vec![0.1, 0.1],
            cp_se: vec![0.1, 0.1],
            aic: 10.0,
            maic: 11.0,
            loglik: -5.0,
            waic: None,
            log_scores: None,
            ml_mean: 0.0,
            cp_mean: 0.0,
            waic1: None,
            waic2: None,
            ml_oos_logscore: None,
            cp_oos_logscore: None,
            convergence: Convergence::Converged,
            small_n: false,
            start: vec![0.0, 1.0],
            cp_monotone_clamped: false,
            degenerate_fit: false,
            unsupported_record: false,
            ru_quantiles: None,
            ru_pdf: None,
            ru_cdf: None,
            ru_deviates: None,
            theta_samples: None,
            ru_nsamples: None,
        };
        assert!(result.is_converged());
        assert_eq!(result.ml_params.len(), 2);
    }

    #[test]
    fn unsupported_record_flag_is_true_for_large_positive_shape() {
        // Issue #5: a GEV record whose ML shape is xi >= 1 is flagged
        // unsupported_record (the reference does not claim to support it), but
        // the numeric output is unchanged (CP == ML after the revert).
        use crate::models::GenExtreme;
        // n = 9 huge-finite record (Rust shape ~ 9.37).
        let y = vec![
            0.3876952502967869,
            9.392801801140093,
            2.219970461327077,
            7.275570605428353,
            0.8203269906875107,
            1.0345629731391943,
            0.3865054610432146,
            2.7959264959148005,
            1.639341466516022,
        ];
        let req = PredictionRequest {
            y,
            x: vec![],
            p: vec![0.99],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.1], 0.01);
        assert!(r.ml_params[2] >= 1.0, "shape {}", r.ml_params[2]);
        assert!(r.unsupported_record, "the flag must be true for xi >= 1");
        // Flag only: the CP output is still the (reverted) ML output.
        assert_eq!(r.cp_quantiles, r.ml_quantiles);
        assert!(r.cp_quantiles[0].is_finite());
    }

    #[test]
    fn unsupported_record_flag_is_false_for_benign_record() {
        // Issue #5: a bening GEV record (xi < 1, n >= 8) is not flagged.
        use crate::models::GenExtreme;
        let y = vec![1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21, 1.95, 1.38];
        let req = PredictionRequest {
            y,
            x: vec![],
            p: vec![0.99],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gev(GenExtreme, &req, &[1.4, 0.3, -0.1], 0.01);
        assert!(r.ml_params[2] < 1.0, "shape {}", r.ml_params[2]);
        assert!(
            !r.unsupported_record,
            "the flag must be false for a bening record"
        );
    }

    #[test]
    fn unsupported_record_flag_is_true_for_short_record() {
        // Issue #5: a GEV record with fewer than MIN_SUPPORTED_N non-zero years
        // is flagged unsupported_record even when the shape is bening.
        use crate::models::GenExtreme;
        let y = vec![1.02, 1.55, 1.31, 1.88, 1.12]; // n = 5 < 8
        let req = PredictionRequest {
            y,
            x: vec![],
            p: vec![0.99],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gev(GenExtreme, &req, &[1.4, 0.3, -0.1], 0.01);
        assert!(
            r.unsupported_record,
            "the flag must be true for n < MIN_SUPPORTED_N"
        );
    }

    // --- W10: small-n propagation through the CP path ----------------------

    fn gev_request(y: Vec<f64>) -> PredictionRequest {
        PredictionRequest {
            y,
            x: vec![1.0, 1.3, 1.6],
            p: vec![0.25, 0.5, 0.75],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        }
    }

    #[test]
    fn small_n_flag_propagates_through_gev_cp_path() {
        // n = 8 < 10 => the flag must be set on the FitResult produced by the
        // GEV CP path (predict_gev), not just on the raw MLE fit.
        let y = vec![1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21];
        assert_eq!(y.len(), 8);
        let r = predict_gev(
            crate::models::GenExtreme,
            &gev_request(y),
            &[1.3, 0.25, -0.1],
            0.01,
        );
        assert!(r.small_n, "small_n must propagate through predict_gev");
        assert_eq!(r.ml_params.len(), 3);
        for v in r.cp_pdf.iter().chain(r.cp_quantiles.iter()) {
            assert!(v.is_finite(), "cp field not finite: {v}");
        }
    }

    #[test]
    fn small_n_flag_cleared_at_threshold_through_gev_cp_path() {
        // n = 10 is NOT flagged (strict n < 10), and the flag must be cleared on
        // the FitResult produced by the GEV CP path.
        let y = vec![1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21, 1.95, 1.38];
        assert_eq!(y.len(), 10);
        let r = predict_gev(
            crate::models::GenExtreme,
            &gev_request(y),
            &[1.4, 0.3, -0.1],
            0.01,
        );
        assert!(!r.small_n, "n = 10 must not set small_n");
    }

    #[test]
    fn predict_gev_reverts_to_ml_when_shape_magnitude_reaches_one() {
        // When |shape| >= 1 the reference reverts the CP output to the MLE
        // output. We check the guard directly through the model predicate and
        // confirm the CP path returns finite, positive values in the normal
        // (non-revert) regime.
        use crate::models::GenExtreme;
        assert!(GenExtreme.revert2ml(-1.2));
        assert!(!GenExtreme.revert2ml(-0.3));
        // Issue #4: the near-−1 band also reverts (`shape <= -0.96`).
        assert!(GenExtreme.revert2ml(-0.99));
        assert!(GenExtreme.revert2ml(-0.97));
        assert!(!GenExtreme.revert2ml(-0.95));
        let y = vec![1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21, 1.95, 1.38];
        let r = predict_gev(GenExtreme, &gev_request(y), &[1.4, 0.3, -0.1], 0.01);
        // In the non-revert regime the CP density is the quantile-derived one and
        // must be finite and positive.
        for (i, v) in r.cp_pdf.iter().enumerate() {
            assert!(v.is_finite() && *v > 0.0, "cp_pdf[{i}] = {v}");
        }
    }

    // --- Phase 2 (Issue 2): GPD robust initial conditions -------------------

    #[test]
    fn predict_gpd_dollar_scale_is_finite() {
        // Issue 2 (Phase 2): GPD on raw dollar-scale data (~10^3-10^5) must fit
        // without NaN. The binding now seeds the scale from `setics` (the data's
        // own sd) instead of the hard-coded 1.0.
        use crate::models::GenPareto;
        let y = vec![
            1200.0, 45000.0, 8300.0, 99000.0, 21000.0, 6700.0, 33000.0, 15000.0, 58000.0, 9200.0,
        ];
        let init = GenPareto.setics(&y, &[0.0, 0.0]);
        let req = PredictionRequest {
            y: y.clone(),
            x: vec![1000.0, 20000.0, 50000.0],
            p: vec![0.25, 0.5, 0.75],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gpd(GenPareto, &req, &init);
        assert!(
            r.ml_params.iter().all(|v| v.is_finite()),
            "dollar-scale ml_params not finite: {:?}",
            r.ml_params
        );
        for v in r.cp_pdf.iter().chain(r.cp_quantiles.iter()) {
            assert!(v.is_finite(), "dollar-scale cp field not finite: {v}");
        }
    }

    #[test]
    fn predict_gpd_reverts_to_ml_for_large_shape() {
        // The `v2hat > 30` clause: a shape above 30 must revert the CP output to
        // the MLE output (finite), not return NaN. (The `abs(v2hat) >= 1` clause
        // already covers shapes >= 1, so the `> 30` clause is a documented
        // redundancy in the reference; we mirror it exactly.)
        use crate::models::GenPareto;
        assert!(GenPareto.revert2ml(31.0));
        assert!(GenPareto.revert2ml(30.5));
        assert!(!GenPareto.revert2ml(0.5));
    }

    #[test]
    fn analytic_cp_means_match_reference_sentinels() {
        let y = vec![0.5, 1.2, 0.3, 2.1, 0.9, 1.7, 0.4, 1.1, 0.8, 1.5];
        let req = PredictionRequest {
            y: y.clone(),
            x: vec![1.0],
            p: vec![0.5, 0.9],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let ln = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
        assert!(
            ln.cp_mean.is_nan(),
            "lnorm cp_mean must encode the reference's no-analytic-expression sentinel"
        );
        let ex = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
        let expected_ex = y.iter().sum::<f64>() / (y.len() as f64 - 1.0);
        assert!(
            (ex.cp_mean - expected_ex).abs() < 1e-14,
            "expon cp_mean {} != reference rh_mean {}",
            ex.cp_mean,
            expected_ex
        );
    }

    #[test]
    fn constant_normal_sample_is_not_reported_as_converged() {
        let req = PredictionRequest {
            y: vec![0.1; 10],
            x: vec![0.1],
            p: vec![0.5, 0.9],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
        assert!(
            !r.convergence.is_converged(),
            "constant sample incorrectly converged: {:?}",
            r.ml_params
        );
    }

    #[test]
    fn gev_unbounded_endpoint_infinite_quantile_is_not_degenerate() {
        // A positive-shape GEV has no finite upper endpoint, so the p=1
        // predictive quantile is legitimately infinite rather than a fit failure.
        let shape = 1.2;
        let probs: Vec<f64> = (1..100).map(|i| i as f64 / 100.0).collect();
        let y: Vec<f64> = probs
            .iter()
            .map(|&p| crate::models::GenExtreme.quantile(p, 1.0, 0.7, shape))
            .collect();
        let req = PredictionRequest {
            x: vec![1.0],
            p: vec![0.5, 1.0],
            y,
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gev(crate::models::GenExtreme, &req, &[1.0, 0.7, 0.1], 1e-4);
        assert!(r.ml_params[2] > 0.0, "fit shape {:?}", r.ml_params);
        assert!(r.cp_quantiles[1].is_infinite());
        assert!(
            !r.degenerate_fit,
            "endpoint infinity incorrectly marked degenerate"
        );
    }

    // --- Phase 6 (Issue 6): genextreme_p12 ----------------------------------

    #[test]
    fn predict_gev_p12_produces_finite_output() {
        // Phase 6 (Issue 6): the 5-parameter GEV-with-two-predictors model must
        // fit and produce finite MLE/CP quantiles and densities.
        use crate::models::GenExtremeP12;
        let t1: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let t2: Vec<f64> = (11..=30).map(|i| i as f64).collect();
        let y = vec![
            -0.9913480238809794,
            -0.9769235070688991,
            -0.8621908965345157,
            -0.7398677117373739,
            -1.1516382552121482,
            -0.8197479252398926,
            -0.7681271113256107,
            -1.3148460507732627,
            -0.47137556796826374,
            -0.9640522997831006,
            -0.5531371188766323,
            -1.4151054520409128,
            -1.2289727692687278,
            -1.7617925135393455,
            -0.6226462562363477,
            -0.785745191074492,
            1.4346107813099191,
            -1.269218100253865,
            -2.0722151365158665,
            6.571634964444661,
        ];
        let model = GenExtremeP12::new(t1, t2, 0.0, 0.0, 1.0, 1.0);
        let req = PredictionRequest {
            y: y.clone(),
            x: y.clone(),
            p: (1..10).map(|i| i as f64 * 0.1).collect(),
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let r = predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01);
        assert_eq!(r.ml_params.len(), 5);
        assert!(
            r.ml_params.iter().all(|v| v.is_finite()),
            "ml_params not finite: {:?}",
            r.ml_params
        );
        for v in r.ml_quantiles.iter().chain(r.cp_quantiles.iter()) {
            assert!(v.is_finite(), "quantile not finite: {v}");
        }
        for v in r.ml_pdf.iter().chain(r.cp_pdf.iter()) {
            assert!(v.is_finite(), "pdf not finite: {v}");
        }
    }
    #[test]
    fn improper_norm_p1_posterior_returns_nan_ru_output() {
        use crate::models::NormalP1;
        let t = vec![0.0, 1.0, 2.0];
        let y = vec![1.0, 2.0, 4.0];
        let req = PredictionRequest {
            y,
            x: vec![0.0],
            p: vec![0.5],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: Some(RuConfig {
                nsamples: 4,
                seed: 0x5eed_c0de,
            }),
        };
        let r = predict_norm_p1(&NormalP1::new(t, 1.0, 1.0), &req);
        assert!(r
            .theta_samples
            .unwrap()
            .iter()
            .flatten()
            .all(|v| v.is_nan()));
        assert!(r.ru_deviates.unwrap().iter().all(|v| v.is_nan()));
    }

    fn expect_nan_ru_block(r: &FitResult, nsamples: usize) {
        assert_eq!(r.ru_nsamples, Some(nsamples));
        assert!(r.ru_pdf.as_ref().unwrap().iter().all(|v| v.is_nan()));
        assert!(r.ru_cdf.as_ref().unwrap().iter().all(|v| v.is_nan()));
        assert!(r.ru_quantiles.as_ref().unwrap().iter().all(|v| v.is_nan()));
        assert_eq!(r.ru_deviates.as_ref().unwrap().len(), nsamples);
        assert!(r.ru_deviates.as_ref().unwrap().iter().all(|v| v.is_nan()));
        assert_eq!(r.theta_samples.as_ref().unwrap().len(), nsamples);
        assert!(r
            .theta_samples
            .as_ref()
            .unwrap()
            .iter()
            .flatten()
            .all(|v| v.is_nan()));
    }

    #[test]
    fn improper_gev_p1_posterior_returns_nan_ru_output() {
        use crate::models::GenExtremeP1;
        let t: Vec<f64> = (0..4).map(|i| i as f64).collect();
        let y = vec![1.0, 2.2, 3.1, 4.4];
        let req = PredictionRequest {
            y,
            x: vec![0.0],
            p: vec![0.5],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: Some(RuConfig {
                nsamples: 4,
                seed: 0x5eed_c0de,
            }),
        };
        let r = predict_gev_p1(
            &GenExtremeP1::new(t, 1.0, 1.0),
            &req,
            &[0.0, 0.0, 1.0, 0.0],
            0.01,
        );
        expect_nan_ru_block(&r, 4);
    }

    #[test]
    fn improper_gev_p12_posterior_returns_nan_ru_output() {
        use crate::models::GenExtremeP12;
        let n = 5;
        let t1: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let t2: Vec<f64> = (0..n).map(|i| (n - i) as f64).collect();
        let y = vec![1.0, 2.2, 3.1, 4.4, 4.9];
        let req = PredictionRequest {
            y,
            x: vec![0.0],
            p: vec![0.5],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: Some(RuConfig {
                nsamples: 4,
                seed: 0x5eed_c0de,
            }),
        };
        let r = predict_gev_p12(
            &GenExtremeP12::new(t1, t2, 1.0, 1.0, 1.0, 1.0),
            &req,
            &[0.0, 0.0, 0.0, 0.0, 0.0],
            0.01,
        );
        expect_nan_ru_block(&r, 4);
    }

    #[test]
    fn predictor_theta_samples_do_not_depend_on_predictor_count() {
        use crate::models::{GenExtremeP1, GenExtremeP12, NormalP1};
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/golden/ru_golden.json")).unwrap();
        let vec_at = |model: &str, key: &str| {
            fixture["cases"][model][key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect::<Vec<_>>()
        };
        let req = |y: Vec<f64>| PredictionRequest {
            y,
            x: vec![0.5],
            p: vec![0.5],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: Some(RuConfig {
                nsamples: 5,
                seed: 0x5eed_c0de,
            }),
        };
        let finite = |r: &FitResult| {
            r.theta_samples
                .as_ref()
                .unwrap()
                .iter()
                .flatten()
                .all(|v| v.is_finite())
        };

        let ny = vec_at("norm_p1", "dataset");
        let nt = vec_at("norm_p1", "t");
        let n1 = predict_norm_p1(&NormalP1::new(nt.clone(), 0.2, 1.0), &req(ny.clone()));
        let n4 = predict_norm_p1(&NormalP1::new(nt, 0.2, 4.0), &req(ny));
        assert_eq!(n1.theta_samples, n4.theta_samples);

        let gy = vec_at("gev_p1", "dataset");
        let gt = vec_at("gev_p1", "t");
        let g1 = predict_gev_p1(
            &GenExtremeP1::new(gt.clone(), 1.0, 1.0),
            &req(gy.clone()),
            &[0.0, 0.0, 1.0, 0.0],
            0.01,
        );
        let g4 = predict_gev_p1(
            &GenExtremeP1::new(gt, 1.0, 4.0),
            &req(gy),
            &[0.0, 0.0, 1.0, 0.0],
            0.01,
        );
        assert!(finite(&g1));
        assert_eq!(g1.theta_samples, g4.theta_samples);

        let hy = vec_at("gev_p12", "dataset");
        let ht1 = vec_at("gev_p12", "t1");
        let ht2 = vec_at("gev_p12", "t2");
        let h1 = predict_gev_p12(
            &GenExtremeP12::new(ht1.clone(), ht2.clone(), 0.1, 0.2, 1.0, 2.0),
            &req(hy.clone()),
            &[0.0, 0.0, 0.0, 0.0, 0.0],
            0.01,
        );
        let h4 = predict_gev_p12(
            &GenExtremeP12::new(ht1, ht2, 0.1, 0.2, 4.0, 5.0),
            &req(hy),
            &[0.0, 0.0, 0.0, 0.0, 0.0],
            0.01,
        );
        assert!(finite(&h1));
        assert_eq!(h1.theta_samples, h4.theta_samples);
    }

    #[test]
    fn predictor_theta_samples_do_not_depend_on_prediction_point() {
        use crate::models::NormalP1;
        let t: Vec<f64> = (0..12).map(|i| i as f64 / 11.0).collect();
        let y: Vec<f64> = t
            .iter()
            .map(|&ti| 0.4 + 1.7 * ti + 0.05 * (10.0 * ti).sin())
            .collect();
        let req = PredictionRequest {
            y,
            x: vec![0.0],
            p: vec![0.5],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: Some(RuConfig {
                nsamples: 30,
                seed: 0x5eed_c0de,
            }),
        };
        let a = predict_norm_p1(&NormalP1::new(t.clone(), 0.0, 1.0), &req);
        let b = predict_norm_p1(&NormalP1::new(t, 0.8, 1.0), &req);
        assert_eq!(a.theta_samples, b.theta_samples);
    }
}
