//! `fitdistcp-r` — extendr bindings over `fitdistcp-core`.
//!
//! Thin adapter: convert R vectors to contiguous `&[f64]`, call the core, and
//! convert results back to R lists. No numerics live here.
//!
//! # W12 scope — R API surface
//!
//! This crate exposes the reference `fitdistcp` R convention (§5.1) for the ten
//! Phase-1 models: the `d/p/q/r` distribution functions and the `t***_cp`
//! (confidence-predictive) functions, with the reference's exact names,
//! argument order, and return field names. The names and signatures are derived
//! from the reference package (`tools/fitdistcp-ref/NAMESPACE` +
//! `tools/fitdistcp-ref/R/*.R`), which is authoritative.
//!
//! ## Function inventory (per model)
//!
//! For each model `M` the reference exports:
//!
//! - `qM_cp(x, p, ...)` — MLE and CP predictive quantiles plus fit diagnostics;
//! - `dM_cp(x, y, ...)` — MLE and CP predictive densities;
//! - `pM_cp(x, y, ...)` — MLE and CP predictive CDFs;
//! - `rM_cp(n, x, ...)` — MLE and CP random deviates;
//! - `tM_cp(...)` — posterior theta samples (RUST). **Phase 2**; the wrapper
//!   accepts the reference signature and returns the reference's
//!   `"rust not selected"` placeholder (see the discrepancy note below).
//!
//! The ten models and their reference prefixes are:
//!
//! | Model            | prefix      |
//! |------------------|-------------|
//! | Normal           | `norm`      |
//! | Normal + pred.   | `norm_p1`   |
//! | GEV              | `gev`       |
//! | GEV + pred.      | `gev_p1`    |
//! | GPD              | `gpd_k1`    |
//! | Gumbel           | `gumbel`    |
//! | Log-normal       | `lnorm`     |
//! | Weibull          | `weibull`   |
//! | Gamma            | `gamma`     |
//! | Exponential      | `exp`       |
//!
//! ## Return fields
//!
//! The `q***_cp` wrappers return the reference field names: `ml_params`,
//! `ml_value`, `standard_errors`, `ml_quantiles`, `cp_quantiles`,
//! `ru_quantiles`, `maic`, `waic1`, `waic2`, `ml_oos_logscore`,
//! `cp_oos_logscore`, `ml_mean`, `cp_mean`, `cp_method`. The GEV wrapper adds
//! `ml_max`, `revert2ml`, `ml_pdf`, `cp_pdf`. The `d***_cp`/`p***_cp` wrappers
//! return `ml_params`, `ml_pdf`/`ml_cdf`, `cp_pdf`/`cp_cdf`, `ru_pdf`/`ru_cdf`,
//! `cp_method`. The `r***_cp` wrappers return `ml_params`, `ml_deviates`,
//! `cp_deviates`, `ru_deviates`, `cp_method`.
//!
//! ## Documented discrepancies (design vs. reference)
//!
//! 1. **RUST / bootstrap / PWM / custom-prior paths are Phase 2.** The
//!    reference `t***_cp` functions sample the posterior via Northrop's `rust`
//!    package; the design defers posterior sampling to Phase 2 (§8, §10). The
//!    `t***_cp` wrappers therefore accept the reference signature but return the
//!    reference's own `"rust not selected"` placeholder rather than samples.
//!    Likewise `ru_*`/`bs_*`/`pw_*`/`custom_*` fields are returned as the
//!    reference's `"rust not selected"` / `"bootstrap not selected"` /
//!    `"pwm not selected"` / `"extramodels not selected"` placeholders.
//! 2. **`waic1`/`waic2`/`ml_oos_logscore`/`cp_oos_logscore` are placeholders.**
//!    The core `FitResult` carries optional `waic`/`log_scores`; the reference
//!    returns 3-vectors for `waic1`/`waic2` and scalars for the log scores. The
//!    core does not yet compute these (they are `None`), so the wrappers return
//!    the reference's `"waicscores not selected"` / `"logscores not selected"`
//!    placeholders. This is a W12 scope boundary, not a numerics change.
//! 3. **`ml_mean`/`cp_mean` are not computed by the core.** The reference
//!    computes predictive means; the core `FitResult` does not carry them, so
//!    the wrappers return `NA` (documented) rather than inventing values.
//! 4. **`cp_params`/`cp_se`.** The core reports the MLE parameters/SEs for the
//!    CP model (the DMGS expansion corrects the predictive distribution, not the
//!    point estimates — see [`fitdistcp_core::api::predict`]). The reference
//!    likewise reports `ml_params` for the CP model, so the wrappers expose
//!    `ml_params`/`standard_errors` only, matching the reference.
//! 5. **Predictor handling (`_p1` models) — W14.** The `_p1` wrappers implement
//!    the reference predictor semantics: the predictor is centered by its mean
//!    (`t - mean(t)`), the prediction point is resolved via `maket0`
//!    (`t0 = t[n0]` when `t0` is `NA`), `ml_params` is decentered, and the
//!    `predictedparameter`/`adjustedx` fields are returned. `norm_p1` uses the
//!    reference **analytic** CP (Student-t predictive); `gev_p1` uses the DMGS
//!    CRHP/flat path with `revert2ml`/`ml_max`/quantile-derived density.

use extendr_api::prelude::*;

use fitdistcp_core::api::{
    predict, predict_analytic, predict_gamma, predict_gev, predict_gev_p1, predict_gev_p12,
    predict_gpd, predict_invgamma, predict_invgauss, predict_lnorm_p1, predict_norm_p1, predict_uniform, predict_gev_p123, predict_gev_p1n, uniform_analytic_cdfs, AnalyticModel,
    DiagnosticsRequest, FitResult, NormP1Result, PredictionRequest, RuConfig,
};
use fitdistcp_core::dmgs::DmgsModel;
use fitdistcp_core::optional::{
    bootstrap, bootstrap_predict, dmgs_quantiles_with_prior, gev_custom_quantiles, gev_pwm_params, gpd_extra_models, norm_p12_bootstrap, norm_p12_bootstrap_predict, BootstrapResult, ThirdDerivatives,
    DEFAULT_BOOT_SEED,
};
use fitdistcp_core::models::{
    Cauchy, CauchyP1, Derivatives, ExpP1, Exponential, FrechetK1, FrechetP2K1, Gamma, GammaScale,
    GenExtreme, GenExtremeP1, GenExtremeP12, GenExtremeP123, GenExtremeP1N, GenPareto, GevK3,
    GevP1K3, GnormK3, Gumbel, GumbelP1, HalfNormal, InvGamma, InvGauss, LnormDmgs, LnormP1,
    LogNormal, LogisP1, Logistic, LstK3, LstP1K3, NormDmgs, Normal, NormalP1, NormalP12, ParetoK2,
    ParetoP1K2, Uniform, Weibull, WeibullP2,
};

// ---------------------------------------------------------------------------
// Phase 0 smoke tests (kept intact).
// ---------------------------------------------------------------------------

/// Return the core crate version string.
#[extendr]
fn core_version() -> String {
    fitdistcp_core::CORE_VERSION.to_string()
}

/// Element-wise sum of two equal-length numeric vectors (Phase 0 smoke test).
#[extendr]
fn add_vectors(a: Robj, b: Robj) -> Result<Doubles> {
    let a = a
        .as_real_slice()
        .ok_or_else(|| Error::from("`a` must be a numeric vector"))?;
    let b = b
        .as_real_slice()
        .ok_or_else(|| Error::from("`b` must be a numeric vector"))?;
    Doubles::try_from(fitdistcp_core::add_vectors(a, b))
}

/// Sum of a numeric vector (Phase 0 smoke test).
#[extendr]
fn sum_values(values: Robj) -> Result<f64> {
    let values = values
        .as_real_slice()
        .ok_or_else(|| Error::from("`values` must be a numeric vector"))?;
    Ok(fitdistcp_core::sum(values))
}

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

/// The reference `cp_method` strings (from `005_utils.R`).
const ANALYTIC_CPMETHOD: &str = "The cp results are based on an analytic solution of the Bayesian prediction integral, using the predictive matching right Haar prior.";
const RHP_DMGS_CPMETHOD: &str = "The cp results are based on the DMGS approximation of the Bayesian prediction integral, using the predictive matching right Haar prior.";
const ADHOC_DMGS_CPMETHOD: &str = "The cp results are based on the DMGS approximation of the Bayesian prediction integral, using an ad-hoc prior.";
const CRHPFLAT_DMGS_CPMETHOD: &str = "The cp results are based on the DMGS approximation of the Bayesian prediction integral, using the CRHP/flat prior.";

/// Reference placeholder strings for the not-yet-implemented optional paths.
const RUST_NOT_SELECTED: &str = "rust not selected";
const BOOT_NOT_SELECTED: &str = "bootstrap not selected";
const PWM_NOT_SELECTED: &str = "pwm not selected";
const EXTRAMODELS_NOT_SELECTED: &str = "extramodels not selected";
const WAICSCORES_NOT_SELECTED: &str = "waicscores not selected";
const LOGSCORES_NOT_SELECTED: &str = "logscores not selected";

/// Extract a required numeric vector from an R object.
///
/// Accepts both R `double` and `integer` vectors (the reference R API accepts
/// either; e.g. `seq(1, 10)` is an integer vector), coercing integers to `f64`.
fn real_vec(obj: &Robj, name: &str) -> Result<Vec<f64>> {
    if let Some(s) = obj.as_real_slice() {
        return Ok(s.to_vec());
    }
    if let Some(s) = obj.as_integer_slice() {
        return Ok(s.iter().map(|&v| v as f64).collect());
    }
    Err(Error::from(format!("`{name}` must be a numeric vector")))
}

/// Extract an optional numeric vector: `NULL`/absent -> `None`.
///
/// Accepts both R `double` and `integer` vectors (see [`real_vec`]).
fn opt_real_vec(obj: &Robj, name: &str) -> Result<Option<Vec<f64>>> {
    if obj.is_null() || obj.is_na() {
        return Ok(None);
    }
    if let Some(s) = obj.as_real_slice() {
        return Ok(Some(s.to_vec()));
    }
    if let Some(s) = obj.as_integer_slice() {
        return Ok(Some(s.iter().map(|&v| v as f64).collect()));
    }
    Err(Error::from(format!(
        "`{name}` must be a numeric vector or NULL"
    )))
}

/// Extract an optional scalar: `NULL`/`NA` -> `None`.
///
/// The reference R API uses `NA` (a **logical** scalar) as the default for
/// `t0`/`n0`, so we must accept logical/integer `NA` as well as `NULL` and
/// numeric scalars. A non-finite numeric value (`NA_real_`/`NaN`) is also
/// treated as absent.
fn opt_scalar(obj: &Robj, name: &str) -> Result<Option<f64>> {
    if obj.is_null() {
        return Ok(None);
    }
    // R's `NA` is a logical scalar; `is_na()` catches it (and `NA_real_`).
    if obj.is_na() {
        return Ok(None);
    }
    if let Some(v) = obj.as_real() {
        return Ok(if v.is_finite() { Some(v) } else { None });
    }
    if let Some(v) = obj.as_integer() {
        return Ok(Some(v as f64));
    }
    if obj.as_logical().is_some() {
        // A non-NA logical (TRUE/FALSE) is not a valid numeric scalar.
        return Err(Error::from(format!(
            "`{name}` must be a numeric scalar or NULL"
        )));
    }
    Err(Error::from(format!(
        "`{name}` must be a numeric scalar or NULL"
    )))
}

/// Build a [`PredictionRequest`] from the common R arguments.
fn make_request(
    y: Vec<f64>,
    x: Vec<f64>,
    p: Vec<f64>,
    t: Option<Vec<f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
) -> PredictionRequest {
    PredictionRequest {
        y,
        x,
        p,
        t,
        t0,
        n0,
        means: None,
        ru: None,
    }
}

/// The reference `maket0`: resolve the prediction point `t0` from the user's
/// `t0`/`n0` (W14, E1).
///
/// Delegates to the core [`fitdistcp_core::utils::maket0`] so the reference
/// error semantics are preserved:
///
/// - if `t0` is supplied, use it directly (`n0` must be absent);
/// - otherwise `t0 = t[n0]` where `n0` is a **1-based positional index** into
///   `t` (the reference `maket0(NA, n0, t) = t[n0]`).
///
/// # Errors
///
/// Raises a proper R error (via [`extendr_api::throw_r_error`]) carrying the
/// reference message text when neither `t0` nor `n0` is supplied
/// (`"Either t0 or n0 must be specified"`), when both are supplied
/// (`"Only one of t0 or n0 must be specified"`), or when `n0` is out of range
/// for `t`. Previously this helper silently returned `0.0`, which let
/// `qgev_p1_cp`/`qnorm_p1_cp`/`qgev_p12_cp` accept a call with no prediction
/// point — the reference raises instead.
///
/// Note: extendr 0.7's `#[extendr]` wrapper treats a `Result::Err` return value
/// as a panic ("User function panicked"), so we cannot propagate the core
/// `Result` through the binding layer; `throw_r_error` is the supported way to
/// surface a language-level R error.

/// Parse the reference `gev_p1n` predictor input: either one vector or an
/// `n x nt` matrix. R matrices are column-major, so column chunks map directly.
fn predictor_matrix(obj: &Robj, name: &str) -> Result<Vec<Vec<f64>>> {
    if obj.is_matrix() {
        let flat = real_vec(obj, name)?;
        let nrow = obj.nrows();
        let ncol = obj.ncols();
        if nrow == 0 || !(1..=3).contains(&ncol) || flat.len() != nrow * ncol {
            throw_r_error(format!("{name} must be a vector or n x 1/2/3 matrix"));
        }
        Ok(flat.chunks(nrow).map(|c| c.to_vec()).collect())
    } else {
        Ok(vec![real_vec(obj, name)?])
    }
}

fn vec_value(v: &[f64], i: usize) -> Option<f64> {
    v.get(i).copied().filter(|z| z.is_finite())
}

fn maket0(t: &[f64], t0: Option<f64>, n0: Option<f64>) -> f64 {
    match fitdistcp_core::utils::maket0(t0, n0, t) {
        Ok(v) => v,
        Err(e) => throw_r_error(e.to_string()),
    }
}


/// Decenter arbitrary intercept/slope pairs in a fitted multi-predictor result.
fn decenter_fit_pairs(r: &FitResult, pairs: &[(usize, usize, f64)]) -> FitResult {
    let mut out = r.clone();
    for &(intercept, slope, mean_t) in pairs {
        if out.ml_params.len() > intercept.max(slope) {
            out.ml_params[intercept] -= out.ml_params[slope] * mean_t;
        }
        if out.cp_params.len() > intercept.max(slope) {
            out.cp_params[intercept] -= out.cp_params[slope] * mean_t;
        }
    }
    out
}

/// Decenter a `_p1` [`FitResult`]'s `ml_params`/`cp_params` intercept.
///
/// The reference fits on the centered predictor and then decenters the reported
/// intercept: `a_ret = a_c - b*mean(t)`. The slope/scale/shape are unchanged.
fn decenter_fit(r: &FitResult, mean_t: f64) -> FitResult {
    let mut out = r.clone();
    if out.ml_params.len() >= 2 {
        out.ml_params[0] -= out.ml_params[1] * mean_t;
    }
    if out.cp_params.len() >= 2 {
        out.cp_params[0] -= out.cp_params[1] * mean_t;
    }
    out
}

/// Decenter a `genextreme_p12` [`FitResult`]'s location intercept and log-scale
/// intercept.
///
/// The reference fits on the centered predictors and then decenters the reported
/// intercepts: `a_ret = a_c - b*mean(t1)` and `sc1_ret = sc1_c - sc2*mean(t2)`.
/// The slopes/scale/shape are unchanged.
fn decenter_fit_p12(r: &FitResult, mean_t1: f64, mean_t2: f64) -> FitResult {
    let mut out = r.clone();
    if out.ml_params.len() >= 5 {
        out.ml_params[0] -= out.ml_params[1] * mean_t1;
        out.ml_params[2] -= out.ml_params[3] * mean_t2;
    }
    if out.cp_params.len() >= 5 {
        out.cp_params[0] -= out.cp_params[1] * mean_t1;
        out.cp_params[2] -= out.cp_params[3] * mean_t2;
    }
    out
}

/// Reference `predictedparameter`/`adjustedx` for GEV predictor models.
///
/// `params` must be the **centered** coefficients returned by the core fit,
/// before the binding decenters them for the public `ml_params` field. The
/// observation CDF uses each observation's predictor; the generalized residual
/// quantile is evaluated at the resolved prediction point.
fn gev_p1_predictordata(
    model: &GenExtremeP1,
    x: &[f64],
    params: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (a, b, sigma, shape) = (params[0], params[1], params[2], params[3]);
    let predicted = model
        .t
        .iter()
        .enumerate()
        .map(|(i, _)| model.location(a, b, i))
        .collect();
    let adjusted = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let pi = model.cdf(xi, a, b, sigma, shape, i);
            DmgsModel::quantile(model, pi, params)
        })
        .collect();
    (predicted, adjusted)
}

/// Reference `predictedparameter`/`adjustedx` for the two-predictor GEV.
fn gev_p12_predictordata(
    model: &GenExtremeP12,
    x: &[f64],
    params: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (a, b, sc1, sc2, shape) = (params[0], params[1], params[2], params[3], params[4]);
    let predicted = model
        .t1
        .iter()
        .enumerate()
        .map(|(i, _)| model.location(a, b, i))
        .collect();
    let adjusted = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let pi = model.cdf(xi, a, b, sc1, sc2, shape, i);
            DmgsModel::quantile(model, pi, params)
        })
        .collect();
    (predicted, adjusted)
}

fn waic_robj(value: Option<[f64; 3]>) -> Robj {
    match value {
        Some(v) => doubles(v.to_vec()).into(),
        None => WAICSCORES_NOT_SELECTED.into(),
    }
}

fn logscore_robj(value: Option<f64>) -> Robj {
    match value {
        Some(v) => v.into(),
        None => LOGSCORES_NOT_SELECTED.into(),
    }
}

/// Build the reference `qnorm_p1_cp` return list from a [`NormP1Result`].
///
/// The reference `qnorm_p1_cp` returns `ml_params` (decentered), `ml_value`,
/// `predictedparameter`, `adjustedx`, `standard_errors`, `ml_quantiles`,
/// `cp_quantiles`, `ru_quantiles`, `maic`, `waic1`, `waic2`,
/// `ml_oos_logscore`, `cp_oos_logscore`, `ml_mean`, `cp_mean`, `cp_method`.
fn q_cp_list_norm_p1(r: &NormP1Result, mean_t: f64, cp_method: &str) -> List {
    // Decenter the intercept: a_ret = a_c - b*mean(t).
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    let ml_value = r.ml_value;
    let maic = make_maic(ml_value, 3);
    named_list(
        vec![
            "ml_params",
            "ml_value",
            "predictedparameter",
            "adjustedx",
            "standard_errors",
            "ml_quantiles",
            "cp_quantiles",
            "ru_quantiles",
            "maic",
            "waic1",
            "waic2",
            "ml_oos_logscore",
            "cp_oos_logscore",
            "ml_mean",
            "cp_mean",
            "cp_method",
        ],
        vec![
            doubles(ml_params).into(),
            ml_value.into(),
            doubles(r.predictedparameter.clone()).into(),
            doubles(r.adjustedx.clone()).into(),
            doubles(r.standard_errors.clone()).into(),
            doubles(r.ml_quantiles.clone()).into(),
            doubles(r.cp_quantiles.clone()).into(),
            ru_robj(&r.ru_quantiles),
            maic.into(),
            waic_robj(r.waic1),
            waic_robj(r.waic2),
            logscore_robj(r.ml_oos_logscore),
            logscore_robj(r.cp_oos_logscore),
            r.muhat0.into(),
            r.muhat0.into(),
            cp_method.into(),
        ],
    )
}

/// Build the reference `dnorm_p1_cp` return list from a [`NormP1Result`].
fn d_cp_list_norm_p1(r: &NormP1Result, mean_t: f64, cp_method: &str) -> List {
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    named_list(
        vec!["ml_params", "ml_pdf", "cp_pdf", "ru_pdf", "cp_method"],
        vec![
            doubles(ml_params).into(),
            doubles(r.ml_pdf.clone()).into(),
            doubles(r.cp_pdf.clone()).into(),
            ru_robj(&r.ru_pdf),
            cp_method.into(),
        ],
    )
}

/// Build the reference `pnorm_p1_cp` return list from a [`NormP1Result`].
fn p_cp_list_norm_p1(r: &NormP1Result, mean_t: f64, cp_method: &str) -> List {
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    named_list(
        vec!["ml_params", "ml_cdf", "cp_cdf", "ru_cdf", "cp_method"],
        vec![
            doubles(ml_params).into(),
            doubles(r.ml_cdf.clone()).into(),
            doubles(r.cp_cdf.clone()).into(),
            ru_robj(&r.ru_cdf),
            cp_method.into(),
        ],
    )
}

/// Build the reference `rnorm_p1_cp` return list from a [`NormP1Result`].
fn r_cp_list_norm_p1(r: &NormP1Result, mean_t: f64, cp_method: &str) -> List {
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    named_list(
        vec![
            "ml_params",
            "ml_deviates",
            "cp_deviates",
            "ru_deviates",
            "cp_method",
        ],
        vec![
            doubles(ml_params).into(),
            doubles(r.ml_quantiles.clone()).into(),
            doubles(r.cp_quantiles.clone()).into(),
            ru_robj(&r.ru_deviates),
            cp_method.into(),
        ],
    )
}

/// Phase R3: read the reference `boot`/`nboot` arguments. `None` when the
/// bootstrap was not requested.
///
/// `nboot` below 1 (or `NA`) is raised to 1, the same clamp `nrust` gets;
/// the reference would loop over `1:nboot` instead.
fn boot_request(boot: &Robj, nboot: &Robj, default_nboot: f64) -> Result<Option<usize>> {
    if !logical_flag(boot) {
        return Ok(None);
    }
    Ok(Some(
        opt_scalar(nboot, "nboot")?.unwrap_or(default_nboot).max(1.0) as usize,
    ))
}

/// Phase R3: bootstrap the GEV and summarize it at the points `x` / levels `p`.
fn gev_bootstrap(y: &[f64], x: &[f64], p: &[f64], nboot: usize) -> BootstrapResult {
    bootstrap_predict(
        &GenExtreme,
        y,
        &[0.0, 1.0, 0.0],
        x,
        p,
        nboot,
        DEFAULT_BOOT_SEED,
    )
}

/// Phase R3: bootstrap the normal and summarize it at the points `x`.
fn norm_bootstrap(y: &[f64], x: &[f64], nboot: usize) -> BootstrapResult {
    bootstrap_predict(&Normal, y, &[0.0, 1.0], x, &[], nboot, DEFAULT_BOOT_SEED)
}

/// Convert a `Vec<f64>` to an R `Doubles`.
fn doubles(v: Vec<f64>) -> Doubles {
    Doubles::from_values(v)
}

/// The reference `make_maic` 3-vector: `[ml_value, -nparams, ml_value - nparams]`.
fn make_maic(ml_value: f64, nparams: usize) -> Doubles {
    doubles(vec![ml_value, -(nparams as f64), ml_value - nparams as f64])
}

/// The reference `make_se`: `sqrt(-lddi[i,i]/nx)` from the inverse information.
///
/// The core already reports `ml_se` (the standard errors from the inverse
/// observed information), so we surface those directly.
fn standard_errors(r: &FitResult) -> Doubles {
    doubles(r.ml_se.clone())
}

/// Build a named R list from parallel name/value vectors.
///
/// `List::from_names_and_values` is the extendr API for constructing a list
/// whose names are known only at runtime (the model-specific extra fields).
fn named_list(names: Vec<&str>, values: Vec<Robj>) -> List {
    List::from_names_and_values(names, values).expect("named_list: names/values length mismatch")
}

/// The reference `ml_value` (the maximized log-likelihood).
///
/// The core reports `aic = 2k - 2*loglik`, so `loglik = k - aic/2`.
fn ml_value(r: &FitResult) -> f64 {
    r.aic / -2.0 + r.ml_params.len() as f64
}

/// Build the reference `q***_cp` return list from a core [`FitResult`].
///
/// `cp_method` is the model-specific reference string. The optional
/// `waic`/`log_scores`/`mean` fields are returned as the reference placeholders
/// (see the module-level discrepancy notes). `extra` appends model-specific
/// fields (e.g. the GEV `ml_max`/`revert2ml`).
fn q_cp_list(r: &FitResult, cp_method: &str, extra: Vec<(&str, Robj)>) -> List {
    q_cp_list_means(r, cp_method, extra, false)
}

/// [`q_cp_list`] with the reference `means` switch (Phase R4): when `means` is
/// set, `ml_mean`/`cp_mean` carry the core predictive means; otherwise they
/// stay `NaN`.
fn q_cp_list_means(
    r: &FitResult,
    cp_method: &str,
    extra: Vec<(&str, Robj)>,
    means: bool,
) -> List {
    let (ml_mean, cp_mean) = if means {
        (r.ml_mean, r.cp_mean)
    } else {
        (f64::NAN, f64::NAN)
    };
    let mut names = vec![
        "ml_params",
        "ml_value",
        "standard_errors",
        "ml_quantiles",
        "cp_quantiles",
        "ru_quantiles",
        "maic",
        "waic1",
        "waic2",
        "ml_oos_logscore",
        "cp_oos_logscore",
        "ml_mean",
        "cp_mean",
        "cp_method",
        // Phase A (Issue 4): whether the CP-quantile monotonicity guard fired.
        "cp_monotone_clamped",
        // Issue 2 re-check (item B2): whether the fit is degenerate.
        "degenerate_fit",
        // Issue #5: whether the record is outside the reference-validated regime.
        "unsupported_record",
    ];
    let mut values: Vec<Robj> = vec![
        doubles(r.ml_params.clone()).into(),
        ml_value(r).into(),
        standard_errors(r).into(),
        doubles(r.ml_quantiles.clone()).into(),
        doubles(r.cp_quantiles.clone()).into(),
        ru_robj(&r.ru_quantiles),
        make_maic(ml_value(r), r.ml_params.len()).into(),
        waic_robj(r.waic1),
        waic_robj(r.waic2),
        logscore_robj(r.ml_oos_logscore),
        logscore_robj(r.cp_oos_logscore),
        ml_mean.into(),
        cp_mean.into(),
        cp_method.into(),
        r.cp_monotone_clamped.into(),
        r.degenerate_fit.into(),
        r.unsupported_record.into(),
    ];
    for (n, v) in extra {
        names.push(n);
        values.push(v);
    }
    named_list(names, values)
}

/// Build the reference `d***_cp` return list.
fn d_cp_list(r: &FitResult, cp_method: &str, extra: Vec<(&str, Robj)>) -> List {
    let mut names = vec![
        "ml_params",
        "ml_pdf",
        "cp_pdf",
        "ru_pdf",
        "cp_method",
        // Phase A (Issue 4): whether the CP-quantile monotonicity guard fired.
        "cp_monotone_clamped",
        // Issue 2 re-check (item B2): whether the fit is degenerate.
        "degenerate_fit",
        // Issue #5: whether the record is outside the reference-validated regime.
        "unsupported_record",
    ];
    let mut values: Vec<Robj> = vec![
        doubles(r.ml_params.clone()).into(),
        doubles(r.ml_pdf.clone()).into(),
        doubles(r.cp_pdf.clone()).into(),
        ru_robj(&r.ru_pdf),
        cp_method.into(),
        r.cp_monotone_clamped.into(),
        r.degenerate_fit.into(),
        r.unsupported_record.into(),
    ];
    for (n, v) in extra {
        names.push(n);
        values.push(v);
    }
    named_list(names, values)
}

/// Build the reference `p***_cp` return list.
///
/// The core does not expose predictive CDFs directly; the reference computes
/// them from the fitted parameters. We evaluate the model CDF at the prediction
/// points using the MLE parameters for `ml_cdf` and the CP parameters for
/// `cp_cdf` (which equal the MLE parameters at this stage — see discrepancy 4).
fn p_cp_list(
    r: &FitResult,
    ml_cdf: Vec<f64>,
    cp_cdf: Vec<f64>,
    cp_method: &str,
    extra: Vec<(&str, Robj)>,
) -> List {
    let mut names = vec![
        "ml_params",
        "ml_cdf",
        "cp_cdf",
        "ru_cdf",
        "cp_method",
        // Phase A (Issue 4): whether the CP-quantile monotonicity guard fired.
        "cp_monotone_clamped",
        // Issue 2 re-check (item B2): whether the fit is degenerate.
        "degenerate_fit",
        // Issue #5: whether the record is outside the reference-validated regime.
        "unsupported_record",
    ];
    let mut values: Vec<Robj> = vec![
        doubles(r.ml_params.clone()).into(),
        doubles(ml_cdf).into(),
        doubles(cp_cdf).into(),
        ru_robj(&r.ru_cdf),
        cp_method.into(),
        r.cp_monotone_clamped.into(),
        r.degenerate_fit.into(),
        r.unsupported_record.into(),
    ];
    for (n, v) in extra {
        names.push(n);
        values.push(v);
    }
    named_list(names, values)
}

/// Build the reference `r***_cp` return list.
fn r_cp_list(r: &FitResult, cp_method: &str, extra: Vec<(&str, Robj)>) -> List {
    let mut names = vec![
        "ml_params",
        "ml_deviates",
        "cp_deviates",
        "ru_deviates",
        "cp_method",
        // Phase A (Issue 4): whether the CP-quantile monotonicity guard fired.
        "cp_monotone_clamped",
        // Issue 2 re-check (item B2): whether the fit is degenerate.
        "degenerate_fit",
        // Issue #5: whether the record is outside the reference-validated regime.
        "unsupported_record",
    ];
    let mut values: Vec<Robj> = vec![
        doubles(r.ml_params.clone()).into(),
        doubles(r.ml_quantiles.clone()).into(),
        doubles(r.cp_quantiles.clone()).into(),
        ru_robj(&r.ru_deviates),
        cp_method.into(),
        r.cp_monotone_clamped.into(),
        r.degenerate_fit.into(),
        r.unsupported_record.into(),
    ];
    for (n, v) in extra {
        names.push(n);
        values.push(v);
    }
    named_list(names, values)
}

fn logical_flag(obj: &Robj) -> bool {
    if let Some(v) = obj.as_logical() {
        return v.is_true();
    }
    if let Some(v) = obj.as_real() {
        return v != 0.0;
    }
    if let Some(v) = obj.as_integer() {
        return v != 0;
    }
    false
}

fn ru_robj(v: &Option<Vec<f64>>) -> Robj {
    match v {
        Some(values) => doubles(values.clone()).into(),
        None => RUST_NOT_SELECTED.into(),
    }
}

fn theta_matrix(samples: &[Vec<f64>]) -> Robj {
    if samples.is_empty() {
        return Robj::from(());
    }
    let n = samples.len();
    let d = samples[0].len();
    RMatrix::new_matrix(n, d, |row, col| samples[row][col]).into()
}

fn t_cp_list(samples: Vec<Vec<f64>>) -> List {
    let theta = theta_matrix(&samples);
    list!(theta_samples = theta)
}

fn sampler_cfg(nsamples: usize) -> Option<RuConfig> {
    Some(RuConfig {
        nsamples,
        // Fixed binding-level seed: posterior output is deterministic across
        // core/R/Python even though reference R used the process-global RNG.
        seed: 0x5eed_c0de_u64,
    })
}

fn with_ru(req: &mut PredictionRequest, rust: bool, nsamples: usize) {
    req.ru = if rust { sampler_cfg(nsamples) } else { None };
}

fn diagnostics_request(waicscores: bool, logscores: bool) -> DiagnosticsRequest {
    DiagnosticsRequest {
        waic: waicscores,
        logscores,
    }
}

fn apply_fit_diagnostics<M>(
    result: FitResult,
    model: &M,
    req: &PredictionRequest,
    cfg: DiagnosticsRequest,
) -> FitResult
where
    M: fitdistcp_core::dmgs::DmgsModel
        + fitdistcp_core::logscores::DiagnosticsLogScores
        + fitdistcp_core::waic::DiagnosticsWaic
        + Clone
        + Sync,
{
    if cfg.waic || cfg.logscores {
        result.with_diagnostics(model, req, &cfg)
    } else {
        result
    }
}

fn apply_gamma_diagnostics(
    result: FitResult,
    req: &PredictionRequest,
    cfg: DiagnosticsRequest,
) -> FitResult {
    if !(cfg.waic || cfg.logscores) {
        return result;
    }
    let scale_params = vec![result.ml_params[0], 1.0 / result.ml_params[1]];
    result.with_diagnostics_at_params(&GammaScale, req, &cfg, &scale_params, &[1.0, 1.0])
}

/// Evaluate a model CDF at each prediction point using the given parameters.
fn cdf_at<M: fitdistcp_core::dmgs::DmgsModel>(model: &M, params: &[f64], x: &[f64]) -> Vec<f64> {
    x.iter().map(|&xi| model.cdf(xi, params)).collect()
}

fn lnorm_p1_analytic_cp_cdf(model: &LnormP1, params: &[f64], x: &[f64]) -> Vec<f64> {
    let n = model.t.len() as f64;
    if n < 3.0 {
        return vec![f64::NAN; x.len()];
    }
    let mean_t = model.mean_t();
    let t0c = model.centered_prediction();
    let sx: f64 = model.t.iter().map(|ti| (ti - mean_t).powi(2)).sum();
    let sigma = params[2];
    let muhat0 = params[0] + params[1] * t0c;
    let sg1 = sigma * ((n - 1.0) / (n - 2.0)).sqrt();
    let sg2 = sg1 * (1.0 + 1.0 / n + t0c * t0c / sx).sqrt();
    x.iter()
        .map(|&v| {
            if v <= 0.0 {
                0.0
            } else {
                fitdistcp_core::special::student_t_cdf((v.ln() - muhat0) / sg2, n - 2.0)
                    .clamp(0.0, 1.0)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Model wrappers.
//
// Each model gets the five reference functions. The `q`/`d`/`p`/`r` wrappers
// call the shared core `predict` (or `predict_gev` for the GEV) and map the
// `FitResult` to the reference field names. The `t` wrapper is the Phase-2
// RUST placeholder.
//
// The `_p1` models accept `t`/`t0`/`n0` and pass them through (W14 completes
// the predictor semantics).
// ---------------------------------------------------------------------------

// --- Normal (`norm`) -------------------------------------------------------

/// Normal CP quantiles (reference `qnorm_cp`).
#[extendr]
fn qnorm_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    means: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    let r = apply_fit_diagnostics(r, &Normal, &req, diagnostics);
    Ok(q_cp_list_means(&r, ANALYTIC_CPMETHOD, vec![], logical_flag(&means)))
}

/// Normal CP densities (reference `dnorm_cp`).
#[extendr]
fn dnorm_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, boot: Robj, nboot: Robj) -> Result<List> {
    let nboot = boot_request(&boot, &nboot, 1000.0)?;
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    let bs_pdf: Robj = match nboot {
        Some(nboot) => doubles(norm_bootstrap(&req.y, &req.x, nboot).bs_pdf).into(),
        None => BOOT_NOT_SELECTED.into(),
    };
    Ok(d_cp_list(&r, ANALYTIC_CPMETHOD, vec![("bs_pdf", bs_pdf)]))
}

/// Normal CP CDFs (reference `pnorm_cp`).
#[extendr]
fn pnorm_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, boot: Robj, nboot: Robj) -> Result<List> {
    let nboot = boot_request(&boot, &nboot, 1000.0)?;
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    let ml_cdf = cdf_at(&Normal, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Normal, &r.cp_params, &y);
    let bs_cdf: Robj = match nboot {
        Some(nboot) => doubles(norm_bootstrap(&req.y, &req.x, nboot).bs_cdf).into(),
        None => BOOT_NOT_SELECTED.into(),
    };
    Ok(p_cp_list(
        &r,
        ml_cdf,
        cp_cdf,
        ANALYTIC_CPMETHOD,
        vec![("bs_cdf", bs_cdf)],
    ))
}

/// Normal CP random deviates (reference `rnorm_cp`).
#[extendr]
fn rnorm_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    Ok(r_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// Normal posterior theta samples (reference `tnorm_cp`; RUST — Phase 2).
#[extendr]
fn tnorm_cp(method: Robj, n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    // Phase R3: `method = "boot"` returns bootstrap refits instead of RUST draws.
    if method.as_str() == Some("boot") {
        return Ok(t_cp_list(bootstrap(
            &Normal,
            &x,
            &[0.0, 1.0],
            n,
            DEFAULT_BOOT_SEED,
        )));
    }
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- Normal + predictor (`norm_p1`) ----------------------------------------

/// Normal-with-predictor CP quantiles (reference `qnorm_p1_cp`).
///
/// W14: the reference `norm_p1` CP is **analytic** (a Student-t predictive
/// distribution), not the DMGS expansion. The predictor is centered by its mean
/// and the prediction point is resolved via `maket0`.
#[extendr]
fn qnorm_p1_cp(
    x: Robj,
    t: Robj,
    t0: Robj,
    n0: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_norm_p1(&model, &req).with_diagnostics(&model, &req, &diagnostics);
    Ok(q_cp_list_norm_p1(&r, mean_t, ANALYTIC_CPMETHOD))
}

/// Normal-with-predictor CP densities (reference `dnorm_p1_cp`).
#[extendr]
fn dnorm_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(y, x, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_norm_p1(&model, &req);
    Ok(d_cp_list_norm_p1(&r, mean_t, ANALYTIC_CPMETHOD))
}

/// Normal-with-predictor CP CDFs (reference `pnorm_p1_cp`).
#[extendr]
fn pnorm_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(y.clone(), x, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_norm_p1(&model, &req);
    Ok(p_cp_list_norm_p1(&r, mean_t, ANALYTIC_CPMETHOD))
}

/// Normal-with-predictor CP random deviates (reference `rnorm_p1_cp`).
#[extendr]
fn rnorm_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_norm_p1(&model, &req);
    Ok(r_cp_list_norm_p1(&r, mean_t, ANALYTIC_CPMETHOD))
}

/// Normal-with-predictor posterior theta samples (reference `tnorm_p1_cp`; RUST — Phase 2).
#[extendr]
fn tnorm_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let model = NormalP1::new(t, 0.0, 1.0);
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_norm_p1(&model, &req);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- GEV (`gev`) -----------------------------------------------------------

/// GEV CP quantiles (reference `qgev_cp`).
#[extendr]
fn qgev_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    pwm: Robj,
    extramodels: Robj,
    customprior: Robj,
    boot: Robj,
    nboot: Robj,
    means: Robj,
) -> Result<List> {
    let pwm = logical_flag(&pwm);
    let extramodels = logical_flag(&extramodels);
    let customprior = opt_scalar(&customprior, "customprior")?.unwrap_or(0.0);
    let nboot = boot_request(&boot, &nboot, 1000.0)?;
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let r = apply_fit_diagnostics(r, &GenExtreme, &req, diagnostics);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let revert2ml = GenExtreme.revert2ml(shape);
    let ml_max = GenExtreme.ml_max(r.ml_params[0], r.ml_params[1], shape);
    let (pw_params, pw_quantiles): (Robj, Robj) = if pwm {
        let pw = gev_pwm_params(&req.y);
        let q = req
            .p
            .iter()
            .map(|&pi| DmgsModel::quantile(&GenExtreme, pi, &pw))
            .collect();
        (doubles(pw.to_vec()).into(), doubles(q).into())
    } else {
        (PWM_NOT_SELECTED.into(), PWM_NOT_SELECTED.into())
    };
    let custom_quantiles: Robj = if extramodels {
        doubles(gev_custom_quantiles(
            &r.ml_params,
            &req.y,
            &req.p,
            customprior,
        ))
        .into()
    } else {
        EXTRAMODELS_NOT_SELECTED.into()
    };
    let bs_quantiles: Robj = match nboot {
        Some(nboot) => doubles(gev_bootstrap(&req.y, &[], &req.p, nboot).bs_quantiles).into(),
        None => BOOT_NOT_SELECTED.into(),
    };
    Ok(q_cp_list_means(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("ml_max", ml_max.into()),
            ("revert2ml", revert2ml.into()),
            ("ml_pdf", doubles(r.ml_pdf.clone()).into()),
            ("cp_pdf", doubles(r.cp_pdf.clone()).into()),
            ("pw_params", pw_params),
            ("pw_quantiles", pw_quantiles),
            ("custom_quantiles", custom_quantiles),
            ("custom_mean", f64::NAN.into()),
            ("bs_quantiles", bs_quantiles),
        ],
        logical_flag(&means),
    ))
}

/// GEV CP densities (reference `dgev_cp`).
#[extendr]
fn dgev_cp(
    x: Robj,
    y: Robj,
    rust: Robj,
    nrust: Robj,
    boot: Robj,
    nboot: Robj,
) -> Result<List> {
    let nboot = boot_request(&boot, &nboot, 1000.0)?;
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let revert2ml = GenExtreme.revert2ml(shape);
    let bs_pdf: Robj = match nboot {
        Some(nboot) => doubles(gev_bootstrap(&req.y, &req.x, &[], nboot).bs_pdf).into(),
        None => BOOT_NOT_SELECTED.into(),
    };
    Ok(d_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("bs_pdf", bs_pdf),
        ],
    ))
}

/// GEV CP CDFs (reference `pgev_cp`).
#[extendr]
fn pgev_cp(
    x: Robj,
    y: Robj,
    rust: Robj,
    nrust: Robj,
    boot: Robj,
    nboot: Robj,
) -> Result<List> {
    let nboot = boot_request(&boot, &nboot, 1000.0)?;
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let revert2ml = GenExtreme.revert2ml(shape);
    let ml_cdf = cdf_at(&GenExtreme, &r.ml_params, &y);
    let cp_cdf = cdf_at(&GenExtreme, &r.cp_params, &y);
    let bs_cdf: Robj = match nboot {
        Some(nboot) => doubles(gev_bootstrap(&req.y, &req.x, &[], nboot).bs_cdf).into(),
        None => BOOT_NOT_SELECTED.into(),
    };
    Ok(p_cp_list(
        &r,
        ml_cdf,
        cp_cdf,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("bs_cdf", bs_cdf),
        ],
    ))
}

/// GEV CP random deviates (reference `rgev_cp`).
#[extendr]
fn rgev_cp(n: Robj, x: Robj, rust: Robj, boot: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let boot = logical_flag(&boot);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let bs_deviates: Robj = if boot {
        doubles(gev_bootstrap(&req.y, &[], &[], n).bs_deviates).into()
    } else {
        BOOT_NOT_SELECTED.into()
    };
    Ok(r_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![("bs_deviates", bs_deviates)],
    ))
}

/// GEV posterior theta samples (reference `tgev_cp`; RUST — Phase 2).
#[extendr]
fn tgev_cp(method: Robj, n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    // Phase R3: `method = "boot"` returns bootstrap refits instead of RUST draws.
    if method.as_str() == Some("boot") {
        return Ok(t_cp_list(gev_bootstrap(&x, &[], &[], n).theta_samples));
    }
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- GEV + predictor (`gev_p1`) --------------------------------------------

/// GEV-with-predictor CP quantiles (reference `qgev_p1_cp`).
///
/// W14: the reference `gev_p1` CP uses the DMGS CRHP/flat path with the
/// `revert2ml` guard and the quantile-derived CP density, exactly like
/// `qgev_cp`. The predictor is centered by its mean and the prediction point is
/// resolved via `maket0`.
#[extendr]
fn qgev_p1_cp(
    x: Robj,
    t: Robj,
    t0: Robj,
    n0: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let raw_fit = predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01);
    let raw_fit = apply_fit_diagnostics(raw_fit, &model, &req, diagnostics);
    let shape = raw_fit.ml_params.get(3).copied().unwrap_or(0.0);
    let revert2ml = model.revert2ml(shape);
    let loc0 = model.location_prediction(raw_fit.ml_params[0], raw_fit.ml_params[1]);
    let ml_max = model.ml_max(loc0, raw_fit.ml_params[2], shape);
    let (_centered_predictedparameter, adjustedx) = gev_p1_predictordata(&model, &req.y, &raw_fit.ml_params);
    let r = decenter_fit(&raw_fit, mean_t);
    // Reference quirk: `predictedparameter` is first formed in the centered
    // parameterization and then shifted again during decentering, leaving
    // `a_decentered + b*(t - mean(t))`.
    let predictedparameter: Vec<f64> = model
        .t
        .iter()
        .enumerate()
        .map(|(i, _)| r.ml_params[0] + r.ml_params[1] * model.centered(i))
        .collect();
    Ok(q_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("predictedparameter", doubles(predictedparameter).into()),
            ("adjustedx", doubles(adjustedx).into()),
            ("ml_max", ml_max.into()),
            ("revert2ml", revert2ml.into()),
            ("ml_pdf", doubles(r.ml_pdf.clone()).into()),
            ("cp_pdf", doubles(r.cp_pdf.clone()).into()),
            ("pw_params", PWM_NOT_SELECTED.into()),
            ("pw_quantiles", PWM_NOT_SELECTED.into()),
            ("custom_quantiles", EXTRAMODELS_NOT_SELECTED.into()),
            ("custom_mean", f64::NAN.into()),
            ("bs_quantiles", BOOT_NOT_SELECTED.into()),
        ],
    ))
}

/// GEV-with-predictor CP densities (reference `dgev_p1_cp`).
#[extendr]
fn dgev_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(y, x, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let revert2ml = model.revert2ml(shape);
    Ok(d_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("bs_pdf", BOOT_NOT_SELECTED.into()),
        ],
    ))
}

/// GEV-with-predictor CP CDFs (reference `pgev_p1_cp`).
#[extendr]
fn pgev_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(y.clone(), x, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let revert2ml = model.revert2ml(shape);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(
        &r,
        ml_cdf,
        cp_cdf,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("bs_cdf", BOOT_NOT_SELECTED.into()),
        ],
    ))
}

/// GEV-with-predictor CP random deviates (reference `rgev_p1_cp`).
#[extendr]
fn rgev_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?;
    let t0 = opt_scalar(&t0, "t0")?;
    let n0 = opt_scalar(&n0, "n0")?;
    let t = t.unwrap_or_default();
    let t0 = maket0(&t, t0, n0);
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    Ok(r_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![("bs_deviates", BOOT_NOT_SELECTED.into())],
    ))
}

/// GEV-with-predictor posterior theta samples (reference `tgev_p1_cp`; RUST — Phase 2).
#[extendr]
fn tgev_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let model = GenExtremeP1::new(t, 0.0, 1.0);
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- GEV + two predictors (`gev_p12`) --------------------------------------

/// GEV-with-two-predictors CP quantiles (reference `qgev_p12_cp`).
///
/// Phase 6 (Issue 6): the reference `gev_p12` CP uses the DMGS CRHP/flat path
/// with the `revert2ml` guard and the quantile-derived CP density, exactly like
/// `qgev_p1_cp`. The predictors are centered by their means and the prediction
/// points are resolved via `maket0`.
#[extendr]
fn qgev_p12_cp(
    x: Robj,
    t1: Robj,
    t2: Robj,
    t01: Robj,
    t02: Robj,
    n01: Robj,
    n02: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?;
    let t2 = opt_real_vec(&t2, "t2")?;
    let t01 = opt_scalar(&t01, "t01")?;
    let t02 = opt_scalar(&t02, "t02")?;
    let n01 = opt_scalar(&n01, "n01")?;
    let n02 = opt_scalar(&n02, "n02")?;
    let p = real_vec(&p, "p")?;
    let t1 = t1.unwrap_or_default();
    let t2 = t2.unwrap_or_default();
    let t01 = maket0(&t1, t01, n01);
    let t02 = maket0(&t2, t02, n02);
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let raw_fit = predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01);
    let raw_fit = apply_fit_diagnostics(raw_fit, &model, &req, diagnostics);
    let shape = raw_fit.ml_params.get(4).copied().unwrap_or(0.0);
    let revert2ml = model.revert2ml(shape);
    let loc0 = model.location_prediction(raw_fit.ml_params[0], raw_fit.ml_params[1]);
    let sigma0 = model.scale_prediction(raw_fit.ml_params[2], raw_fit.ml_params[3]);
    let ml_max = model.ml_max(loc0, sigma0, shape);
    let (_centered_predictedparameter, adjustedx) = gev_p12_predictordata(&model, &req.y, &raw_fit.ml_params);
    let r = decenter_fit_p12(&raw_fit, mean_t1, mean_t2);
    // Same reference decentering transform as `gev_p1` (see above).
    let predictedparameter: Vec<f64> = model
        .t1
        .iter()
        .enumerate()
        .map(|(i, _)| r.ml_params[0] + r.ml_params[1] * model.centered1(i))
        .collect();
    Ok(q_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("predictedparameter", doubles(predictedparameter).into()),
            ("adjustedx", doubles(adjustedx).into()),
            ("ml_max", ml_max.into()),
            ("revert2ml", revert2ml.into()),
            ("ml_pdf", doubles(r.ml_pdf.clone()).into()),
            ("cp_pdf", doubles(r.cp_pdf.clone()).into()),
            ("pw_params", PWM_NOT_SELECTED.into()),
            ("pw_quantiles", PWM_NOT_SELECTED.into()),
            ("custom_quantiles", EXTRAMODELS_NOT_SELECTED.into()),
            ("custom_mean", f64::NAN.into()),
            ("bs_quantiles", BOOT_NOT_SELECTED.into()),
        ],
    ))
}

/// GEV-with-two-predictors CP densities (reference `dgev_p12_cp`).
#[extendr]
fn dgev_p12_cp(x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?;
    let t2 = opt_real_vec(&t2, "t2")?;
    let t01 = opt_scalar(&t01, "t01")?;
    let t02 = opt_scalar(&t02, "t02")?;
    let n01 = opt_scalar(&n01, "n01")?;
    let n02 = opt_scalar(&n02, "n02")?;
    let y = real_vec(&y, "y")?;
    let t1 = t1.unwrap_or_default();
    let t2 = t2.unwrap_or_default();
    let t01 = maket0(&t1, t01, n01);
    let t02 = maket0(&t2, t02, n02);
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let mut req = make_request(y, x, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = decenter_fit_p12(
        &predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01),
        mean_t1,
        mean_t2,
    );
    let shape = r.ml_params.get(4).copied().unwrap_or(0.0);
    let revert2ml = model.revert2ml(shape);
    Ok(d_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("bs_pdf", BOOT_NOT_SELECTED.into()),
        ],
    ))
}

/// GEV-with-two-predictors CP CDFs (reference `pgev_p12_cp`).
#[extendr]
fn pgev_p12_cp(x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?;
    let t2 = opt_real_vec(&t2, "t2")?;
    let t01 = opt_scalar(&t01, "t01")?;
    let t02 = opt_scalar(&t02, "t02")?;
    let n01 = opt_scalar(&n01, "n01")?;
    let n02 = opt_scalar(&n02, "n02")?;
    let y = real_vec(&y, "y")?;
    let t1 = t1.unwrap_or_default();
    let t2 = t2.unwrap_or_default();
    let t01 = maket0(&t1, t01, n01);
    let t02 = maket0(&t2, t02, n02);
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let mut req = make_request(y.clone(), x, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = decenter_fit_p12(
        &predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01),
        mean_t1,
        mean_t2,
    );
    let shape = r.ml_params.get(4).copied().unwrap_or(0.0);
    let revert2ml = model.revert2ml(shape);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(
        &r,
        ml_cdf,
        cp_cdf,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("bs_cdf", BOOT_NOT_SELECTED.into()),
        ],
    ))
}

/// GEV-with-two-predictors CP random deviates (reference `rgev_p12_cp`).
#[extendr]
fn rgev_p12_cp(n: Robj, x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?;
    let t2 = opt_real_vec(&t2, "t2")?;
    let t01 = opt_scalar(&t01, "t01")?;
    let t02 = opt_scalar(&t02, "t02")?;
    let n01 = opt_scalar(&n01, "n01")?;
    let n02 = opt_scalar(&n02, "n02")?;
    let t1 = t1.unwrap_or_default();
    let t2 = t2.unwrap_or_default();
    let t01 = maket0(&t1, t01, n01);
    let t02 = maket0(&t2, t02, n02);
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = decenter_fit_p12(
        &predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01),
        mean_t1,
        mean_t2,
    );
    Ok(r_cp_list(
        &r,
        CRHPFLAT_DMGS_CPMETHOD,
        vec![("bs_deviates", BOOT_NOT_SELECTED.into())],
    ))
}

/// GEV-with-two-predictors posterior theta samples (reference `tgev_p12_cp`; RUST — Phase 2).
#[extendr]
fn tgev_p12_cp(n: Robj, x: Robj, t1: Robj, t2: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let model = GenExtremeP12::new(t1, t2, 0.0, 0.0, 1.0, 1.0);
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- GPD (`gpd_k1`) --------------------------------------------------------

/// GPD CP quantiles (reference `qgpd_k1_cp`).
#[extendr]
fn qgpd_k1_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    extramodels: Robj,
    customprior: Robj,
    means: Robj,
) -> Result<List> {
    let extramodels = logical_flag(&extramodels);
    let customprior = opt_scalar(&customprior, "customprior")?.unwrap_or(0.0);
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    // Phase 2 (Issue 2): seed the GPD scale from `setics` (the data's own sd)
    // instead of the hard-coded 1.0, so dollar-scale data fits without NaN.
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    let r = apply_fit_diagnostics(r, &GenPareto, &req, diagnostics);
    let shape = r.ml_params.get(1).copied().unwrap_or(0.0);
    let revert2ml = GenPareto.revert2ml(shape);
    let (lp_quantiles, lp2_quantiles, dpi_quantiles): (Robj, Robj, Robj) = if extramodels {
        let extra = gpd_extra_models(&GenPareto, &r.ml_params, &req.y, &req.p, customprior);
        (
            doubles(extra.lp_quantiles).into(),
            doubles(extra.lp2_quantiles).into(),
            doubles(extra.dpi_quantiles).into(),
        )
    } else {
        (
            EXTRAMODELS_NOT_SELECTED.into(),
            EXTRAMODELS_NOT_SELECTED.into(),
            EXTRAMODELS_NOT_SELECTED.into(),
        )
    };
    Ok(q_cp_list_means(
        &r,
        ADHOC_DMGS_CPMETHOD,
        vec![
            ("revert2ml", revert2ml.into()),
            ("ml_pdf", doubles(r.ml_pdf.clone()).into()),
            ("cp_pdf", doubles(r.cp_pdf.clone()).into()),
            ("rh_flat_quantiles", doubles(r.cp_quantiles.clone()).into()),
            ("lp_quantiles", lp_quantiles),
            ("lp2_quantiles", lp2_quantiles),
            ("dpi_quantiles", dpi_quantiles),
            ("rh_flat_pdf", doubles(r.cp_pdf.clone()).into()),
            ("rh_flat_mean", f64::NAN.into()),
        ],
        logical_flag(&means),
    ))
}

/// GPD CP densities (reference `dgpd_k1_cp`).
#[extendr]
fn dgpd_k1_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    Ok(d_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// GPD CP CDFs (reference `pgpd_k1_cp`).
#[extendr]
fn pgpd_k1_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    let ml_cdf = cdf_at(&GenPareto, &r.ml_params, &y);
    let cp_cdf = cdf_at(&GenPareto, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// GPD CP random deviates (reference `rgpd_k1_cp`).
#[extendr]
fn rgpd_k1_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    Ok(r_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// GPD posterior theta samples (reference `tgpd_k1_cp`; RUST — Phase 2).
#[extendr]
fn tgpd_k1_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_gpd(GenPareto, &req, &[1.0, 0.0]);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- Gumbel (`gumbel`) -----------------------------------------------------

/// Gumbel CP quantiles (reference `qgumbel_cp`).
#[extendr]
fn qgumbel_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    means: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    let r = apply_fit_diagnostics(r, &Gumbel, &req, diagnostics);
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// Gumbel CP densities (reference `dgumbel_cp`).
#[extendr]
fn dgumbel_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// Gumbel CP CDFs (reference `pgumbel_cp`).
#[extendr]
fn pgumbel_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    let ml_cdf = cdf_at(&Gumbel, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Gumbel, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// Gumbel CP random deviates (reference `rgumbel_cp`).
#[extendr]
fn rgumbel_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// Gumbel posterior theta samples (reference `tgumbel_cp`; RUST — Phase 2).
#[extendr]
fn tgumbel_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- Log-normal (`lnorm`) --------------------------------------------------

/// Log-normal CP quantiles (reference `qlnorm_cp`).
#[extendr]
fn qlnorm_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    means: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    let r = apply_fit_diagnostics(r, &LogNormal, &req, diagnostics);
    Ok(q_cp_list_means(&r, ANALYTIC_CPMETHOD, vec![], logical_flag(&means)))
}

/// Log-normal CP densities (reference `dlnorm_cp`).
#[extendr]
fn dlnorm_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    Ok(d_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// Log-normal CP CDFs (reference `plnorm_cp`).
#[extendr]
fn plnorm_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    let ml_cdf = cdf_at(&LogNormal, &r.ml_params, &y);
    let cp_cdf = cdf_at(&LogNormal, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD, vec![]))
}

/// Log-normal CP random deviates (reference `rlnorm_cp`).
#[extendr]
fn rlnorm_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    Ok(r_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// Log-normal posterior theta samples (reference `tlnorm_cp`; RUST — Phase 2).
#[extendr]
fn tlnorm_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- Weibull (`weibull`) ---------------------------------------------------

/// Weibull CP quantiles (reference `qweibull_cp`).
#[extendr]
fn qweibull_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    means: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    let r = apply_fit_diagnostics(r, &Weibull, &req, diagnostics);
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// Weibull CP densities (reference `dweibull_cp`).
#[extendr]
fn dweibull_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// Weibull CP CDFs (reference `pweibull_cp`).
#[extendr]
fn pweibull_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    let ml_cdf = cdf_at(&Weibull, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Weibull, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// Weibull CP random deviates (reference `rweibull_cp`).
#[extendr]
fn rweibull_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// Weibull posterior theta samples (reference `tweibull_cp`; RUST — Phase 2).
#[extendr]
fn tweibull_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- Gamma (`gamma`) -------------------------------------------------------

/// Gamma CP quantiles (reference `qgamma_cp`).
#[extendr]
fn qgamma_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    means: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    let r = apply_gamma_diagnostics(r, &req, diagnostics);
    Ok(q_cp_list_means(&r, ADHOC_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// Gamma CP densities (reference `dgamma_cp`).
#[extendr]
fn dgamma_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    Ok(d_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// Gamma CP CDFs (reference `pgamma_cp`).
#[extendr]
fn pgamma_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    let ml_cdf = cdf_at(&Gamma, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Gamma, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// Gamma CP random deviates (reference `rgamma_cp`).
#[extendr]
fn rgamma_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    Ok(r_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// Gamma posterior theta samples (reference `tgamma_cp`; RUST — Phase 2).
#[extendr]
fn tgamma_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- Exponential (`exp`) ---------------------------------------------------

/// Exponential CP quantiles (reference `qexp_cp`).
#[extendr]
fn qexp_cp(
    x: Robj,
    p: Robj,
    waicscores: Robj,
    logscores: Robj,
    rust: Robj,
    nrust: Robj,
    means: Robj,
) -> Result<List> {
    let waicscores = logical_flag(&waicscores);
    let logscores = logical_flag(&logscores);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    let r = apply_fit_diagnostics(r, &Exponential, &req, diagnostics);
    Ok(q_cp_list_means(&r, ANALYTIC_CPMETHOD, vec![], logical_flag(&means)))
}

/// Exponential CP densities (reference `dexp_cp`).
#[extendr]
fn dexp_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    Ok(d_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// Exponential CP CDFs (reference `pexp_cp`).
#[extendr]
fn pexp_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    let ml_cdf = cdf_at(&Exponential, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Exponential, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD, vec![]))
}

/// Exponential CP random deviates (reference `rexp_cp`).
#[extendr]
fn rexp_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    Ok(r_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// Exponential posterior theta samples (reference `texp_cp`; RUST — Phase 2).
#[extendr]
fn texp_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// ---------------------------------------------------------------------------
// R2 generated wrappers.
// ---------------------------------------------------------------------------

// --- R2 `cauchy` -----------------------------------------------------------

/// `cauchy` CP quantiles.
#[extendr]
fn qcauchy_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, means: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Cauchy;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `cauchy` CP densities.
#[extendr]
fn dcauchy_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Cauchy;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy` CP CDFs.
#[extendr]
fn pcauchy_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Cauchy;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy` CP random deviates.
#[extendr]
fn rcauchy_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = Cauchy;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy` posterior theta samples.
#[extendr]
fn tcauchy_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = Cauchy;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `logis` -----------------------------------------------------------

/// `logis` CP quantiles.
#[extendr]
fn qlogis_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, means: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Logistic;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let mut r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // Reference convention: both means are the fitted location.
    r.cp_mean = r.ml_mean;
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `logis` CP densities.
#[extendr]
fn dlogis_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Logistic;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis` CP CDFs.
#[extendr]
fn plogis_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Logistic;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis` CP random deviates.
#[extendr]
fn rlogis_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = Logistic;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis` posterior theta samples.
#[extendr]
fn tlogis_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = Logistic;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `frechet_k1` -----------------------------------------------------------

/// `frechet_k1` CP quantiles.
#[extendr]
fn qfrechet_k1_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kloc: Robj, means: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = FrechetK1::new(kloc);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let mut r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // Reference convention: the CP predictive mean is reported as infinite.
    r.cp_mean = f64::INFINITY;
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `frechet_k1` CP densities.
#[extendr]
fn dfrechet_k1_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = FrechetK1::new(kloc);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `frechet_k1` CP CDFs.
#[extendr]
fn pfrechet_k1_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = FrechetK1::new(kloc);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `frechet_k1` CP random deviates.
#[extendr]
fn rfrechet_k1_cp(n: Robj, x: Robj, rust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = FrechetK1::new(kloc);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `frechet_k1` posterior theta samples.
#[extendr]
fn tfrechet_k1_cp(n: Robj, x: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = FrechetK1::new(kloc);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `halfnorm` -----------------------------------------------------------

/// `halfnorm` CP quantiles.
#[extendr]
fn qhalfnorm_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, means: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = HalfNormal;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `halfnorm` CP densities.
#[extendr]
fn dhalfnorm_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = HalfNormal;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `halfnorm` CP CDFs.
#[extendr]
fn phalfnorm_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = HalfNormal;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `halfnorm` CP random deviates.
#[extendr]
fn rhalfnorm_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = HalfNormal;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `halfnorm` posterior theta samples.
#[extendr]
fn thalfnorm_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = HalfNormal;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `unif` -----------------------------------------------------------

/// `unif` CP quantiles.
#[extendr]
fn qunif_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = Uniform;
    let r = predict_uniform(&req);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// `unif` CP densities.
#[extendr]
fn dunif_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_uniform(&req);
    Ok(d_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// `unif` CP CDFs.
#[extendr]
fn punif_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let r = predict_uniform(&req);
    let (ml_cdf, cp_cdf) = uniform_analytic_cdfs(&req.y, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD, vec![]))
}

/// `unif` CP random deviates.
#[extendr]
fn runif_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let r = predict_uniform(&req);
    Ok(r_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// `unif` posterior theta samples.
#[extendr]
fn tunif_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = Uniform;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `pareto_k2` -----------------------------------------------------------

/// `pareto_k2` CP quantiles.
#[extendr]
fn qpareto_k2_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kscale: Robj, means: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ParetoK2::new(kscale);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let mut r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // Reference convention: the CP predictive mean is reported as infinite.
    r.cp_mean = f64::INFINITY;
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `pareto_k2` CP densities.
#[extendr]
fn dpareto_k2_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ParetoK2::new(kscale);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `pareto_k2` CP CDFs.
#[extendr]
fn ppareto_k2_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ParetoK2::new(kscale);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `pareto_k2` CP random deviates.
#[extendr]
fn rpareto_k2_cp(n: Robj, x: Robj, rust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = ParetoK2::new(kscale);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `pareto_k2` posterior theta samples.
#[extendr]
fn tpareto_k2_cp(n: Robj, x: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = ParetoK2::new(kscale);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `gnorm_k3` -----------------------------------------------------------

/// `gnorm_k3` CP quantiles.
#[extendr]
fn qgnorm_k3_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kbeta: Robj, means: Robj) -> Result<List> {
    let kbeta = opt_scalar(&kbeta, "kbeta")?.unwrap_or(4.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GnormK3::new(kbeta);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let mut r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // Reference convention: both means are the fitted location.
    r.cp_mean = r.ml_mean;
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `gnorm_k3` CP densities.
#[extendr]
fn dgnorm_k3_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kbeta: Robj) -> Result<List> {
    let kbeta = opt_scalar(&kbeta, "kbeta")?.unwrap_or(4.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GnormK3::new(kbeta);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gnorm_k3` CP CDFs.
#[extendr]
fn pgnorm_k3_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kbeta: Robj) -> Result<List> {
    let kbeta = opt_scalar(&kbeta, "kbeta")?.unwrap_or(4.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GnormK3::new(kbeta);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gnorm_k3` CP random deviates.
#[extendr]
fn rgnorm_k3_cp(n: Robj, x: Robj, rust: Robj, kbeta: Robj) -> Result<List> {
    let kbeta = opt_scalar(&kbeta, "kbeta")?.unwrap_or(4.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = GnormK3::new(kbeta);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gnorm_k3` posterior theta samples.
#[extendr]
fn tgnorm_k3_cp(n: Robj, x: Robj, kbeta: Robj) -> Result<List> {
    let kbeta = opt_scalar(&kbeta, "kbeta")?.unwrap_or(4.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = GnormK3::new(kbeta);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `lst_k3` -----------------------------------------------------------

/// `lst_k3` CP quantiles.
#[extendr]
fn qlst_k3_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kdf: Robj, means: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(5.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LstK3::new(kdf);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let mut r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // Reference convention: both means are the fitted location.
    r.cp_mean = r.ml_mean;
    Ok(q_cp_list_means(&r, RHP_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `lst_k3` CP densities.
#[extendr]
fn dlst_k3_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(5.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LstK3::new(kdf);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_k3` CP CDFs.
#[extendr]
fn plst_k3_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(5.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LstK3::new(kdf);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_k3` CP random deviates.
#[extendr]
fn rlst_k3_cp(n: Robj, x: Robj, rust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(5.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = LstK3::new(kdf);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_k3` posterior theta samples.
#[extendr]
fn tlst_k3_cp(n: Robj, x: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(5.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = LstK3::new(kdf);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `gev_k3` -----------------------------------------------------------

/// `gev_k3` CP quantiles.
#[extendr]
fn qgev_k3_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GevK3::new(kshape);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![("revert2ml", model.revert2ml().into())]))
}

/// `gev_k3` CP densities.
#[extendr]
fn dgev_k3_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GevK3::new(kshape);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![("revert2ml", model.revert2ml().into())]))
}

/// `gev_k3` CP CDFs.
#[extendr]
fn pgev_k3_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GevK3::new(kshape);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![("revert2ml", model.revert2ml().into())]))
}

/// `gev_k3` CP random deviates.
#[extendr]
fn rgev_k3_cp(n: Robj, x: Robj, rust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = GevK3::new(kshape);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![("revert2ml", model.revert2ml().into())]))
}

/// `gev_k3` posterior theta samples.
#[extendr]
fn tgev_k3_cp(n: Robj, x: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = GevK3::new(kshape);
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `invgamma` -----------------------------------------------------------

/// `invgamma` CP quantiles.
#[extendr]
fn qinvgamma_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, means: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = InvGamma;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgamma(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list_means(&r, ADHOC_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `invgamma` CP densities.
#[extendr]
fn dinvgamma_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = InvGamma;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgamma(model, &req, &init);
    Ok(d_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// `invgamma` CP CDFs.
#[extendr]
fn pinvgamma_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = InvGamma;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgamma(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// `invgamma` CP random deviates.
#[extendr]
fn rinvgamma_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = InvGamma;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgamma(model, &req, &init);
    Ok(r_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// `invgamma` posterior theta samples.
#[extendr]
fn tinvgamma_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = InvGamma;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgamma(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `invgauss` -----------------------------------------------------------

/// `invgauss` CP quantiles.
#[extendr]
fn qinvgauss_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, means: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = InvGauss;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgauss(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list_means(&r, ADHOC_DMGS_CPMETHOD, vec![], logical_flag(&means)))
}

/// `invgauss` CP densities.
#[extendr]
fn dinvgauss_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = InvGauss;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgauss(model, &req, &init);
    Ok(d_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// `invgauss` CP CDFs.
#[extendr]
fn pinvgauss_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = InvGauss;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgauss(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// `invgauss` CP random deviates.
#[extendr]
fn rinvgauss_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = InvGauss;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgauss(model, &req, &init);
    Ok(r_cp_list(&r, ADHOC_DMGS_CPMETHOD, vec![]))
}

/// `invgauss` posterior theta samples.
#[extendr]
fn tinvgauss_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = InvGauss;
    let init = model.setics(&req.y, &[]);
    let r = predict_invgauss(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `norm_dmgs` -----------------------------------------------------------

/// Experimental reference-parity/testing `norm_dmgs` CP quantiles.
#[extendr]
fn qnorm_dmgs_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = NormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `norm_dmgs` CP densities.
#[extendr]
fn dnorm_dmgs_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = NormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `norm_dmgs` CP CDFs.
#[extendr]
fn pnorm_dmgs_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = NormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `norm_dmgs` CP random deviates.
#[extendr]
fn rnorm_dmgs_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    // Deliberate port-wide deviation: return a deterministic stratified grid,
    // not the reference's random `runif(n)` deviates.
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = NormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `norm_dmgs` posterior theta samples.
#[extendr]
fn tnorm_dmgs_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = NormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `lnorm_dmgs` -----------------------------------------------------------

/// Experimental reference-parity/testing `lnorm_dmgs` CP quantiles.
#[extendr]
fn qlnorm_dmgs_cp(x: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LnormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lnorm_dmgs` CP densities.
#[extendr]
fn dlnorm_dmgs_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y, vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LnormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lnorm_dmgs` CP CDFs.
#[extendr]
fn plnorm_dmgs_cp(x: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LnormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lnorm_dmgs` CP random deviates.
#[extendr]
fn rlnorm_dmgs_cp(n: Robj, x: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    // Deliberate port-wide deviation: return a deterministic stratified grid,
    // not the reference's random `runif(n)` deviates.
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = LnormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lnorm_dmgs` posterior theta samples.
#[extendr]
fn tlnorm_dmgs_cp(n: Robj, x: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = LnormDmgs;
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `exp_p1` -----------------------------------------------------------

/// `exp_p1` CP quantiles.
#[extendr]
fn qexp_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ExpP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `exp_p1` CP densities.
#[extendr]
fn dexp_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ExpP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `exp_p1` CP CDFs.
#[extendr]
fn pexp_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ExpP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `exp_p1` CP random deviates.
#[extendr]
fn rexp_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = ExpP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `exp_p1` posterior theta samples.
#[extendr]
fn texp_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = ExpP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `pareto_p1k2` -----------------------------------------------------------

/// `pareto_p1k2` CP quantiles.
#[extendr]
fn qpareto_p1k2_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ParetoP1K2::new(t, t0, n0v, kscale);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `pareto_p1k2` CP densities.
#[extendr]
fn dpareto_p1k2_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ParetoP1K2::new(t, t0, n0v, kscale);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `pareto_p1k2` CP CDFs.
#[extendr]
fn ppareto_p1k2_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = ParetoP1K2::new(t, t0, n0v, kscale);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `pareto_p1k2` CP random deviates.
#[extendr]
fn rpareto_p1k2_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = ParetoP1K2::new(t, t0, n0v, kscale);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `pareto_p1k2` posterior theta samples.
#[extendr]
fn tpareto_p1k2_cp(n: Robj, x: Robj, t: Robj, kscale: Robj) -> Result<List> {
    let kscale = opt_scalar(&kscale, "kscale")?.unwrap_or(1.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = ParetoP1K2::new(t, t0, n0v, kscale);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `lnorm_p1` -----------------------------------------------------------

/// `lnorm_p1` CP quantiles.
#[extendr]
fn qlnorm_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LnormP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let r = predict_lnorm_p1(&model, &req);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// `lnorm_p1` CP densities.
#[extendr]
fn dlnorm_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LnormP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let _ = init;
    let r = predict_lnorm_p1(&model, &req);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// `lnorm_p1` CP CDFs.
#[extendr]
fn plnorm_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LnormP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let _ = init;
    let r = predict_lnorm_p1(&model, &req);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = lnorm_p1_analytic_cp_cdf(&model, &r.ml_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD, vec![]))
}

/// `lnorm_p1` CP random deviates.
#[extendr]
fn rlnorm_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = LnormP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let _ = init;
    let r = predict_lnorm_p1(&model, &req);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, ANALYTIC_CPMETHOD, vec![]))
}

/// `lnorm_p1` posterior theta samples.
#[extendr]
fn tlnorm_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = LnormP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let _ = init;
    let r = predict_lnorm_p1(&model, &req);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `logis_p1` -----------------------------------------------------------

/// `logis_p1` CP quantiles.
#[extendr]
fn qlogis_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LogisP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis_p1` CP densities.
#[extendr]
fn dlogis_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LogisP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis_p1` CP CDFs.
#[extendr]
fn plogis_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LogisP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis_p1` CP random deviates.
#[extendr]
fn rlogis_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = LogisP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `logis_p1` posterior theta samples.
#[extendr]
fn tlogis_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = LogisP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `cauchy_p1` -----------------------------------------------------------

/// `cauchy_p1` CP quantiles.
#[extendr]
fn qcauchy_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = CauchyP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy_p1` CP densities.
#[extendr]
fn dcauchy_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = CauchyP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy_p1` CP CDFs.
#[extendr]
fn pcauchy_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = CauchyP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy_p1` CP random deviates.
#[extendr]
fn rcauchy_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = CauchyP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `cauchy_p1` posterior theta samples.
#[extendr]
fn tcauchy_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = CauchyP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `gumbel_p1` -----------------------------------------------------------

/// `gumbel_p1` CP quantiles.
#[extendr]
fn qgumbel_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GumbelP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gumbel_p1` CP densities.
#[extendr]
fn dgumbel_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GumbelP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gumbel_p1` CP CDFs.
#[extendr]
fn pgumbel_p1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GumbelP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gumbel_p1` CP random deviates.
#[extendr]
fn rgumbel_p1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = GumbelP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `gumbel_p1` posterior theta samples.
#[extendr]
fn tgumbel_p1_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = GumbelP1::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `frechet_p2k1` -----------------------------------------------------------

/// `frechet_p2k1` CP quantiles.
#[extendr]
fn qfrechet_p2k1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = FrechetP2K1::new(t, t0, n0v, kloc);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `frechet_p2k1` CP densities.
#[extendr]
fn dfrechet_p2k1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = FrechetP2K1::new(t, t0, n0v, kloc);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `frechet_p2k1` CP CDFs.
#[extendr]
fn pfrechet_p2k1_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = FrechetP2K1::new(t, t0, n0v, kloc);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `frechet_p2k1` CP random deviates.
#[extendr]
fn rfrechet_p2k1_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = FrechetP2K1::new(t, t0, n0v, kloc);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `frechet_p2k1` posterior theta samples.
#[extendr]
fn tfrechet_p2k1_cp(n: Robj, x: Robj, t: Robj, kloc: Robj) -> Result<List> {
    let kloc = opt_scalar(&kloc, "kloc")?.unwrap_or(0.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = FrechetP2K1::new(t, t0, n0v, kloc);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `weibull_p2` -----------------------------------------------------------

/// `weibull_p2` CP quantiles.
#[extendr]
fn qweibull_p2_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = WeibullP2::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `weibull_p2` CP densities.
#[extendr]
fn dweibull_p2_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = WeibullP2::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `weibull_p2` CP CDFs.
#[extendr]
fn pweibull_p2_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = WeibullP2::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `weibull_p2` CP random deviates.
#[extendr]
fn rweibull_p2_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = WeibullP2::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `weibull_p2` posterior theta samples.
#[extendr]
fn tweibull_p2_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = WeibullP2::new(t, t0, n0v);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `gev_p1k3` -----------------------------------------------------------

/// `gev_p1k3` CP quantiles.
#[extendr]
fn qgev_p1k3_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GevP1K3::new(t, t0, n0v, kshape);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `gev_p1k3` CP densities.
#[extendr]
fn dgev_p1k3_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GevP1K3::new(t, t0, n0v, kshape);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `gev_p1k3` CP CDFs.
#[extendr]
fn pgev_p1k3_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GevP1K3::new(t, t0, n0v, kshape);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `gev_p1k3` CP random deviates.
#[extendr]
fn rgev_p1k3_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = GevP1K3::new(t, t0, n0v, kshape);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}

/// `gev_p1k3` posterior theta samples.
#[extendr]
fn tgev_p1k3_cp(n: Robj, x: Robj, t: Robj, kshape: Robj) -> Result<List> {
    let kshape = opt_scalar(&kshape, "kshape")?.unwrap_or(0.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = GevP1K3::new(t, t0, n0v, kshape);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `lst_p1k3` -----------------------------------------------------------

/// `lst_p1k3` CP quantiles.
#[extendr]
fn qlst_p1k3_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(10.0);
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let p = real_vec(&p, "p")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LstP1K3::new(t, t0, n0v, kdf);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let r = decenter_fit(&r, mean_t);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_p1k3` CP densities.
#[extendr]
fn dlst_p1k3_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(10.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LstP1K3::new(t, t0, n0v, kdf);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_p1k3` CP CDFs.
#[extendr]
fn plst_p1k3_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(10.0);
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let y = real_vec(&y, "y")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = LstP1K3::new(t, t0, n0v, kdf);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit(&r, mean_t);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_p1k3` CP random deviates.
#[extendr]
fn rlst_p1k3_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(10.0);
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0i = opt_scalar(&t0, "t0")?;
    let n0i = opt_scalar(&n0, "n0")?;
    let t0 = maket0(&t, t0i, n0i);
    let n0v = n0i.unwrap_or(1.0);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = LstP1K3::new(t, t0, n0v, kdf);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}

/// `lst_p1k3` posterior theta samples.
#[extendr]
fn tlst_p1k3_cp(n: Robj, x: Robj, t: Robj, kdf: Robj) -> Result<List> {
    let kdf = opt_scalar(&kdf, "kdf")?.unwrap_or(10.0);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = opt_real_vec(&t, "t")?.unwrap_or_default();
    let t0 = 0.0;
    let n0v = 1.0;
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = LstP1K3::new(t, t0, n0v, kdf);
    let mean_t = model.mean_t();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let r = decenter_fit(&r, mean_t);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}


// --- R2 `norm_p12` -----------------------------------------------------------
#[extendr]
fn qnorm_p12_cp(x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj, extramodels: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = NormalP12::new(t1, t2, t01, t02, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // Phase R3: Laplace's method (flat prior, zero third derivatives), evaluated
    // at the centered ML estimate.
    let lp_quantiles: Robj = if logical_flag(&extramodels) {
        doubles(dmgs_quantiles_with_prior(&model, &r.ml_params, &req.y, &req.p, &[0.0; 4], ThirdDerivatives::Zero)).into()
    } else {
        EXTRAMODELS_NOT_SELECTED.into()
    };
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    Ok(q_cp_list(&r, RHP_DMGS_CPMETHOD, vec![("lp_quantiles", lp_quantiles)]))
}
#[extendr]
fn dnorm_p12_cp(x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, y: Robj, rust: Robj, nrust: Robj, boot: Robj, nboot: Robj) -> Result<List> {
    let nboot = boot_request(&boot, &nboot, 10.0)?;
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let bs_pdf: Robj = match nboot {
        Some(nboot) => {
            let th = norm_p12_bootstrap(&x, &t1, &t2, nboot, DEFAULT_BOOT_SEED);
            doubles(norm_p12_bootstrap_predict(&th, t01, t02, &y).0).into()
        }
        None => BOOT_NOT_SELECTED.into(),
    };
    let model = NormalP12::new(t1, t2, t01, t02, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    Ok(d_cp_list(&r, RHP_DMGS_CPMETHOD, vec![("bs_pdf", bs_pdf)]))
}
#[extendr]
fn pnorm_p12_cp(x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, y: Robj, rust: Robj, nrust: Robj, boot: Robj, nboot: Robj) -> Result<List> {
    let nboot = boot_request(&boot, &nboot, 10.0)?;
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let bs_cdf: Robj = match nboot {
        Some(nboot) => {
            let th = norm_p12_bootstrap(&x, &t1, &t2, nboot, DEFAULT_BOOT_SEED);
            doubles(norm_p12_bootstrap_predict(&th, t01, t02, &y).1).into()
        }
        None => BOOT_NOT_SELECTED.into(),
    };
    let model = NormalP12::new(t1, t2, t01, t02, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD, vec![("bs_cdf", bs_cdf)]))
}
#[extendr]
fn rnorm_p12_cp(n: Robj, x: Robj, t1: Robj, t2: Robj, t01: Robj, t02: Robj, n01: Robj, n02: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = NormalP12::new(t1, t2, t01, t02, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    Ok(r_cp_list(&r, RHP_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn tnorm_p12_cp(n: Robj, x: Robj, t1: Robj, t2: Robj, method: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    // Phase R3: `method = "boot"` returns paired-bootstrap refits.
    if method.as_str() == Some("boot") {
        return Ok(t_cp_list(norm_p12_bootstrap(&x, &t1, &t2, n, DEFAULT_BOOT_SEED)));
    }
    let t01 = 0.0;
    let t02 = 0.0;
    let n01v = Some(1.0);
    let n02v = Some(1.0);
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = NormalP12::new(t1, t2, t01, t02, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// --- R2 `gev_p123` -----------------------------------------------------------
#[extendr]
fn qgev_p123_cp(x: Robj, t1: Robj, t2: Robj, t3: Robj, t01: Robj, t02: Robj, t03: Robj, n01: Robj, n02: Robj, n03: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let t3 = opt_real_vec(&t3, "t3")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let n03v = opt_scalar(&n03, "n03")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let t03 = maket0(&t3, opt_scalar(&t03, "t03")?, n03v);
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GenExtremeP123::new(t1, t2, t3, t01, t02, t03, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0), n03v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p123(&model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    // The reference `qgev_p123_cp` decenters only location and log-scale in
    // the returned `ml_params`; its shape intercept remains centered.
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn dgev_p123_cp(x: Robj, t1: Robj, t2: Robj, t3: Robj, t01: Robj, t02: Robj, t03: Robj, n01: Robj, n02: Robj, n03: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let t3 = opt_real_vec(&t3, "t3")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let n03v = opt_scalar(&n03, "n03")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let t03 = maket0(&t3, opt_scalar(&t03, "t03")?, n03v);
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GenExtremeP123::new(t1, t2, t3, t01, t02, t03, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0), n03v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p123(&model, &req, &init);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2()), (4, 5, model.mean_t3())]);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn pgev_p123_cp(x: Robj, t1: Robj, t2: Robj, t3: Robj, t01: Robj, t02: Robj, t03: Robj, n01: Robj, n02: Robj, n03: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let t3 = opt_real_vec(&t3, "t3")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let n03v = opt_scalar(&n03, "n03")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let t03 = maket0(&t3, opt_scalar(&t03, "t03")?, n03v);
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GenExtremeP123::new(t1, t2, t3, t01, t02, t03, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0), n03v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p123(&model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2()), (4, 5, model.mean_t3())]);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn rgev_p123_cp(n: Robj, x: Robj, t1: Robj, t2: Robj, t3: Robj, t01: Robj, t02: Robj, t03: Robj, n01: Robj, n02: Robj, n03: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let t3 = opt_real_vec(&t3, "t3")?.unwrap_or_default();
    let n01v = opt_scalar(&n01, "n01")?;
    let n02v = opt_scalar(&n02, "n02")?;
    let n03v = opt_scalar(&n03, "n03")?;
    let t01 = maket0(&t1, opt_scalar(&t01, "t01")?, n01v);
    let t02 = maket0(&t2, opt_scalar(&t02, "t02")?, n02v);
    let t03 = maket0(&t3, opt_scalar(&t03, "t03")?, n03v);
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = GenExtremeP123::new(t1, t2, t3, t01, t02, t03, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0), n03v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p123(&model, &req, &init);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2()), (4, 5, model.mean_t3())]);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn tgev_p123_cp(n: Robj, x: Robj, t1: Robj, t2: Robj, t3: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t1 = opt_real_vec(&t1, "t1")?.unwrap_or_default();
    let t2 = opt_real_vec(&t2, "t2")?.unwrap_or_default();
    let t3 = opt_real_vec(&t3, "t3")?.unwrap_or_default();
    let t01 = 0.0;
    let t02 = 0.0;
    let t03 = 0.0;
    let n01v = Some(1.0);
    let n02v = Some(1.0);
    let n03v = Some(1.0);
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let model = GenExtremeP123::new(t1, t2, t3, t01, t02, t03, n01v.unwrap_or(1.0), n02v.unwrap_or(1.0), n03v.unwrap_or(1.0));
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p123(&model, &req, &init);
    let r = decenter_fit_pairs(&r, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2()), (4, 5, model.mean_t3())]);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}


// --- R2 `gev_p1n` -----------------------------------------------------------
#[extendr]
fn qgev_p1n_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, p: Robj, waicscores: Robj, logscores: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let diagnostics = diagnostics_request(logical_flag(&waicscores), logical_flag(&logscores));
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(100000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = predictor_matrix(&t, "t")?;
    let t0v = opt_real_vec(&t0, "t0")?.unwrap_or_default();
    let n0v_in = opt_real_vec(&n0, "n0")?.unwrap_or_default();
    let mut t0 = Vec::new();
    let mut n0v = Vec::new();
    for (j, col) in t.iter().enumerate() {
        let nv = vec_value(&n0v_in, j);
        t0.push(maket0(col, vec_value(&t0v, j), nv));
        n0v.push(nv.unwrap_or(1.0));
    }
    let p = real_vec(&p, "p")?;
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GenExtremeP1N::new(t, t0, n0v);
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p1n(&model, &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let pairs: Vec<_> = (0..model.nt()).map(|j| (0, j + 1, model.mean_t(j))).collect();
    let r = decenter_fit_pairs(&r, &pairs);
    Ok(q_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn dgev_p1n_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = predictor_matrix(&t, "t")?;
    let t0v = opt_real_vec(&t0, "t0")?.unwrap_or_default();
    let n0v_in = opt_real_vec(&n0, "n0")?.unwrap_or_default();
    let mut t0r = Vec::new(); let mut n0v = Vec::new();
    for (j, col) in t.iter().enumerate() { let nv=vec_value(&n0v_in,j); t0r.push(maket0(col,vec_value(&t0v,j),nv)); n0v.push(nv.unwrap_or(1.0)); }
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GenExtremeP1N::new(t, t0r, n0v);
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p1n(&model, &req, &init);
    let pairs: Vec<_> = (0..model.nt()).map(|j| (0, j + 1, model.mean_t(j))).collect();
    let r = decenter_fit_pairs(&r, &pairs);
    Ok(d_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn pgev_p1n_cp(x: Robj, t: Robj, t0: Robj, n0: Robj, y: Robj, rust: Robj, nrust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let nrust = opt_scalar(&nrust, "nrust")?.unwrap_or(1000.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = predictor_matrix(&t, "t")?;
    let t0v = opt_real_vec(&t0, "t0")?.unwrap_or_default();
    let n0v_in = opt_real_vec(&n0, "n0")?.unwrap_or_default();
    let mut t0r = Vec::new(); let mut n0v = Vec::new();
    for (j, col) in t.iter().enumerate() { let nv=vec_value(&n0v_in,j); t0r.push(maket0(col,vec_value(&t0v,j),nv)); n0v.push(nv.unwrap_or(1.0)); }
    let y = real_vec(&y, "y")?;
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None);
    with_ru(&mut req, rust, nrust);
    let model = GenExtremeP1N::new(t, t0r, n0v);
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p1n(&model, &req, &init);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let pairs: Vec<_> = (0..model.nt()).map(|j| (0, j + 1, model.mean_t(j))).collect();
    let r = decenter_fit_pairs(&r, &pairs);
    Ok(p_cp_list(&r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn rgev_p1n_cp(n: Robj, x: Robj, t: Robj, t0: Robj, n0: Robj, rust: Robj) -> Result<List> {
    let rust = logical_flag(&rust);
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = predictor_matrix(&t, "t")?;
    let t0v = opt_real_vec(&t0, "t0")?.unwrap_or_default();
    let n0v_in = opt_real_vec(&n0, "n0")?.unwrap_or_default();
    let mut t0r = Vec::new(); let mut n0v = Vec::new();
    for (j, col) in t.iter().enumerate() { let nv=vec_value(&n0v_in,j); t0r.push(maket0(col,vec_value(&t0v,j),nv)); n0v.push(nv.unwrap_or(1.0)); }
    let p: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let mut req = make_request(x.clone(), x, p, None, None, None);
    with_ru(&mut req, rust, n);
    let model = GenExtremeP1N::new(t, t0r, n0v);
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p1n(&model, &req, &init);
    let pairs: Vec<_> = (0..model.nt()).map(|j| (0, j + 1, model.mean_t(j))).collect();
    let r = decenter_fit_pairs(&r, &pairs);
    Ok(r_cp_list(&r, CRHPFLAT_DMGS_CPMETHOD, vec![]))
}
#[extendr]
fn tgev_p1n_cp(n: Robj, x: Robj, t: Robj) -> Result<List> {
    let n = opt_scalar(&n, "n")?.unwrap_or(1.0).max(1.0) as usize;
    let x = real_vec(&x, "x")?;
    let t = predictor_matrix(&t, "t")?;
    let nt = t.len();
    let model = GenExtremeP1N::new(t, vec![0.0; nt], vec![1.0; nt]);
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None);
    with_ru(&mut req, true, n);
    let init = model.setics(&req.y, &[]);
    let r = predict_gev_p1n(&model, &req, &init);
    let pairs: Vec<_> = (0..model.nt()).map(|j| (0, j + 1, model.mean_t(j))).collect();
    let r = decenter_fit_pairs(&r, &pairs);
    Ok(t_cp_list(r.theta_samples.unwrap_or_default()))
}

// ---------------------------------------------------------------------------
// Registration.
// ---------------------------------------------------------------------------

// Macro to generate the R wrapper registration.
extendr_module! {
    mod fitdistcp;
    fn core_version;
    fn add_vectors;
    fn sum_values;

    // norm
    fn qnorm_cp;
    fn dnorm_cp;
    fn pnorm_cp;
    fn rnorm_cp;
    fn tnorm_cp;

    // norm_p1
    fn qnorm_p1_cp;
    fn dnorm_p1_cp;
    fn pnorm_p1_cp;
    fn rnorm_p1_cp;
    fn tnorm_p1_cp;

    // gev
    fn qgev_cp;
    fn dgev_cp;
    fn pgev_cp;
    fn rgev_cp;
    fn tgev_cp;

    // gev_p1
    fn qgev_p1_cp;
    fn dgev_p1_cp;
    fn pgev_p1_cp;
    fn rgev_p1_cp;
    fn tgev_p1_cp;

    // gev_p12
    fn qgev_p12_cp;
    fn dgev_p12_cp;
    fn pgev_p12_cp;
    fn rgev_p12_cp;
    fn tgev_p12_cp;

    // gpd_k1
    fn qgpd_k1_cp;
    fn dgpd_k1_cp;
    fn pgpd_k1_cp;
    fn rgpd_k1_cp;
    fn tgpd_k1_cp;

    // gumbel
    fn qgumbel_cp;
    fn dgumbel_cp;
    fn pgumbel_cp;
    fn rgumbel_cp;
    fn tgumbel_cp;

    // lnorm
    fn qlnorm_cp;
    fn dlnorm_cp;
    fn plnorm_cp;
    fn rlnorm_cp;
    fn tlnorm_cp;

    // weibull
    fn qweibull_cp;
    fn dweibull_cp;
    fn pweibull_cp;
    fn rweibull_cp;
    fn tweibull_cp;

    // gamma
    fn qgamma_cp;
    fn dgamma_cp;
    fn pgamma_cp;
    fn rgamma_cp;
    fn tgamma_cp;

    // exp
    fn qexp_cp;
    fn dexp_cp;
    fn pexp_cp;
    fn rexp_cp;
    fn texp_cp;

    // R2 generated families
    fn qgev_p1n_cp;
    fn dgev_p1n_cp;
    fn pgev_p1n_cp;
    fn rgev_p1n_cp;
    fn tgev_p1n_cp;
    fn qnorm_p12_cp;
    fn dnorm_p12_cp;
    fn pnorm_p12_cp;
    fn rnorm_p12_cp;
    fn tnorm_p12_cp;
    fn qgev_p123_cp;
    fn dgev_p123_cp;
    fn pgev_p123_cp;
    fn rgev_p123_cp;
    fn tgev_p123_cp;
    fn qcauchy_cp;
    fn dcauchy_cp;
    fn pcauchy_cp;
    fn rcauchy_cp;
    fn tcauchy_cp;
    fn qlogis_cp;
    fn dlogis_cp;
    fn plogis_cp;
    fn rlogis_cp;
    fn tlogis_cp;
    fn qfrechet_k1_cp;
    fn dfrechet_k1_cp;
    fn pfrechet_k1_cp;
    fn rfrechet_k1_cp;
    fn tfrechet_k1_cp;
    fn qhalfnorm_cp;
    fn dhalfnorm_cp;
    fn phalfnorm_cp;
    fn rhalfnorm_cp;
    fn thalfnorm_cp;
    fn qunif_cp;
    fn dunif_cp;
    fn punif_cp;
    fn runif_cp;
    fn tunif_cp;
    fn qpareto_k2_cp;
    fn dpareto_k2_cp;
    fn ppareto_k2_cp;
    fn rpareto_k2_cp;
    fn tpareto_k2_cp;
    fn qgnorm_k3_cp;
    fn dgnorm_k3_cp;
    fn pgnorm_k3_cp;
    fn rgnorm_k3_cp;
    fn tgnorm_k3_cp;
    fn qlst_k3_cp;
    fn dlst_k3_cp;
    fn plst_k3_cp;
    fn rlst_k3_cp;
    fn tlst_k3_cp;
    fn qgev_k3_cp;
    fn dgev_k3_cp;
    fn pgev_k3_cp;
    fn rgev_k3_cp;
    fn tgev_k3_cp;
    fn qinvgamma_cp;
    fn dinvgamma_cp;
    fn pinvgamma_cp;
    fn rinvgamma_cp;
    fn tinvgamma_cp;
    fn qinvgauss_cp;
    fn dinvgauss_cp;
    fn pinvgauss_cp;
    fn rinvgauss_cp;
    fn tinvgauss_cp;
    fn qnorm_dmgs_cp;
    fn dnorm_dmgs_cp;
    fn pnorm_dmgs_cp;
    fn rnorm_dmgs_cp;
    fn tnorm_dmgs_cp;
    fn qlnorm_dmgs_cp;
    fn dlnorm_dmgs_cp;
    fn plnorm_dmgs_cp;
    fn rlnorm_dmgs_cp;
    fn tlnorm_dmgs_cp;
    fn qexp_p1_cp;
    fn dexp_p1_cp;
    fn pexp_p1_cp;
    fn rexp_p1_cp;
    fn texp_p1_cp;
    fn qpareto_p1k2_cp;
    fn dpareto_p1k2_cp;
    fn ppareto_p1k2_cp;
    fn rpareto_p1k2_cp;
    fn tpareto_p1k2_cp;
    fn qlnorm_p1_cp;
    fn dlnorm_p1_cp;
    fn plnorm_p1_cp;
    fn rlnorm_p1_cp;
    fn tlnorm_p1_cp;
    fn qlogis_p1_cp;
    fn dlogis_p1_cp;
    fn plogis_p1_cp;
    fn rlogis_p1_cp;
    fn tlogis_p1_cp;
    fn qcauchy_p1_cp;
    fn dcauchy_p1_cp;
    fn pcauchy_p1_cp;
    fn rcauchy_p1_cp;
    fn tcauchy_p1_cp;
    fn qgumbel_p1_cp;
    fn dgumbel_p1_cp;
    fn pgumbel_p1_cp;
    fn rgumbel_p1_cp;
    fn tgumbel_p1_cp;
    fn qfrechet_p2k1_cp;
    fn dfrechet_p2k1_cp;
    fn pfrechet_p2k1_cp;
    fn rfrechet_p2k1_cp;
    fn tfrechet_p2k1_cp;
    fn qweibull_p2_cp;
    fn dweibull_p2_cp;
    fn pweibull_p2_cp;
    fn rweibull_p2_cp;
    fn tweibull_p2_cp;
    fn qgev_p1k3_cp;
    fn dgev_p1k3_cp;
    fn pgev_p1k3_cp;
    fn rgev_p1k3_cp;
    fn tgev_p1k3_cp;
    fn qlst_p1k3_cp;
    fn dlst_p1k3_cp;
    fn plst_p1k3_cp;
    fn rlst_p1k3_cp;
    fn tlst_p1k3_cp;
}
