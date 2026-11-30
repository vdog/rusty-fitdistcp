#![allow(clippy::too_many_arguments, clippy::unnecessary_literal_unwrap)]
//! `fitdistcp-py` — PyO3 bindings over `fitdistcp-core`.
//!
//! Thin adapter: convert NumPy arrays to contiguous `&[f64]`, call the core, and
//! convert results back to NumPy arrays / Python dicts. No numerics live here.
//!
//! # W13 scope — Python API surface
//!
//! This crate exposes the core numerics to Python following the design document
//! §5.2 convention: the `pdf` / `cdf` / `ppf` / `rvs` distribution functions for
//! the ten Phase-1 models, with the optional arguments `p`, `means`,
//! `waicscores`, `logscores`, `y` and the predictor arguments `t`, `t0`, `n0`
//! for the `_p1` models.
//!
//! ## Relationship to the R API (documented discrepancy)
//!
//! The reference `fitdistcp` package (`tools/fitdistcp-ref/`) is **R-only** — it
//! ships no Python package. The Python API surface therefore follows the design
//! §5.2 naming convention (`pdf`/`cdf`/`ppf`/`rvs`) rather than the R `d/p/q/r`
//! convention, but it **mirrors the R API's semantics and return fields** so the
//! numerics are identical across the two bindings. Concretely:
//!
//! | Python (this crate)        | R (reference / W12) | Meaning                          |
//! |----------------------------|---------------------|----------------------------------|
//! | `pdf_<model>(x, y, ...)`   | `d<model>_cp`       | MLE + CP predictive densities    |
//! | `cdf_<model>(x, y, ...)`   | `p<model>_cp`       | MLE + CP predictive CDFs         |
//! | `ppf_<model>(x, p, ...)`   | `q<model>_cp`       | MLE + CP predictive quantiles    |
//! | `rvs_<model>(n, x, ...)`   | `r<model>_cp`       | MLE + CP random deviates         |
//!
//! The ten models and their Python suffixes are:
//!
//! | Model            | suffix        |
//! |------------------|---------------|
//! | Normal           | `norm`        |
//! | Normal + pred.   | `norm_p1`     |
//! | GEV              | `gev`         |
//! | GEV + pred.      | `gev_p1`      |
//! | GPD              | `gpd_k1`      |
//! | Gumbel           | `gumbel`      |
//! | Log-normal       | `lnorm`       |
//! | Weibull          | `weibull`     |
//! | Gamma            | `gamma`       |
//! | Exponential      | `exp`         |
//!
//! ## Return values
//!
//! Each function returns a Python `dict` whose keys are the design §5.2 / R
//! return field names: `ml_params`, `cp_params`, `ml_pdf`/`cp_pdf`,
//! `ml_cdf`/`cp_cdf`, `ml_quantiles`/`cp_quantiles`, `ml_se`/`cp_se`, `aic`,
//! `maic`, `waic`, `log_scores`, `convergence`, `small_n`, plus the model-specific
//! extras (`ml_max`, `revert2ml`, `cp_method`). Array fields are NumPy `float64`
//! arrays; scalars are Python floats/bools/strings.
//!
//! ## Documented discrepancies (design vs. reference)
//!
//! 1. **No reference Python package.** The reference is R-only; the Python API
//!    mirrors the R semantics/return fields under the §5.2 `pdf`/`cdf`/`ppf`/`rvs`
//!    naming convention.
//! 2. **`waic` / `log_scores` are `None`.** The core `FitResult` carries optional
//!    `waic`/`log_scores`; the core does not yet compute them, so the wrappers
//!    return `None` (the `waicscores`/`logscores` optional args are accepted and
//!    passed through, but the values are not yet populated). This is a W13 scope
//!    boundary, not a numerics change.
//! 3. **`cp_params`/`cp_se` equal the MLE values.** The DMGS expansion corrects
//!    the predictive distribution, not the point estimates; the reference likewise
//!    reports the MLE parameters for the CP model (see
//!    [`fitdistcp_core::api::predict`]).
//! 4. **Predictor handling (`_p1` models) — W14.** The `_p1` wrappers implement
//!    the reference predictor semantics: the predictor is centered by its mean
//!    (`t - mean(t)`), the prediction point is resolved via `maket0`
//!    (`t0 = t[n0]` when `t0` is `None`), `ml_params` is decentered, and the
//!    `predictedparameter`/`adjustedx` fields are returned. `norm_p1` uses the
//!    reference **analytic** CP (Student-t predictive); `gev_p1` uses the DMGS
//!    CRHP/flat path with `revert2ml`/`ml_max`/quantile-derived density.
//! 5. **`means` is accepted and passed through** to the core
//!    [`PredictionRequest`]; the core does not yet consume it (W14/Phase 2).

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::Py;

use fitdistcp_core::api::{
    predict, predict_analytic, predict_gamma, predict_gev, predict_gev_p1, predict_gev_p12,
    predict_gev_p123, predict_gev_p1n, predict_gpd, predict_lnorm_p1, predict_norm_p1,
    predict_uniform, uniform_analytic_cdfs, AnalyticModel, DiagnosticsRequest, FitResult,
    NormP1Result, PredictionRequest, RuConfig,
};
use fitdistcp_core::dmgs::DmgsModel;
use fitdistcp_core::models::{
    Cauchy, CauchyP1, Derivatives, ExpP1, Exponential, FrechetK1, FrechetP2K1, Gamma, GammaScale,
    GenExtreme, GenExtremeP1, GenExtremeP12, GenExtremeP123, GenExtremeP1N, GenPareto, GevK3,
    GevP1K3, GnormK3, Gumbel, GumbelP1, HalfNormal, InvGamma, InvGauss, LnormDmgs, LnormP1,
    LogNormal, LogisP1, Logistic, LstK3, LstP1K3, NormDmgs, Normal, NormalP1, NormalP12, ParetoK2,
    ParetoP1K2, Uniform, Weibull, WeibullP2,
};
use fitdistcp_core::optional::{gev_custom_quantiles, gev_pwm_params, gpd_extra_models};

// ---------------------------------------------------------------------------
// Phase 0 smoke tests (kept intact).
// ---------------------------------------------------------------------------

/// Return the core crate version string.
#[pyfunction]
fn core_version() -> String {
    fitdistcp_core::CORE_VERSION.to_string()
}

/// Element-wise sum of two equal-length arrays (Phase 0 smoke test).
#[pyfunction]
fn add_vectors<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a = a.as_slice()?;
    let b = b.as_slice()?;
    let out = fitdistcp_core::add_vectors(a, b);
    Ok(out.into_pyarray(py))
}

/// Sum of an array (Phase 0 smoke test).
#[pyfunction]
fn sum_values(values: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    Ok(fitdistcp_core::sum(values.as_slice()?))
}

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

/// The reference `cp_method` strings (from the R package `005_utils.R`).
const ANALYTIC_CPMETHOD: &str = "The cp results are based on an analytic solution of the Bayesian prediction integral, using the predictive matching right Haar prior.";
const RHP_DMGS_CPMETHOD: &str = "The cp results are based on the DMGS approximation of the Bayesian prediction integral, using the predictive matching right Haar prior.";
const ADHOC_DMGS_CPMETHOD: &str = "The cp results are based on the DMGS approximation of the Bayesian prediction integral, using an ad-hoc prior.";
const CRHPFLAT_DMGS_CPMETHOD: &str = "The cp results are based on the DMGS approximation of the Bayesian prediction integral, using the CRHP/flat prior.";

/// Build a [`PredictionRequest`] from the common Python arguments.
///
/// `means` is accepted and passed through (the core does not yet consume it —
/// see the module-level discrepancy notes).
fn make_request(
    y: Vec<f64>,
    x: Vec<f64>,
    p: Vec<f64>,
    t: Option<Vec<f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<Vec<f64>>,
) -> PredictionRequest {
    PredictionRequest {
        y,
        x,
        p,
        t,
        t0,
        n0,
        means,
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
/// Returns a [`PyValueError`] carrying the reference message text when neither
/// `t0` nor `n0` is supplied (`"Either t0 or n0 must be specified"`), when both
/// are supplied (`"Only one of t0 or n0 must be specified"`), or when `n0` is
/// out of range for `t`. Previously this helper silently returned `0.0`, which
/// let `genextreme_p1`/`norm_p1`/`genextreme_p12` accept a call with no
/// prediction point — the reference raises instead.
fn ru_config(ru: bool, ru_nsamples: usize) -> Option<RuConfig> {
    ru.then_some(RuConfig {
        nsamples: ru_nsamples,
        // Fixed binding-level default: the core seed is explicit, so results are
        // reproducible even though the reference R implementation uses global RNG.
        seed: 0x5eed_c0de_u64,
    })
}

fn maket0(t: &[f64], t0: Option<f64>, n0: Option<f64>) -> PyResult<f64> {
    fitdistcp_core::utils::maket0(t0, n0, t)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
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

fn predictor_columns(t: PyReadonlyArray2<'_, f64>) -> Vec<Vec<f64>> {
    let a = t.as_array();
    (0..a.ncols()).map(|j| a.column(j).to_vec()).collect()
}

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

/// Build the `ppf` return dict for the analytic `norm_p1` path.
fn ppf_dict_norm_p1<'py>(
    py: Python<'py>,
    r: &NormP1Result,
    mean_t: f64,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    put_arr(py, &d, "ml_params", ml_params.clone())?;
    put_arr(py, &d, "cp_params", ml_params)?;
    put_arr(py, &d, "ml_quantiles", r.ml_quantiles.clone())?;
    put_arr(py, &d, "cp_quantiles", r.cp_quantiles.clone())?;
    put_arr(py, &d, "standard_errors", r.standard_errors.clone())?;
    put_arr(py, &d, "predictedparameter", r.predictedparameter.clone())?;
    put_arr(py, &d, "adjustedx", r.adjustedx.clone())?;
    d.set_item("ml_value", r.ml_value)?;
    match r.waic1 {
        Some(v) => put_arr(py, &d, "waic1", v.to_vec())?,
        None => d.set_item("waic1", py.None())?,
    }
    match r.waic2 {
        Some(v) => put_arr(py, &d, "waic2", v.to_vec())?,
        None => d.set_item("waic2", py.None())?,
    }
    match r.ml_oos_logscore {
        Some(v) => d.set_item("ml_oos_logscore", v)?,
        None => d.set_item("ml_oos_logscore", py.None())?,
    }
    match r.cp_oos_logscore {
        Some(v) => d.set_item("cp_oos_logscore", v)?,
        None => d.set_item("cp_oos_logscore", py.None())?,
    }
    d.set_item("muhat0", r.muhat0)?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// Build the `pdf` return dict for the analytic `norm_p1` path.
fn pdf_dict_norm_p1<'py>(
    py: Python<'py>,
    r: &NormP1Result,
    mean_t: f64,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    put_arr(py, &d, "ml_params", ml_params.clone())?;
    put_arr(py, &d, "cp_params", ml_params)?;
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// Build the `cdf` return dict for the analytic `norm_p1` path.
fn cdf_dict_norm_p1<'py>(
    py: Python<'py>,
    r: &NormP1Result,
    mean_t: f64,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    put_arr(py, &d, "ml_params", ml_params.clone())?;
    put_arr(py, &d, "cp_params", ml_params)?;
    put_arr(py, &d, "ml_cdf", r.ml_cdf.clone())?;
    put_arr(py, &d, "cp_cdf", r.cp_cdf.clone())?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// Build the `rvs` return dict for the analytic `norm_p1` path.
fn rvs_dict_norm_p1<'py>(
    py: Python<'py>,
    r: &NormP1Result,
    mean_t: f64,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let mut ml_params = r.ml_params.clone();
    ml_params[0] -= ml_params[1] * mean_t;
    put_arr(py, &d, "ml_params", ml_params.clone())?;
    put_arr(py, &d, "cp_params", ml_params)?;
    put_arr(py, &d, "ml_deviates", r.ml_quantiles.clone())?;
    put_arr(py, &d, "cp_deviates", r.cp_quantiles.clone())?;
    match &r.ru_deviates {
        Some(v) => put_arr(py, &d, "ru_deviates", v.clone())?,
        None => d.set_item("ru_deviates", RU_NOT_SELECTED)?,
    }
    put_theta_samples(py, &d, &r.theta_samples)?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// The reference `ml_value` (the maximized log-likelihood).
///
/// B3.2: the core [`FitResult`] carries `loglik` explicitly (the Phase A
/// amendment), so we surface it directly rather than reconstructing it from
/// `aic`. The reference reports `ml_value = sum(logpdf(x))` (e.g. `norm.py`).
fn ml_value(r: &FitResult) -> f64 {
    r.loglik
}

/// B2.1/B3.2: the reference `ml_value` from a core [`FitResult`]'s `loglik`.
///
/// Alias of [`ml_value`] with the plan's helper name, used by the
/// reference-named extension functions.
fn ml_value_from_loglik(r: &FitResult) -> f64 {
    r.loglik
}

/// B2.1/B3.3: build the reference object-dtype `standard_errors` array.
///
/// Replicates the reference `utils.py::make_se(nx, lddi)` exactly: for each
/// diagonal entry `lddi[i, i]`, if `lddi[i, i] > 0` store the string
/// `"square root not possible"`, else store `sqrt(-lddi[i, i] / nx)`. The
/// result is a NumPy **object-dtype** array so it can hold both floats and the
/// string.
fn make_se_object<'py>(
    py: Python<'py>,
    lddi_diag: &[f64],
    nx: f64,
) -> PyResult<Bound<'py, PyArray1<Py<PyAny>>>> {
    use pyo3::IntoPyObject;
    let mut out: Vec<Py<PyAny>> = Vec::with_capacity(lddi_diag.len());
    for &d in lddi_diag {
        if d > 0.0 {
            out.push(
                "square root not possible"
                    .into_pyobject(py)?
                    .unbind()
                    .into(),
            );
        } else {
            let v = (-d / nx).sqrt();
            out.push(v.into_pyobject(py)?.unbind().into());
        }
    }
    Ok(PyArray1::from_vec(py, out))
}

/// B2.1/B3.3: recompute the reference `standard_errors` from the normalized
/// observed information `ldd`.
///
/// The reference `make_se` takes `lddi = inv(ldd)` where `ldd` is the
/// **normalized** observed information `(1/n) Σ ∂²ℓ/∂θ_i∂θ_j` (the core
/// [`DmgsIntegrator::normalized_ldd`]). We invert `ldd` with `nalgebra` and
/// build the object-dtype array from its diagonal.
fn standard_errors_from_ldd<'py, M: DmgsModel + Clone + Sync>(
    py: Python<'py>,
    model: M,
    params: &[f64],
    y: &[f64],
) -> PyResult<Bound<'py, PyArray1<Py<PyAny>>>> {
    use nalgebra::DMatrix;
    let integ = fitdistcp_core::dmgs::DmgsIntegrator::new(model);
    let ldd = integ.normalized_ldd(params, y);
    let p = ldd.nrows();
    let lddi = ldd
        .clone()
        .try_inverse()
        .unwrap_or_else(|| DMatrix::<f64>::zeros(p, p));
    let diag: Vec<f64> = (0..p).map(|i| lddi[(i, i)]).collect();
    make_se_object(py, &diag, y.len() as f64)
}

/// B2.1/B3.1: draw `n` uniform probabilities via `numpy.random.uniform`.
///
/// The reference `rvs` draws `np.random.uniform(size=n)` and inverts via `ppf`.
/// We call NumPy through PyO3 so the RNG state is the global NumPy one (the
/// reference behaviour).
fn rvs_uniform_probs(py: Python<'_>, n: usize) -> PyResult<Vec<f64>> {
    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("size", n)?;
    let arr = np
        .getattr("random")?
        .call_method("uniform", (), Some(&kwargs))?;
    let arr: Vec<f64> = arr.extract()?;
    Ok(arr)
}

/// B2.1: insert an object-dtype NumPy array under `key`.
fn put_obj_arr<'py>(
    _py: Python<'py>,
    d: &Bound<'py, PyDict>,
    key: &str,
    values: Bound<'py, PyArray1<Py<PyAny>>>,
) -> PyResult<()> {
    d.set_item(key, values)
}

/// The reference `make_maic` 3-vector: `[ml_value, -nparams, ml_value - nparams]`.
fn make_maic(ml_value: f64, nparams: usize) -> Vec<f64> {
    vec![ml_value, -(nparams as f64), ml_value - nparams as f64]
}

/// The convergence status as a stable lowercase string.
fn convergence_str(r: &FitResult) -> &'static str {
    use fitdistcp_core::api::Convergence::*;
    match r.convergence {
        Converged => "converged",
        MaxIterationsReached => "max_iterations_reached",
        Stalled => "stalled",
        Failed => "failed",
    }
}

/// Evaluate a model CDF at each prediction point using the given parameters.
fn cdf_at<M: DmgsModel>(model: &M, params: &[f64], x: &[f64]) -> Vec<f64> {
    x.iter().map(|&xi| model.cdf(xi, params)).collect()
}

/// Insert a `Vec<f64>` as a NumPy `float64` array under `key`.
fn put_arr<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, key: &str, v: Vec<f64>) -> PyResult<()> {
    d.set_item(key, v.into_pyarray(py))
}

/// Build the common return dict shared by all four function families.
///
/// Populates the design §5.2 / R return fields from a core [`FitResult`]. The
/// `pdf`/`cdf`/`ppf`/`rvs` families then add their family-specific fields.
fn base_dict<'py>(py: Python<'py>, r: &FitResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    put_arr(py, &d, "ml_params", r.ml_params.clone())?;
    put_arr(py, &d, "cp_params", r.cp_params.clone())?;
    put_arr(py, &d, "ml_se", r.ml_se.clone())?;
    put_arr(py, &d, "cp_se", r.cp_se.clone())?;
    d.set_item("ml_value", ml_value(r))?;
    d.set_item("aic", r.aic)?;
    d.set_item("maic", r.maic)?;
    d.set_item("maic_vector", make_maic(ml_value(r), r.ml_params.len()))?;
    // Optional diagnostics: the core does not yet compute these (W13 boundary).
    d.set_item("waic", r.waic)?;
    d.set_item("log_scores", r.log_scores.clone())?;
    d.set_item("convergence", convergence_str(r))?;
    d.set_item("small_n", r.small_n)?;
    // Phase A (Issue 4): whether the CP-quantile monotonicity guard fired.
    d.set_item("cp_monotone_clamped", r.cp_monotone_clamped)?;
    // Issue 2 re-check (item B2): whether the fit is degenerate (CP output NaN).
    d.set_item("degenerate_fit", r.degenerate_fit)?;
    // Issue #5: whether the record is outside the reference-validated regime
    // (GEV xi >= 1 or n < MIN_SUPPORTED_N). Flag only — no numeric change.
    d.set_item("unsupported_record", r.unsupported_record)?;
    Ok(d)
}

/// Build the `pdf` return dict: `ml_pdf` / `cp_pdf`.
fn pdf_dict<'py>(py: Python<'py>, r: &FitResult, cp_method: &str) -> PyResult<Bound<'py, PyDict>> {
    let d = base_dict(py, r)?;
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// Build the `cdf` return dict: `ml_cdf` / `cp_cdf`.
fn cdf_dict<'py>(
    py: Python<'py>,
    r: &FitResult,
    ml_cdf: Vec<f64>,
    cp_cdf: Vec<f64>,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = base_dict(py, r)?;
    put_arr(py, &d, "ml_cdf", ml_cdf)?;
    put_arr(py, &d, "cp_cdf", cp_cdf)?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// Build the `ppf` return dict: `ml_quantiles` / `cp_quantiles`.
fn ppf_dict<'py>(py: Python<'py>, r: &FitResult, cp_method: &str) -> PyResult<Bound<'py, PyDict>> {
    let d = base_dict(py, r)?;
    put_arr(py, &d, "ml_quantiles", r.ml_quantiles.clone())?;
    put_arr(py, &d, "cp_quantiles", r.cp_quantiles.clone())?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// Build the `rvs` return dict: `ml_deviates` / `cp_deviates`.
fn rvs_dict<'py>(py: Python<'py>, r: &FitResult, cp_method: &str) -> PyResult<Bound<'py, PyDict>> {
    let d = base_dict(py, r)?;
    put_arr(py, &d, "ml_deviates", r.ml_quantiles.clone())?;
    put_arr(py, &d, "cp_deviates", r.cp_quantiles.clone())?;
    d.set_item("cp_method", cp_method)?;
    Ok(d)
}

/// The probability grid used by `rvs` for `n` deviates: midpoints `(i+0.5)/n`.
///
/// Kept for the legacy flat API; the reference-named `rvs` functions use
/// [`rvs_uniform_probs`] (B3.1).
fn rvs_probs(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect()
}

// ---------------------------------------------------------------------------
// B2: reference-named extension functions.
//
// These mirror the reference `fitdistcp` submodule API (`norm.ppf`, `expon.pdf`,
// ...) with the reference signatures/defaults and return-dict keys. The thin
// Python submodules under `python/fitdistcp/` (B4) delegate to these.
//
// The reference `ru` sampling is disabled by default and returns the placeholder
// string `"ru not selected"` (scope decision 1). `extramodels`/`customprior`/PWM
// are out of scope and return reference placeholders (scope decision 5).
// ---------------------------------------------------------------------------

/// The reference placeholder for an unselected `ru` result.
const RU_NOT_SELECTED: &str = "ru not selected";
/// The reference placeholder for an unselected `unbiasedv` result.
const UNBIASEDV_NOT_SELECTED: &str = "unbiasedv not selected";
/// The reference placeholder for an unselected PWM result.
const PWM_NOT_SELECTED: &str = "pwm not selected";
/// The reference placeholder for an unselected `extramodels` result.
const EXTRAMODELS_NOT_SELECTED: &str = "extramodels not selected";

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

/// Insert the reference `maic` 3-vector `[ml_value, -nparams, ml_value - nparams]`.
fn put_maic<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    ml_value: f64,
    nparams: usize,
) -> PyResult<()> {
    put_arr(py, d, "maic", make_maic(ml_value, nparams))
}

/// Insert the optional WAIC 3-vectors (`waic1`/`waic2`), or `None`.
fn put_waic<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, r: &FitResult) -> PyResult<()> {
    match r.waic1 {
        Some(v) => put_arr(py, d, "waic1", v.to_vec())?,
        None => d.set_item("waic1", py.None())?,
    }
    match r.waic2 {
        Some(v) => put_arr(py, d, "waic2", v.to_vec())?,
        None => d.set_item("waic2", py.None())?,
    }
    Ok(())
}

/// Insert the optional out-of-sample log-scores, or `None`.
fn put_logscores<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, r: &FitResult) -> PyResult<()> {
    match r.ml_oos_logscore {
        Some(v) => d.set_item("ml_oos_logscore", v)?,
        None => d.set_item("ml_oos_logscore", py.None())?,
    }
    match r.cp_oos_logscore {
        Some(v) => d.set_item("cp_oos_logscore", v)?,
        None => d.set_item("cp_oos_logscore", py.None())?,
    }
    Ok(())
}

/// Insert theta samples as an `(n, d)` NumPy array, or the reference placeholder.
fn put_theta_samples<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    samples: &Option<Vec<Vec<f64>>>,
) -> PyResult<()> {
    match samples {
        Some(rows) => {
            let arr = PyArray2::from_vec2(py, rows)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            d.set_item("theta_samples", arr)?;
        }
        None => d.set_item("theta_samples", RU_NOT_SELECTED)?,
    }
    Ok(())
}

/// Insert the fit diagnostic flags the R API exposes but the reference-named
/// Python dicts previously omitted (Issue #7 item 3).
fn put_fit_flags(d: &Bound<'_, PyDict>, r: &FitResult) -> PyResult<()> {
    d.set_item("cp_monotone_clamped", r.cp_monotone_clamped)?;
    d.set_item("degenerate_fit", r.degenerate_fit)?;
    d.set_item("unsupported_record", r.unsupported_record)?;
    Ok(())
}

/// Build the reference `ppf` return dict for a homogeneous (non-predictor) model.
///
/// Keys (reference `norm.py`/`expon.py`/`gumbel.py`/...):
/// `ml_params, ml_value, standard_errors, ml_quantiles, cp_quantiles,
/// ru_quantiles, maic, waic1, waic2, ml_oos_logscore, cp_oos_logscore,
/// ml_mean, cp_mean, cp_method`.
///
/// For log-normal `cp_mean` is `NaN`, matching the reference R sentinel
/// `"no analytic expression"` in numeric form.
#[allow(clippy::too_many_arguments)]
fn ref_ppf_dict<'py, M: DmgsModel + Clone + Sync>(
    py: Python<'py>,
    r: &FitResult,
    model: M,
    y: &[f64],
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    put_arr(py, &d, "ml_params", r.ml_params.clone())?;
    d.set_item("ml_value", ml_value_from_loglik(r))?;
    let se = standard_errors_from_ldd(py, model, &r.ml_params, y)?;
    put_obj_arr(py, &d, "standard_errors", se)?;
    put_arr(py, &d, "ml_quantiles", r.ml_quantiles.clone())?;
    put_arr(py, &d, "cp_quantiles", r.cp_quantiles.clone())?;
    match &r.ru_quantiles {
        Some(v) => put_arr(py, &d, "ru_quantiles", v.clone())?,
        None => d.set_item("ru_quantiles", RU_NOT_SELECTED)?,
    }
    put_maic(py, &d, ml_value_from_loglik(r), r.ml_params.len())?;
    put_waic(py, &d, r)?;
    put_logscores(py, &d, r)?;
    d.set_item("ml_mean", r.ml_mean)?;
    d.set_item("cp_mean", r.cp_mean)?;
    put_theta_samples(py, &d, &r.theta_samples)?;
    d.set_item("cp_method", cp_method)?;
    put_fit_flags(&d, r)?;
    Ok(d)
}

/// Build the reference `pdf` return dict: `ml_params, ml_pdf, cp_pdf, ru_pdf,
/// cp_method`.
fn ref_pdf_dict<'py>(
    py: Python<'py>,
    r: &FitResult,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    put_arr(py, &d, "ml_params", r.ml_params.clone())?;
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    match &r.ru_pdf {
        Some(v) => put_arr(py, &d, "ru_pdf", v.clone())?,
        None => d.set_item("ru_pdf", RU_NOT_SELECTED)?,
    }
    put_theta_samples(py, &d, &r.theta_samples)?;
    d.set_item("cp_method", cp_method)?;
    put_fit_flags(&d, r)?;
    Ok(d)
}

/// Build the reference `cdf` return dict: `ml_params, ml_cdf, cp_cdf, ru_cdf,
/// cp_method`.
fn ref_cdf_dict<'py>(
    py: Python<'py>,
    r: &FitResult,
    ml_cdf: Vec<f64>,
    cp_cdf: Vec<f64>,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    put_arr(py, &d, "ml_params", r.ml_params.clone())?;
    put_arr(py, &d, "ml_cdf", ml_cdf)?;
    put_arr(py, &d, "cp_cdf", cp_cdf)?;
    match &r.ru_cdf {
        Some(v) => put_arr(py, &d, "ru_cdf", v.clone())?,
        None => d.set_item("ru_cdf", RU_NOT_SELECTED)?,
    }
    put_theta_samples(py, &d, &r.theta_samples)?;
    d.set_item("cp_method", cp_method)?;
    put_fit_flags(&d, r)?;
    Ok(d)
}

/// Build the reference `rvs` return dict: `ml_params, ml_deviates, cp_deviates,
/// ru_deviates, cp_method`.
fn ref_rvs_dict<'py>(
    py: Python<'py>,
    r: &FitResult,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    put_arr(py, &d, "ml_params", r.ml_params.clone())?;
    put_arr(py, &d, "ml_deviates", r.ml_quantiles.clone())?;
    put_arr(py, &d, "cp_deviates", r.cp_quantiles.clone())?;
    match &r.ru_deviates {
        Some(v) => put_arr(py, &d, "ru_deviates", v.clone())?,
        None => d.set_item("ru_deviates", RU_NOT_SELECTED)?,
    }
    put_theta_samples(py, &d, &r.theta_samples)?;
    d.set_item("cp_method", cp_method)?;
    put_fit_flags(&d, r)?;
    Ok(d)
}

/// Build an `rvs` return when the caller selected posterior draws but not the
/// ML/CP paths (`rust=TRUE, mlcp=FALSE` in the reference).
fn ref_rvs_ru_only_dict<'py>(
    py: Python<'py>,
    r: &FitResult,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ml_params", "mlcp not selected")?;
    d.set_item("ml_deviates", "mlcp not selected")?;
    d.set_item("cp_deviates", "mlcp not selected")?;
    match &r.ru_deviates {
        Some(v) => put_arr(py, &d, "ru_deviates", v.clone())?,
        None => d.set_item("ru_deviates", RU_NOT_SELECTED)?,
    }
    put_theta_samples(py, &d, &r.theta_samples)?;
    d.set_item("cp_method", cp_method)?;
    put_fit_flags(&d, r)?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// R2 generic wrapper helpers.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn ppf_model_ref<'py, M, F>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: Vec<f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    make: F,
    cp_method: &str,
) -> PyResult<(FitResult, PredictionRequest, M, Bound<'py, PyDict>)>
where
    M: DmgsModel
        + fitdistcp_core::dmgs::sampling::PosteriorDensity
        + fitdistcp_core::logscores::DiagnosticsLogScores
        + fitdistcp_core::waic::DiagnosticsWaic
        + Clone
        + Sync,
    F: FnOnce() -> M,
{
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = make();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let r = apply_fit_diagnostics(r, &model, &req, diagnostics);
    let d = ref_ppf_dict(py, &r, model.clone(), &x, cp_method)?;
    Ok((r, req, model, d))
}

fn pdf_model_ref<'py, M, F>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    make: F,
    cp_method: &str,
) -> PyResult<(FitResult, M, Vec<f64>, Bound<'py, PyDict>)>
where
    M: DmgsModel + fitdistcp_core::dmgs::sampling::PosteriorDensity + Clone + Sync,
    F: FnOnce() -> M,
{
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = make();
    let init = model.setics(&req.y, &[]);
    let r = predict(model.clone(), &req, &init);
    let d = ref_pdf_dict(py, &r, cp_method)?;
    Ok((r, model, y, d))
}

fn cdf_model_ref<'py, M, F>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    make: F,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>>
where
    M: DmgsModel + fitdistcp_core::dmgs::sampling::PosteriorDensity + Clone + Sync,
    F: FnOnce() -> M,
{
    let (r, model, y, _) = pdf_model_ref(py, x, y, ru, ru_nsamples, make, cp_method)?;
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, cp_method)
}

fn rvs_model_ref<'py, M, F>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
    make: F,
    cp_method: &str,
) -> PyResult<Bound<'py, PyDict>>
where
    M: DmgsModel + fitdistcp_core::dmgs::sampling::PosteriorDensity + Clone + Sync,
    F: FnOnce() -> M,
{
    let x = x.as_slice()?.to_vec();
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let model = make();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, cp_method);
    }
    ref_rvs_dict(py, &r, cp_method)
}

fn theta_model_ref<'py, M, F>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    make: F,
) -> PyResult<Bound<'py, PyDict>>
where
    M: DmgsModel + fitdistcp_core::dmgs::sampling::PosteriorDensity + Clone + Sync,
    F: FnOnce() -> M,
{
    let x = x.as_slice()?.to_vec();
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None, None);
    req.ru = ru_config(true, n);
    let model = make();
    let init = model.setics(&req.y, &[]);
    let r = predict(model, &req, &init);
    let d = PyDict::new(py);
    put_theta_samples(py, &d, &r.theta_samples)?;
    Ok(d)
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
    let df = n - 2.0;
    x.iter()
        .map(|&v| {
            if v <= 0.0 {
                0.0
            } else {
                fitdistcp_core::special::student_t_cdf((v.ln() - muhat0) / sg2, df).clamp(0.0, 1.0)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// B2.2: reference-named functions — `norm`, `expon`, `lnorm` (analytic CP).
// ---------------------------------------------------------------------------

/// Reference `norm.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, means=false, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, unbiasedv=false))]
#[allow(clippy::too_many_arguments)]
fn ppf_norm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: bool,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    unbiasedv: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = means;
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    let r = apply_fit_diagnostics(r, &Normal, &req, diagnostics);
    let d = ref_ppf_dict(py, &r, Normal, &x, ANALYTIC_CPMETHOD)?;
    // norm-specific extras.
    d.set_item("uv_params", UNBIASEDV_NOT_SELECTED)?;
    d.set_item("uv_quantiles", UNBIASEDV_NOT_SELECTED)?;
    let _ = unbiasedv;
    Ok(d)
}

/// Reference `norm.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_norm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    ref_pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Reference `norm.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_norm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    let ml_cdf = cdf_at(&Normal, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Normal, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}

/// Reference `norm.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_norm_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", ANALYTIC_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, ANALYTIC_CPMETHOD);
    }
    ref_rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Reference `expon.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, means=false, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_expon_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: bool,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = means;
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    let r = apply_fit_diagnostics(r, &Exponential, &req, diagnostics);
    ref_ppf_dict(py, &r, Exponential, &x, ANALYTIC_CPMETHOD)
}

/// Reference `expon.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_expon_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    ref_pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Reference `expon.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_expon_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    let ml_cdf = cdf_at(&Exponential, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Exponential, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}

/// Reference `expon.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_expon_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", ANALYTIC_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, ANALYTIC_CPMETHOD);
    }
    ref_rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Reference `lnorm.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, means=false, waicscores=false, logscores=false, dmgs=true, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_lnorm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: bool,
    waicscores: bool,
    logscores: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (means, dmgs);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    let r = apply_fit_diagnostics(r, &LogNormal, &req, diagnostics);
    ref_ppf_dict(py, &r, LogNormal, &x, ANALYTIC_CPMETHOD)
}

/// Reference `lnorm.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_lnorm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    ref_pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Reference `lnorm.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_lnorm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    let ml_cdf = cdf_at(&LogNormal, &r.ml_params, &y);
    let cp_cdf = cdf_at(&LogNormal, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}

/// Reference `lnorm.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_lnorm_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", ANALYTIC_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, ANALYTIC_CPMETHOD);
    }
    ref_rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}

// ---------------------------------------------------------------------------
// B2.3: reference-named functions — `gumbel`, `weibull`, `gamma` (DMGS CP).
// ---------------------------------------------------------------------------

/// Reference `gumbel.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, means=false, waicscores=false, logscores=false, dmgs=true, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_gumbel_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: bool,
    waicscores: bool,
    logscores: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (means, dmgs);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    let r = apply_fit_diagnostics(r, &Gumbel, &req, diagnostics);
    ref_ppf_dict(py, &r, Gumbel, &x, RHP_DMGS_CPMETHOD)
}

/// Reference `gumbel.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_gumbel_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    ref_pdf_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Reference `gumbel.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_gumbel_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    let ml_cdf = cdf_at(&Gumbel, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Gumbel, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD)
}

/// Reference `gumbel.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_gumbel_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", RHP_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, RHP_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Reference `weibull.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, means=false, waicscores=false, logscores=false, dmgs=true, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_weibull_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: bool,
    waicscores: bool,
    logscores: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (means, dmgs);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    let r = apply_fit_diagnostics(r, &Weibull, &req, diagnostics);
    ref_ppf_dict(py, &r, Weibull, &x, RHP_DMGS_CPMETHOD)
}

/// Reference `weibull.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_weibull_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    ref_pdf_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Reference `weibull.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_weibull_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    let ml_cdf = cdf_at(&Weibull, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Weibull, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD)
}

/// Reference `weibull.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_weibull_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", RHP_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, RHP_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Reference `gamma.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, fd1=0.01, fd2=0.01, means=false, waicscores=false, logscores=false, dmgs=true, ru=false, ru_nsamples=100000, prior="type 1", aderivs=true))]
#[allow(clippy::too_many_arguments)]
fn ppf_gamma_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    fd1: f64,
    fd2: f64,
    means: bool,
    waicscores: bool,
    logscores: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    prior: &str,
    aderivs: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (fd1, fd2, means, dmgs, ru, ru_nsamples, prior, aderivs);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    let r = apply_gamma_diagnostics(r, &req, diagnostics);
    ref_ppf_dict(py, &r, Gamma, &x, ADHOC_DMGS_CPMETHOD)
}

/// Reference `gamma.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_gamma_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    ref_pdf_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

/// Reference `gamma.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_gamma_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    let ml_cdf = cdf_at(&Gamma, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Gamma, &r.cp_params, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD)
}

/// Reference `gamma.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_gamma_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", ADHOC_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, ADHOC_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

// ---------------------------------------------------------------------------
// B2.4: reference-named functions — `genextreme`, `genpareto` (DMGS + revert2ml).
// ---------------------------------------------------------------------------

/// Reference `genextreme.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, ics=None, fdalpha=0.01, means=false, waicscores=false, extramodels=false, pdf=false, customprior=0.0, dmgs=true, ru=false, ru_nsamples=100000, logscores=false, pwm=false))]
#[allow(clippy::too_many_arguments)]
fn ppf_genextreme_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    means: bool,
    waicscores: bool,
    extramodels: bool,
    pdf: bool,
    customprior: f64,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    logscores: bool,
    pwm: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ics, means, pdf, dmgs, ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], fdalpha);
    let r = apply_fit_diagnostics(r, &GenExtreme, &req, diagnostics);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let d = ref_ppf_dict(py, &r, GenExtreme, &x, CRHPFLAT_DMGS_CPMETHOD)?;
    // genextreme-specific extras.
    // Phase R3: PWM and custom-prior outputs.
    if pwm {
        let pw = gev_pwm_params(&req.y);
        let pw_q = req
            .p
            .iter()
            .map(|&pi| DmgsModel::quantile(&GenExtreme, pi, &pw))
            .collect();
        put_arr(py, &d, "pw_params", pw.to_vec())?;
        put_arr(py, &d, "pw_quantiles", pw_q)?;
    } else {
        d.set_item("pw_params", PWM_NOT_SELECTED)?;
        d.set_item("pw_quantiles", PWM_NOT_SELECTED)?;
    }
    if extramodels {
        put_arr(
            py,
            &d,
            "custom_quantiles",
            gev_custom_quantiles(&r.ml_params, &req.y, &req.p, customprior),
        )?;
    } else {
        d.set_item("custom_quantiles", EXTRAMODELS_NOT_SELECTED)?;
    }
    d.set_item(
        "ml_max",
        GenExtreme.ml_max(r.ml_params[0], r.ml_params[1], shape),
    )?;
    d.set_item("revert2ml", GenExtreme.revert2ml(shape))?;
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    d.set_item("custom_mean", EXTRAMODELS_NOT_SELECTED)?;
    Ok(d)
}

/// Reference `genextreme.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ics=None))]
fn pdf_genextreme_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ics;
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let req = make_request(x, y, vec![0.5], None, None, None, None);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let d = ref_pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", GenExtreme.revert2ml(shape))?;
    Ok(d)
}

/// Reference `genextreme.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, ics=None, extramodels=false))]
fn cdf_genextreme_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    extramodels: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ics, extramodels);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let ml_cdf = cdf_at(&GenExtreme, &r.ml_params, &y);
    let cp_cdf = cdf_at(&GenExtreme, &r.cp_params, &y);
    let d = ref_cdf_dict(py, &r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", GenExtreme.revert2ml(shape))?;
    Ok(d)
}

/// Reference `genextreme.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, ics=None, extramodels=false, mlcp=true, ru=false))]
fn rvs_genextreme_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    extramodels: bool,
    mlcp: bool,
    ru: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ics, extramodels);
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", CRHPFLAT_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}

/// Reference `genpareto.ppf`.
#[pyfunction]
#[pyo3(signature = (x, p, kloc=0.0, ics=None, fdalpha=0.01, customprior=0.0, minxi=-1.0, maxxi=2.0, means=false, waicscores=false, extramodels=false, pdf=false, dmgs=true, ru=false, ru_nsamples=100000, logscores=false))]
#[allow(clippy::too_many_arguments)]
fn ppf_genpareto_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    kloc: f64,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    customprior: f64,
    minxi: f64,
    maxxi: f64,
    means: bool,
    waicscores: bool,
    extramodels: bool,
    pdf: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    logscores: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        kloc,
        ics,
        fdalpha,
        minxi,
        maxxi,
        means,
        pdf,
        dmgs,
        ru,
        ru_nsamples,
    );
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    // Phase 2 (Issue 2): seed the GPD scale from `setics` (the data's own sd)
    // instead of the hard-coded 1.0, so dollar-scale data fits without NaN.
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let r = predict_gpd(GenPareto, &req, &init);
    let r = apply_fit_diagnostics(r, &GenPareto, &req, diagnostics);
    let shape = r.ml_params.get(1).copied().unwrap_or(0.0);
    let d = ref_ppf_dict(py, &r, GenPareto, &x, CRHPFLAT_DMGS_CPMETHOD)?;
    // genpareto-specific extras.
    let ml_max = if shape < 0.0 {
        -r.ml_params[0] / shape
    } else {
        f64::INFINITY
    };
    d.set_item("ml_max", ml_max)?;
    // Item C1: report the core `revert2ml` predicate (which now also fires for
    // a shape approaching -1 from above), so the flag matches the CP output
    // produced by `predict_gpd`.
    d.set_item("revert2ml", GenPareto.revert2ml(shape))?;
    // Phase R3: Laplace / Laplace-with-1/sigma / user-gradient variants.
    if extramodels {
        let extra = gpd_extra_models(&GenPareto, &r.ml_params, &req.y, &req.p, customprior);
        put_arr(py, &d, "lp_quantiles", extra.lp_quantiles)?;
        put_arr(py, &d, "lp2_quantiles", extra.lp2_quantiles)?;
        put_arr(py, &d, "dpi_quantiles", extra.dpi_quantiles)?;
    } else {
        d.set_item("lp_quantiles", EXTRAMODELS_NOT_SELECTED)?;
        d.set_item("lp2_quantiles", EXTRAMODELS_NOT_SELECTED)?;
        d.set_item("dpi_quantiles", EXTRAMODELS_NOT_SELECTED)?;
    }
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    Ok(d)
}

/// Reference `genpareto.pdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, kloc=0.0, ics=None, minxi=-1.0, maxxi=2.0, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_genpareto_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    kloc: f64,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    minxi: f64,
    maxxi: f64,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (kloc, ics, minxi, maxxi, ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    let shape = r.ml_params.get(1).copied().unwrap_or(0.0);
    let d = ref_pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", shape <= -1.0)?;
    Ok(d)
}

/// Reference `genpareto.cdf`.
#[pyfunction]
#[pyo3(signature = (x, y=None, kloc=0.0, ics=None, minxi=-1.0, maxxi=2.0, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_genpareto_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    kloc: f64,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    minxi: f64,
    maxxi: f64,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (kloc, ics, minxi, maxxi, ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    let shape = r.ml_params.get(1).copied().unwrap_or(0.0);
    let ml_cdf = cdf_at(&GenPareto, &r.ml_params, &y);
    let cp_cdf = cdf_at(&GenPareto, &r.cp_params, &y);
    let d = ref_cdf_dict(py, &r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", shape <= -1.0)?;
    Ok(d)
}

/// Reference `genpareto.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, kloc=0.0, ics=None, minxi=-1.0, maxxi=2.0, extramodels=false, ru=false, mlcp=true))]
#[allow(clippy::too_many_arguments)]
fn rvs_genpareto_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    kloc: f64,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (kloc, ics, minxi, maxxi, extramodels, ru);
    let x = x.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", CRHPFLAT_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}

// ---------------------------------------------------------------------------
// B2.5: reference-named functions — `genextreme_p1` (predictor).
// ---------------------------------------------------------------------------

/// Reference `genextreme_p1.ppf`.
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, ics=None, fdalpha=0.01, minxi=-1.0, maxxi=1.0, means=false, waicscores=false, extramodels=false, pdf=false, dmgs=true, ru=false, ru_nsamples=100000, predictordata=true, centering=true, logscores=false))]
#[allow(clippy::too_many_arguments)]
fn ppf_genextreme_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    minxi: f64,
    maxxi: f64,
    means: bool,
    waicscores: bool,
    extramodels: bool,
    pdf: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    predictordata: bool,
    centering: bool,
    logscores: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        ics,
        minxi,
        maxxi,
        means,
        extramodels,
        pdf,
        dmgs,
        ru,
        ru_nsamples,
        predictordata,
        centering,
    );
    let x = x.as_slice()?.to_vec();
    let t = t.as_slice()?.to_vec();
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let raw_fit = predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], fdalpha);
    let raw_fit = apply_fit_diagnostics(raw_fit, &model, &req, diagnostics);
    let shape = raw_fit.ml_params.get(3).copied().unwrap_or(0.0);
    let a = raw_fit.ml_params[0];
    let b = raw_fit.ml_params[1];
    let sigma = raw_fit.ml_params[2];
    let predictedparameter: Vec<f64> = model
        .t
        .iter()
        .map(|&ti| (a - b * mean_t) + b * (ti - mean_t))
        .collect();
    let adjustedx: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let p_i = model.cdf(xi, a, b, sigma, shape, i);
            DmgsModel::quantile(&model, p_i, &raw_fit.ml_params)
        })
        .collect();
    let loc0 = model.location_prediction(a, b);
    let ml_max = model.ml_max(loc0, sigma, shape);
    let r = decenter_fit(&raw_fit, mean_t);
    let d = ref_ppf_dict(py, &r, model.clone(), &x, CRHPFLAT_DMGS_CPMETHOD)?;
    put_arr(py, &d, "predictedparameter", predictedparameter)?;
    put_arr(py, &d, "adjustedx", adjustedx)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    d.set_item("ml_max", ml_max)?;
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    Ok(d)
}

/// Reference `genextreme_p1.pdf`.
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ics=None, fdalpha=0.01, minxi=-1.0, maxxi=1.0, extramodels=false, pdf=false, dmgs=true, ru=false, ru_nsamples=1000, predictordata=true, centering=true))]
#[allow(clippy::too_many_arguments)]
fn pdf_genextreme_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    pdf: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    predictordata: bool,
    centering: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        ics,
        minxi,
        maxxi,
        extramodels,
        pdf,
        dmgs,
        ru,
        ru_nsamples,
        predictordata,
        centering,
    );
    let x = x.as_slice()?.to_vec();
    let t = t.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], fdalpha),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let d = ref_pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// Reference `genextreme_p1.cdf`.
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ics=None, fdalpha=0.01, minxi=-1.0, maxxi=1.0, extramodels=false, dmgs=true, ru=false, ru_nsamples=1000, predictordata=true, centering=true))]
#[allow(clippy::too_many_arguments)]
fn cdf_genextreme_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    predictordata: bool,
    centering: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        ics,
        minxi,
        maxxi,
        extramodels,
        dmgs,
        ru,
        ru_nsamples,
        predictordata,
        centering,
    );
    let x = x.as_slice()?.to_vec();
    let t = t.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], fdalpha),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let d = ref_cdf_dict(py, &r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// Reference `genextreme_p1.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ics=None, minxi=-1.0, maxxi=1.0, extramodels=false, ru=false, mlcp=true))]
#[allow(clippy::too_many_arguments)]
fn rvs_genextreme_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ics, minxi, maxxi, extramodels, ru);
    let x = x.as_slice()?.to_vec();
    let t = t.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", CRHPFLAT_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}

// ---------------------------------------------------------------------------
// B2.5b: reference-named functions — `genextreme_p12` (two predictors).
// ---------------------------------------------------------------------------

/// Reference `genextreme_p12.ppf`.
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t01=None, t02=None, n01=None, n02=None, p=None, ics=None, fdalpha=0.01, minxi=-1.0, maxxi=1.0, means=false, waicscores=false, extramodels=false, pdf=false, dmgs=true, ru=false, ru_nsamples=100000, predictordata=true, centering=true, logscores=false))]
#[allow(clippy::too_many_arguments)]
fn ppf_genextreme_p12_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    t02: Option<f64>,
    n01: Option<f64>,
    n02: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    minxi: f64,
    maxxi: f64,
    means: bool,
    waicscores: bool,
    extramodels: bool,
    pdf: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    predictordata: bool,
    centering: bool,
    logscores: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        ics,
        minxi,
        maxxi,
        means,
        extramodels,
        pdf,
        dmgs,
        ru,
        ru_nsamples,
        predictordata,
        centering,
    );
    let x = x.as_slice()?.to_vec();
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t01 = maket0(&t1, t01, n01)?;
    let t02 = maket0(&t2, t02, n02)?;
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let mut req = make_request(x.clone(), x.clone(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let raw_fit = predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], fdalpha);
    let raw_fit = apply_fit_diagnostics(raw_fit, &model, &req, diagnostics);
    let shape = raw_fit.ml_params.get(4).copied().unwrap_or(0.0);
    let a = raw_fit.ml_params[0];
    let b = raw_fit.ml_params[1];
    let sc1 = raw_fit.ml_params[2];
    let sc2 = raw_fit.ml_params[3];
    let predictedparameter: Vec<f64> = model
        .t1
        .iter()
        .map(|&ti| (a - b * mean_t1) + b * (ti - mean_t1))
        .collect();
    let adjustedx: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let p_i = model.cdf(xi, a, b, sc1, sc2, shape, i);
            DmgsModel::quantile(&model, p_i, &raw_fit.ml_params)
        })
        .collect();
    let loc0 = model.location_prediction(a, b);
    let sigma0 = model.scale_prediction(sc1, sc2);
    let ml_max = model.ml_max(loc0, sigma0, shape);
    let r = decenter_fit_p12(&raw_fit, mean_t1, mean_t2);
    let d = ref_ppf_dict(py, &r, model.clone(), &x, CRHPFLAT_DMGS_CPMETHOD)?;
    put_arr(py, &d, "predictedparameter", predictedparameter)?;
    put_arr(py, &d, "adjustedx", adjustedx)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    d.set_item("ml_max", ml_max)?;
    put_arr(py, &d, "ml_pdf", r.ml_pdf.clone())?;
    put_arr(py, &d, "cp_pdf", r.cp_pdf.clone())?;
    Ok(d)
}

/// Reference `genextreme_p12.pdf`.
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t01=None, t02=None, n01=None, n02=None, y=None, ics=None, fdalpha=0.01, minxi=-1.0, maxxi=1.0, extramodels=false, pdf=false, dmgs=true, ru=false, ru_nsamples=1000, predictordata=true, centering=true))]
#[allow(clippy::too_many_arguments)]
fn pdf_genextreme_p12_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    t02: Option<f64>,
    n01: Option<f64>,
    n02: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    pdf: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    predictordata: bool,
    centering: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        ics,
        minxi,
        maxxi,
        extramodels,
        pdf,
        dmgs,
        ru,
        ru_nsamples,
        predictordata,
        centering,
    );
    let x = x.as_slice()?.to_vec();
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let t01 = maket0(&t1, t01, n01)?;
    let t02 = maket0(&t2, t02, n02)?;
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = decenter_fit_p12(
        &predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], fdalpha),
        mean_t1,
        mean_t2,
    );
    let shape = r.ml_params.get(4).copied().unwrap_or(0.0);
    let d = ref_pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// Reference `genextreme_p12.cdf`.
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t01=None, t02=None, n01=None, n02=None, y=None, ics=None, fdalpha=0.01, minxi=-1.0, maxxi=1.0, extramodels=false, dmgs=true, ru=false, ru_nsamples=1000, predictordata=true, centering=true))]
#[allow(clippy::too_many_arguments)]
fn cdf_genextreme_p12_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    t02: Option<f64>,
    n01: Option<f64>,
    n02: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    fdalpha: f64,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    dmgs: bool,
    ru: bool,
    ru_nsamples: usize,
    predictordata: bool,
    centering: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        ics,
        minxi,
        maxxi,
        extramodels,
        dmgs,
        ru,
        ru_nsamples,
        predictordata,
        centering,
    );
    let x = x.as_slice()?.to_vec();
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let t01 = maket0(&t1, t01, n01)?;
    let t02 = maket0(&t2, t02, n02)?;
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let mut req = make_request(x, y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let r = decenter_fit_p12(
        &predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], fdalpha),
        mean_t1,
        mean_t2,
    );
    let shape = r.ml_params.get(4).copied().unwrap_or(0.0);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let d = ref_cdf_dict(py, &r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// Reference `genextreme_p12.rvs`.
#[pyfunction]
#[pyo3(signature = (n, x, t1, t2, t01=None, t02=None, n01=None, n02=None, ics=None, minxi=-1.0, maxxi=1.0, extramodels=false, ru=false, mlcp=true))]
#[allow(clippy::too_many_arguments)]
fn rvs_genextreme_p12_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    t02: Option<f64>,
    n01: Option<f64>,
    n02: Option<f64>,
    ics: Option<PyReadonlyArray1<'py, f64>>,
    minxi: f64,
    maxxi: f64,
    extramodels: bool,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ics, minxi, maxxi, extramodels, ru);
    let x = x.as_slice()?.to_vec();
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    if !mlcp && !ru {
        let d = PyDict::new(py);
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
        d.set_item("ru_deviates", RU_NOT_SELECTED)?;
        d.set_item("cp_method", CRHPFLAT_DMGS_CPMETHOD)?;
        return Ok(d);
    }
    let t01 = maket0(&t1, t01, n01)?;
    let t02 = maket0(&t2, t02, n02)?;
    let model = GenExtremeP12::new(t1, t2, t01, t02, n01.unwrap_or(1.0), n02.unwrap_or(1.0));
    let mean_t1 = model.mean_t1();
    let mean_t2 = model.mean_t2();
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = decenter_fit_p12(
        &predict_gev_p12(&model, &req, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01),
        mean_t1,
        mean_t2,
    );
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}

// ---------------------------------------------------------------------------
// B2.6: reference `reltest` module function.
// ---------------------------------------------------------------------------

/// Reference `reltest` (delegates to the core reliability test).
///
/// Returns `{'actual_p_ml', 'actual_p_cp', 'p'}` as Python **lists** (the
/// reference `reltest_dep.py` return shape).
#[pyfunction]
#[pyo3(signature = (model, ntrials=100, nx=30, p=None, true_params=None, init=None))]
fn reltest_ref<'py>(
    py: Python<'py>,
    model: &str,
    ntrials: usize,
    nx: usize,
    p: Option<PyReadonlyArray1<'py, f64>>,
    true_params: Option<PyReadonlyArray1<'py, f64>>,
    init: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    use fitdistcp_core::reltest::{reltest, RelModel};
    let rel_model = match model {
        "expon" => RelModel::Expon,
        "genextreme" => RelModel::GenExtreme,
        "genpareto" => RelModel::GenPareto,
        "gumbel" => RelModel::Gumbel,
        "norm" => RelModel::Norm,
        "gamma" => RelModel::Gamma,
        "weibull" => RelModel::Weibull,
        "lnorm" => RelModel::LogNormal,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown reltest model: {other}"
            )))
        }
    };
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10000).map(|i| 0.0001 * i as f64).collect(),
    };
    let true_params = match true_params {
        Some(v) => v.as_slice()?.to_vec(),
        None => default_reltest_params(rel_model),
    };
    let init = match init {
        Some(v) => v.as_slice()?.to_vec(),
        None => default_reltest_params(rel_model),
    };
    let res = reltest(rel_model, ntrials, nx, &p, &true_params, &init);
    let d = PyDict::new(py);
    d.set_item("actual_p_ml", res.actual_p_ml)?;
    d.set_item("actual_p_cp", res.actual_p_cp)?;
    d.set_item("p", res.p)?;
    Ok(d)
}

/// Default true/init parameters for each `reltest` model (reference defaults).
fn default_reltest_params(model: fitdistcp_core::reltest::RelModel) -> Vec<f64> {
    use fitdistcp_core::reltest::RelModel::*;
    match model {
        Expon => vec![1.0],
        GenExtreme => vec![0.0, 1.0, 0.0],
        GenPareto => vec![1.0, 0.0],
        Gumbel => vec![0.0, 1.0],
        Norm => vec![0.0, 1.0],
        Gamma => vec![1.0, 1.0],
        Weibull => vec![1.0, 1.0],
        LogNormal => vec![0.0, 1.0],
    }
}

// ---------------------------------------------------------------------------
// Model wrappers.
//
// Each model gets the four §5.2 functions (`pdf`/`cdf`/`ppf`/`rvs`). The
// `ppf`/`pdf`/`cdf`/`rvs` wrappers call the shared core `predict` (or
// `predict_gev` for the GEV) and map the `FitResult` to the §5.2 field names.
//
// The `_p1` models accept `t`/`t0`/`n0` and pass them through (W14 completes
// the predictor semantics).
// ---------------------------------------------------------------------------

// --- Normal (`norm`) -------------------------------------------------------

/// Normal CP predictive quantiles (mirrors R `qnorm_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_norm<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    ppf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Normal CP predictive densities (mirrors R `dnorm_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_norm<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // `make_request(y, x, ...)` maps the first arg to `req.y` (training data)
    // and the second to `req.x` (prediction grid). The core evaluates the
    // predictive density at `req.x`, so the data `x` must be passed first and
    // the grid `y` second (mirroring the R `dnorm_cp(x, y)` wrapper).
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Normal CP predictive CDFs (mirrors R `pnorm_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_norm<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    let ml_cdf = cdf_at(&Normal, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Normal, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}

/// Normal CP random deviates (mirrors R `rnorm_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_norm<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_analytic(AnalyticModel::Norm, &req, &[0.0, 1.0], false);
    rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}

// --- Normal + predictor (`norm_p1`) ----------------------------------------

/// Normal-with-predictor CP predictive quantiles (mirrors R `qnorm_p1_cp`).
///
/// W14: the reference `norm_p1` CP is **analytic** (a Student-t predictive
/// distribution), not the DMGS expansion. The predictor is centered by its mean
/// and the prediction point is resolved via `maket0`.
#[pyfunction]
#[pyo3(signature = (x, p, t=None, t0=None, n0=None, means=None, waicscores=false, logscores=false))]
#[allow(clippy::too_many_arguments)]
fn ppf_norm_p1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let req = make_request(x.clone(), x, p, None, None, None, None);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let r = predict_norm_p1(&model, &req).with_diagnostics(&model, &req, &diagnostics);
    ppf_dict_norm_p1(py, &r, mean_t, ANALYTIC_CPMETHOD)
}

/// Normal-with-predictor CP predictive densities (mirrors R `dnorm_p1_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, t=None, t0=None, n0=None, means=None))]
fn pdf_norm_p1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, None);
    let r = predict_norm_p1(&model, &req);
    pdf_dict_norm_p1(py, &r, mean_t, ANALYTIC_CPMETHOD)
}

/// Normal-with-predictor CP predictive CDFs (mirrors R `pnorm_p1_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, t=None, t0=None, n0=None, means=None))]
fn cdf_norm_p1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, None);
    let r = predict_norm_p1(&model, &req);
    cdf_dict_norm_p1(py, &r, mean_t, ANALYTIC_CPMETHOD)
}

/// Normal-with-predictor CP random deviates (mirrors R `rnorm_p1_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, t=None, t0=None, n0=None, means=None, ru=false, mlcp=true))]
#[allow(clippy::too_many_arguments)]
fn rvs_norm_p1<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = NormalP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let p = rvs_probs(n.max(1));
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let r = predict_norm_p1(&model, &req);
    let d = rvs_dict_norm_p1(py, &r, mean_t, ANALYTIC_CPMETHOD)?;
    if !mlcp {
        d.set_item("ml_params", "mlcp not selected")?;
        d.set_item("ml_deviates", "mlcp not selected")?;
        d.set_item("cp_deviates", "mlcp not selected")?;
    }
    Ok(d)
}

// --- GEV (`gev`) -----------------------------------------------------------

/// GEV CP predictive quantiles (mirrors R `qgev_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_gev<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let d = ppf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item(
        "ml_max",
        GenExtreme.ml_max(r.ml_params[0], r.ml_params[1], shape),
    )?;
    d.set_item("revert2ml", GenExtreme.revert2ml(shape))?;
    Ok(d)
}

/// GEV CP predictive densities (mirrors R `dgev_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_gev<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let d = pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", GenExtreme.revert2ml(shape))?;
    Ok(d)
}

/// GEV CP predictive CDFs (mirrors R `pgev_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_gev<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    let shape = r.ml_params.get(2).copied().unwrap_or(0.0);
    let ml_cdf = cdf_at(&GenExtreme, &r.ml_params, &y);
    let cp_cdf = cdf_at(&GenExtreme, &r.cp_params, &y);
    let d = cdf_dict(py, &r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", GenExtreme.revert2ml(shape))?;
    Ok(d)
}

/// GEV CP random deviates (mirrors R `rgev_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_gev<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01);
    rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}

// --- GEV + predictor (`gev_p1`) --------------------------------------------

/// GEV-with-predictor CP predictive quantiles (mirrors R `qgev_p1_cp`).
///
/// W14: the reference `gev_p1` CP uses the DMGS CRHP/flat path with the
/// `revert2ml` guard and the quantile-derived CP density, exactly like `qgev_cp`.
#[pyfunction]
#[pyo3(signature = (x, p, t=None, t0=None, n0=None, means=None))]
fn ppf_gev_p1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let req = make_request(x.clone(), x, p, None, None, None, None);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let d = ppf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item(
        "ml_max",
        model.ml_max(r.ml_params[0], r.ml_params[2], shape),
    )?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// GEV-with-predictor CP predictive densities (mirrors R `dgev_p1_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, t=None, t0=None, n0=None, means=None))]
fn pdf_gev_p1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, None);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let d = pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// GEV-with-predictor CP predictive CDFs (mirrors R `pgev_p1_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, t=None, t0=None, n0=None, means=None))]
fn cdf_gev_p1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, None);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    let shape = r.ml_params.get(3).copied().unwrap_or(0.0);
    let ml_cdf = cdf_at(&model, &r.ml_params, &y);
    let cp_cdf = cdf_at(&model, &r.cp_params, &y);
    let d = cdf_dict(py, &r, ml_cdf, cp_cdf, CRHPFLAT_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", model.revert2ml(shape))?;
    Ok(d)
}

/// GEV-with-predictor CP random deviates (mirrors R `rgev_p1_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, t=None, t0=None, n0=None, means=None))]
fn rvs_gev_p1<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: Option<PyReadonlyArray1<'py, f64>>,
    t0: Option<f64>,
    n0: Option<f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let t = t
        .map(|v| v.as_slice().map(|s| s.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let _ = means;
    let t0 = maket0(&t, t0, n0)?;
    let model = GenExtremeP1::new(t, t0, n0.unwrap_or(1.0));
    let mean_t = model.mean_t();
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, None);
    let r = decenter_fit(
        &predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01),
        mean_t,
    );
    rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}

// --- GPD (`gpd_k1`) --------------------------------------------------------

/// GPD CP predictive quantiles (mirrors R `qgpd_k1_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_gpd_k1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    let shape = r.ml_params.get(1).copied().unwrap_or(0.0);
    let d = ppf_dict(py, &r, ADHOC_DMGS_CPMETHOD)?;
    d.set_item("revert2ml", GenPareto.revert2ml(shape))?;
    Ok(d)
}

/// GPD CP predictive densities (mirrors R `dgpd_k1_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_gpd_k1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    pdf_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

/// GPD CP predictive CDFs (mirrors R `pgpd_k1_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_gpd_k1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    let ml_cdf = cdf_at(&GenPareto, &r.ml_params, &y);
    let cp_cdf = cdf_at(&GenPareto, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD)
}

/// GPD CP random deviates (mirrors R `rgpd_k1_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_gpd_k1<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
    let r = predict_gpd(GenPareto, &req, &init);
    rvs_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

// --- Gumbel (`gumbel`) -----------------------------------------------------

/// Gumbel CP predictive quantiles (mirrors R `qgumbel_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_gumbel<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    ppf_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Gumbel CP predictive densities (mirrors R `dgumbel_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_gumbel<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    pdf_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Gumbel CP predictive CDFs (mirrors R `pgumbel_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_gumbel<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    let ml_cdf = cdf_at(&Gumbel, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Gumbel, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD)
}

/// Gumbel CP random deviates (mirrors R `rgumbel_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_gumbel<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict(Gumbel, &req, &[0.0, 1.0]);
    rvs_dict(py, &r, RHP_DMGS_CPMETHOD)
}

// --- Log-normal (`lnorm`) --------------------------------------------------

/// Log-normal CP predictive quantiles (mirrors R `qlnorm_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_lnorm<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    ppf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Log-normal CP predictive densities (mirrors R `dlnorm_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_lnorm<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Log-normal CP predictive CDFs (mirrors R `plnorm_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_lnorm<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    let ml_cdf = cdf_at(&LogNormal, &r.ml_params, &y);
    let cp_cdf = cdf_at(&LogNormal, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}

/// Log-normal CP random deviates (mirrors R `rlnorm_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_lnorm<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_analytic(AnalyticModel::Lnorm, &req, &[0.0, 1.0], false);
    rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}

// --- Weibull (`weibull`) ---------------------------------------------------

/// Weibull CP predictive quantiles (mirrors R `qweibull_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_weibull<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    ppf_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Weibull CP predictive densities (mirrors R `dweibull_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_weibull<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    pdf_dict(py, &r, RHP_DMGS_CPMETHOD)
}

/// Weibull CP predictive CDFs (mirrors R `pweibull_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_weibull<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    let ml_cdf = cdf_at(&Weibull, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Weibull, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, RHP_DMGS_CPMETHOD)
}

/// Weibull CP random deviates (mirrors R `rweibull_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_weibull<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict(Weibull, &req, &[1.0, 1.0]);
    rvs_dict(py, &r, RHP_DMGS_CPMETHOD)
}

// --- Gamma (`gamma`) -------------------------------------------------------

/// Gamma CP predictive quantiles (mirrors R `qgamma_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_gamma<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    ppf_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

/// Gamma CP predictive densities (mirrors R `dgamma_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_gamma<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    pdf_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

/// Gamma CP predictive CDFs (mirrors R `pgamma_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_gamma<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    let ml_cdf = cdf_at(&Gamma, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Gamma, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, ADHOC_DMGS_CPMETHOD)
}

/// Gamma CP random deviates (mirrors R `rgamma_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_gamma<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_gamma(&req, &[1.0, 1.0]);
    rvs_dict(py, &r, ADHOC_DMGS_CPMETHOD)
}

// --- Exponential (`exp`) ---------------------------------------------------

/// Exponential CP predictive quantiles (mirrors R `qexp_cp`).
#[pyfunction]
#[pyo3(signature = (x, p, means=None))]
fn ppf_exp<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let p = p.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    ppf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Exponential CP predictive densities (mirrors R `dexp_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn pdf_exp<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    // Data `x` first (→ `req.y`), grid `y` second (→ `req.x`); see `pdf_norm`.
    let req = make_request(x, y, vec![0.5], None, None, None, means);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}

/// Exponential CP predictive CDFs (mirrors R `pexp_cp`).
#[pyfunction]
#[pyo3(signature = (x, y, means=None))]
fn cdf_exp<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let y = y.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let req = make_request(y.clone(), x, vec![0.5], None, None, None, means);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    let ml_cdf = cdf_at(&Exponential, &r.ml_params, &y);
    let cp_cdf = cdf_at(&Exponential, &r.cp_params, &y);
    cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}

/// Exponential CP random deviates (mirrors R `rexp_cp`).
#[pyfunction]
#[pyo3(signature = (n, x, means=None))]
fn rvs_exp<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    means: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.as_slice()?.to_vec();
    let means = means
        .map(|m| m.as_slice().map(|s| s.to_vec()))
        .transpose()?;
    let p = rvs_probs(n.max(1));
    let req = make_request(x.clone(), x, p, None, None, None, means);
    let r = predict_analytic(AnalyticModel::Expon, &req, &[1.0], false);
    rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}

// ---------------------------------------------------------------------------
// Registration.
// ---------------------------------------------------------------------------

/// Python module definition.
///
/// B1: the extension module is private (`fitdistcp._fitdistcp`); the public
/// reference API is provided by the thin Python submodules under
/// `python/fitdistcp/`. `pyproject.toml` sets `module-name =
/// "fitdistcp._fitdistcp"`, so this must export `PyInit__fitdistcp`.

// ---------------------------------------------------------------------------
// R2 generated reference wrappers.
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_cauchy_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || Cauchy,
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_cauchy_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || Cauchy, RHP_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_cauchy_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || Cauchy, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_cauchy_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || Cauchy, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_cauchy_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || Cauchy)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_logis_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || Logistic,
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_logis_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || Logistic, RHP_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_logis_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || Logistic, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_logis_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || Logistic, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_logis_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || Logistic)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kloc=0.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_frechet_k1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || FrechetK1::new(kloc),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kloc=0.0))]
fn pdf_frechet_k1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || FrechetK1::new(kloc),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kloc=0.0))]
fn cdf_frechet_k1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || FrechetK1::new(kloc),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true, kloc=0.0))]
fn rvs_frechet_k1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || FrechetK1::new(kloc),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, kloc=0.0))]
fn theta_frechet_k1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || FrechetK1::new(kloc))
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_halfnorm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || HalfNormal,
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_halfnorm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || HalfNormal, RHP_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_halfnorm_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || HalfNormal, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_halfnorm_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || HalfNormal, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_halfnorm_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || HalfNormal)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_unif_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let req = make_request(
        x.clone(),
        Vec::new(),
        p.as_slice()?.to_vec(),
        None,
        None,
        None,
        None,
    );
    let r = predict_uniform(&req);
    let r = apply_fit_diagnostics(r, &Uniform, &req, diagnostics);
    ref_ppf_dict(py, &r, Uniform, &x, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_unif_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let req = make_request(x, y, vec![0.5], None, None, None, None);
    let r = predict_uniform(&req);
    ref_pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_unif_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (ru, ru_nsamples);
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None, None);
    let r = predict_uniform(&req);
    let (ml_cdf, cp_cdf) = uniform_analytic_cdfs(&x, &y);
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_unif_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = ru;
    let x = x.as_slice()?.to_vec();
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let req = make_request(x.clone(), x, p, None, None, None, None);
    let r = predict_uniform(&req);
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, ANALYTIC_CPMETHOD);
    }
    ref_rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_unif_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || Uniform)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kscale=1.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_pareto_k2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || ParetoK2::new(kscale),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kscale=1.0))]
fn pdf_pareto_k2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || ParetoK2::new(kscale),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kscale=1.0))]
fn cdf_pareto_k2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || ParetoK2::new(kscale),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true, kscale=1.0))]
fn rvs_pareto_k2_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || ParetoK2::new(kscale),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, kscale=1.0))]
fn theta_pareto_k2_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || ParetoK2::new(kscale))
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kbeta=4.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_gnorm_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kbeta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || GnormK3::new(kbeta),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kbeta=4.0))]
fn pdf_gnorm_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kbeta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GnormK3::new(kbeta),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kbeta=4.0))]
fn cdf_gnorm_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kbeta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GnormK3::new(kbeta),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true, kbeta=4.0))]
fn rvs_gnorm_k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
    kbeta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || GnormK3::new(kbeta),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, kbeta=4.0))]
fn theta_gnorm_k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    kbeta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || GnormK3::new(kbeta))
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kdf=5.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_lst_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || LstK3::new(kdf),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kdf=5.0))]
fn pdf_lst_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || LstK3::new(kdf),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kdf=5.0))]
fn cdf_lst_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || LstK3::new(kdf),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true, kdf=5.0))]
fn rvs_lst_k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || LstK3::new(kdf), RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, kdf=5.0))]
fn theta_lst_k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || LstK3::new(kdf))
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kshape=0.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_gev_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || GevK3::new(kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    out.3
        .set_item("revert2ml", GevK3::new(kshape).revert2ml())?;
    Ok(out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kshape=0.0))]
fn pdf_gev_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GevK3::new(kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    out.3
        .set_item("revert2ml", GevK3::new(kshape).revert2ml())?;
    Ok(out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000, kshape=0.0))]
fn cdf_gev_k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GevK3::new(kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    out.set_item("revert2ml", GevK3::new(kshape).revert2ml())?;
    Ok(out)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true, kshape=0.0))]
fn rvs_gev_k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || GevK3::new(kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    out.set_item("revert2ml", GevK3::new(kshape).revert2ml())?;
    Ok(out)
}
#[pyfunction]
#[pyo3(signature = (n, x, kshape=0.0))]
fn theta_gev_k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || GevK3::new(kshape))
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_invgamma_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || InvGamma,
        ADHOC_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_invgamma_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || InvGamma, ADHOC_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_invgamma_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || InvGamma, ADHOC_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_invgamma_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || InvGamma, ADHOC_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_invgamma_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || InvGamma)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_invgauss_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || InvGauss,
        ADHOC_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_invgauss_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || InvGauss, ADHOC_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_invgauss_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || InvGauss, ADHOC_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_invgauss_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || InvGauss, ADHOC_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_invgauss_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || InvGauss)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_norm_dmgs_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || NormDmgs,
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_norm_dmgs_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || NormDmgs, RHP_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_norm_dmgs_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || NormDmgs, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_norm_dmgs_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || NormDmgs, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_norm_dmgs_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || NormDmgs)
}

#[pyfunction]
#[pyo3(signature = (x, p, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_lnorm_dmgs_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    ppf_model_ref(
        py,
        x,
        p.as_slice()?.to_vec(),
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || LnormDmgs,
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn pdf_lnorm_dmgs_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    pdf_model_ref(py, x, y, ru, ru_nsamples, || LnormDmgs, RHP_DMGS_CPMETHOD).map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, y=None, ru=false, ru_nsamples=1000))]
fn cdf_lnorm_dmgs_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    cdf_model_ref(py, x, y, ru, ru_nsamples, || LnormDmgs, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, ru=false, mlcp=true))]
fn rvs_lnorm_dmgs_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    rvs_model_ref(py, n, x, ru, mlcp, || LnormDmgs, RHP_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x))]
fn theta_lnorm_dmgs_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    theta_model_ref(py, n, x, || LnormDmgs)
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_exp_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || ExpP1::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_exp_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || ExpP1::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_exp_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || ExpP1::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true))]
fn rvs_exp_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || ExpP1::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_exp_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || ExpP1::new(t, t0, n0.unwrap_or(1.0)))
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kscale=1.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_pareto_p1k2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || ParetoP1K2::new(t, t0, n0.unwrap_or(1.0), kscale),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kscale=1.0))]
#[allow(clippy::too_many_arguments)]
fn pdf_pareto_p1k2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || ParetoP1K2::new(t, t0, n0.unwrap_or(1.0), kscale),
        CRHPFLAT_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kscale=1.0))]
#[allow(clippy::too_many_arguments)]
fn cdf_pareto_p1k2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || ParetoP1K2::new(t, t0, n0.unwrap_or(1.0), kscale),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true, kscale=1.0))]
fn rvs_pareto_p1k2_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || ParetoP1K2::new(t, t0, n0.unwrap_or(1.0), kscale),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, kscale=1.0))]
fn theta_pareto_p1k2_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    kscale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || {
        ParetoP1K2::new(t, t0, n0.unwrap_or(1.0), kscale)
    })
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_lnorm_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = LnormP1::new(t, t0, n0.unwrap_or(1.0));
    let raw = predict_lnorm_p1(&model, &req);
    let raw = apply_fit_diagnostics(raw, &model, &req, diagnostics);
    let d = ref_ppf_dict(py, &raw, model.clone(), &x, ANALYTIC_CPMETHOD)?;
    let r = decenter_fit(&raw, model.mean_t());
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_lnorm_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = LnormP1::new(t, t0, n0.unwrap_or(1.0));
    let raw = predict_lnorm_p1(&model, &req);
    let r = decenter_fit(&raw, model.mean_t());
    ref_pdf_dict(py, &r, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_lnorm_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x.clone(), y.clone(), vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = LnormP1::new(t, t0, n0.unwrap_or(1.0));
    let raw = predict_lnorm_p1(&model, &req);
    let ml_cdf = cdf_at(&model, &raw.ml_params, &y);
    let cp_cdf = lnorm_p1_analytic_cp_cdf(&model, &raw.ml_params, &y);
    let r = decenter_fit(&raw, model.mean_t());
    ref_cdf_dict(py, &r, ml_cdf, cp_cdf, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true))]
fn rvs_lnorm_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    let x = x.as_slice()?.to_vec();
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let model = LnormP1::new(t, t0, n0.unwrap_or(1.0));
    let raw = predict_lnorm_p1(&model, &req);
    let r = decenter_fit(&raw, model.mean_t());
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, ANALYTIC_CPMETHOD);
    }
    ref_rvs_dict(py, &r, ANALYTIC_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_lnorm_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let x = x.as_slice()?.to_vec();
    let mut req = make_request(x, Vec::new(), vec![0.5], None, None, None, None);
    req.ru = ru_config(true, n);
    let model = LnormP1::new(t, 0.0, 1.0);
    let r = predict_lnorm_p1(&model, &req);
    let d = PyDict::new(py);
    put_theta_samples(py, &d, &r.theta_samples)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_logis_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || LogisP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_logis_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || LogisP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_logis_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || LogisP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true))]
fn rvs_logis_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || LogisP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_logis_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || LogisP1::new(t, t0, n0.unwrap_or(1.0)))
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_cauchy_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || CauchyP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_cauchy_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || CauchyP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_cauchy_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || CauchyP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true))]
fn rvs_cauchy_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || CauchyP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_cauchy_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || CauchyP1::new(t, t0, n0.unwrap_or(1.0)))
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_gumbel_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || GumbelP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_gumbel_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GumbelP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_gumbel_p1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GumbelP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true))]
fn rvs_gumbel_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || GumbelP1::new(t, t0, n0.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_gumbel_p1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || GumbelP1::new(t, t0, n0.unwrap_or(1.0)))
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kloc=0.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_frechet_p2k1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || FrechetP2K1::new(t, t0, n0.unwrap_or(1.0), kloc),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kloc=0.0))]
#[allow(clippy::too_many_arguments)]
fn pdf_frechet_p2k1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || FrechetP2K1::new(t, t0, n0.unwrap_or(1.0), kloc),
        CRHPFLAT_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kloc=0.0))]
#[allow(clippy::too_many_arguments)]
fn cdf_frechet_p2k1_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || FrechetP2K1::new(t, t0, n0.unwrap_or(1.0), kloc),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true, kloc=0.0))]
fn rvs_frechet_p2k1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || FrechetP2K1::new(t, t0, n0.unwrap_or(1.0), kloc),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, kloc=0.0))]
fn theta_frechet_p2k1_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    kloc: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || {
        FrechetP2K1::new(t, t0, n0.unwrap_or(1.0), kloc)
    })
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_weibull_p2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || WeibullP2::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_weibull_p2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || WeibullP2::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_weibull_p2_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || WeibullP2::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true))]
fn rvs_weibull_p2_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || WeibullP2::new(t, t0, n0.unwrap_or(1.0)),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_weibull_p2_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || WeibullP2::new(t, t0, n0.unwrap_or(1.0)))
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kshape=0.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_gev_p1k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || GevP1K3::new(t, t0, n0.unwrap_or(1.0), kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kshape=0.0))]
#[allow(clippy::too_many_arguments)]
fn pdf_gev_p1k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GevP1K3::new(t, t0, n0.unwrap_or(1.0), kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kshape=0.0))]
#[allow(clippy::too_many_arguments)]
fn cdf_gev_p1k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GevP1K3::new(t, t0, n0.unwrap_or(1.0), kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true, kshape=0.0))]
fn rvs_gev_p1k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || GevP1K3::new(t, t0, n0.unwrap_or(1.0), kshape),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, kshape=0.0))]
fn theta_gev_p1k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    kshape: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || GevP1K3::new(t, t0, n0.unwrap_or(1.0), kshape))
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000, kdf=10.0))]
#[allow(clippy::too_many_arguments)]
fn ppf_lst_p1k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0v = maket0(&t, t0, n0)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let t0 = t0v;
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || LstP1K3::new(t, t0, n0.unwrap_or(1.0), kdf),
        RHP_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let mean_t = model.mean_t();
    let r = decenter_fit(&raw, mean_t);
    // Rebuild using the decentered parameter values while retaining the arrays
    // already produced by the shared dictionary helper.
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kdf=10.0))]
#[allow(clippy::too_many_arguments)]
fn pdf_lst_p1k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || LstP1K3::new(t, t0, n0.unwrap_or(1.0), kdf),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, y=None, ru=false, ru_nsamples=1000, kdf=10.0))]
#[allow(clippy::too_many_arguments)]
fn cdf_lst_p1k3_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || LstP1K3::new(t, t0, n0.unwrap_or(1.0), kdf),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, t0=None, n0=None, ru=false, mlcp=true, kdf=10.0))]
fn rvs_lst_p1k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    t0: Option<f64>,
    n0: Option<f64>,
    ru: bool,
    mlcp: bool,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = maket0(&t, t0, n0)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || LstP1K3::new(t, t0, n0.unwrap_or(1.0), kdf),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, kdf=10.0))]
fn theta_lst_p1k3_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    kdf: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = t.as_slice()?.to_vec();
    let t0 = 0.0;
    let n0 = Some(1.0);
    theta_model_ref(py, n, x, || LstP1K3::new(t, t0, n0.unwrap_or(1.0), kdf))
}

#[pyfunction]
#[pyo3(signature = (x, t1, t2, t01=None, n01=None, t02=None, n02=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_norm_p12_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let out = ppf_model_ref(
        py,
        x,
        p,
        waicscores,
        logscores,
        ru,
        ru_nsamples,
        || NormalP12::new(t1, t2, t01v, t02v, n01.unwrap_or(1.0), n02.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )?;
    let (raw, _req, model, d) = out;
    let r = decenter_fit_pairs(&raw, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t01=None, n01=None, t02=None, n02=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_norm_p12_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || NormalP12::new(t1, t2, t01v, t02v, n01.unwrap_or(1.0), n02.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t01=None, n01=None, t02=None, n02=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_norm_p12_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || NormalP12::new(t1, t2, t01v, t02v, n01.unwrap_or(1.0), n02.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t1, t2, t01=None, n01=None, t02=None, n02=None, ru=false, mlcp=true))]
#[allow(clippy::too_many_arguments)]
fn rvs_norm_p12_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || NormalP12::new(t1, t2, t01v, t02v, n01.unwrap_or(1.0), n02.unwrap_or(1.0)),
        RHP_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t1, t2))]
#[allow(clippy::too_many_arguments)]
fn theta_norm_p12_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    theta_model_ref(py, n, x, || NormalP12::new(t1, t2, 0.0, 0.0, 1.0, 1.0))
}

#[pyfunction]
#[pyo3(signature = (x, t1, t2, t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_gev_p123_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t3: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    t03: Option<f64>,
    n03: Option<f64>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t3 = t3.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    let t03v = maket0(&t3, t03, n03)?;
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = GenExtremeP123::new(
        t1,
        t2,
        t3,
        t01v,
        t02v,
        t03v,
        n01.unwrap_or(1.0),
        n02.unwrap_or(1.0),
        n03.unwrap_or(1.0),
    );
    let init = model.setics(&req.y, &[]);
    let raw = predict_gev_p123(&model, &req, &init);
    let raw = apply_fit_diagnostics(raw, &model, &req, diagnostics);
    let d = ref_ppf_dict(py, &raw, model.clone(), &x, CRHPFLAT_DMGS_CPMETHOD)?;
    // The reference `qgev_p123_cp` decenters only location and log-scale in
    // the returned `ml_params`; its shape intercept remains centered.
    let r = decenter_fit_pairs(&raw, &[(0, 1, model.mean_t1()), (2, 3, model.mean_t2())]);
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn pdf_gev_p123_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t3: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    t03: Option<f64>,
    n03: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t3 = t3.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    let t03v = maket0(&t3, t03, n03)?;
    let x = x.as_slice()?.to_vec();
    let y = match y {
        Some(v) => v.as_slice()?.to_vec(),
        None => x.clone(),
    };
    let mut req = make_request(x, y, vec![0.5], None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = GenExtremeP123::new(
        t1,
        t2,
        t3,
        t01v,
        t02v,
        t03v,
        n01.unwrap_or(1.0),
        n02.unwrap_or(1.0),
        n03.unwrap_or(1.0),
    );
    let init = model.setics(&req.y, &[]);
    let raw = predict_gev_p123(&model, &req, &init);
    let r = decenter_fit_pairs(
        &raw,
        [
            (0, 1, model.mean_t1()),
            (2, 3, model.mean_t2()),
            (4, 5, model.mean_t3()),
        ]
        .as_slice(),
    );
    ref_pdf_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (x, t1, t2, t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, y=None, ru=false, ru_nsamples=1000))]
#[allow(clippy::too_many_arguments)]
fn cdf_gev_p123_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t3: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    t03: Option<f64>,
    n03: Option<f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t3 = t3.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    let t03v = maket0(&t3, t03, n03)?;
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || {
            GenExtremeP123::new(
                t1,
                t2,
                t3,
                t01v,
                t02v,
                t03v,
                n01.unwrap_or(1.0),
                n02.unwrap_or(1.0),
                n03.unwrap_or(1.0),
            )
        },
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t1, t2, t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, ru=false, mlcp=true))]
#[allow(clippy::too_many_arguments)]
fn rvs_gev_p123_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t3: PyReadonlyArray1<'py, f64>,
    t01: Option<f64>,
    n01: Option<f64>,
    t02: Option<f64>,
    n02: Option<f64>,
    t03: Option<f64>,
    n03: Option<f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t3 = t3.as_slice()?.to_vec();
    let t01v = maket0(&t1, t01, n01)?;
    let t02v = maket0(&t2, t02, n02)?;
    let t03v = maket0(&t3, t03, n03)?;
    let x = x.as_slice()?.to_vec();
    let p = if mlcp {
        rvs_uniform_probs(py, n)?
    } else {
        vec![0.5]
    };
    let mut req = make_request(x.clone(), x, p, None, None, None, None);
    req.ru = ru_config(ru, n);
    let model = GenExtremeP123::new(
        t1,
        t2,
        t3,
        t01v,
        t02v,
        t03v,
        n01.unwrap_or(1.0),
        n02.unwrap_or(1.0),
        n03.unwrap_or(1.0),
    );
    let init = model.setics(&req.y, &[]);
    let raw = predict_gev_p123(&model, &req, &init);
    let r = decenter_fit_pairs(
        &raw,
        [
            (0, 1, model.mean_t1()),
            (2, 3, model.mean_t2()),
            (4, 5, model.mean_t3()),
        ]
        .as_slice(),
    );
    if !mlcp {
        return ref_rvs_ru_only_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD);
    }
    ref_rvs_dict(py, &r, CRHPFLAT_DMGS_CPMETHOD)
}
#[pyfunction]
#[pyo3(signature = (n, x, t1, t2, t3))]
#[allow(clippy::too_many_arguments)]
fn theta_gev_p123_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t1: PyReadonlyArray1<'py, f64>,
    t2: PyReadonlyArray1<'py, f64>,
    t3: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let t1 = t1.as_slice()?.to_vec();
    let t2 = t2.as_slice()?.to_vec();
    let t3 = t3.as_slice()?.to_vec();
    theta_model_ref(py, n, x, || {
        GenExtremeP123::new(t1, t2, t3, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    })
}

#[pyfunction]
#[pyo3(signature = (x, t, t0=None, n0=None, p=None, waicscores=false, logscores=false, ru=false, ru_nsamples=100000))]
#[allow(clippy::too_many_arguments)]
fn ppf_gev_p1n_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
    t0: Option<PyReadonlyArray1<'py, f64>>,
    n0: Option<PyReadonlyArray1<'py, f64>>,
    p: Option<PyReadonlyArray1<'py, f64>>,
    waicscores: bool,
    logscores: bool,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let cols = predictor_columns(t);
    let t0v = t0
        .map(|v| v.as_slice().map(|z| z.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let n0v_in = n0
        .map(|v| v.as_slice().map(|z| z.to_vec()))
        .transpose()?
        .unwrap_or_default();
    let mut points = Vec::new();
    let mut indexes = Vec::new();
    for (j, col) in cols.iter().enumerate() {
        let nv = n0v_in.get(j).copied();
        points.push(maket0(col, t0v.get(j).copied(), nv)?);
        indexes.push(nv.unwrap_or(1.0));
    }
    let p = match p {
        Some(v) => v.as_slice()?.to_vec(),
        None => (1..10).map(|i| i as f64 * 0.1).collect(),
    };
    let diagnostics = diagnostics_request(waicscores, logscores);
    let x = x.as_slice()?.to_vec();
    let mut req = make_request(x.clone(), Vec::new(), p, None, None, None, None);
    req.ru = ru_config(ru, ru_nsamples);
    let model = GenExtremeP1N::new(cols, points, indexes);
    let init = model.setics(&req.y, &[]);
    let raw = predict_gev_p1n(&model, &req, &init);
    let raw = apply_fit_diagnostics(raw, &model, &req, diagnostics);
    let d = ref_ppf_dict(py, &raw, model.clone(), &x, CRHPFLAT_DMGS_CPMETHOD)?;
    let pairs: Vec<_> = (0..model.nt())
        .map(|j| (0, j + 1, model.mean_t(j)))
        .collect();
    let r = decenter_fit_pairs(&raw, &pairs);
    put_arr(py, &d, "ml_params", r.ml_params)?;
    put_arr(py, &d, "cp_params", r.cp_params)?;
    Ok(d)
}
#[pyfunction]
#[pyo3(signature = (x, t, y=None, ru=false, ru_nsamples=1000))]
fn pdf_gev_p1n_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let cols = predictor_columns(t);
    let nt = cols.len();
    pdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GenExtremeP1N::new(cols, vec![0.0; nt], vec![1.0; nt]),
        CRHPFLAT_DMGS_CPMETHOD,
    )
    .map(|out| out.3)
}
#[pyfunction]
#[pyo3(signature = (x, t, y=None, ru=false, ru_nsamples=1000))]
fn cdf_gev_p1n_ref<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
    y: Option<PyReadonlyArray1<'py, f64>>,
    ru: bool,
    ru_nsamples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let cols = predictor_columns(t);
    let nt = cols.len();
    cdf_model_ref(
        py,
        x,
        y,
        ru,
        ru_nsamples,
        || GenExtremeP1N::new(cols, vec![0.0; nt], vec![1.0; nt]),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t, ru=false, mlcp=true))]
fn rvs_gev_p1n_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
    ru: bool,
    mlcp: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cols = predictor_columns(t);
    let nt = cols.len();
    rvs_model_ref(
        py,
        n,
        x,
        ru,
        mlcp,
        || GenExtremeP1N::new(cols, vec![0.0; nt], vec![1.0; nt]),
        CRHPFLAT_DMGS_CPMETHOD,
    )
}
#[pyfunction]
#[pyo3(signature = (n, x, t))]
fn theta_gev_p1n_ref<'py>(
    py: Python<'py>,
    n: usize,
    x: PyReadonlyArray1<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let cols = predictor_columns(t);
    let nt = cols.len();
    theta_model_ref(py, n, x, || {
        GenExtremeP1N::new(cols, vec![0.0; nt], vec![1.0; nt])
    })
}

#[pymodule]
fn _fitdistcp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Phase 0 smoke tests.
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(add_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(sum_values, m)?)?;

    // B2: reference-named functions (delegated to by the Python submodules).
    // norm
    m.add_function(wrap_pyfunction!(ppf_norm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_norm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_norm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_norm_ref, m)?)?;
    // expon
    m.add_function(wrap_pyfunction!(ppf_expon_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_expon_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_expon_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_expon_ref, m)?)?;
    // lnorm
    m.add_function(wrap_pyfunction!(ppf_lnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_lnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_lnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_lnorm_ref, m)?)?;
    // gumbel
    m.add_function(wrap_pyfunction!(ppf_gumbel_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gumbel_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gumbel_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gumbel_ref, m)?)?;
    // weibull
    m.add_function(wrap_pyfunction!(ppf_weibull_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_weibull_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_weibull_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_weibull_ref, m)?)?;
    // gamma
    m.add_function(wrap_pyfunction!(ppf_gamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gamma_ref, m)?)?;
    // genextreme
    m.add_function(wrap_pyfunction!(ppf_genextreme_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_genextreme_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_genextreme_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_genextreme_ref, m)?)?;
    // genpareto
    m.add_function(wrap_pyfunction!(ppf_genpareto_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_genpareto_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_genpareto_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_genpareto_ref, m)?)?;
    // genextreme_p1
    m.add_function(wrap_pyfunction!(ppf_genextreme_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_genextreme_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_genextreme_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_genextreme_p1_ref, m)?)?;
    // genextreme_p12
    m.add_function(wrap_pyfunction!(ppf_genextreme_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_genextreme_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_genextreme_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_genextreme_p12_ref, m)?)?;

    // R2 generated reference families
    m.add_function(wrap_pyfunction!(ppf_cauchy_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_cauchy_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_cauchy_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_cauchy_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_cauchy_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_logis_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_logis_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_logis_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_logis_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_logis_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_frechet_k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_frechet_k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_frechet_k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_frechet_k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_frechet_k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_halfnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_halfnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_halfnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_halfnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_halfnorm_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_unif_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_unif_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_unif_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_unif_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_unif_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_pareto_k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_pareto_k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_pareto_k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_pareto_k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_pareto_k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_gnorm_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gnorm_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gnorm_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gnorm_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_gnorm_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_lst_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_lst_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_lst_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_lst_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_lst_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_gev_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gev_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gev_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gev_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_gev_k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_invgamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_invgamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_invgamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_invgamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_invgamma_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_invgauss_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_invgauss_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_invgauss_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_invgauss_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_invgauss_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_norm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_norm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_norm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_norm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_norm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_lnorm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_lnorm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_lnorm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_lnorm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_lnorm_dmgs_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_exp_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_exp_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_exp_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_exp_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_exp_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_pareto_p1k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_pareto_p1k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_pareto_p1k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_pareto_p1k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_pareto_p1k2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_lnorm_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_lnorm_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_lnorm_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_lnorm_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_lnorm_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_logis_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_logis_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_logis_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_logis_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_logis_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_cauchy_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_cauchy_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_cauchy_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_cauchy_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_cauchy_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_gumbel_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gumbel_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gumbel_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gumbel_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_gumbel_p1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_frechet_p2k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_frechet_p2k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_frechet_p2k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_frechet_p2k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_frechet_p2k1_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_weibull_p2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_weibull_p2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_weibull_p2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_weibull_p2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_weibull_p2_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_gev_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gev_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gev_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gev_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_gev_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_lst_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_lst_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_lst_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_lst_p1k3_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_lst_p1k3_ref, m)?)?;

    // R2 multi-predictor reference families
    m.add_function(wrap_pyfunction!(ppf_norm_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_norm_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_norm_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_norm_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_norm_p12_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_gev_p123_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gev_p123_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gev_p123_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gev_p123_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_gev_p123_ref, m)?)?;
    m.add_function(wrap_pyfunction!(ppf_gev_p1n_ref, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gev_p1n_ref, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gev_p1n_ref, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gev_p1n_ref, m)?)?;
    m.add_function(wrap_pyfunction!(theta_gev_p1n_ref, m)?)?;

    // reltest
    m.add_function(wrap_pyfunction!(reltest_ref, m)?)?;

    // norm
    m.add_function(wrap_pyfunction!(ppf_norm, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_norm, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_norm, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_norm, m)?)?;

    // norm_p1
    m.add_function(wrap_pyfunction!(ppf_norm_p1, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_norm_p1, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_norm_p1, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_norm_p1, m)?)?;

    // gev
    m.add_function(wrap_pyfunction!(ppf_gev, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gev, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gev, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gev, m)?)?;

    // gev_p1
    m.add_function(wrap_pyfunction!(ppf_gev_p1, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gev_p1, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gev_p1, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gev_p1, m)?)?;

    // gpd_k1
    m.add_function(wrap_pyfunction!(ppf_gpd_k1, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gpd_k1, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gpd_k1, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gpd_k1, m)?)?;

    // gumbel
    m.add_function(wrap_pyfunction!(ppf_gumbel, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gumbel, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gumbel, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gumbel, m)?)?;

    // lnorm
    m.add_function(wrap_pyfunction!(ppf_lnorm, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_lnorm, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_lnorm, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_lnorm, m)?)?;

    // weibull
    m.add_function(wrap_pyfunction!(ppf_weibull, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_weibull, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_weibull, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_weibull, m)?)?;

    // gamma
    m.add_function(wrap_pyfunction!(ppf_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_gamma, m)?)?;

    // exp
    m.add_function(wrap_pyfunction!(ppf_exp, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_exp, m)?)?;
    m.add_function(wrap_pyfunction!(cdf_exp, m)?)?;
    m.add_function(wrap_pyfunction!(rvs_exp, m)?)?;

    Ok(())
}
