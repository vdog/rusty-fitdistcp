//! Optional `q/d/p/r/t***_cp` outputs (roadmap phase R3).
//!
//! - **Bootstrap** (`boot`/`nboot`): the reference `*_boot` helpers resample the
//!   data with replacement, refit by maximum likelihood, and return the fitted
//!   parameter vectors; `bs_pdf`/`bs_cdf` average the model density/CDF over
//!   those vectors and `bs_quantiles` are Hazen quantiles of one predictive
//!   deviate per vector.
//! - **PWM** (`pwm`): the probability-weighted-moment GEV estimator used by the
//!   reference through `fExtremes::gevFit(type = "pwm")`.
//! - **Custom prior / extra models** (`customprior`/`extramodels`): DMGS
//!   quantiles with a caller-supplied log-prior slope and, for the Laplace
//!   variants, a zeroed third-derivative tensor.
//!
//! Everything here is deterministic: resampling uses the explicit-seed
//! [`XorShift64Star`] stream, never a process-global RNG.

use crate::dmgs::sampling::XorShift64Star;
use crate::dmgs::{DmgsIntegrator, DmgsModel};
use crate::models::Derivatives;

/// Default seed for the bootstrap resampling stream.
pub const DEFAULT_BOOT_SEED: u64 = 0x0b00_7517_a9c0_ffee;

/// Bootstrap output: fitted parameter vectors plus the predictive summaries.
#[derive(Debug, Clone, PartialEq)]
pub struct BootstrapResult {
    /// One fitted parameter vector per resample (reference `sim_vals`).
    pub theta_samples: Vec<Vec<f64>>,
    /// Sample-averaged density at the prediction points (`bs_pdf`).
    pub bs_pdf: Vec<f64>,
    /// Sample-averaged CDF at the prediction points (`bs_cdf`).
    pub bs_cdf: Vec<f64>,
    /// One predictive deviate per resample (`bs_deviates`).
    pub bs_deviates: Vec<f64>,
    /// Hazen quantiles of the deviates at the requested levels (`bs_quantiles`).
    pub bs_quantiles: Vec<f64>,
}

/// Draw `nboot` index vectors of length `n`, sampling with replacement.
pub fn bootstrap_indices(n: usize, nboot: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = XorShift64Star::new(seed);
    (0..nboot)
        .map(|_| {
            (0..n)
                .map(|_| ((rng.uniform() * n as f64) as usize).min(n.saturating_sub(1)))
                .collect()
        })
        .collect()
}

/// Nonparametric bootstrap of the maximum-likelihood parameters.
///
/// Each of the `nboot` resamples of `y` is refitted from `init` (the model's
/// `setics` heuristic is applied by [`crate::mle::fit`]). Rows whose refit is
/// non-finite or outside the model's parameter space for that resample are
/// returned as `NaN` so the row count always equals `nboot`.
pub fn bootstrap<M: Derivatives>(
    model: &M,
    y: &[f64],
    init: &[f64],
    nboot: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    bootstrap_indices(y.len(), nboot, seed)
        .into_iter()
        .map(|index| {
            let by: Vec<f64> = index.into_iter().map(|i| y[i]).collect();
            // A non-finite observation leaves the optimizer at its start,
            // which must not be reported as a fit.
            if by.is_empty() || by.iter().any(|v| !v.is_finite()) {
                return vec![f64::NAN; model.n_params()];
            }
            // One distinct value cannot identify two or more parameters (no
            // positive-scale normal maximum exists), though it does identify
            // a single one such as an exponential rate.
            if model.n_params() > 1 && is_constant(&by) {
                return vec![f64::NAN; model.n_params()];
            }
            let params = crate::mle::fit(model, &by, init).ml_params;
            if params.iter().all(|v| v.is_finite()) && model.valid_params_for(&params, &by) {
                params
            } else {
                vec![f64::NAN; model.n_params()]
            }
        })
        .collect()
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

/// Bootstrap the model and summarize the predictive distribution.
///
/// `x` are the density/CDF evaluation points and `p` the quantile levels.
/// Resamples whose refit is non-finite or outside the model's parameter space
/// are excluded from the averages and the quantiles; `bs_deviates` keeps one
/// slot per resample, `NaN` for an excluded one.
pub fn bootstrap_predict<M: DmgsModel>(
    model: &M,
    y: &[f64],
    init: &[f64],
    x: &[f64],
    p: &[f64],
    nboot: usize,
    seed: u64,
) -> BootstrapResult {
    let theta_samples = bootstrap(model, y, init, nboot, seed);
    let valid: Vec<&Vec<f64>> = theta_samples
        .iter()
        .filter(|th| th.iter().all(|v| v.is_finite()) && model.valid_params(th))
        .collect();
    let average = |eval: &dyn Fn(f64, &[f64]) -> f64| -> Vec<f64> {
        if valid.is_empty() {
            return vec![f64::NAN; x.len()];
        }
        x.iter()
            .map(|&xi| valid.iter().map(|th| eval(xi, th)).sum::<f64>() / valid.len() as f64)
            .collect()
    };
    let bs_pdf = average(&|xi, th| model.pdf(xi, th));
    let bs_cdf = average(&|xi, th| model.cdf(xi, th));
    let mut rng = XorShift64Star::new(seed ^ 0xfeed_5eed_cafe_beef);
    let bs_deviates: Vec<f64> = theta_samples
        .iter()
        .map(|th| {
            let u = rng.uniform();
            if th.iter().all(|v| v.is_finite()) && model.valid_params(th) {
                model.quantile(u, th)
            } else {
                f64::NAN
            }
        })
        .collect();
    let mut sorted: Vec<f64> = bs_deviates
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let bs_quantiles = p.iter().map(|&pi| hazen_quantile(&sorted, pi)).collect();
    BootstrapResult {
        theta_samples,
        bs_pdf,
        bs_cdf,
        bs_deviates,
        bs_quantiles,
    }
}

/// Probability-weighted-moment GEV parameters `[mu, sigma, xi]`.
///
/// This is the estimator behind `fExtremes::gevFit(type = "pwm")`, which the
/// reference `gev_pwm_params` calls: with the unbiased sample moments
/// `w_r = E[X F(X)^r]`, the shape solves
/// `(3^xi - 1)/(2^xi - 1) = (3 w2 - w0)/(2 w1 - w0)` on `[-5, 5]`, then
/// `sigma = (2 w1 - w0) xi / (Gamma(1 - xi) (2^xi - 1))` and
/// `mu = w0 + sigma (1 - Gamma(1 - xi)) / xi`.
///
/// The root is found to machine precision (the reference's `uniroot` stops at
/// its default `~1.2e-4` tolerance). Returns `NaN`s when fewer than three
/// observations are supplied or no root is bracketed.
pub fn gev_pwm_params(x: &[f64]) -> [f64; 3] {
    let n = x.len();
    if n < 3 || x.iter().any(|v| !v.is_finite()) {
        return [f64::NAN; 3];
    }
    let mut sorted = x.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let nf = n as f64;
    let (mut w0, mut w1, mut w2) = (0.0, 0.0, 0.0);
    for (i, &v) in sorted.iter().enumerate() {
        let i = i as f64;
        w0 += v;
        w1 += v * i / (nf - 1.0);
        w2 += v * i * (i - 1.0) / ((nf - 1.0) * (nf - 2.0));
    }
    w0 /= nf;
    w1 /= nf;
    w2 /= nf;
    let target = (3.0 * w2 - w0) / (2.0 * w1 - w0);
    // (3^xi - 1)/(2^xi - 1), with its removable singularity at xi = 0.
    let ratio = |xi: f64| -> f64 {
        if xi.abs() < 1e-8 {
            3f64.ln() / 2f64.ln()
        } else {
            (xi * 3f64.ln()).exp_m1() / (xi * 2f64.ln()).exp_m1()
        }
    };
    let f = |xi: f64| ratio(xi) - target;
    let (mut lo, mut hi) = (-5.0_f64, 5.0_f64);
    let (flo, fhi) = (f(lo), f(hi));
    if !(flo.is_finite() && fhi.is_finite()) || flo * fhi > 0.0 {
        return [f64::NAN; 3];
    }
    // `ratio` is strictly increasing, so bisection converges to the unique root.
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == (fhi > 0.0) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let xi = 0.5 * (lo + hi);
    let l2 = 2.0 * w1 - w0;
    let (sigma, mu) = if xi.abs() < 1e-8 {
        // Gumbel limit: sigma = l2 / ln 2, mu = w0 - gamma_E * sigma.
        let sigma = l2 / 2f64.ln();
        (sigma, w0 - 0.577_215_664_901_532_9 * sigma)
    } else {
        let g = crate::special::gamma(1.0 - xi);
        let sigma = l2 * xi / (g * (xi * 2f64.ln()).exp_m1());
        (sigma, w0 + sigma * (1.0 - g) / xi)
    };
    // PWM estimates exist only for xi < 1; at the boundary (heavily tied
    // samples) Gamma(1 - xi) has a pole and the scale is not positive.
    if !(sigma.is_finite() && sigma > 0.0 && mu.is_finite()) {
        return [f64::NAN; 3];
    }
    [mu, sigma, xi]
}

fn is_constant(v: &[f64]) -> bool {
    v.windows(2).all(|w| w[0] == w[1])
}

/// Bootstrap of the `norm_p12` parameters with paired resampling.
///
/// Each resample draws `(y, t1, t2)` rows together, refits from the model's
/// regression start, and reports `[a, b, c, d]` in the caller's raw predictor
/// coordinates (`mean = a + b t1`, `log sd = c + d t2`), as the reference
/// `tnorm_p12_cp("boot", ...)` does after decentering. Rows whose refit is
/// non-finite are `NaN`. Returns no rows when the input lengths differ.
pub fn norm_p12_bootstrap(
    y: &[f64],
    t1: &[f64],
    t2: &[f64],
    nboot: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    use crate::models::NormalP12;
    if t1.len() != y.len() || t2.len() != y.len() {
        return Vec::new();
    }
    bootstrap_indices(y.len(), nboot, seed)
        .into_iter()
        .map(|index| {
            let by: Vec<f64> = index.iter().map(|&i| y[i]).collect();
            let bt1: Vec<f64> = index.iter().map(|&i| t1[i]).collect();
            let bt2: Vec<f64> = index.iter().map(|&i| t2[i]).collect();
            let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
            if !(finite(&by) && finite(&bt1) && finite(&bt2)) {
                return vec![f64::NAN; 4];
            }
            // A constant predictor leaves its slope unidentified.
            if is_constant(&by) || is_constant(&bt1) || is_constant(&bt2) {
                return vec![f64::NAN; 4];
            }
            let model = NormalP12::new(bt1, bt2, 0.0, 0.0, 1.0, 1.0);
            let init = model.setics(&by, &[]);
            let mut th = crate::mle::fit(&model, &by, &init).ml_params;
            if th.len() != 4 || !finite(&th) {
                return vec![f64::NAN; 4];
            }
            // The model centers each predictor by its (resample) mean.
            th[0] -= th[1] * model.mean_t1();
            th[2] -= th[3] * model.mean_t2();
            th
        })
        .collect()
}

/// Bootstrap predictive density and CDF of `norm_p12` at the points `x` for
/// the prediction point `(t01, t02)`, averaged over the finite rows of
/// `theta` (as returned by [`norm_p12_bootstrap`]). Returns `(bs_pdf, bs_cdf)`.
pub fn norm_p12_bootstrap_predict(
    theta: &[Vec<f64>],
    t01: f64,
    t02: f64,
    x: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let normal = crate::models::Normal;
    let valid: Vec<[f64; 2]> = theta
        .iter()
        .filter(|th| th.len() == 4 && th.iter().all(|v| v.is_finite()))
        .map(|th| [th[0] + t01 * th[1], (th[2] + t02 * th[3]).exp()])
        .filter(|ms| ms[1].is_finite() && ms[1] > 0.0)
        .collect();
    if valid.is_empty() {
        return (vec![f64::NAN; x.len()], vec![f64::NAN; x.len()]);
    }
    let nv = valid.len() as f64;
    let pdf = x
        .iter()
        .map(|&xi| {
            valid
                .iter()
                .map(|ms| DmgsModel::pdf(&normal, xi, ms))
                .sum::<f64>()
                / nv
        })
        .collect();
    let cdf = x
        .iter()
        .map(|&xi| {
            valid
                .iter()
                .map(|ms| DmgsModel::cdf(&normal, xi, ms))
                .sum::<f64>()
                / nv
        })
        .collect();
    (pdf, cdf)
}

/// Which third-derivative tensor a DMGS variant uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThirdDerivatives {
    /// The model's own tensor (the standard DMGS expansion).
    Model,
    /// A zero tensor (the reference's Laplace-method variants).
    Zero,
}

/// DMGS predictive quantiles with an explicit log-prior slope `lambdad`.
///
/// This is [`DmgsIntegrator::cp_quantiles`] with the prior slope (and
/// optionally the third-derivative tensor) replaced, which is how the
/// reference builds its `custom_quantiles`, `lp_quantiles`, `lp2_quantiles`
/// and `dpi_quantiles`. Returns `NaN`s when the observed information is
/// singular, or when `params` or `lambdad` do not have `model.n_params()`
/// entries.
pub fn dmgs_quantiles_with_prior<M: DmgsModel + Clone + Sync>(
    model: &M,
    params: &[f64],
    y: &[f64],
    p: &[f64],
    lambdad: &[f64],
    third: ThirdDerivatives,
) -> Vec<f64> {
    let dim = model.n_params();
    let nalpha = p.len();
    if lambdad.len() != dim || params.len() != dim {
        return vec![f64::NAN; nalpha];
    }
    let n = y.len() as f64;
    let integ = DmgsIntegrator::new(model.clone());
    let Some(lddi) = crate::dmgs::invert(&integ.normalized_ldd(params, y)) else {
        return vec![f64::NAN; nalpha];
    };
    let lddd = match third {
        ThirdDerivatives::Model => integ.normalized_lddd(params, y),
        ThirdDerivatives::Zero => vec![0.0; dim * dim * dim],
    };
    let mut mu1 = vec![0.0; dim * nalpha];
    let mut mu2 = vec![0.0; dim * dim * nalpha];
    let mut ml_q = vec![0.0; nalpha];
    let mut fhat = vec![0.0; nalpha];
    for (a, &pi) in p.iter().enumerate() {
        let q = model.quantile(pi, params);
        ml_q[a] = q;
        fhat[a] = model.pdf(q, params);
        let d1 = model.cdf_first_derivs(params, q);
        let d2 = model.cdf_second_derivs(params, q);
        for t in 0..dim {
            mu1[t * nalpha + a] = -d1[t];
        }
        for jr in 0..dim * dim {
            mu2[jr * nalpha + a] = -d2[jr];
        }
    }
    let dq = integ.dmgs_expansion(&lddi, &lddd, &mu1, lambdad, &mu2, dim, nalpha);
    (0..nalpha)
        .map(|a| ml_q[a] + dq[a] / (n * fhat[a]))
        .collect()
}

/// GEV quantiles under the CRHP prior with a custom shape slope
/// (`lambdad = [0, -1/sigma, customprior]`; reference `custom_quantiles`).
///
/// `params` is the fitted `[mu, sigma, xi]`. When the reference's `revert2ml`
/// guard fires the maximum-likelihood quantiles are returned, as in the
/// reference.
pub fn gev_custom_quantiles(params: &[f64], y: &[f64], p: &[f64], customprior: f64) -> Vec<f64> {
    let model = crate::models::GenExtreme;
    if params.len() != 3 {
        return vec![f64::NAN; p.len()];
    }
    if model.revert2ml(params[2]) {
        return p
            .iter()
            .map(|&pi| DmgsModel::quantile(&model, pi, params))
            .collect();
    }
    dmgs_quantiles_with_prior(
        &model,
        params,
        y,
        p,
        &[0.0, -1.0 / params[1], customprior],
        ThirdDerivatives::Model,
    )
}

/// The reference GPD `extramodels` quantiles.
#[derive(Debug, Clone, PartialEq)]
pub struct GpdExtraModels {
    /// Laplace's method: flat prior and zero third derivatives (`lp_quantiles`).
    pub lp_quantiles: Vec<f64>,
    /// Laplace's method with the `1/sigma` prior (`lp2_quantiles`).
    pub lp2_quantiles: Vec<f64>,
    /// `1/sigma` prior with a user shape slope (`dpi_quantiles`).
    pub dpi_quantiles: Vec<f64>,
}

/// GPD `extramodels` quantiles for fitted `params = [sigma, xi]`.
///
/// When the reference's `revert2ml` guard fires all three variants are the
/// maximum-likelihood quantiles, as in the reference.
pub fn gpd_extra_models(
    model: &crate::models::GenPareto,
    params: &[f64],
    y: &[f64],
    p: &[f64],
    customprior: f64,
) -> GpdExtraModels {
    if params.len() != 2 {
        let nan = vec![f64::NAN; p.len()];
        return GpdExtraModels {
            lp_quantiles: nan.clone(),
            lp2_quantiles: nan.clone(),
            dpi_quantiles: nan,
        };
    }
    if model.revert2ml(params[1]) {
        let ml: Vec<f64> = p
            .iter()
            .map(|&pi| DmgsModel::quantile(model, pi, params))
            .collect();
        return GpdExtraModels {
            lp_quantiles: ml.clone(),
            lp2_quantiles: ml.clone(),
            dpi_quantiles: ml,
        };
    }
    let rhp = -1.0 / params[0];
    let q =
        |lambdad: [f64; 2], third| dmgs_quantiles_with_prior(model, params, y, p, &lambdad, third);
    GpdExtraModels {
        lp_quantiles: q([0.0, 0.0], ThirdDerivatives::Zero),
        lp2_quantiles: q([rhp, 0.0], ThirdDerivatives::Zero),
        dpi_quantiles: q([rhp, customprior], ThirdDerivatives::Model),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{GenExtreme, GenPareto, Normal};

    fn gev_sample(n: usize, seed: u64, params: &[f64]) -> Vec<f64> {
        let mut rng = XorShift64Star::new(seed);
        (0..n)
            .map(|_| DmgsModel::quantile(&GenExtreme, rng.uniform(), params))
            .collect()
    }

    #[test]
    fn norm_p12_bootstrap_recovers_raw_coordinates() {
        let n = 200;
        let mut rng = XorShift64Star::new(11);
        let t1: Vec<f64> = (0..n).map(|i| 5.0 + i as f64 / 20.0).collect();
        let t2: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 / 13.0).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                // Sum of 12 uniforms minus 6: approximately standard normal.
                let z: f64 = (0..12).map(|_| rng.uniform()).sum::<f64>() - 6.0;
                1.0 + 0.5 * t1[i] + (-0.5 + 0.8 * t2[i]).exp() * z
            })
            .collect();
        let th = norm_p12_bootstrap(&y, &t1, &t2, 40, 3);
        assert_eq!(th.len(), 40);
        let mean = |k: usize| th.iter().map(|r| r[k]).sum::<f64>() / th.len() as f64;
        assert!((mean(0) - 1.0).abs() < 0.3, "a = {}", mean(0));
        assert!((mean(1) - 0.5).abs() < 0.05, "b = {}", mean(1));
        assert!((mean(2) + 0.5).abs() < 0.3, "c = {}", mean(2));
        assert!((mean(3) - 0.8).abs() < 0.4, "d = {}", mean(3));
        let grid = [-100.0, 5.0, 100.0];
        let (pdf, cdf) = norm_p12_bootstrap_predict(&th, 8.0, 0.5, &grid);
        assert!(pdf[1] > 0.0 && pdf[0] < 1e-12);
        assert!(cdf[0] < 1e-9 && cdf[2] > 1.0 - 1e-9 && cdf[1] > 0.0 && cdf[1] < 1.0);
        assert!(norm_p12_bootstrap(&y, &t1[..5], &t2, 3, 1).is_empty());
    }

    #[test]
    fn wrong_length_inputs_give_nan_not_a_panic() {
        let y = [1.0, 2.0, 3.5, 5.0];
        let p = [0.1, 0.9];
        let nan = |v: &[f64]| v.len() == 2 && v.iter().all(|x| x.is_nan());
        assert!(nan(&gev_custom_quantiles(&[1.0, 1.0], &y, &p, 0.0)));
        assert!(nan(
            &gpd_extra_models(&GenPareto, &[1.0], &y, &p, 0.0).dpi_quantiles
        ));
        assert!(nan(&dmgs_quantiles_with_prior(
            &Normal,
            &[2.0, 1.0],
            &y,
            &p,
            &[0.0],
            ThirdDerivatives::Zero
        )));
    }

    #[test]
    fn degenerate_resamples_are_not_counted() {
        // Two observations: half of the resamples repeat one value.
        let y = [1.0, 2.0];
        let rows = bootstrap(&crate::models::Normal, &y, &[0.0, 1.0], 40, 5);
        let idx = bootstrap_indices(2, 40, 5);
        assert!(idx.iter().any(|ix| ix[0] == ix[1]));
        for (row, ix) in rows.iter().zip(&idx) {
            assert_eq!(ix[0] == ix[1], row.iter().all(|v| v.is_nan()));
        }
        // Excluded resamples keep their deviate slot.
        let b = bootstrap_predict(
            &crate::models::Normal,
            &y,
            &[0.0, 1.0],
            &[1.5],
            &[0.5],
            40,
            5,
        );
        assert_eq!(b.bs_deviates.len(), 40);
        for (d, row) in b.bs_deviates.iter().zip(&b.theta_samples) {
            assert_eq!(d.is_nan(), row[0].is_nan());
        }
        assert!(b.bs_pdf[0].is_finite() && b.bs_quantiles[0].is_finite());
        // No observations: missing rows, not a panic.
        let rows = bootstrap(&crate::models::Exponential, &[], &[1.0], 3, 5);
        assert!(rows.len() == 3 && rows.iter().all(|r| r[0].is_nan()));
        // A constant positive sample still has an exponential rate.
        let rows = bootstrap(&crate::models::Exponential, &[2.0, 2.0, 2.0], &[1.0], 5, 5);
        assert!(rows.iter().all(|r| r[0].is_finite()), "{rows:?}");
        // Three rows with two distinct predictor levels each: a resample that
        // keeps one level cannot estimate the slopes.
        let (y, t1, t2) = ([1.0, 2.0, 4.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]);
        let rows = norm_p12_bootstrap(&y, &t1, &t2, 40, 5);
        let idx = bootstrap_indices(3, 40, 5);
        let mut seen = false;
        for (row, ix) in rows.iter().zip(&idx) {
            let same = |t: &[f64]| ix.iter().all(|&i| t[i] == t[ix[0]]);
            if same(&t1) || same(&t2) {
                seen = true;
                assert!(row.iter().all(|v| v.is_nan()));
            }
        }
        assert!(seen);
    }

    #[test]
    fn pwm_rejects_boundary_shape_and_bootstrap_skips_non_finite() {
        // (0, 0, 1) puts the moment ratio at 2, i.e. xi = 1.
        assert!(gev_pwm_params(&[0.0, 0.0, 1.0]).iter().all(|v| v.is_nan()));
        let y = [1.0, f64::NAN, 2.0, 3.0];
        let rows = bootstrap(&crate::models::Normal, &y, &[0.0, 1.0], 20, 7);
        let idx = bootstrap_indices(y.len(), 20, 7);
        for (row, ix) in rows.iter().zip(&idx) {
            if ix.contains(&1) {
                assert!(row.iter().all(|v| v.is_nan()));
            }
        }
        assert!(idx.iter().any(|ix| ix.contains(&1)));
    }

    #[test]
    fn bootstrap_indices_are_deterministic_and_in_range() {
        let a = bootstrap_indices(17, 50, 7);
        assert_eq!(a, bootstrap_indices(17, 50, 7));
        assert_ne!(a, bootstrap_indices(17, 50, 8));
        assert_eq!(a.len(), 50);
        assert!(a.iter().all(|r| r.len() == 17 && r.iter().all(|&i| i < 17)));
        // Sampling is with replacement: some resample repeats an index.
        assert!(a.iter().any(|r| {
            let mut s = r.clone();
            s.sort_unstable();
            s.dedup();
            s.len() < r.len()
        }));
    }

    #[test]
    fn normal_bootstrap_centres_on_the_mle() {
        let y: Vec<f64> = (0..200)
            .map(|i| 3.0 + 2.0 * ((i as f64 * 0.7).sin() + (i as f64 * 0.13).cos()))
            .collect();
        let ml = crate::mle::fit(&Normal, &y, &[0.0, 1.0]).ml_params;
        let th = bootstrap(&Normal, &y, &[0.0, 1.0], 400, DEFAULT_BOOT_SEED);
        assert_eq!(th.len(), 400);
        let mean0 = th.iter().map(|t| t[0]).sum::<f64>() / 400.0;
        let sd0 = (th.iter().map(|t| (t[0] - mean0).powi(2)).sum::<f64>() / 399.0).sqrt();
        // Bootstrap mean ~ MLE; bootstrap sd of the mean ~ sigma/sqrt(n).
        assert!(
            (mean0 - ml[0]).abs() < 4.0 * sd0 / 20.0,
            "{mean0} vs {}",
            ml[0]
        );
        let se = ml[1] / (y.len() as f64).sqrt();
        assert!((sd0 / se - 1.0).abs() < 0.2, "{sd0} vs {se}");
    }

    #[test]
    fn gev_bootstrap_predict_is_a_proper_predictive_summary() {
        let y = gev_sample(60, 11, &[10.0, 2.0, 0.1]);
        let x = [8.0, 10.0, 12.0, 15.0];
        let p = [0.1, 0.5, 0.9];
        let r = bootstrap_predict(&GenExtreme, &y, &[0.0, 1.0, 0.0], &x, &p, 200, 3);
        assert_eq!(
            r,
            bootstrap_predict(&GenExtreme, &y, &[0.0, 1.0, 0.0], &x, &p, 200, 3)
        );
        assert_eq!(r.theta_samples.len(), 200);
        assert!(r.bs_pdf.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(r.bs_cdf.windows(2).all(|w| w[0] < w[1]));
        assert!(r.bs_cdf.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(r.bs_quantiles.windows(2).all(|w| w[0] < w[1]));
        let ml = crate::mle::fit(&GenExtreme, &y, &[0.0, 1.0, 0.0]).ml_params;
        let ml_median = DmgsModel::quantile(&GenExtreme, 0.5, &ml);
        assert!((r.bs_quantiles[1] - ml_median).abs() < 1.0);
    }

    #[test]
    fn pwm_recovers_gev_parameters_on_a_large_sample() {
        let truth = [10.0, 2.0, 0.15];
        let pw = gev_pwm_params(&gev_sample(20_000, 5, &truth));
        for (a, b) in pw.iter().zip(truth) {
            assert!((a - b).abs() < 0.08, "{pw:?}");
        }
        assert!(gev_pwm_params(&[1.0, 2.0]).iter().all(|v| v.is_nan()));
    }

    #[test]
    fn default_prior_slopes_reproduce_cp_quantiles() {
        let y = gev_sample(50, 21, &[0.0, 1.0, -0.1]);
        let ml = crate::mle::fit(&GenExtreme, &y, &[0.0, 1.0, 0.0]).ml_params;
        let p = [0.05, 0.5, 0.95];
        let integ = DmgsIntegrator::new(GenExtreme);
        let cp = integ.cp_quantiles(&ml, &y, &p);
        let custom = dmgs_quantiles_with_prior(
            &GenExtreme,
            &ml,
            &y,
            &p,
            &integ.log_prior_slope(&ml),
            ThirdDerivatives::Model,
        );
        assert_eq!(cp, custom);
        // A non-zero shape slope moves the upper tail.
        let shifted = gev_custom_quantiles(&ml, &y, &p, 2.0);
        assert!((shifted[2] - cp[2]).abs() > 1e-6);
    }

    #[test]
    fn gpd_extra_models_differ_from_each_other() {
        let mut rng = XorShift64Star::new(9);
        let y: Vec<f64> = (0..80)
            .map(|_| DmgsModel::quantile(&GenPareto, rng.uniform(), &[2.0, 0.1]))
            .collect();
        let init = crate::models::Derivatives::setics(&GenPareto, &y, &[0.0, 0.0]);
        let ml = crate::mle::fit(&GenPareto, &y, &init).ml_params;
        let e = gpd_extra_models(&GenPareto, &ml, &y, &[0.5, 0.99], 0.5);
        assert!(e.lp_quantiles.iter().all(|v| v.is_finite()));
        assert_ne!(e.lp_quantiles, e.lp2_quantiles);
        assert_ne!(e.lp2_quantiles, e.dpi_quantiles);
    }
}
