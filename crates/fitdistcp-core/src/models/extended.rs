//! R2 group A/B model families.
//!
//! These implementations keep the reference parameterizations exactly. In
//! particular `halfnorm` uses the `fdrtool` precision-like `theta` parameter
//! (`sd = sqrt(pi/2) / theta`), not the more common normal-scale
//! parameterization, and the `_k*` types hold their reference known parameter
//! fixed outside the fitted parameter vector.
//!
//! Derivative-heavy log-likelihood quantities intentionally use the core
//! numerical fallbacks except where a compact closed form is available.

// R2A: this file is shared R2 scaffolding. Some primitive helpers and the
// small model macro are intentionally used only through specific families or
// binding/test configurations, so the file-level allow is retained deliberately.
#![allow(dead_code, unused_macros)]

use crate::models::{sample_mean, sample_std_ddof1, Derivatives};
use statrs::distribution::ContinuousCDF;
use statrs::function::gamma::{digamma, gamma, gamma_lr, gamma_ur, ln_gamma};

const EPS: f64 = f64::EPSILON;
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

pub(crate) fn normal_q(p: f64) -> f64 {
    crate::models::norm::standard_normal_quantile(p)
}

fn inv_cdf<F: Fn(f64) -> f64>(p: f64, mu: f64, scale: f64, cdf: F) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let mut lo = mu - 10.0 * scale.max(1e-12);
    let mut hi = mu + 10.0 * scale.max(1e-12);
    for _ in 0..200 {
        if cdf(lo) <= p {
            break;
        }
        let width = (hi - lo).max(1.0);
        lo -= width;
    }
    for _ in 0..200 {
        if cdf(hi) >= p {
            break;
        }
        let width = (hi - lo).max(1.0);
        hi += width;
    }
    for _ in 0..160 {
        let mid = 0.5 * (lo + hi);
        if cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub(crate) fn cauchy_logpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let z = (y - mu) / sigma;
    -std::f64::consts::PI.ln() - sigma.ln() - (1.0 + z * z).ln()
}
pub(crate) fn cauchy_cdf(y: f64, mu: f64, sigma: f64) -> f64 {
    0.5 + ((y - mu) / sigma).atan() / std::f64::consts::PI
}
pub(crate) fn cauchy_quantile(p: f64, mu: f64, sigma: f64) -> f64 {
    mu + sigma * (std::f64::consts::PI * (p - 0.5)).tan()
}

pub(crate) fn logis_logpdf(y: f64, loc: f64, scale: f64) -> f64 {
    if scale <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let z = (y - loc) / scale;
    -scale.ln() - z.abs() - 2.0 * (-z.abs()).exp().ln_1p()
}
pub(crate) fn logis_cdf(y: f64, loc: f64, scale: f64) -> f64 {
    let z = (y - loc) / scale;
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}
pub(crate) fn logis_quantile(p: f64, loc: f64, scale: f64) -> f64 {
    loc + scale * (p / (1.0 - p)).ln()
}

pub(crate) fn frechet_logpdf(y: f64, loc: f64, sigma: f64, lambda: f64) -> f64 {
    if y <= loc || sigma <= 0.0 || lambda <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let z = (y - loc) / sigma;
    lambda.ln() - sigma.ln() - (1.0 + lambda) * z.ln() - z.powf(-lambda)
}
pub(crate) fn frechet_cdf(y: f64, loc: f64, sigma: f64, lambda: f64) -> f64 {
    if y <= loc {
        0.0
    } else {
        (-((y - loc) / sigma).powf(-lambda)).exp()
    }
}
pub(crate) fn frechet_quantile(p: f64, loc: f64, sigma: f64, lambda: f64) -> f64 {
    loc + sigma * (-p.ln()).powf(-1.0 / lambda)
}

/// Reference `fdrtool::dhalfnorm(..., log=TRUE)` density.
///
/// `theta` is related to the underlying normal standard deviation by
/// `sd = sqrt(pi/2) / theta`.
pub(crate) fn halfnorm_logpdf(y: f64, theta: f64) -> f64 {
    if y < 0.0 || theta <= 0.0 {
        f64::NEG_INFINITY
    } else {
        (2.0 * theta / std::f64::consts::PI).ln() - theta * theta * y * y / std::f64::consts::PI
    }
}
pub(crate) fn halfnorm_cdf(y: f64, theta: f64) -> f64 {
    if y <= 0.0 {
        0.0
    } else {
        1.0 - crate::special::erfc(theta * y / std::f64::consts::PI.sqrt())
    }
}
pub(crate) fn halfnorm_quantile(p: f64, theta: f64) -> f64 {
    (std::f64::consts::PI / 2.0).sqrt() * normal_q((p + 1.0) / 2.0) / theta
}

pub(crate) fn unif_pdf(y: f64, min: f64, max: f64) -> f64 {
    if min < max && (min..=max).contains(&y) {
        1.0 / (max - min)
    } else {
        0.0
    }
}
pub(crate) fn unif_cdf(y: f64, min: f64, max: f64) -> f64 {
    if y < min {
        0.0
    } else if y > max {
        1.0
    } else {
        (y - min) / (max - min)
    }
}
pub(crate) fn unif_quantile(p: f64, min: f64, max: f64) -> f64 {
    min + p * (max - min)
}

pub(crate) fn pareto_logpdf(y: f64, shape: f64, scale: f64) -> f64 {
    if y < scale || shape <= 0.0 || scale <= 0.0 {
        f64::NEG_INFINITY
    } else {
        shape.ln() + shape * scale.ln() - (shape + 1.0) * y.ln()
    }
}
pub(crate) fn pareto_cdf(y: f64, shape: f64, scale: f64) -> f64 {
    if y < scale {
        0.0
    } else {
        1.0 - (scale / y).powf(shape)
    }
}
pub(crate) fn pareto_quantile(p: f64, shape: f64, scale: f64) -> f64 {
    scale * (1.0 - p).powf(-1.0 / shape)
}

pub(crate) fn gnorm_logpdf(y: f64, mu: f64, alpha: f64, beta: f64) -> f64 {
    if alpha <= 0.0 || beta <= 0.0 {
        return f64::NEG_INFINITY;
    }
    beta.ln() - (2.0 * alpha * gamma(1.0 / beta)).ln() - ((y - mu).abs() / alpha).powf(beta)
}
pub(crate) fn gnorm_cdf(y: f64, mu: f64, alpha: f64, beta: f64) -> f64 {
    let z = ((y - mu).abs() / alpha).powf(beta);
    let g = if z <= 0.0 {
        0.0
    } else {
        gamma_lr(1.0 / beta, z)
    };
    if y < mu {
        0.5 * (1.0 - g)
    } else {
        0.5 * (1.0 + g)
    }
}
pub(crate) fn gnorm_quantile(p: f64, mu: f64, alpha: f64, beta: f64) -> f64 {
    inv_cdf(p, mu, alpha, |x| gnorm_cdf(x, mu, alpha, beta))
}

pub(crate) fn lst_logpdf(y: f64, mu: f64, sigma: f64, df: f64) -> f64 {
    if sigma <= 0.0 || df <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let z = (y - mu) / sigma;
    ln_gamma((df + 1.0) / 2.0)
        - ln_gamma(df / 2.0)
        - 0.5 * (df * std::f64::consts::PI).ln()
        - sigma.ln()
        - ((df + 1.0) / 2.0) * (1.0 + z * z / df).ln()
}
pub(crate) fn lst_cdf(y: f64, mu: f64, sigma: f64, df: f64) -> f64 {
    if sigma <= 0.0 || df <= 0.0 || !df.is_finite() {
        return f64::NAN;
    }
    statrs::distribution::StudentsT::new(0.0, 1.0, df)
        .unwrap()
        .cdf((y - mu) / sigma)
}
pub(crate) fn lst_quantile(p: f64, mu: f64, sigma: f64, df: f64) -> f64 {
    if sigma <= 0.0 || df <= 0.0 || !df.is_finite() {
        return f64::NAN;
    }
    mu + sigma
        * statrs::distribution::StudentsT::new(0.0, 1.0, df)
            .unwrap()
            .inverse_cdf(p)
}

pub(crate) fn gev_logpdf(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
    if sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let z = (y - mu) / sigma;
    if xi.abs() < 1e-12 {
        return -sigma.ln() - z - (-z).exp();
    }
    let u = 1.0 + xi * z;
    if u <= 0.0 {
        return f64::NEG_INFINITY;
    }
    -sigma.ln() - (1.0 + 1.0 / xi) * u.ln() - u.powf(-1.0 / xi)
}
pub(crate) fn gev_cdf(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
    let z = (y - mu) / sigma;
    if xi.abs() < 1e-12 {
        return (-(-z).exp()).exp();
    }
    let u = 1.0 + xi * z;
    if u <= 0.0 {
        return if xi > 0.0 { 0.0 } else { 1.0 };
    }
    (-u.powf(-1.0 / xi)).exp()
}
pub(crate) fn gev_quantile(p: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
    let y = -p.ln();
    if xi.abs() < 1e-12 {
        mu - sigma * y.ln()
    } else {
        mu + sigma * (y.powf(-xi) - 1.0) / xi
    }
}

pub(crate) fn normal_cdf_z(z: f64) -> f64 {
    0.5 * crate::special::erfc(-z / std::f64::consts::SQRT_2)
}

pub(crate) fn invgamma_logpdf(y: f64, shape: f64, scale: f64) -> f64 {
    if y <= 0.0 || shape <= 0.0 || scale <= 0.0 {
        f64::NEG_INFINITY
    } else {
        shape * scale.ln() - gamma(shape).ln() - (shape + 1.0) * y.ln() - scale / y
    }
}

pub(crate) fn invgamma_cdf(y: f64, shape: f64, scale: f64) -> f64 {
    if y <= 0.0 {
        0.0
    } else {
        // statrs::gamma_ur is already regularized (Q(shape, x)); dividing by
        // gamma(shape) again would square the normalizing constant.
        gamma_ur(shape, scale / y)
    }
}

pub(crate) fn invgamma_quantile(p: f64, shape: f64, scale: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    inv_cdf(p, scale, scale.max(1.0), |x| invgamma_cdf(x, shape, scale))
}

pub(crate) fn invgauss_logpdf(y: f64, mean: f64, shape: f64) -> f64 {
    if y <= 0.0 || mean <= 0.0 || shape <= 0.0 {
        return f64::NEG_INFINITY;
    }
    0.5 * (shape / (2.0 * std::f64::consts::PI * y.powi(3))).ln()
        - shape * (y - mean).powi(2) / (2.0 * mean * mean * y)
}

fn log_normal_cdf_z(z: f64) -> f64 {
    // For moderate z the ordinary CDF is accurate and log() is safe. Further
    // into the left tail, evaluate the Mills ratio by its convergent continued
    // fraction instead of taking log() of a tiny or rounded probability:
    //   Phi(-x) / phi(x) = 1 / (x + 1/(x + 2/(x + 3/(...)))).
    // This is smooth across the branch point and avoids both the subnormal
    // rounding of Phi(z) and the underflowing exp(a)*Phi(b) product.
    if z > -5.0 {
        return normal_cdf_z(z).ln();
    }
    let x = -z;
    const N: usize = 40;
    let mut denom = x + N as f64;
    for k in (1..N).rev() {
        denom = x + k as f64 / denom;
    }
    let mills_ratio = 1.0 / denom;
    -0.5 * x * x - 0.5 * (2.0 * std::f64::consts::PI).ln() + mills_ratio.ln()
}

pub(crate) fn invgauss_cdf(y: f64, mean: f64, shape: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }
    let a = (shape / y).sqrt() * (y / mean - 1.0);
    let b = -(shape / y).sqrt() * (y / mean + 1.0);
    let log_tail_term = 2.0 * shape / mean + log_normal_cdf_z(b);
    let tail_term = if log_tail_term < -745.0 {
        0.0
    } else {
        log_tail_term.exp()
    };
    (normal_cdf_z(a) + tail_term).clamp(0.0, 1.0)
}

pub(crate) fn invgauss_quantile(p: f64, mean: f64, shape: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    inv_cdf(p, mean, mean.max(1.0), |x| invgauss_cdf(x, mean, shape))
}

fn data_loc_scale(y: &[f64], init: &[f64]) -> Vec<f64> {
    let sd = sample_std_ddof1(y);
    if sd > 0.0 {
        vec![sample_mean(y), sd]
    } else {
        init.to_vec()
    }
}
fn valid_loc_scale(params: &[f64]) -> bool {
    params.len() == 2 && params[0].is_finite() && params[1].is_finite() && params[1] > 0.0
}

macro_rules! loc_scale_model {
    ($ty:ident, $logpdf:expr) => {
        impl Derivatives for $ty {
            fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
                let loc = params[0];
                let scale = params[1].max(EPS);
                y.iter().map(|&v| ($logpdf)(v, loc, scale)).sum()
            }
            fn n_params(&self) -> usize {
                2
            }
            fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
                data_loc_scale(y, init)
            }
            fn valid_params(&self, params: &[f64]) -> bool {
                valid_loc_scale(params)
            }
            fn needs_multistart(&self) -> bool {
                false
            }
        }
    };
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cauchy;
impl Cauchy {
    pub fn new() -> Self {
        Self
    }
}
loc_scale_model!(Cauchy, |y: f64, loc: f64, scale: f64| cauchy_logpdf(
    y, loc, scale
));

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Logistic;
impl Logistic {
    pub fn new() -> Self {
        Self
    }
}
loc_scale_model!(Logistic, |y: f64, loc: f64, scale: f64| logis_logpdf(
    y, loc, scale
));

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HalfNormal;
impl HalfNormal {
    pub fn new() -> Self {
        Self
    }
}
impl Derivatives for HalfNormal {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let theta = params[0].max(EPS);
        y.iter().map(|&v| halfnorm_logpdf(v, theta)).sum()
    }
    fn n_params(&self) -> usize {
        1
    }
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        // Reference initial value: sqrt(n / sum(x^2)), followed by Brent optimization.
        let ss: f64 = y.iter().map(|v| v * v).sum();
        if ss > 0.0 {
            vec![(y.len() as f64 / ss).sqrt()]
        } else {
            init.to_vec()
        }
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 1 && params[0].is_finite() && params[0] > 0.0
    }
    fn needs_multistart(&self) -> bool {
        false
    }

    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let theta = params[0];
        let ss: f64 = y.iter().map(|v| v * v).sum();
        vec![y.len() as f64 / theta - 2.0 * theta * ss / std::f64::consts::PI]
    }
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let theta = params[0];
        let ss: f64 = y.iter().map(|v| v * v).sum();
        vec![-(y.len() as f64) / (theta * theta) - 2.0 * ss / std::f64::consts::PI]
    }
    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        vec![2.0 * y.len() as f64 / params[0].powi(3)]
    }
    fn mixed_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        y.iter()
            .map(|v| -4.0 * params[0] * v / std::f64::consts::PI)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Uniform;
impl Uniform {
    pub fn new() -> Self {
        Self
    }
}
impl Derivatives for Uniform {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let min = params[0];
        let max = params[1];
        if min >= max || y.iter().any(|&v| v < min || v > max) {
            f64::NEG_INFINITY
        } else {
            -(y.len() as f64) * (max - min).ln()
        }
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        vec![
            y.iter().copied().fold(f64::INFINITY, f64::min),
            y.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ]
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 2 && params.iter().all(|v| v.is_finite()) && params[0] < params[1]
    }
    fn valid_params_for(&self, params: &[f64], y: &[f64]) -> bool {
        self.valid_params(params) && y.iter().all(|&v| v >= params[0] && v <= params[1])
    }
    fn needs_multistart(&self) -> bool {
        false
    }

    // Interior analytic derivatives of -n log(max-min). The endpoint MLE itself
    // is a support boundary, but these are the correct derivatives wherever all
    // observations are strictly inside the support.
    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let w = params[1] - params[0];
        let n = y.len() as f64;
        vec![n / w, -n / w]
    }
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let w = params[1] - params[0];
        let c = y.len() as f64 / (w * w);
        vec![c, -c, -c, c]
    }
    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let w = params[1] - params[0];
        let c = 2.0 * y.len() as f64 / w.powi(3);
        // Row-major 2 x 2 x 2; each differentiation with respect to max adds a sign.
        vec![c, -c, -c, c, -c, c, c, -c]
    }
    fn mixed_derivatives(&self, _params: &[f64], y: &[f64]) -> Vec<f64> {
        vec![0.0; 2 * y.len()]
    }
}

/// Reference `norm_dmgs`, an alternate DMGS implementation of the normal model.
///
/// The original R package labels this family “using DMGS (for testing only)”.
/// It is retained as an experimental reference-parity path rather than the
/// recommended normal-family API; use [`crate::models::Normal`] for the
/// first-class normal implementation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NormDmgs;
impl NormDmgs {
    pub fn new() -> Self {
        Self
    }
}
impl Derivatives for NormDmgs {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        crate::models::Normal.loglik(p, y)
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        // Reference qnorm_dmgs_cp starts optim at (mean(x), sd(x)).
        vec![sample_mean(y), sample_std_ddof1(y).max(EPS)]
    }
    fn valid_params(&self, p: &[f64]) -> bool {
        crate::models::Normal.valid_params(p)
    }
    fn score(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Normal.score(p, y)
    }
    fn hessian(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Normal.hessian(p, y)
    }
    fn third_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Normal.third_derivatives(p, y)
    }
    fn mixed_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::Normal.mixed_derivatives(p, y)
    }
}

/// Reference `lnorm_dmgs`, an alternate DMGS implementation of the lognormal model.
///
/// The original R package labels this family “using DMGS (for testing only)”.
/// It is retained as an experimental reference-parity path rather than the
/// recommended lognormal-family API; use [`crate::models::LogNormal`] for the
/// first-class lognormal implementation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LnormDmgs;
impl LnormDmgs {
    pub fn new() -> Self {
        Self
    }
}
impl Derivatives for LnormDmgs {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        crate::models::LogNormal.loglik(p, y)
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        // Reference qlnorm_dmgs_cp also starts at the raw-data (mean, sd),
        // even though the fitted parameters are meanlog/sdlog.
        vec![sample_mean(y), sample_std_ddof1(y).max(EPS)]
    }
    fn valid_params(&self, p: &[f64]) -> bool {
        crate::models::LogNormal.valid_params(p)
    }
    fn score(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::LogNormal.score(p, y)
    }
    fn hessian(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::LogNormal.hessian(p, y)
    }
    fn third_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::LogNormal.third_derivatives(p, y)
    }
    fn mixed_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        crate::models::LogNormal.mixed_derivatives(p, y)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InvGamma;
impl InvGamma {
    pub fn new() -> Self {
        Self
    }
}
impl Derivatives for InvGamma {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        let a = p[0].max(EPS);
        let b = p[1].max(EPS);
        y.iter().map(|&v| invgamma_logpdf(v, a, b)).sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, _y: &[f64], _: &[f64]) -> Vec<f64> {
        // Reference qinvgamma_cp starts optim at c(1, 1).
        vec![1.0, 1.0]
    }
    fn valid_params(&self, p: &[f64]) -> bool {
        p.len() == 2 && p.iter().all(|v| v.is_finite() && *v > 0.0)
    }
    fn score(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let a = p[0];
        let b = p[1];
        let n = y.len() as f64;
        let sum_ln: f64 = y.iter().map(|v| v.ln()).sum();
        let sum_inv: f64 = y.iter().map(|v| 1.0 / v).sum();
        vec![
            n * (b.ln() - crate::special::digamma(a)) - sum_ln,
            n * a / b - sum_inv,
        ]
    }
    fn hessian(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let a = p[0];
        let b = p[1];
        let n = y.len() as f64;
        vec![
            -n * crate::special::trigamma(a),
            n / b,
            n / b,
            -n * a / (b * b),
        ]
    }
    fn third_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let a = p[0];
        let b = p[1];
        let n = y.len() as f64;
        let abb = -n / (b * b);
        vec![
            -n * crate::special::tetragamma(a),
            0.0,
            0.0,
            abb,
            0.0,
            abb,
            abb,
            2.0 * n * a / (b * b * b),
        ]
    }
    fn mixed_derivatives(&self, _p: &[f64], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; 2 * y.len()];
        let (row0, row1) = out.split_at_mut(y.len());
        for ((r0, r1), &x) in row0.iter_mut().zip(row1.iter_mut()).zip(y) {
            *r0 = -1.0 / x;
            *r1 = 1.0 / (x * x);
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InvGauss;
impl InvGauss {
    pub fn new() -> Self {
        Self
    }
}
impl Derivatives for InvGauss {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        let mu = p[0].max(EPS);
        let lambda = p[1].max(EPS);
        y.iter().map(|&v| invgauss_logpdf(v, mu, lambda)).sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, _y: &[f64], _: &[f64]) -> Vec<f64> {
        // Reference qinvgauss_cp starts optim at c(1, 1).
        vec![1.0, 1.0]
    }
    fn valid_params(&self, p: &[f64]) -> bool {
        p.len() == 2 && p.iter().all(|v| v.is_finite() && *v > 0.0)
    }
    fn score(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let mu = p[0];
        let lambda = p[1];
        let mu2 = mu * mu;
        let mu3 = mu2 * mu;
        let mut dmu = 0.0;
        let mut dl = 0.0;
        for &x in y {
            let d = x - mu;
            dmu += lambda * d / mu3;
            dl += 0.5 / lambda - d * d / (2.0 * mu2 * x);
        }
        vec![dmu, dl]
    }
    fn hessian(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let mu = p[0];
        let lambda = p[1];
        let mu2 = mu * mu;
        let mu3 = mu2 * mu;
        let mu4 = mu3 * mu;
        let mut dmm = 0.0;
        let mut dml = 0.0;
        for &x in y {
            dmm += lambda * (2.0 * mu - 3.0 * x) / mu4;
            dml += (x - mu) / mu3;
        }
        vec![dmm, dml, dml, -(y.len() as f64) * 0.5 / (lambda * lambda)]
    }
    fn third_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let mu = p[0];
        let lambda = p[1];
        let mu4 = mu.powi(4);
        let mu5 = mu.powi(5);
        let mut dmmm = 0.0;
        let mut dmml = 0.0;
        for &x in y {
            dmmm += 6.0 * lambda * (2.0 * x - mu) / mu5;
            dmml += (2.0 * mu - 3.0 * x) / mu4;
        }
        let dlll = (y.len() as f64) / (lambda * lambda * lambda);
        vec![dmmm, dmml, dmml, 0.0, dmml, 0.0, 0.0, dlll]
    }
    fn mixed_derivatives(&self, p: &[f64], y: &[f64]) -> Vec<f64> {
        let mu = p[0];
        let lambda = p[1];
        let mu2 = mu * mu;
        let mu3 = mu2 * mu;
        let mut out = vec![0.0; 2 * y.len()];
        let (row0, row1) = out.split_at_mut(y.len());
        for ((r0, r1), &x) in row0.iter_mut().zip(row1.iter_mut()).zip(y) {
            *r0 = lambda / mu3;
            *r1 = -0.5 / mu2 + 0.5 / (x * x);
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParetoK2 {
    pub kscale: f64,
}
impl ParetoK2 {
    pub fn new(kscale: f64) -> Self {
        Self { kscale }
    }
}
impl Derivatives for ParetoK2 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let shape = params[0].max(EPS);
        y.iter()
            .map(|&v| pareto_logpdf(v, shape, self.kscale))
            .sum()
    }
    fn n_params(&self) -> usize {
        1
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        // Closed-form reference MLE n / sum(log(x / kscale)); it is also the best start.
        let s: f64 = y.iter().map(|v| (v / self.kscale).ln()).sum();
        if s > 0.0 {
            vec![y.len() as f64 / s]
        } else {
            vec![1.0]
        }
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 1 && params[0].is_finite() && params[0] > 0.0
    }
    fn needs_multistart(&self) -> bool {
        false
    }

    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let shape = params[0];
        let sl: f64 = y.iter().map(|v| (v / self.kscale).ln()).sum();
        vec![y.len() as f64 / shape - sl]
    }
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        vec![-(y.len() as f64) / (params[0] * params[0])]
    }
    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        vec![2.0 * y.len() as f64 / params[0].powi(3)]
    }
    fn mixed_derivatives(&self, _params: &[f64], y: &[f64]) -> Vec<f64> {
        y.iter().map(|v| -1.0 / v).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrechetK1 {
    pub kloc: f64,
}
impl FrechetK1 {
    pub fn new(kloc: f64) -> Self {
        Self { kloc }
    }
}
impl Derivatives for FrechetK1 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let sigma = params[0].max(EPS);
        let lambda = params[1].max(EPS);
        y.iter()
            .map(|&v| frechet_logpdf(v, self.kloc, sigma, lambda))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, _y: &[f64], _init: &[f64]) -> Vec<f64> {
        // Reference optim start: c(1, 1).
        vec![1.0, 1.0]
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 2
            && params.iter().all(|v| v.is_finite())
            && params[0] > 0.0
            && params[1] > 0.0
    }
    fn needs_multistart(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnormK3 {
    pub kbeta: f64,
}
impl GnormK3 {
    pub fn new(kbeta: f64) -> Self {
        Self { kbeta }
    }

    /// Whether the reference supports the DMGS expansion at this known shape.
    /// It stops for `kbeta <= 1` because the density is not differentiable at
    /// the centre there.
    pub fn dmgs_supported(&self) -> bool {
        self.kbeta > 1.0
    }
}
impl Derivatives for GnormK3 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let alpha = params[1].max(EPS);
        y.iter()
            .map(|&v| gnorm_logpdf(v, params[0], alpha, self.kbeta))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        data_loc_scale(y, init)
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        valid_loc_scale(params)
    }
    fn needs_multistart(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LstK3 {
    pub kdf: f64,
}
impl LstK3 {
    pub fn new(kdf: f64) -> Self {
        Self { kdf }
    }
}
impl Derivatives for LstK3 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let sigma = params[1].max(EPS);
        y.iter()
            .map(|&v| lst_logpdf(v, params[0], sigma, self.kdf))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        data_loc_scale(y, init)
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        valid_loc_scale(params)
    }
    fn needs_multistart(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GevK3 {
    pub kshape: f64,
}
impl GevK3 {
    pub fn new(kshape: f64) -> Self {
        Self { kshape }
    }

    /// Reference `revert2ml` rule for the fixed-shape GEV: `kshape <= -1`.
    pub fn revert2ml(&self) -> bool {
        self.kshape <= -1.0
    }
}
impl Derivatives for GevK3 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let sigma = params[1].max(EPS);
        y.iter()
            .map(|&v| gev_logpdf(v, params[0], sigma, self.kshape))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        data_loc_scale(y, init)
    }
    fn valid_params(&self, params: &[f64]) -> bool {
        valid_loc_scale(params)
    }
    fn needs_multistart(&self) -> bool {
        false
    }
}

pub(crate) fn frechet_mean_derivs(params: &[f64], loc: f64) -> (f64, Vec<f64>, Vec<f64>) {
    // Transcribe the reference `frechet_means` array exactly. In particular the
    // reference assigns both intended first-derivative expressions to the same
    // `[1, 1]` cell, so the second assignment is the observable derivative vector.
    let sigma = params[0];
    let lambda = params[1];
    if lambda <= 1.0 {
        return (f64::INFINITY, vec![0.0, 0.0], vec![0.0; 4]);
    }
    let a = 1.0 - 1.0 / lambda;
    let g = gamma(a);
    let dg = digamma(a);
    let tg = crate::special::trigamma(a);
    let il2 = 1.0 / (lambda * lambda);
    let il3 = il2 / lambda;
    let il4 = il3 / lambda;
    let ml = loc + sigma * g;
    let d1 = vec![sigma * g * dg * il2, 0.0];
    let cross = g * dg * il2;
    let d22 = sigma * (g * tg * il4 - 2.0 * g * dg * il3);
    (ml, d1, vec![0.0, cross, cross, d22])
}

pub(crate) fn location_mean_derivs(params: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    (params[0], vec![1.0, 0.0], vec![0.0; 4])
}

pub(crate) fn halfnorm_mean_derivs(params: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    // Reference `halfnorm_means` uses `1/theta^3` for the second derivative.
    let theta = params[0];
    (
        1.0 / theta,
        vec![-1.0 / (theta * theta)],
        vec![1.0 / theta.powi(3)],
    )
}

pub(crate) fn uniform_mean_derivs(params: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    (0.5 * (params[0] + params[1]), vec![0.5, 0.5], vec![0.0; 4])
}

pub(crate) fn pareto_mean_derivs(params: &[f64], scale: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let shape = params[0];
    if shape <= 1.0 {
        return (f64::INFINITY, vec![0.0], vec![0.0]);
    }
    let d = shape - 1.0;
    (
        scale * shape / d,
        vec![-scale / (d * d)],
        vec![2.0 * scale / d.powi(3)],
    )
}

pub(crate) fn gev_mean_derivs(params: &[f64], shape: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let mu = params[0];
    let sigma = params[1];
    if shape.abs() < 1e-12 {
        (
            mu + sigma * EULER_MASCHERONI,
            vec![1.0, EULER_MASCHERONI],
            vec![0.0; 4],
        )
    } else {
        let g = gamma(1.0 - shape);
        (
            mu + sigma * (g - 1.0) / shape,
            vec![1.0, (g - 1.0) / shape],
            vec![0.0; 4],
        )
    }
}
