//! R2 model families. Derivative-heavy quantities intentionally use the core
//! numerical fallbacks; these types supply the distribution primitives.

use crate::models::{sample_mean, sample_std_ddof1, Derivatives};
use statrs::distribution::{Continuous, ContinuousCDF};
use statrs::function::gamma::{gamma, gamma_lr, gamma_ur};

const EPS: f64 = f64::EPSILON;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

pub(crate) fn inv_cdf<F: Fn(f64) -> f64>(p: f64, mut lo: f64, mut hi: f64, cdf: F) -> f64 {
    if !lo.is_finite() {
        lo = -1.0;
    }
    if !hi.is_finite() {
        hi = 1.0;
    }
    let mut expand = 0;
    while cdf(lo) > p && expand < 200 {
        lo -= (hi - lo).abs().max(1.0);
        expand += 1;
    }
    while cdf(hi) < p && expand < 400 {
        hi += (hi - lo).abs().max(1.0);
        expand += 1;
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

pub(crate) fn normal_pdf_z(z: f64) -> f64 {
    (-0.5 * z * z - LN_SQRT_2PI).exp()
}
pub(crate) fn normal_cdf_z(z: f64) -> f64 {
    0.5 * crate::special::erfc(-z / std::f64::consts::SQRT_2)
}
pub(crate) fn normal_q(p: f64) -> f64 {
    crate::models::norm::standard_normal_quantile(p)
}

pub(crate) fn gev_logpdf(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
    if sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let z = (y - mu) / sigma;
    let u = 1.0 + xi * z;
    if u <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let tx = if xi.abs() < 1e-12 {
        (-z).exp()
    } else {
        u.powf(-1.0 / xi)
    };
    -sigma.ln() - tx
        + if xi.abs() < 1e-12 {
            -z
        } else {
            -(1.0 + 1.0 / xi) * u.ln()
        }
}
pub(crate) fn gev_cdf(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
    let z = (y - mu) / sigma;
    let u = 1.0 + xi * z;
    if u <= 0.0 {
        return if xi > 0.0 { 0.0 } else { 1.0 };
    }
    (-if xi.abs() < 1e-12 {
        (-z).exp()
    } else {
        u.powf(-1.0 / xi)
    })
    .exp()
}
pub(crate) fn gev_quantile(p: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
    let y = -p.ln();
    if xi.abs() < 1e-12 {
        mu - sigma * y.ln()
    } else {
        mu + sigma * (y.powf(-xi) - 1.0) / xi
    }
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

pub(crate) fn logis_logpdf(y: f64, loc: f64, scale: f64) -> f64 {
    let z = (y - loc) / scale;
    -z - scale.ln() - 2.0 * (1.0 + (-z).exp()).ln()
}
pub(crate) fn logis_cdf(y: f64, loc: f64, scale: f64) -> f64 {
    1.0 / (1.0 + (-(y - loc) / scale).exp())
}
pub(crate) fn logis_quantile(p: f64, loc: f64, scale: f64) -> f64 {
    loc + scale * (p / (1.0 - p)).ln()
}

pub(crate) fn halfnorm_logpdf(y: f64, sigma: f64) -> f64 {
    if y < 0.0 || sigma <= 0.0 {
        f64::NEG_INFINITY
    } else {
        0.5 * (2.0 / std::f64::consts::PI).ln() - sigma.ln() - y * y / (2.0 * sigma * sigma)
    }
}
pub(crate) fn halfnorm_cdf(y: f64, sigma: f64) -> f64 {
    if y <= 0.0 {
        0.0
    } else {
        2.0 * normal_cdf_z(y / sigma) - 1.0
    }
}
pub(crate) fn halfnorm_quantile(p: f64, sigma: f64) -> f64 {
    sigma * normal_q((p + 1.0) / 2.0)
}

pub(crate) fn lst_logpdf(y: f64, mu: f64, sigma: f64, df: f64) -> f64 {
    let z = (y - mu) / sigma;
    statrs::distribution::StudentsT::new(0.0, 1.0, df)
        .unwrap()
        .pdf(z)
        .ln()
        - sigma.ln()
}
pub(crate) fn lst_cdf(y: f64, mu: f64, sigma: f64, df: f64) -> f64 {
    statrs::distribution::StudentsT::new(0.0, 1.0, df)
        .unwrap()
        .cdf((y - mu) / sigma)
}
pub(crate) fn lst_quantile(p: f64, mu: f64, sigma: f64, df: f64) -> f64 {
    mu + sigma
        * statrs::distribution::StudentsT::new(0.0, 1.0, df)
            .unwrap()
            .inverse_cdf(p)
}

pub(crate) fn gnorm_logpdf(y: f64, mu: f64, alpha: f64, beta: f64) -> f64 {
    if alpha <= 0.0 || beta <= 0.0 {
        return f64::NEG_INFINITY;
    }
    beta.ln() - (2.0 * alpha * gamma(1.0 / beta)).ln() - ((y - mu).abs() / alpha).powf(beta)
}
pub(crate) fn gnorm_cdf(y: f64, mu: f64, alpha: f64, beta: f64) -> f64 {
    let z = ((y - mu).abs() / alpha).powf(beta);
    let g = gamma_lr(1.0 / beta, z);
    if y < mu {
        0.5 * (1.0 - g)
    } else {
        0.5 * (1.0 + g)
    }
}
pub(crate) fn gnorm_quantile(p: f64, mu: f64, alpha: f64, beta: f64) -> f64 {
    inv_cdf(p, mu - 10.0 * alpha, mu + 10.0 * alpha, |x| {
        gnorm_cdf(x, mu, alpha, beta)
    })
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
    inv_cdf(p, 1e-12, scale.max(1.0), |x| invgamma_cdf(x, shape, scale))
}

pub(crate) fn invgauss_logpdf(y: f64, mean: f64, shape: f64) -> f64 {
    if y <= 0.0 || mean <= 0.0 || shape <= 0.0 {
        return f64::NEG_INFINITY;
    }
    0.5 * (shape / (2.0 * std::f64::consts::PI * y.powi(3))).ln()
        - shape * (y - mean).powi(2) / (2.0 * mean * mean * y)
}
pub(crate) fn invgauss_cdf(y: f64, mean: f64, shape: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }
    let a = (shape / y).sqrt() * (y / mean - 1.0);
    let b = -(shape / y).sqrt() * (y / mean + 1.0);
    normal_cdf_z(a) + (2.0 * shape / mean).exp() * normal_cdf_z(b)
}
pub(crate) fn invgauss_quantile(p: f64, mean: f64, shape: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    inv_cdf(p, 1e-12, mean.max(1.0), |x| invgauss_cdf(x, mean, shape))
}

macro_rules! simple_model {
    ($ty:ident,$np:expr,$logpdf:expr,$pdf:expr,$cdf:expr,$quant:expr,$init:expr,$prior:expr) => {
        #[derive(Debug, Clone, Copy, Default, PartialEq)]
        pub struct $ty;
        impl Derivatives for $ty {
            fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
                y.iter().map(|&v| ($logpdf)(self, v, params)).sum()
            }
            fn n_params(&self) -> usize {
                $np
            }
            fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
                ($init)(y, init)
            }
        }
    };
}

fn mean_sd2(_y: &[f64], init: &[f64]) -> Vec<f64> {
    init.to_vec()
}
fn data_loc_scale(y: &[f64], _init: &[f64]) -> Vec<f64> {
    vec![sample_mean(y), sample_std_ddof1(y).max(0.1)]
}
fn data_scale1(y: &[f64], _init: &[f64]) -> Vec<f64> {
    vec![sample_std_ddof1(y).max(sample_mean(y) / 2.0).max(0.1)]
}
fn data_shape_scale(y: &[f64], _init: &[f64]) -> Vec<f64> {
    vec![1.0, sample_mean(y).max(0.1)]
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cauchy;
impl Derivatives for Cauchy {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| {
                let z = (v - p[0]) / p[1];
                -std::f64::consts::PI.ln() - p[1].ln() - (1.0 + z * z).ln()
            })
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        data_loc_scale(y, &[])
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Logistic;
impl Derivatives for Logistic {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| logis_logpdf(v, p[0], p[1].max(EPS)))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        data_loc_scale(y, &[])
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HalfNormal;
impl Derivatives for HalfNormal {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter().map(|&v| halfnorm_logpdf(v, p[0].max(EPS))).sum()
    }
    fn n_params(&self) -> usize {
        1
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        data_scale1(y, &[])
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Uniform;
impl Derivatives for Uniform {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        if p[0] >= p[1] || y.iter().any(|&v| v < p[0] || v > p[1]) {
            f64::NEG_INFINITY
        } else {
            -(y.len() as f64) * (p[1] - p[0]).ln()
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
    fn needs_multistart(&self) -> bool {
        false
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NormDmgs;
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
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LnormDmgs;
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParetoK2 {
    pub kscale: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrechetK1 {
    pub kloc: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GevK3 {
    pub kshape: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnormK3 {
    pub kbeta: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LstK3 {
    pub kdf: f64,
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InvGamma;
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InvGauss;

impl Derivatives for ParetoK2 {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| pareto_logpdf(v, p[0].max(EPS), self.kscale))
            .sum()
    }
    fn n_params(&self) -> usize {
        1
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        let s: f64 = y.iter().map(|v| (v / self.kscale).ln()).sum();
        vec![(y.len() as f64 / s).max(0.1)]
    }
    fn needs_multistart(&self) -> bool {
        false
    }
}
impl Derivatives for FrechetK1 {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| frechet_logpdf(v, self.kloc, p[0].max(EPS), p[1].max(EPS)))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        vec![sample_std_ddof1(y).max(0.1), 1.0]
    }
}
impl Derivatives for GevK3 {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| gev_logpdf(v, p[0], p[1].max(EPS), self.kshape))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        data_loc_scale(y, &[])
    }
}
impl Derivatives for GnormK3 {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| gnorm_logpdf(v, p[0], p[1].max(EPS), self.kbeta))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        data_loc_scale(y, &[])
    }
}
impl Derivatives for LstK3 {
    fn loglik(&self, p: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| lst_logpdf(v, p[0], p[1].max(EPS), self.kdf))
            .sum()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn setics(&self, y: &[f64], _: &[f64]) -> Vec<f64> {
        data_loc_scale(y, &[])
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
        let mu3 = mu * mu * mu;
        let mu4 = mu3 * mu;
        let mu5 = mu4 * mu;
        let mut dmmm = 0.0;
        let mut dmml = 0.0;
        for &x in y {
            dmmm += 6.0 * lambda * (2.0 * x - mu) / mu5;
            dmml += (2.0 * mu - 3.0 * x) / mu4;
        }
        let dlll = (y.len() as f64) / (lambda * lambda * lambda);
        let _ = mu3;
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
