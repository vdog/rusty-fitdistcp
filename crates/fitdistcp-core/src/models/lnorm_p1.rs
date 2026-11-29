//! Log-normal distribution with a single centered predictor (`lnorm_p1`).
//!
//! `meanlog_i = a + b (t_i-mean(t))`, with `sdlog = sigma`. The reference uses
//! the analytic normal-predictor CP on `log(y)`; these primitives keep the same
//! parameterization and centered-predictor semantics for the core model traits.

use crate::models::{norm::standard_normal_quantile, p1_common, Derivatives};
use crate::special::erfc;

#[derive(Debug, Clone, PartialEq)]
pub struct LnormP1 {
    pub t: Vec<f64>,
    pub t0: f64,
    pub n0: f64,
}

impl Default for LnormP1 {
    fn default() -> Self {
        Self {
            t: Vec::new(),
            t0: 0.0,
            n0: 1.0,
        }
    }
}

impl LnormP1 {
    pub fn new(t: Vec<f64>, t0: f64, n0: f64) -> Self {
        Self { t, t0, n0 }
    }
    pub fn without_predictor() -> Self {
        Self::default()
    }
    #[inline]
    pub fn mean_t(&self) -> f64 {
        p1_common::mean_t(&self.t)
    }
    #[inline]
    pub fn centered(&self, i: usize) -> f64 {
        p1_common::centered(&self.t, i)
    }
    #[inline]
    pub fn centered_prediction(&self) -> f64 {
        p1_common::centered_prediction(&self.t, self.t0)
    }
    #[inline]
    pub fn location(&self, a: f64, b: f64, i: usize) -> f64 {
        a + b * self.centered(i)
    }
    #[inline]
    pub fn location_prediction(&self, a: f64, b: f64) -> f64 {
        a + b * self.centered_prediction()
    }

    pub fn logpdf_at_mu(&self, y: f64, mu: f64, sigma: f64) -> f64 {
        if y <= 0.0 || sigma <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let z = (y.ln() - mu) / sigma;
        -0.5 * z * z - y.ln() - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }

    pub fn pdf(&self, y: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        if y <= 0.0 {
            0.0
        } else {
            self.logpdf_at_mu(y, self.location(a, b, i), sigma).exp()
        }
    }

    pub fn cdf(&self, y: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        if y <= 0.0 {
            0.0
        } else {
            let z = (y.ln() - self.location(a, b, i)) / (sigma * std::f64::consts::SQRT_2);
            0.5 * erfc(-z)
        }
    }

    pub fn quantile(&self, p: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        (self.location(a, b, i) + sigma * standard_normal_quantile(p)).exp()
    }
}

impl Derivatives for LnormP1 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                self.logpdf_at_mu(yi, self.location(params[0], params[1], i), params[2])
            })
            .sum()
    }

    fn n_params(&self) -> usize {
        3
    }

    /// The reference uses the exact normal-linear-model MLE on `log(y)`.
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        if y.iter().all(|v| *v > 0.0) {
            let z: Vec<f64> = y.iter().map(|v| v.ln()).collect();
            p1_common::ols_start(&z, &self.t, false)
        } else {
            init.to_vec()
        }
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 3 && params.iter().all(|v| v.is_finite()) && params[2] > 0.0
    }

    fn needs_multistart(&self) -> bool {
        false
    }
}
