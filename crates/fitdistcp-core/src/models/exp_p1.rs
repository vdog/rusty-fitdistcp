//! Exponential distribution with a single centered predictor (`exp_p1`).
//!
//! The reference parameterization is a log-linear scale (equivalently mean):
//! `mu_i = a + b (t_i - mean(t))`, `scale_i = exp(mu_i)`, and the rate is
//! `exp(-mu_i)`. `params = [a, b]`; both parameters are unconstrained and the
//! right-Haar prior is flat in these coefficients.

use crate::models::{p1_common, Derivatives};

#[derive(Debug, Clone, PartialEq)]
pub struct ExpP1 {
    /// Raw predictor values, one per observation.
    pub t: Vec<f64>,
    /// Resolved prediction point.
    pub t0: f64,
    /// Retained positional plumbing; it does not enter the fit.
    pub n0: f64,
}

impl Default for ExpP1 {
    fn default() -> Self {
        Self {
            t: Vec::new(),
            t0: 0.0,
            n0: 1.0,
        }
    }
}

impl ExpP1 {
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
    pub fn linear(&self, a: f64, b: f64, i: usize) -> f64 {
        a + b * self.centered(i)
    }
    #[inline]
    pub fn linear_prediction(&self, a: f64, b: f64) -> f64 {
        a + b * self.centered_prediction()
    }
    #[inline]
    pub fn scale_prediction(&self, a: f64, b: f64) -> f64 {
        self.linear_prediction(a, b).exp()
    }
    #[inline]
    pub fn rate_prediction(&self, a: f64, b: f64) -> f64 {
        (-self.linear_prediction(a, b)).exp()
    }

    /// Log-density at an observation whose log-scale is `mu`.
    pub fn logpdf_at_mu(&self, y: f64, mu: f64) -> f64 {
        if y < 0.0 || mu.is_nan() {
            f64::NEG_INFINITY
        } else {
            // rate = exp(-mu), so log f = -mu - y exp(-mu).
            -mu - y * (-mu).exp()
        }
    }

    pub fn pdf(&self, y: f64, a: f64, b: f64, i: usize) -> f64 {
        if y < 0.0 {
            0.0
        } else {
            self.logpdf_at_mu(y, self.linear(a, b, i)).exp()
        }
    }

    pub fn cdf(&self, y: f64, a: f64, b: f64, i: usize) -> f64 {
        if y < 0.0 {
            0.0
        } else {
            let rate = (-self.linear(a, b, i)).exp();
            -(-rate * y).exp_m1()
        }
    }

    pub fn quantile(&self, p: f64, a: f64, b: f64, i: usize) -> f64 {
        -(1.0 - p).ln() * self.linear(a, b, i).exp()
    }
}

impl Derivatives for ExpP1 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .enumerate()
            .map(|(i, &yi)| self.logpdf_at_mu(yi, self.linear(params[0], params[1], i)))
            .sum()
    }

    fn n_params(&self) -> usize {
        2
    }

    /// The reference starts `optim` at `(0, 0)` for this model.
    fn setics(&self, _y: &[f64], _init: &[f64]) -> Vec<f64> {
        vec![0.0, 0.0]
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 2 && params.iter().all(|v| v.is_finite())
    }

    fn needs_multistart(&self) -> bool {
        false
    }
}
