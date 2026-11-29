//! Fréchet distribution with a predictor on log scale and a known location
//! (`frechet_p2k1`).
//!
//! # Parameterization (reference `fitdistcp`)
//!
//! `params = [a, b, lambda]`, where
//!
//! ```text
//! sigma_i = exp(a + b * (t_i - mean(t)))
//! y_i     ~ Frechet(location = kloc, scale = sigma_i, shape = lambda)
//! ```
//!
//! `kloc` is fixed and known. The predictor is centered by its mean, following
//! the reference's default `centering=TRUE` path; `t0` is the resolved
//! prediction point and is centered by the same mean. `n0` is retained as
//! positional plumbing and does not enter the fit.

use crate::models::{extended, Derivatives};

/// Fréchet with predictor on log scale and known location.
#[derive(Debug, Clone, PartialEq)]
pub struct FrechetP2K1 {
    /// Raw predictor values, one per observation (empty when absent).
    pub t: Vec<f64>,
    /// Resolved prediction point in the original predictor units.
    pub t0: f64,
    /// Retained positional plumbing; unused in the fit.
    pub n0: f64,
    /// Fixed known location `kloc`.
    pub kloc: f64,
}

impl FrechetP2K1 {
    pub fn new(t: Vec<f64>, t0: f64, n0: f64, kloc: f64) -> Self {
        Self { t, t0, n0, kloc }
    }

    pub fn without_predictor(kloc: f64) -> Self {
        Self::new(Vec::new(), 0.0, 1.0, kloc)
    }

    #[inline]
    pub fn mean_t(&self) -> f64 {
        if self.t.is_empty() {
            0.0
        } else {
            self.t.iter().sum::<f64>() / self.t.len() as f64
        }
    }

    #[inline]
    pub fn centered(&self, i: usize) -> f64 {
        if self.t.is_empty() {
            0.0
        } else {
            self.t[i] - self.mean_t()
        }
    }

    #[inline]
    pub fn centered_prediction(&self) -> f64 {
        if self.t.is_empty() {
            0.0
        } else {
            self.t0 - self.mean_t()
        }
    }

    #[inline]
    pub fn log_scale(&self, a: f64, b: f64, i: usize) -> f64 {
        a + b * self.centered(i)
    }

    #[inline]
    pub fn scale_prediction(&self, a: f64, b: f64) -> f64 {
        (a + b * self.centered_prediction()).exp()
    }

    /// Log-density at observation `i`, without the reference's positive-shape
    /// clamp. Invalid support or non-positive shape returns `-inf`.
    pub fn logpdf(&self, y: f64, a: f64, b: f64, lambda: f64, i: usize) -> f64 {
        let sigma = self.log_scale(a, b, i).exp();
        extended::frechet_logpdf(y, self.kloc, sigma, lambda)
    }

    pub fn pdf(&self, y: f64, a: f64, b: f64, lambda: f64, i: usize) -> f64 {
        self.logpdf(y, a, b, lambda, i).exp()
    }

    pub fn cdf(&self, y: f64, a: f64, b: f64, lambda: f64, i: usize) -> f64 {
        let sigma = self.log_scale(a, b, i).exp();
        extended::frechet_cdf(y, self.kloc, sigma, lambda)
    }

    pub fn quantile(&self, p: f64, a: f64, b: f64, lambda: f64, i: usize) -> f64 {
        let sigma = self.log_scale(a, b, i).exp();
        extended::frechet_quantile(p, self.kloc, sigma, lambda)
    }
}

impl Derivatives for FrechetP2K1 {
    /// Reference `frechet_p2k1_loglik`: the shape is clamped below at
    /// `.Machine$double.eps`; unlike the Weibull model, the scale is not
    /// additionally clamped.
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let a = params[0];
        let b = params[1];
        let lambda = params[2].max(f64::EPSILON);
        y.iter()
            .enumerate()
            .map(|(i, &yi)| self.logpdf(yi, a, b, lambda, i))
            .sum()
    }

    fn n_params(&self) -> usize {
        3
    }

    /// Reference optimization start `c(kloc, 0, 2)`.
    fn setics(&self, _y: &[f64], _init: &[f64]) -> Vec<f64> {
        vec![self.kloc, 0.0, 2.0]
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 3
            && params[0].is_finite()
            && params[1].is_finite()
            && params[2].is_finite()
            && params[2] > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dmgs::DmgsModel;

    fn assert_close(actual: f64, expected: f64, what: &str) {
        let tol = 1e-12 + 1e-12 * expected.abs();
        assert!(
            (actual - expected).abs() <= tol,
            "{what}: actual={actual:.17e}, expected={expected:.17e}"
        );
    }

    #[test]
    fn primitives_match_frechet_definition() {
        let m = FrechetP2K1::new(vec![0.0, 2.0], 1.0, 1.0, 0.5);
        // Centered predictor is zero at t0=mean(t), so scale=exp(a).
        let a = 0.2f64;
        let sigma = a.exp();
        let lambda: f64 = 2.5;
        let x = 1.7;
        let z = (x - 0.5) / sigma;
        let want_logpdf = lambda.ln() - sigma.ln() - (1.0 + lambda) * z.ln() - z.powf(-lambda);
        assert_close(m.logpdf(x, a, 0.0, lambda, 0), want_logpdf, "logpdf");
        assert_close(
            extended::frechet_cdf(x, 0.5, sigma, lambda),
            (-z.powf(-lambda)).exp(),
            "cdf",
        );
        assert_close(
            extended::frechet_quantile(0.5, 0.5, sigma, lambda),
            0.5 + sigma * (2.0f64.ln()).powf(-1.0 / lambda),
            "quantile",
        );
    }

    #[test]
    fn predictor_centers_scale_and_fixed_location_is_exact() {
        let m = FrechetP2K1::new(vec![1.0, 3.0, 5.0], 5.0, 1.0, 2.25);
        assert_close(m.mean_t(), 3.0, "mean_t");
        assert_close(m.centered(0), -2.0, "centered");
        assert_close(m.centered_prediction(), 2.0, "centered prediction");
        let scale = (1.0_f64 + 0.5 * 2.0).exp();
        assert_close(m.scale_prediction(1.0, 0.5), scale, "prediction scale");
        assert_eq!(m.kloc, 2.25);
        assert_eq!(m.cdf(2.25, 1.0, 0.5, 2.0, 0), 0.0);
    }

    #[test]
    fn reference_prior_slope_is_on_shape() {
        let m = FrechetP2K1::without_predictor(0.0);
        assert_eq!(m.log_prior_slope(&[0.3, -0.2, 4.0]), vec![0.0, 0.0, -0.25]);
    }

    #[test]
    fn loglik_clamps_shape_like_reference() {
        let m = FrechetP2K1::without_predictor(0.0);
        let y = [1.0, 1.5, 2.0];
        let at_eps = m.loglik(&[0.0, 0.0, f64::EPSILON], &y);
        let below = m.loglik(&[0.0, 0.0, 0.0], &y);
        assert_eq!(at_eps, below);
    }
}
