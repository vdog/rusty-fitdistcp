//! Weibull distribution with a predictor on log scale (`weibull_p2`).
//!
//! # Parameterization (reference `fitdistcp`)
//!
//! `params = [shape, a, b]`, where
//!
//! ```text
//! scale_i = exp(a + b * (t_i - mean(t)))
//! y_i     ~ Weibull(shape, scale_i)
//! ```
//!
//! The predictor is centered by its mean, following the reference's default
//! `centering=TRUE` path; `t0` is the resolved prediction point and is centered
//! by the same mean. `n0` is retained positional plumbing and does not enter
//! the fit.

use crate::models::{
    numerical_hessian, numerical_mixed_derivatives, numerical_score, numerical_third_derivatives,
    Derivatives, Weibull,
};

/// Weibull with predictor on log scale.
#[derive(Debug, Clone, PartialEq)]
pub struct WeibullP2 {
    /// Raw predictor values, one per observation (empty when absent).
    pub t: Vec<f64>,
    /// Resolved prediction point in the original predictor units.
    pub t0: f64,
    /// Retained positional plumbing; unused in the fit.
    pub n0: f64,
}

impl WeibullP2 {
    pub fn new(t: Vec<f64>, t0: f64, n0: f64) -> Self {
        Self { t, t0, n0 }
    }

    pub fn without_predictor() -> Self {
        Self::new(Vec::new(), 0.0, 1.0)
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

    /// Reference shape clamp: `pmax(min(20, shape), .Machine$double.eps)`.
    #[inline]
    pub fn clamped_shape(shape: f64) -> f64 {
        shape.min(20.0).max(f64::EPSILON)
    }

    /// Reference scale clamp: `pmax(exp(a + b*t), .Machine$double.eps)`.
    #[inline]
    pub fn clamped_scale(log_scale: f64) -> f64 {
        log_scale.exp().max(f64::EPSILON)
    }

    pub fn logpdf(&self, y: f64, shape: f64, a: f64, b: f64, i: usize) -> f64 {
        Weibull.logpdf(y, shape, self.log_scale(a, b, i).exp())
    }

    pub fn pdf(&self, y: f64, shape: f64, a: f64, b: f64, i: usize) -> f64 {
        Weibull.pdf(y, shape, self.log_scale(a, b, i).exp())
    }

    pub fn cdf(&self, y: f64, shape: f64, a: f64, b: f64, i: usize) -> f64 {
        Weibull.cdf(y, shape, self.log_scale(a, b, i).exp())
    }

    pub fn quantile(&self, p: f64, shape: f64, a: f64, b: f64, i: usize) -> f64 {
        Weibull.quantile(p, shape, self.log_scale(a, b, i).exp())
    }

    /// Density at the centered prediction point without the reference shape cap.
    ///
    /// The reference's exported density helper caps the shape at 20, but its
    /// derivative routines (`weibull_p2_fd`/`fdd`) use the uncapped parameter.
    /// Keeping both surfaces separate preserves that deliberate reference split.
    pub(crate) fn uncapped_pdf_prediction(&self, x: f64, params: &[f64]) -> f64 {
        let scale = self.scale_prediction(params[1], params[2]);
        Weibull.pdf(x, params[0], scale)
    }

    /// Uncapped log-likelihood used for derivative hooks.
    ///
    /// `weibull_p2_loglik` caps the shape at 20, but the reference derivative
    /// routines (`weibull_p2_logfd`/`logfdd`/`logfddd`) do not. The distinction
    /// matters once an optimization step lands above 20: differentiating the
    /// capped likelihood would make the shape direction exactly flat and the
    /// observed-information matrix singular.
    fn uncapped_loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let shape = params[0];
        let a = params[1];
        let b = params[2];
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                let scale = self.log_scale(a, b, i).exp();
                Weibull.logpdf(yi, shape, scale)
            })
            .sum()
    }
}

impl Derivatives for WeibullP2 {
    /// Reference `weibull_p2_loglik`: shape is capped at 20 and both positive
    /// quantities are clamped below at `.Machine$double.eps`.
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let shape = Self::clamped_shape(params[0]);
        let a = params[1];
        let b = params[2];
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                let scale = Self::clamped_scale(self.log_scale(a, b, i));
                Weibull.logpdf(yi, shape, scale)
            })
            .sum()
    }

    fn n_params(&self) -> usize {
        3
    }

    /// Reference optimization start `c(1, 0, 0)`.
    fn setics(&self, _y: &[f64], _init: &[f64]) -> Vec<f64> {
        vec![1.0, 0.0, 0.0]
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 3
            && params[0].is_finite()
            && params[0] > 0.0
            && params[1].is_finite()
            && params[2].is_finite()
    }

    /// Reference derivatives are uncapped even though the optimizer objective
    /// caps shape at 20; numerical forms of the uncapped surface are used here.
    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        numerical_score(
            &|p: &[f64]| self.uncapped_loglik(p, y),
            params,
            &self.fd_config(),
        )
    }

    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        numerical_hessian(
            &|p: &[f64]| self.uncapped_loglik(p, y),
            params,
            &self.fd_config(),
        )
    }

    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        numerical_third_derivatives(
            &|p: &[f64]| self.uncapped_loglik(p, y),
            params,
            &self.fd_config(),
        )
    }

    fn mixed_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        numerical_mixed_derivatives(
            &|p: &[f64], yy: &[f64]| self.uncapped_loglik(p, yy),
            params,
            y,
            &self.fd_config(),
        )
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
    fn primitives_match_weibull_definition() {
        let m = WeibullP2::new(vec![0.0, 2.0], 1.0, 1.0);
        // t0=mean(t), so the prediction scale is exp(a).
        let shape = 1.7;
        let scale = 0.4f64.exp();
        let x = 1.2;
        let base = Weibull;
        assert_close(
            m.pdf(x, shape, 0.4, 0.0, 0),
            base.pdf(x, shape, scale),
            "pdf",
        );
        assert_close(
            m.cdf(x, shape, 0.4, 0.0, 0),
            base.cdf(x, shape, scale),
            "cdf",
        );
        assert_close(
            m.quantile(0.7, shape, 0.4, 0.0, 0),
            base.quantile(0.7, shape, scale),
            "quantile",
        );
    }

    #[test]
    fn predictor_centers_scale() {
        let m = WeibullP2::new(vec![1.0, 3.0, 5.0], 5.0, 1.0);
        assert_close(m.mean_t(), 3.0, "mean_t");
        assert_close(m.centered(0), -2.0, "centered");
        assert_close(m.centered_prediction(), 2.0, "centered prediction");
        assert_close(
            m.scale_prediction(0.25, 0.5),
            (0.25_f64 + 0.5 * 2.0).exp(),
            "prediction scale",
        );
    }

    #[test]
    fn reference_prior_slope_is_on_shape() {
        let m = WeibullP2::without_predictor();
        assert_eq!(m.log_prior_slope(&[4.0, 0.3, -0.2]), vec![-0.25, 0.0, 0.0]);
    }

    #[test]
    fn reference_shape_cap_is_exact() {
        assert_eq!(WeibullP2::clamped_shape(25.0), 20.0);
        assert_eq!(WeibullP2::clamped_shape(0.0), f64::EPSILON);
        let m = WeibullP2::without_predictor();
        let y = [0.5, 1.0, 1.5];
        assert_eq!(
            m.loglik(&[21.0, 0.0, 0.0], &y),
            m.loglik(&[20.0, 0.0, 0.0], &y)
        );
    }
}
