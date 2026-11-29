//! GEV distribution with a predictor on location and a fixed known shape
//! (`gev_p1k3`).
//!
//! # Parameterization (reference `fitdistcp`)
//!
//! `params = [a, b, sigma]`, where
//!
//! ```text
//! mu_i = a + b * (t_i - mean(t))
//! y_i  ~ GEV(location = mu_i, scale = sigma, shape = kshape)
//! ```
//!
//! `kshape` is fixed and known exactly. The predictor is centered by its mean,
//! following the reference's default `centering=TRUE` path; `t0` is the
//! resolved prediction point and is centered by the same mean. `n0` is retained
//! positional plumbing and does not enter the fit.

use crate::models::{extended, sample_mean, sample_std_ddof1, Derivatives};

/// GEV with predictor on location and fixed known shape.
#[derive(Debug, Clone, PartialEq)]
pub struct GevP1K3 {
    /// Raw predictor values, one per observation (empty when absent).
    pub t: Vec<f64>,
    /// Resolved prediction point in the original predictor units.
    pub t0: f64,
    /// Retained positional plumbing; unused in the fit.
    pub n0: f64,
    /// Fixed known GEV shape `kshape`.
    pub kshape: f64,
}

impl GevP1K3 {
    pub fn new(t: Vec<f64>, t0: f64, n0: f64, kshape: f64) -> Self {
        Self { t, t0, n0, kshape }
    }

    pub fn without_predictor(kshape: f64) -> Self {
        Self::new(Vec::new(), 0.0, 1.0, kshape)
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
    pub fn location(&self, a: f64, b: f64, i: usize) -> f64 {
        a + b * self.centered(i)
    }

    #[inline]
    pub fn location_prediction(&self, a: f64, b: f64) -> f64 {
        a + b * self.centered_prediction()
    }

    pub fn logpdf(&self, y: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        extended::gev_logpdf(y, self.location(a, b, i), sigma, self.kshape)
    }

    pub fn pdf(&self, y: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        self.logpdf(y, a, b, sigma, i).exp()
    }

    pub fn cdf(&self, y: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        extended::gev_cdf(y, self.location(a, b, i), sigma, self.kshape)
    }

    pub fn quantile(&self, p: f64, a: f64, b: f64, sigma: f64, i: usize) -> f64 {
        extended::gev_quantile(p, self.location(a, b, i), sigma, self.kshape)
    }

    /// Reference `qgev_p1k3_cp` reversion rule: the fixed shape itself decides
    /// reversion, independently of the fit (`kshape <= -1`).
    pub fn revert2ml(&self) -> bool {
        self.kshape <= -1.0
    }
}

impl Derivatives for GevP1K3 {
    /// Reference `gev_p1k3_loglik`: the scale is clamped below at
    /// `.Machine$double.eps`; the shape is the fixed `kshape`.
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let a = params[0];
        let b = params[1];
        let sigma = params[2].max(f64::EPSILON);
        let loglik: f64 = y
            .iter()
            .enumerate()
            .map(|(i, &yi)| self.logpdf(yi, a, b, sigma, i))
            .sum();
        // Reference `gev_p1k3_loglik`: an infinite endpoint likelihood is
        // replaced by the finite sentinel `100000000`.
        if loglik == f64::INFINITY {
            100_000_000.0
        } else {
            loglik
        }
    }

    fn n_params(&self) -> usize {
        3
    }

    /// Regression-style start: location linear in the centered predictor,
    /// residual standard deviation as the scale. This is the same data scale as
    /// the reference `gev_p1_setics` start (the fixed-shape reference uses a
    /// deliberately huge scale start, which the robust multi-start does not need).
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        if self.t.is_empty() || self.t.len() != y.len() {
            let sd = sample_std_ddof1(y);
            return if sd > 0.0 {
                vec![sample_mean(y), 0.0, sd]
            } else {
                init.to_vec()
            };
        }
        let mean_t = self.mean_t();
        let mean_y = sample_mean(y);
        let mut s_tt = 0.0;
        let mut s_ty = 0.0;
        for (i, &ti) in self.t.iter().enumerate() {
            let ct = ti - mean_t;
            s_tt += ct * ct;
            s_ty += ct * (y[i] - mean_y);
        }
        let slope = if s_tt > 0.0 { s_ty / s_tt } else { 0.0 };
        let intercept = mean_y;
        let rss: f64 = self
            .t
            .iter()
            .enumerate()
            .map(|(i, &ti)| {
                let fitted = intercept + slope * (ti - mean_t);
                (y[i] - fitted).powi(2)
            })
            .sum();
        let scale = (rss / y.len() as f64).sqrt().max(f64::EPSILON);
        vec![intercept, slope, scale]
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
    fn primitives_match_gev_definition() {
        let xi = 0.2;
        let m = GevP1K3::new(vec![0.0, 2.0], 1.0, 1.0, xi);
        // t0=mean(t), so prediction location is exactly a.
        let loc = 0.3;
        let sigma = 1.4;
        let x = 1.1;
        let z = (x - loc) / sigma;
        let u = 1.0 + xi * z;
        let want_logpdf = -sigma.ln() - (1.0 + 1.0 / xi) * u.ln() - u.powf(-1.0 / xi);
        assert_close(m.logpdf(x, loc, 0.0, sigma, 0), want_logpdf, "logpdf");
        assert_close(
            extended::gev_cdf(x, loc, sigma, xi),
            (-u.powf(-1.0 / xi)).exp(),
            "cdf",
        );
        assert_close(
            extended::gev_quantile(0.5, loc, sigma, xi),
            loc + sigma * ((2.0f64.ln()).powf(-xi) - 1.0) / xi,
            "quantile",
        );
    }

    #[test]
    fn predictor_centers_location_and_fixed_shape_is_exact() {
        let xi = -0.15;
        let m = GevP1K3::new(vec![1.0, 3.0, 5.0], 5.0, 1.0, xi);
        assert_close(m.mean_t(), 3.0, "mean_t");
        assert_close(m.centered(0), -2.0, "centered");
        assert_close(m.centered_prediction(), 2.0, "centered prediction");
        assert_close(m.location_prediction(1.0, 0.5), 2.0, "prediction location");
        assert_eq!(m.kshape, xi);
    }

    #[test]
    fn reference_prior_slope_is_on_scale() {
        let m = GevP1K3::without_predictor(0.1);
        assert_eq!(m.log_prior_slope(&[0.3, -0.2, 4.0]), vec![0.0, 0.0, -0.25]);
    }

    #[test]
    fn reversion_depends_only_on_fixed_shape() {
        assert!(GevP1K3::without_predictor(-1.0).revert2ml());
        assert!(GevP1K3::without_predictor(-1.2).revert2ml());
        assert!(!GevP1K3::without_predictor(-0.999).revert2ml());
    }

    #[test]
    fn loglik_clamps_scale_like_reference() {
        let m = GevP1K3::without_predictor(0.0);
        let y = [0.2, 0.5, 1.0];
        let at_eps = m.loglik(&[0.4, 0.0, f64::EPSILON], &y);
        let below = m.loglik(&[0.4, 0.0, 0.0], &y);
        assert_eq!(at_eps, below);
    }
}
