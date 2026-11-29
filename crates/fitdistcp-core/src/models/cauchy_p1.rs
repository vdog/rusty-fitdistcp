//! Cauchy distribution with a single centered predictor (`cauchy_p1`).
//!
//! `location_i = a + b (t_i-mean(t))` and `scale = sigma`. As in the reference,
//! the reported predictive location is used as the model mean even though the
//! Cauchy expectation is not mathematically defined.

use crate::models::{p1_common, Derivatives};

#[derive(Debug, Clone, PartialEq)]
pub struct CauchyP1 {
    pub t: Vec<f64>,
    pub t0: f64,
    pub n0: f64,
}

impl Default for CauchyP1 {
    fn default() -> Self {
        Self {
            t: Vec::new(),
            t0: 0.0,
            n0: 1.0,
        }
    }
}

impl CauchyP1 {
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

    pub fn pdf_at_location(&self, y: f64, loc: f64, scale: f64) -> f64 {
        if scale <= 0.0 {
            0.0
        } else {
            let z = (y - loc) / scale;
            1.0 / (std::f64::consts::PI * scale * (1.0 + z * z))
        }
    }
    pub fn cdf_at_location(&self, y: f64, loc: f64, scale: f64) -> f64 {
        0.5 + ((y - loc) / scale).atan() / std::f64::consts::PI
    }
    pub fn quantile_at_location(&self, p: f64, loc: f64, scale: f64) -> f64 {
        loc + scale * (std::f64::consts::PI * (p - 0.5)).tan()
    }
    pub fn pdf(&self, y: f64, a: f64, b: f64, scale: f64, i: usize) -> f64 {
        self.pdf_at_location(y, self.location(a, b, i), scale)
    }
    pub fn cdf(&self, y: f64, a: f64, b: f64, scale: f64, i: usize) -> f64 {
        self.cdf_at_location(y, self.location(a, b, i), scale)
    }
    pub fn quantile(&self, p: f64, a: f64, b: f64, scale: f64, i: usize) -> f64 {
        self.quantile_at_location(p, self.location(a, b, i), scale)
    }
}

impl Derivatives for CauchyP1 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        if params[2] <= 0.0 {
            return f64::NEG_INFINITY;
        }
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                self.pdf_at_location(yi, self.location(params[0], params[1], i), params[2])
                    .ln()
            })
            .sum()
    }

    fn n_params(&self) -> usize {
        3
    }

    /// The reference starts from least squares plus `sd(residuals)`.
    fn setics(&self, y: &[f64], _init: &[f64]) -> Vec<f64> {
        p1_common::ols_start(y, &self.t, false)
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 3 && params.iter().all(|v| v.is_finite()) && params[2] > 0.0
    }
}
