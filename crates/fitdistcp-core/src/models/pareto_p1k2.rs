//! Pareto distribution with a predictor on log-inverse-shape (`pareto_p1k2`).
//!
//! The reference parameterization is `alpha_i = exp(-a - b (t_i-mean(t)))`
//! for the Pareto shape and a fixed known scale `kscale`. `params = [a, b]`;
//! both coefficients are unconstrained and the right-Haar prior is flat.

use crate::models::{p1_common, Derivatives};

#[derive(Debug, Clone, PartialEq)]
pub struct ParetoP1K2 {
    pub t: Vec<f64>,
    pub t0: f64,
    pub n0: f64,
    /// Fixed known Pareto scale (`kscale` in the reference).
    pub kscale: f64,
}

impl Default for ParetoP1K2 {
    fn default() -> Self {
        Self {
            t: Vec::new(),
            t0: 0.0,
            n0: 1.0,
            kscale: 1.0,
        }
    }
}

impl ParetoP1K2 {
    pub fn new(t: Vec<f64>, t0: f64, n0: f64, kscale: f64) -> Self {
        Self { t, t0, n0, kscale }
    }

    pub fn without_predictor(kscale: f64) -> Self {
        Self {
            kscale,
            ..Self::default()
        }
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
    pub fn shape_prediction(&self, a: f64, b: f64) -> f64 {
        (-self.linear_prediction(a, b)).exp()
    }

    pub fn logpdf_at_shape(&self, y: f64, shape: f64) -> f64 {
        if y < self.kscale || shape <= 0.0 || self.kscale <= 0.0 {
            f64::NEG_INFINITY
        } else {
            shape.ln() + shape * self.kscale.ln() - (shape + 1.0) * y.ln()
        }
    }

    pub fn pdf(&self, y: f64, a: f64, b: f64, i: usize) -> f64 {
        let shape = (-self.linear(a, b, i)).exp();
        self.logpdf_at_shape(y, shape).exp()
    }

    pub fn cdf(&self, y: f64, a: f64, b: f64, i: usize) -> f64 {
        if y < self.kscale {
            0.0
        } else {
            let shape = (-self.linear(a, b, i)).exp();
            1.0 - (self.kscale / y).powf(shape)
        }
    }

    pub fn quantile(&self, p: f64, a: f64, b: f64, i: usize) -> f64 {
        let shape = (-self.linear(a, b, i)).exp();
        self.kscale * (1.0 - p).powf(-1.0 / shape)
    }
}

impl Derivatives for ParetoP1K2 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                let shape = (-self.linear(params[0], params[1], i)).exp();
                self.logpdf_at_shape(yi, shape)
            })
            .sum()
    }

    fn n_params(&self) -> usize {
        2
    }

    /// The reference `qpareto_p1k2_cp` starts `optim` at `(0, 1)`.
    fn setics(&self, _y: &[f64], _init: &[f64]) -> Vec<f64> {
        vec![0.0, 1.0]
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 2
            && params.iter().all(|v| v.is_finite())
            && self.kscale.is_finite()
            && self.kscale > 0.0
    }

    fn needs_multistart(&self) -> bool {
        false
    }
}
