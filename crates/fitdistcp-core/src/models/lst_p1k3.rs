//! Location-scale Student-t with a single centered predictor and known df
//! (`lst_p1k3`).
//!
//! `location_i = a + b (t_i-mean(t))`, `scale = sigma`, and the degrees of
//! freedom are fixed at `kdf`.

use crate::models::{p1_common, Derivatives};
use statrs::distribution::{Continuous, ContinuousCDF, StudentsT};

#[derive(Debug, Clone, PartialEq)]
pub struct LstP1K3 {
    pub t: Vec<f64>,
    pub t0: f64,
    pub n0: f64,
    /// Fixed known degrees of freedom (`kdf` in the reference).
    pub kdf: f64,
}

impl Default for LstP1K3 {
    fn default() -> Self {
        Self {
            t: Vec::new(),
            t0: 0.0,
            n0: 1.0,
            kdf: 10.0,
        }
    }
}

impl LstP1K3 {
    pub fn new(t: Vec<f64>, t0: f64, n0: f64, kdf: f64) -> Self {
        Self { t, t0, n0, kdf }
    }
    pub fn without_predictor(kdf: f64) -> Self {
        Self {
            kdf,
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
    pub fn location(&self, a: f64, b: f64, i: usize) -> f64 {
        a + b * self.centered(i)
    }
    #[inline]
    pub fn location_prediction(&self, a: f64, b: f64) -> f64 {
        a + b * self.centered_prediction()
    }

    fn standard_t(&self) -> Option<StudentsT> {
        StudentsT::new(0.0, 1.0, self.kdf).ok()
    }

    pub fn pdf_at_location(&self, y: f64, loc: f64, scale: f64) -> f64 {
        if scale <= 0.0 {
            return 0.0;
        }
        match self.standard_t() {
            Some(d) => d.pdf((y - loc) / scale) / scale,
            None => 0.0,
        }
    }
    pub fn cdf_at_location(&self, y: f64, loc: f64, scale: f64) -> f64 {
        match self.standard_t() {
            Some(d) => d.cdf((y - loc) / scale),
            None => f64::NAN,
        }
    }
    pub fn quantile_at_location(&self, p: f64, loc: f64, scale: f64) -> f64 {
        match self.standard_t() {
            Some(d) => loc + scale * d.inverse_cdf(p),
            None => f64::NAN,
        }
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

impl Derivatives for LstP1K3 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        if params[2] <= 0.0 || self.kdf <= 0.0 {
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

    /// The reference `lst_p1k3_setics` replaces an all-zero start by least
    /// squares with residual scale `sqrt(ss/n)`.
    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        if init.len() == 3 && init.iter().all(|v| *v == 0.0) {
            p1_common::ols_start(y, &self.t, true)
        } else {
            init.to_vec()
        }
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 3
            && params.iter().all(|v| v.is_finite())
            && params[2] > 0.0
            && self.kdf.is_finite()
            && self.kdf > 0.0
    }
}
