//! GEV with predictors on location, log scale, and shape (`gev_p123`).
//!
//! # Parameterization (reference `fitdistcp`)
//!
//! ```text
//! mu_i    = a1 + b1 * (t1_i - mean(t1))
//! sigma_i = exp(a2 + b2 * (t2_i - mean(t2)))
//! xi_i    = a3 + b3 * (t3_i - mean(t3))
//! y_i     ~ GEV(mu_i, sigma_i, xi_i)
//! ```
//!
//! `params = [a1, b1, a2, b2, a3, b3]`, preserving the reference ordering.
//! The three predictors are centered independently. `t01`/`t02`/`t03` are
//! resolved prediction-point values; `n01`/`n02`/`n03` are retained positional
//! plumbing and do not enter the fit.

use crate::models::Derivatives;

/// GEV with separate predictors on all three distributional parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GenExtremeP123 {
    pub t1: Vec<f64>,
    pub t2: Vec<f64>,
    pub t3: Vec<f64>,
    pub t01: f64,
    pub t02: f64,
    pub t03: f64,
    pub n01: f64,
    pub n02: f64,
    pub n03: f64,
}

impl Default for GenExtremeP123 {
    fn default() -> Self {
        Self {
            t1: Vec::new(),
            t2: Vec::new(),
            t3: Vec::new(),
            t01: 0.0,
            t02: 0.0,
            t03: 0.0,
            n01: 1.0,
            n02: 1.0,
            n03: 1.0,
        }
    }
}

impl GenExtremeP123 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        t1: Vec<f64>,
        t2: Vec<f64>,
        t3: Vec<f64>,
        t01: f64,
        t02: f64,
        t03: f64,
        n01: f64,
        n02: f64,
        n03: f64,
    ) -> Self {
        Self {
            t1,
            t2,
            t3,
            t01,
            t02,
            t03,
            n01,
            n02,
            n03,
        }
    }

    pub fn without_predictor() -> Self {
        Self::default()
    }

    fn mean_of(t: &[f64]) -> f64 {
        if t.is_empty() {
            0.0
        } else {
            t.iter().sum::<f64>() / t.len() as f64
        }
    }

    pub fn mean_t1(&self) -> f64 {
        Self::mean_of(&self.t1)
    }
    pub fn mean_t2(&self) -> f64 {
        Self::mean_of(&self.t2)
    }
    pub fn mean_t3(&self) -> f64 {
        Self::mean_of(&self.t3)
    }

    pub fn centered1(&self, i: usize) -> f64 {
        if self.t1.is_empty() {
            0.0
        } else {
            self.t1[i] - self.mean_t1()
        }
    }
    pub fn centered2(&self, i: usize) -> f64 {
        if self.t2.is_empty() {
            0.0
        } else {
            self.t2[i] - self.mean_t2()
        }
    }
    pub fn centered3(&self, i: usize) -> f64 {
        if self.t3.is_empty() {
            0.0
        } else {
            self.t3[i] - self.mean_t3()
        }
    }

    pub fn centered_prediction1(&self) -> f64 {
        if self.t1.is_empty() {
            0.0
        } else {
            self.t01 - self.mean_t1()
        }
    }
    pub fn centered_prediction2(&self) -> f64 {
        if self.t2.is_empty() {
            0.0
        } else {
            self.t02 - self.mean_t2()
        }
    }
    pub fn centered_prediction3(&self) -> f64 {
        if self.t3.is_empty() {
            0.0
        } else {
            self.t03 - self.mean_t3()
        }
    }

    pub fn location(&self, a1: f64, b1: f64, i: usize) -> f64 {
        a1 + b1 * self.centered1(i)
    }
    pub fn scale(&self, a2: f64, b2: f64, i: usize) -> f64 {
        (a2 + b2 * self.centered2(i)).exp()
    }
    pub fn shape(&self, a3: f64, b3: f64, i: usize) -> f64 {
        a3 + b3 * self.centered3(i)
    }

    pub fn location_prediction(&self, a1: f64, b1: f64) -> f64 {
        a1 + b1 * self.centered_prediction1()
    }
    pub fn scale_prediction(&self, a2: f64, b2: f64) -> f64 {
        (a2 + b2 * self.centered_prediction2()).exp()
    }
    pub fn shape_prediction(&self, a3: f64, b3: f64) -> f64 {
        a3 + b3 * self.centered_prediction3()
    }

    pub fn logpdf_at(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
        if !(sigma.is_finite() && sigma > 0.0) {
            return f64::NEG_INFINITY;
        }
        let z = (y - mu) / sigma;
        if xi.abs() < 1e-12 {
            return -z - (-z).exp() - sigma.ln();
        }
        let u = 1.0 + xi * z;
        if u <= 0.0 {
            return f64::NEG_INFINITY;
        }
        -sigma.ln() - (1.0 / xi + 1.0) * u.ln() - u.powf(-1.0 / xi)
    }

    pub fn logpdf(&self, y: f64, params: &[f64], i: usize) -> f64 {
        Self::logpdf_at(
            y,
            self.location(params[0], params[1], i),
            self.scale(params[2], params[3], i),
            self.shape(params[4], params[5], i),
        )
    }

    pub fn pdf_at(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
        Self::logpdf_at(y, mu, sigma, xi).exp()
    }

    pub fn cdf_at(y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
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

    pub fn quantile_at(p: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
        if xi.abs() < 1e-12 {
            mu - sigma * (-p.ln()).ln()
        } else {
            mu + (sigma / xi) * ((-p.ln()).powf(-xi) - 1.0)
        }
    }

    /// The reference `calc_revert2ml`: revert if any observation-level shape
    /// has magnitude at least one, with the same Rust near-−1 widening used by
    /// the other GEV families.
    pub fn revert2ml(&self, a3: f64, b3: f64) -> bool {
        if self.t3.is_empty() {
            return a3.abs() >= 1.0 || crate::models::gev_near_minus_one_shape(a3);
        }
        (0..self.t3.len()).any(|i| {
            let xi = self.shape(a3, b3, i);
            xi.abs() >= 1.0 || crate::models::gev_near_minus_one_shape(xi)
        })
    }

    /// Residual sum of squares of the location regression `y ~ t1`, used only
    /// as a structural zero-residual posterior-propriety check.
    pub fn location_residual_rss(&self, y: &[f64]) -> f64 {
        if self.t1.len() != y.len() || y.len() < 2 {
            return f64::NAN;
        }
        let mean_y = crate::models::sample_mean(y);
        let mean_t = self.mean_t1();
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (i, &yi) in y.iter().enumerate() {
            let c = self.t1[i] - mean_t;
            sxx += c * c;
            sxy += c * (yi - mean_y);
        }
        let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                let c = self.t1[i] - mean_t;
                let r = yi - (mean_y + slope * c);
                r * r
            })
            .sum()
    }

    /// The reference `gev_p123_setics`: regress `y` on `t1` and start all
    /// scale/shape coefficients at zero when the supplied `ics` are all zero.
    pub fn regression_setics(&self, y: &[f64]) -> Vec<f64> {
        if self.t1.len() != y.len() || y.is_empty() {
            return vec![0.0; 6];
        }
        let mean_y = crate::models::sample_mean(y);
        let mean_t = self.mean_t1();
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (i, &yi) in y.iter().enumerate() {
            let c = self.t1[i] - mean_t;
            sxx += c * c;
            sxy += c * (yi - mean_y);
        }
        let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        vec![mean_y, slope, 0.0, 0.0, 0.0, 0.0]
    }
}

impl Derivatives for GenExtremeP123 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .enumerate()
            .map(|(i, &yi)| self.logpdf(yi, params, i))
            .sum()
    }

    fn n_params(&self) -> usize {
        6
    }

    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        if init.iter().all(|&v| v == 0.0) {
            self.regression_setics(y)
        } else {
            init.to_vec()
        }
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        if params.len() != 6 || !params.iter().all(|v| v.is_finite()) {
            return false;
        }
        // Keep the variable shape in the same broad non-runaway region used by
        // the other Rust GEV models. Scale positivity is structural because it
        // is exponentiated.
        (0..self.t3.len()).all(|i| self.shape(params[4], params[5], i).abs() < 10.0)
    }

    fn valid_params_for(&self, params: &[f64], y: &[f64]) -> bool {
        if !self.valid_params(params) {
            return false;
        }
        // See `GEV_SHAPE_ARTIFACT_FLOOR`: reject endpoint-likelihood artifacts
        // at any observation-level shape.
        if (0..self.t3.len()).any(|i| {
            self.shape(params[4], params[5], i)
                < crate::models::genextreme::GEV_SHAPE_ARTIFACT_FLOOR
        }) {
            return false;
        }
        crate::models::gev_scale_and_location_ok(
            self.location_prediction(params[0], params[1]),
            self.scale_prediction(params[2], params[3]),
            y,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mle::fit;

    fn assert_close(actual: f64, expected: f64, what: &str) {
        let tol = 1e-10 + 1e-8 * expected.abs();
        assert!(
            (actual - expected).abs() <= tol,
            "{what}: actual={actual:.17e}, expected={expected:.17e}"
        );
    }

    fn sample() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let t1: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let t2: Vec<f64> = (0..12).map(|i| ((i * 5) % 12) as f64).collect();
        let t3: Vec<f64> = (0..12).map(|i| ((i * 7) % 12) as f64).collect();
        let y = vec![0.4, 1.2, 1.8, 3.4, 3.9, 5.2, 5.8, 7.1, 7.8, 9.0, 9.7, 11.2];
        (t1, t2, t3, y)
    }

    #[test]
    fn parameter_order_centering_and_prediction_points() {
        let m = GenExtremeP123::new(
            vec![0.0, 2.0],
            vec![10.0, 14.0],
            vec![20.0, 24.0],
            1.0,
            12.0,
            22.0,
            1.0,
            1.0,
            1.0,
        );
        assert_close(m.centered1(0), -1.0, "centered1");
        assert_close(m.centered2(1), 2.0, "centered2");
        assert_close(m.centered3(1), 2.0, "centered3");
        assert_close(m.centered_prediction1(), 0.0, "t01 centered");
        assert_close(m.centered_prediction2(), 0.0, "t02 centered");
        assert_close(m.centered_prediction3(), 0.0, "t03 centered");
        assert_close(m.location(1.0, 2.0, 0), -1.0, "location");
        assert_close(m.scale(0.2, 0.1, 1), (0.4_f64).exp(), "scale");
        assert_close(m.shape(0.3, 0.2, 1), 0.7, "shape");
    }

    #[test]
    fn revert2ml_checks_every_observation_shape() {
        let m = GenExtremeP123::new(
            vec![0.0; 3],
            vec![0.0; 3],
            vec![0.0, 1.0, 2.0],
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
        );
        assert!(!m.revert2ml(0.1, 0.2));
        assert!(m.revert2ml(0.1, 1.0));
    }

    #[test]
    fn setics_matches_reference_regression_start() {
        let (t1, t2, t3, y) = sample();
        let m = GenExtremeP123::new(t1, t2, t3, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0);
        let ics = m.setics(&y, &[0.0; 6]);
        assert_eq!(ics.len(), 6);
        assert_close(ics[0], crate::models::sample_mean(&y), "intercept");
        assert!(ics[1] > 0.0);
        assert!(ics[2..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fits_synthetic_data() {
        let (t1, t2, t3, y) = sample();
        let m = GenExtremeP123::new(t1, t2, t3, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0);
        let init = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let fit = fit(&m, &y, &init);
        assert!(fit.ml_params.iter().all(|v| v.is_finite()));
        assert!(fit.loglik > m.loglik(&init, &y));
    }
}
