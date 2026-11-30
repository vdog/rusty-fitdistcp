//! GEV with one to three predictors on location (`gev_p1n`).
//!
//! # Parameterization (reference `fitdistcp`)
//!
//! For `nt in 1..=3`,
//!
//! ```text
//! mu_i = alpha + sum_j beta_j * (t[j]_i - mean(t[j]))
//! y_i  ~ GEV(mu_i, sigma, xi)
//! ```
//!
//! `params = [alpha, beta_1, ..., beta_nt, sigma, xi]`. Each predictor is
//! centered independently. The reference `t0`/`n0` values only select the
//! prediction point; `n0` is retained as positional plumbing.

use nalgebra::{DMatrix, DVector};

use crate::models::Derivatives;

/// GEV with `nt` predictors on location.
#[derive(Debug, Clone, PartialEq)]
pub struct GenExtremeP1N {
    /// Predictor columns. Each non-empty column must have one value per observation.
    pub t: Vec<Vec<f64>>,
    /// Resolved prediction point for each predictor.
    pub t0: Vec<f64>,
    /// Retained positional plumbing; unused in the fit.
    pub n0: Vec<f64>,
}

impl Default for GenExtremeP1N {
    fn default() -> Self {
        Self {
            t: vec![Vec::new()],
            t0: vec![0.0],
            n0: vec![1.0],
        }
    }
}

impl GenExtremeP1N {
    /// Create a model with `t.len()` predictor columns (1, 2, or 3).
    pub fn new(t: Vec<Vec<f64>>, t0: Vec<f64>, n0: Vec<f64>) -> Self {
        assert!(
            (1..=3).contains(&t.len()),
            "gev_p1n supports 1, 2, or 3 predictors"
        );
        assert_eq!(t.len(), t0.len(), "t0 length must match predictor count");
        assert_eq!(t.len(), n0.len(), "n0 length must match predictor count");
        Self { t, t0, n0 }
    }

    pub fn without_predictor() -> Self {
        Self::default()
    }

    pub fn nt(&self) -> usize {
        self.t.len()
    }

    pub fn scale_index(&self) -> usize {
        self.nt() + 1
    }

    pub fn shape_index(&self) -> usize {
        self.nt() + 2
    }

    pub fn mean_t(&self, j: usize) -> f64 {
        if self.t[j].is_empty() {
            0.0
        } else {
            self.t[j].iter().sum::<f64>() / self.t[j].len() as f64
        }
    }

    pub fn centered(&self, j: usize, i: usize) -> f64 {
        if self.t[j].is_empty() {
            0.0
        } else {
            self.t[j][i] - self.mean_t(j)
        }
    }

    pub fn centered_prediction(&self, j: usize) -> f64 {
        if self.t[j].is_empty() {
            0.0
        } else {
            self.t0[j] - self.mean_t(j)
        }
    }

    /// The predictor linear combination at observation `i`, excluding alpha.
    pub fn predictor_part(&self, params: &[f64], i: usize) -> f64 {
        (0..self.nt())
            .map(|j| params[j + 1] * self.centered(j, i))
            .sum()
    }

    /// The predictor linear combination at the prediction point, excluding alpha.
    pub fn predictor_part_prediction(&self, params: &[f64]) -> f64 {
        (0..self.nt())
            .map(|j| params[j + 1] * self.centered_prediction(j))
            .sum()
    }

    pub fn location(&self, params: &[f64], i: usize) -> f64 {
        params[0] + self.predictor_part(params, i)
    }

    pub fn location_prediction(&self, params: &[f64]) -> f64 {
        params[0] + self.predictor_part_prediction(params)
    }

    pub fn scale(&self, params: &[f64]) -> f64 {
        params[self.scale_index()]
    }

    pub fn shape(&self, params: &[f64]) -> f64 {
        params[self.shape_index()]
    }

    pub fn logpdf_at(&self, y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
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
        self.logpdf_at(
            y,
            self.location(params, i),
            self.scale(params),
            self.shape(params),
        )
    }

    pub fn pdf_at(&self, y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
        self.logpdf_at(y, mu, sigma, xi).exp()
    }

    pub fn cdf_at(&self, y: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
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

    pub fn quantile_at(&self, p: f64, mu: f64, sigma: f64, xi: f64) -> f64 {
        if xi.abs() < 1e-12 {
            mu - sigma * (-p.ln()).ln()
        } else {
            mu + (sigma / xi) * ((-p.ln()).powf(-xi) - 1.0)
        }
    }

    /// Multiple linear regression coefficients for `y ~ 1 + t1 + ...` on the
    /// centered predictors. Returns `(intercept, slopes, fitted, rss)`.
    fn regression(&self, y: &[f64]) -> (f64, Vec<f64>, Vec<f64>, f64) {
        let nt = self.nt();
        let intercept = crate::models::sample_mean(y);
        let mut a = DMatrix::<f64>::zeros(nt, nt);
        let mut b = DVector::<f64>::zeros(nt);
        for (i, &yi) in y.iter().enumerate() {
            let c: Vec<f64> = (0..nt).map(|j| self.centered(j, i)).collect();
            for j in 0..nt {
                b[j] += c[j] * (yi - intercept);
                for k in 0..nt {
                    a[(j, k)] += c[j] * c[k];
                }
            }
        }
        let slopes = a
            .cholesky()
            .map(|ch| ch.solve(&b).as_slice().to_vec())
            // Rank-deficient designs fall back to zero slopes. This is only a
            // starting-value heuristic; `predictor_design_full_rank` is the
            // identifiability guard.
            .unwrap_or_else(|| vec![0.0; nt]);
        let fitted: Vec<f64> = (0..y.len())
            .map(|i| {
                intercept
                    + (0..nt)
                        .map(|j| slopes[j] * self.centered(j, i))
                        .sum::<f64>()
            })
            .collect();
        let rss = y
            .iter()
            .zip(fitted.iter())
            .map(|(yi, fi)| (yi - fi) * (yi - fi))
            .sum();
        (intercept, slopes, fitted, rss)
    }

    /// Residual sum of squares of the joint multiple-predictor location fit.
    pub fn location_residual_rss(&self, y: &[f64]) -> f64 {
        if y.is_empty() || self.t.iter().any(|tj| tj.len() != y.len()) {
            return f64::NAN;
        }
        self.regression(y).3
    }

    /// Whether the centered predictor design matrix has full column rank.
    pub fn predictor_design_full_rank(&self) -> bool {
        let nt = self.nt();
        let n = self.t[0].len();
        if n < nt || self.t.iter().any(|tj| tj.len() != n) {
            return false;
        }
        let mut a = DMatrix::<f64>::zeros(nt, nt);
        for i in 0..n {
            let c: Vec<f64> = (0..nt).map(|j| self.centered(j, i)).collect();
            for j in 0..nt {
                for k in 0..nt {
                    a[(j, k)] += c[j] * c[k];
                }
            }
        }
        a.cholesky().is_some()
    }

    /// The reference `gev_p1n_setics`: linear-regression location coefficients,
    /// root-mean-square residual scale (denominator `n`), and zero shape.
    pub fn regression_setics(&self, y: &[f64]) -> Vec<f64> {
        let nt = self.nt();
        if y.is_empty() || self.t.iter().any(|tj| tj.len() != y.len()) {
            return vec![0.0; nt + 3];
        }
        let (intercept, slopes, _fitted, rss) = self.regression(y);
        let sigma = (rss / y.len() as f64).sqrt();
        let mut out = vec![intercept];
        out.extend(slopes);
        out.push(sigma.max(f64::MIN_POSITIVE));
        out.push(0.0);
        out
    }

    /// Reference `qgev_p1n_cp` shape guard, with the same Rust near-−1 widening
    /// used by the other GEV families.
    pub fn revert2ml(&self, shape: f64) -> bool {
        shape.abs() >= 1.0 || crate::models::gev_near_minus_one_shape(shape)
    }

    pub fn ml_max(&self, loc: f64, scale: f64, shape: f64) -> f64 {
        if shape < 0.0 {
            loc - scale / shape
        } else {
            f64::INFINITY
        }
    }
}

impl Derivatives for GenExtremeP1N {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        // The reference `gev_p1n_loglik` clamps the scale at `.Machine$double.eps`.
        let mut pp = params.to_vec();
        pp[self.scale_index()] = pp[self.scale_index()].max(f64::EPSILON);
        y.iter()
            .enumerate()
            .map(|(i, &yi)| self.logpdf(yi, &pp, i))
            .sum()
    }

    fn n_params(&self) -> usize {
        self.nt() + 3
    }

    fn setics(&self, y: &[f64], _init: &[f64]) -> Vec<f64> {
        self.regression_setics(y)
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == self.n_params()
            && params.iter().all(|v| v.is_finite())
            && self.scale(params) > 0.0
            && self.shape(params).abs() < 10.0
    }

    fn valid_params_for(&self, params: &[f64], y: &[f64]) -> bool {
        // See `GEV_SHAPE_ARTIFACT_FLOOR`: reject endpoint-likelihood artifacts.
        if !self.valid_params(params)
            || self.shape(params) < crate::models::genextreme::GEV_SHAPE_ARTIFACT_FLOOR
        {
            return false;
        }
        crate::models::gev_scale_and_location_ok(
            self.location_prediction(params),
            self.scale(params),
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

    fn sample2() -> (Vec<Vec<f64>>, Vec<f64>) {
        let t1: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let t2: Vec<f64> = (0..12).map(|i| ((i * 5) % 12) as f64).collect();
        let y = vec![0.4, 1.2, 1.8, 3.4, 3.9, 5.2, 5.8, 7.1, 7.8, 9.0, 9.7, 11.2];
        (vec![t1, t2], y)
    }

    #[test]
    fn parameter_order_and_centering_match_reference() {
        let m = GenExtremeP1N::new(
            vec![vec![0.0, 2.0], vec![10.0, 14.0]],
            vec![1.0, 12.0],
            vec![1.0, 1.0],
        );
        assert_eq!(m.n_params(), 5);
        assert_eq!(m.scale_index(), 3);
        assert_eq!(m.shape_index(), 4);
        assert_close(m.centered(0, 0), -1.0, "centered t1");
        assert_close(m.centered(1, 1), 2.0, "centered t2");
        assert_close(m.centered_prediction(0), 0.0, "prediction t1");
        assert_close(m.centered_prediction(1), 0.0, "prediction t2");
    }

    #[test]
    fn one_predictor_primitives_match_gev_p1() {
        let (t, y) = (vec![vec![0.0, 2.0]], vec![0.4, 1.2]);
        let m = GenExtremeP1N::new(t, vec![1.0], vec![1.0]);
        let p1 = crate::models::GenExtremeP1::new(vec![0.0, 2.0], 1.0, 1.0);
        let params = [0.5, 0.2, 1.3, 0.1];
        for (i, &yi) in y.iter().enumerate() {
            assert_close(
                m.logpdf(yi, &params, i),
                p1.logpdf(yi, params[0], params[1], params[2], params[3], i),
                "logpdf",
            );
        }
    }

    #[test]
    fn multivariate_setics_recovers_linear_location_start() {
        let (t, y) = sample2();
        let m = GenExtremeP1N::new(t, vec![4.0, 4.0], vec![1.0, 1.0]);
        let ics = m.setics(&y, &[]);
        assert_eq!(ics.len(), 5);
        assert!(ics[1].abs() > 0.1);
        assert!(ics[3] > 0.0);
        assert_eq!(ics[4], 0.0);
    }

    #[test]
    fn design_rank_and_exact_residual_guard() {
        let (t, y) = sample2();
        let m = GenExtremeP1N::new(t.clone(), vec![4.0, 4.0], vec![1.0, 1.0]);
        assert!(m.predictor_design_full_rank());
        assert!(m.location_residual_rss(&y) > 0.0);
        let collinear = vec![t[0].clone(), t[0].clone()];
        let mc = GenExtremeP1N::new(collinear, vec![4.0, 4.0], vec![1.0, 1.0]);
        assert!(!mc.predictor_design_full_rank());
    }

    #[test]
    fn fits_synthetic_data() {
        let (t, y) = sample2();
        let m = GenExtremeP1N::new(t, vec![4.0, 4.0], vec![1.0, 1.0]);
        let init = vec![0.0, 0.0, 0.0, 1.0, 0.0];
        let fit = fit(&m, &y, &init);
        assert!(fit.ml_params.iter().all(|v| v.is_finite()));
        assert!(fit.loglik > m.loglik(&init, &y));
    }
}
