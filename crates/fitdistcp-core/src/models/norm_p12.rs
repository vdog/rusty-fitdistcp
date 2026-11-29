//! Normal distribution with predictors on location and log scale (`norm_p12`).
//!
//! # Parameterization (reference `fitdistcp`)
//!
//! ```text
//! mu_i    = beta0 + beta1 * (t1_i - mean(t1))
//! sigma_i = exp(gamma + delta * (t2_i - mean(t2)))
//! y_i     ~ Normal(mu_i, sigma_i)
//! ```
//!
//! `params = [beta0, beta1, gamma, delta]`. The two predictors are centered
//! independently, exactly as in the reference. `t01`/`t02` are resolved
//! prediction-point predictor values; `n01`/`n02` are retained positional
//! plumbing and do not enter the fit.

use crate::models::Derivatives;
use crate::special::erfc;

/// Normal with predictors on location and log scale.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalP12 {
    /// Raw location-predictor values, one per observation.
    pub t1: Vec<f64>,
    /// Raw log-scale-predictor values, one per observation.
    pub t2: Vec<f64>,
    /// Resolved prediction point for `t1`.
    pub t01: f64,
    /// Resolved prediction point for `t2`.
    pub t02: f64,
    /// Retained for API compatibility; unused in the fit.
    pub n01: f64,
    /// Retained for API compatibility; unused in the fit.
    pub n02: f64,
}

impl Default for NormalP12 {
    fn default() -> Self {
        Self {
            t1: Vec::new(),
            t2: Vec::new(),
            t01: 0.0,
            t02: 0.0,
            n01: 1.0,
            n02: 1.0,
        }
    }
}

impl NormalP12 {
    pub fn new(t1: Vec<f64>, t2: Vec<f64>, t01: f64, t02: f64, n01: f64, n02: f64) -> Self {
        Self {
            t1,
            t2,
            t01,
            t02,
            n01,
            n02,
        }
    }

    pub fn without_predictor() -> Self {
        Self::default()
    }

    pub fn mean_t1(&self) -> f64 {
        if self.t1.is_empty() {
            0.0
        } else {
            self.t1.iter().sum::<f64>() / self.t1.len() as f64
        }
    }

    pub fn mean_t2(&self) -> f64 {
        if self.t2.is_empty() {
            0.0
        } else {
            self.t2.iter().sum::<f64>() / self.t2.len() as f64
        }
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

    pub fn location(&self, beta0: f64, beta1: f64, i: usize) -> f64 {
        beta0 + beta1 * self.centered1(i)
    }

    pub fn log_scale(&self, gamma: f64, delta: f64, i: usize) -> f64 {
        gamma + delta * self.centered2(i)
    }

    pub fn scale(&self, gamma: f64, delta: f64, i: usize) -> f64 {
        self.log_scale(gamma, delta, i).exp()
    }

    pub fn location_prediction(&self, beta0: f64, beta1: f64) -> f64 {
        beta0 + beta1 * self.centered_prediction1()
    }

    pub fn scale_prediction(&self, gamma: f64, delta: f64) -> f64 {
        (gamma + delta * self.centered_prediction2()).exp()
    }

    pub fn logpdf(&self, y: f64, beta0: f64, beta1: f64, gamma: f64, delta: f64, i: usize) -> f64 {
        let mu = self.location(beta0, beta1, i);
        let sigma = self.scale(gamma, delta, i);
        if !(sigma.is_finite() && sigma > 0.0) {
            return f64::NEG_INFINITY;
        }
        let z = (y - mu) / sigma;
        -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }

    pub fn pdf(&self, y: f64, beta0: f64, beta1: f64, gamma: f64, delta: f64, i: usize) -> f64 {
        self.logpdf(y, beta0, beta1, gamma, delta, i).exp()
    }

    pub fn cdf(&self, y: f64, beta0: f64, beta1: f64, gamma: f64, delta: f64, i: usize) -> f64 {
        let mu = self.location(beta0, beta1, i);
        let sigma = self.scale(gamma, delta, i);
        let z = (y - mu) / (sigma * std::f64::consts::SQRT_2);
        0.5 * erfc(-z)
    }

    pub fn quantile(
        &self,
        p: f64,
        beta0: f64,
        beta1: f64,
        gamma: f64,
        delta: f64,
        i: usize,
    ) -> f64 {
        self.location(beta0, beta1, i)
            + self.scale(gamma, delta, i) * crate::models::norm::standard_normal_quantile(p)
    }

    /// Residual standard deviation of the location regression `y ~ t1`, using
    /// the normal-equations denominator `n`. Used only as a structural
    /// zero-residual check by posterior propriety.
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

    /// The reference `norm_p12_setics`: when all initial values are zero,
    /// regress `y` on `t1`, use `log(sqrt(mean(residual^2)))` for the log-scale
    /// intercept, and start the log-scale slope at zero.
    pub fn regression_setics(&self, y: &[f64]) -> Vec<f64> {
        if self.t1.len() != y.len() || y.is_empty() {
            return vec![0.0; 4];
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
        let rss: f64 = y
            .iter()
            .enumerate()
            .map(|(i, &yi)| {
                let c = self.t1[i] - mean_t;
                let r = yi - (mean_y + slope * c);
                r * r
            })
            .sum();
        let sigma_mle = (rss / y.len() as f64).sqrt();
        vec![mean_y, slope, sigma_mle.max(f64::MIN_POSITIVE).ln(), 0.0]
    }
}

impl Derivatives for NormalP12 {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        y.iter()
            .enumerate()
            .map(|(i, &yi)| self.logpdf(yi, params[0], params[1], params[2], params[3], i))
            .sum()
    }

    fn n_params(&self) -> usize {
        4
    }

    fn setics(&self, y: &[f64], init: &[f64]) -> Vec<f64> {
        if init.iter().all(|&v| v == 0.0) {
            self.regression_setics(y)
        } else {
            init.to_vec()
        }
    }

    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 4 && params.iter().all(|v| v.is_finite())
    }

    /// Analytic score for the heteroscedastic normal regression.
    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; 4];
        for (i, &yi) in y.iter().enumerate() {
            let c1 = self.centered1(i);
            let c2 = self.centered2(i);
            let sigma = self.scale(params[2], params[3], i);
            let s2 = sigma * sigma;
            let r = yi - self.location(params[0], params[1], i);
            let rr_s2 = r * r / s2;
            out[0] += r / s2;
            out[1] += c1 * r / s2;
            out[2] += -1.0 + rr_s2;
            out[3] += c2 * (-1.0 + rr_s2);
        }
        out
    }

    /// Analytic Hessian. For each observation write `q = (1,c1,0,0)` for
    /// location derivatives and `h = (0,0,1,c2)` for log-scale derivatives;
    /// the Hessian contribution is
    /// `-q q'/sigma^2 - 2r(q h' + h q')/sigma^2 - 2r^2 h h'/sigma^2`.
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; 16];
        for (i, &yi) in y.iter().enumerate() {
            let c1 = self.centered1(i);
            let c2 = self.centered2(i);
            let q = [1.0, c1, 0.0, 0.0];
            let h = [0.0, 0.0, 1.0, c2];
            let sigma = self.scale(params[2], params[3], i);
            let s2 = sigma * sigma;
            let r = yi - self.location(params[0], params[1], i);
            for a in 0..4 {
                for b in 0..4 {
                    out[a * 4 + b] += -q[a] * q[b] / s2
                        - 2.0 * r * (q[a] * h[b] + h[a] * q[b]) / s2
                        - 2.0 * h[a] * h[b] * r * r / s2;
                }
            }
        }
        out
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

    fn sample() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let t1: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let t2: Vec<f64> = (0..12).map(|i| ((i * 7) % 12) as f64 - 5.0).collect();
        let y = vec![0.1, 1.1, 2.2, 2.8, 4.2, 4.9, 6.2, 6.8, 8.1, 9.2, 9.8, 11.1];
        (t1, t2, y)
    }

    #[test]
    fn centering_and_primitives_are_reference_semantics() {
        let m = NormalP12::new(vec![0.0, 2.0], vec![10.0, 14.0], 1.0, 12.0, 1.0, 1.0);
        assert_close(m.centered1(0), -1.0, "centered1");
        assert_close(m.centered2(1), 2.0, "centered2");
        assert_close(m.centered_prediction1(), 0.0, "centered prediction 1");
        assert_close(m.centered_prediction2(), 0.0, "centered prediction 2");
        assert_close(m.scale(0.25, 0.5, 1), (1.25_f64).exp(), "scale");
    }

    #[test]
    fn analytic_score_and_hessian_match_numerical() {
        let (t1, t2, y) = sample();
        let m = NormalP12::new(t1, t2, 4.0, 0.0, 1.0, 1.0);
        let params = [0.2, 0.8, 0.1, 0.05];
        let score = m.score(&params, &y);
        let nscore = crate::models::numerical_score(
            &|p: &[f64]| m.loglik(p, &y),
            &params,
            &crate::models::FiniteDiffConfig::default(),
        );
        for i in 0..4 {
            assert_close(score[i], nscore[i], "score");
        }
        let hess = m.hessian(&params, &y);
        let nhess = crate::models::numerical_hessian(
            &|p: &[f64]| m.loglik(p, &y),
            &params,
            &crate::models::FiniteDiffConfig::default(),
        );
        for i in 0..16 {
            let tol = 2e-4 + 2e-4 * nhess[i].abs();
            assert!(
                (hess[i] - nhess[i]).abs() <= tol,
                "hessian[{i}]: analytic={:.10e}, numerical={:.10e}",
                hess[i],
                nhess[i]
            );
        }
    }

    #[test]
    fn setics_matches_reference_regression_start() {
        let (t1, t2, y) = sample();
        let m = NormalP12::new(t1, t2, 4.0, 0.0, 1.0, 1.0);
        let ics = m.setics(&y, &[0.0; 4]);
        assert_close(ics[0], crate::models::sample_mean(&y), "intercept");
        assert!(ics[1] > 0.0);
        assert!(ics[2].is_finite());
        assert_eq!(ics[3], 0.0);
    }

    #[test]
    fn fits_synthetic_data() {
        let (t1, t2, y) = sample();
        let m = NormalP12::new(t1, t2, 4.0, 0.0, 1.0, 1.0);
        let init = [0.0, 0.0, 0.0, 0.0];
        let fit = fit(&m, &y, &init);
        assert!(fit.ml_params.iter().all(|v| v.is_finite()));
        assert!(fit.loglik > m.loglik(&init, &y));
    }
}
