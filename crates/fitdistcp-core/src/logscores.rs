//! Leave-one-out out-of-sample log-scores (reference `*_logscores`).
//!
//! The reference `fitdistcp` computes, for each model, the MLE and CP
//! out-of-sample log-scores by **leave-one-out** cross-validation:
//!
//! ```text
//! for i in 0..nx:
//!     x1 = x without x[i]
//!     dd = <model>sub(x1, x[i])          # fit on x1, evaluate density at x[i]
//!     ml_oos_logscore += log(dd.ml_pdf)
//!     cp_oos_logscore += log(max(dd.cp_pdf, eps))
//! ```
//!
//! This is a faithful port. The MLE density is the fitted model's density at the
//! held-out point; the CP density is the DMGS CP predictive density at the
//! held-out point (the reference `rh_pdf` / `cp_pdf`).
//!
//! # Reference agreement
//!
//! The reference `norm_logscores` uses the **analytic** normal CP density
//! (`dnormsub`), not the DMGS expansion. For the normal we therefore use the
//! analytic Student-t CP density (matching `norm_libs.py::dnormsub`); for the
//! DMGS models we use [`crate::dmgs::DmgsIntegrator::cp_pdf`], which is the
//! reference `rh_pdf`.

use crate::dmgs::{DmgsIntegrator, DmgsModel};
use crate::mle::fit;

/// The MLE and CP leave-one-out out-of-sample log-scores.
///
/// Mirrors the reference `*_logscores` return dict
/// `{'ml_oos_logscore': ..., 'cp_oos_logscore': ...}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogScores {
    /// MLE out-of-sample log-score (`ml_oos_logscore`).
    pub ml_oos_logscore: f64,
    /// CP out-of-sample log-score (`cp_oos_logscore`).
    pub cp_oos_logscore: f64,
}

/// Compute the leave-one-out MLE and CP log-scores for a DMGS model.
///
/// For each held-out observation `x[i]` the model is refit on the remaining
/// `n - 1` points (starting from `init`), and the MLE density and DMGS CP
/// density are evaluated at `x[i]`. The scores are the sums of their logs.
///
/// `init` is the initial parameter guess for each refit (length
/// `model.n_params()`).
///
/// # Panics
///
/// Panics if `init.len() != model.n_params()` or if `x` is empty.
pub fn logscores<M: DmgsModel + Clone + Sync>(model: M, x: &[f64], init: &[f64]) -> LogScores {
    let nx = x.len();
    assert!(nx > 0, "logscores: x must be non-empty");
    let eps = f64::EPSILON;
    let integ = DmgsIntegrator::new(model.clone());
    let mut ml_oos = 0.0;
    let mut cp_oos = 0.0;
    for i in 0..nx {
        // x1 = x without x[i].
        let mut x1: Vec<f64> = Vec::with_capacity(nx - 1);
        x1.extend_from_slice(&x[..i]);
        x1.extend_from_slice(&x[i + 1..]);
        if x1.is_empty() {
            continue;
        }
        let mle = fit(&model, &x1, init);
        let ml_pdf = model.pdf(x[i], &mle.ml_params);
        ml_oos += ml_pdf.max(eps).ln();
        let cp_pdf = if model.revert_cp_to_ml(&mle.ml_params) {
            ml_pdf
        } else {
            integ.cp_pdf(&mle.ml_params, &x1, &[x[i]])[0]
        };
        cp_oos += cp_pdf.max(eps).ln();
    }
    LogScores {
        ml_oos_logscore: ml_oos,
        cp_oos_logscore: cp_oos,
    }
}

/// Compute the leave-one-out MLE and CP log-scores for the **normal** model
/// using the reference's **analytic** CP density (reference
/// `norm_libs.py::norm_logscores` / `dnormsub`).
///
/// The reference normal CP density is the Student-t predictive
/// `t((y - mu)/sg1, df = n - 1) / sg1` with
/// `sg1 = sigma_ml·√(n/(n-1))·√((n+1)/n)`, where `sigma_ml` is the MLE sigma
/// (`√((n-1)/n)·sd(x)`). This is the analytic path the reference uses for the
/// normal, distinct from the DMGS expansion.
///
/// # Panics
///
/// Panics if `x` is empty.
pub fn norm_logscores(x: &[f64]) -> LogScores {
    use crate::special::student_t_pdf;

    let nx = x.len();
    assert!(nx > 0, "norm_logscores: x must be non-empty");
    let eps = f64::EPSILON;
    let mut ml_oos = 0.0;
    let mut cp_oos = 0.0;
    for i in 0..nx {
        let mut x1: Vec<f64> = Vec::with_capacity(nx - 1);
        x1.extend_from_slice(&x[..i]);
        x1.extend_from_slice(&x[i + 1..]);
        let n1 = x1.len();
        if n1 < 2 {
            continue;
        }
        let n1f = n1 as f64;
        // MLE params (reference norm_ml_params): mean and sqrt((n-1)/n)*sd(ddof=1).
        let mean = x1.iter().sum::<f64>() / n1f;
        let var1 = x1.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n1f - 1.0);
        let sd1 = var1.sqrt();
        let sigma_ml = ((n1f - 1.0) / n1f).sqrt() * sd1;
        // MLE density at the held-out point.
        let z = (x[i] - mean) / sigma_ml;
        let ml_pdf = (-0.5 * z * z).exp() / (sigma_ml * (2.0 * std::f64::consts::PI).sqrt());
        ml_oos += ml_pdf.max(eps).ln();
        // Analytic CP density (reference dnormsub rh_pdf).
        let sgu = sigma_ml * (n1f / (n1f - 1.0)).sqrt();
        let sg1 = sgu * ((n1f + 1.0) / n1f).sqrt();
        let yd = (x[i] - mean) / sg1;
        let rh_pdf = (student_t_pdf(yd, n1f - 1.0) / sg1).max(0.0);
        cp_oos += rh_pdf.max(eps).ln();
    }
    LogScores {
        ml_oos_logscore: ml_oos,
        cp_oos_logscore: cp_oos,
    }
}

/// Model-specific leave-one-out log-score hook used by the diagnostics wiring.
///
/// Homogeneous models use the generic DMGS implementation. Predictor models
/// override this so each leave-one-out refit also subsets and re-centers the
/// predictor, matching the reference `*sub` cross-validation helpers.
pub trait DiagnosticsLogScores: DmgsModel + Clone + Sync {
    /// Compute the leave-one-out scores for this model.
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        logscores(self.clone(), x, init)
    }
}

macro_rules! generic_diagnostics_logscores {
    ($($ty:ty),* $(,)?) => {
        $(impl DiagnosticsLogScores for $ty {})*
    };
}

generic_diagnostics_logscores!(
    crate::models::Cauchy,
    crate::models::FrechetK1,
    crate::models::Gamma,
    crate::models::GammaScale,
    crate::models::GenExtreme,
    crate::models::GevK3,
    crate::models::GnormK3,
    crate::models::Gumbel,
    crate::models::HalfNormal,
    crate::models::InvGamma,
    crate::models::InvGauss,
    crate::models::LnormDmgs,
    crate::models::Logistic,
    crate::models::LstK3,
    crate::models::NormDmgs,
    crate::models::ParetoK2,
    crate::models::Uniform,
    crate::models::Weibull,
);

impl DiagnosticsLogScores for crate::models::GenPareto {
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        let mut scores = logscores(*self, x, init);
        // The reference does not define a GPD calibrating-prior log score.
        scores.cp_oos_logscore = f64::NAN;
        scores
    }
}

impl DiagnosticsLogScores for crate::models::Normal {
    fn diagnostic_logscores(&self, x: &[f64], _init: &[f64]) -> LogScores {
        norm_logscores(x)
    }
}

fn lognormal_pdf(x: f64, meanlog: f64, sdlog: f64) -> f64 {
    let z = (x.ln() - meanlog) / sdlog;
    (-0.5 * z * z).exp() / (x * sdlog * (2.0 * std::f64::consts::PI).sqrt())
}

impl DiagnosticsLogScores for crate::models::LogNormal {
    fn diagnostic_logscores(&self, x: &[f64], _init: &[f64]) -> LogScores {
        use crate::special::student_t_pdf;

        let eps = f64::EPSILON;
        let mut ml_oos = 0.0;
        let mut cp_oos = 0.0;
        for i in 0..x.len() {
            let mut x1 = x.to_vec();
            x1.remove(i);
            let n1 = x1.len();
            if n1 < 2 {
                continue;
            }
            let n1f = n1 as f64;
            let logx: Vec<f64> = x1.iter().map(|v| v.ln()).collect();
            let mean = logx.iter().sum::<f64>() / n1f;
            let var1 = logx.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n1f - 1.0);
            let sd1 = var1.sqrt();
            let sigma_ml = ((n1f - 1.0) / n1f).sqrt() * sd1;
            ml_oos += lognormal_pdf(x[i], mean, sigma_ml).max(eps).ln();
            let sgu = sigma_ml * (n1f / (n1f - 1.0)).sqrt();
            let sg1 = sgu * ((n1f + 1.0) / n1f).sqrt();
            let yd = (x[i].ln() - mean) / sg1;
            let cp_pdf = student_t_pdf(yd, n1f - 1.0) / (x[i] * sg1);
            cp_oos += cp_pdf.max(eps).ln();
        }
        LogScores {
            ml_oos_logscore: ml_oos,
            cp_oos_logscore: cp_oos,
        }
    }
}

impl DiagnosticsLogScores for crate::models::Exponential {
    fn diagnostic_logscores(&self, x: &[f64], _init: &[f64]) -> LogScores {
        let eps = f64::EPSILON;
        let mut ml_oos = 0.0;
        let mut cp_oos = 0.0;
        for i in 0..x.len() {
            let mut x1 = x.to_vec();
            x1.remove(i);
            if x1.is_empty() {
                continue;
            }
            let n1 = x1.len() as f64;
            let sx: f64 = x1.iter().sum();
            let rate = n1 / sx;
            ml_oos += (rate * (-rate * x[i]).exp()).max(eps).ln();
            let log_cp_pdf = n1.ln() + n1 * sx.ln() - (n1 + 1.0) * (sx + x[i]).ln();
            cp_oos += log_cp_pdf.exp().max(eps).ln();
        }
        LogScores {
            ml_oos_logscore: ml_oos,
            cp_oos_logscore: cp_oos,
        }
    }
}

fn normal_p1_logscores(model: &crate::models::NormalP1, x: &[f64]) -> LogScores {
    use crate::special::student_t_pdf;

    let eps = f64::EPSILON;
    let mut ml_oos = 0.0;
    let mut cp_oos = 0.0;
    let mut scored = 0usize;
    for i in 0..x.len() {
        let mut x1 = x.to_vec();
        let mut t1 = model.t.clone();
        x1.remove(i);
        let heldout_t = if t1.is_empty() { 0.0 } else { t1.remove(i) };
        if x1.len() < 3 {
            continue;
        }
        let submodel = crate::models::NormalP1::new(t1, heldout_t, model.n0);
        let params = submodel.mlparams_ols(&x1);
        let a = params[0];
        let b = params[1];
        let sigma = params[2];
        if sigma <= 0.0 || !sigma.is_finite() {
            ml_oos += eps.ln();
            cp_oos += eps.ln();
            continue;
        }
        let mean_t = submodel.mean_t();
        let t0c = heldout_t - mean_t;
        let mu0 = a + b * t0c;
        let z = (x[i] - mu0) / sigma;
        let ml_pdf = (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt());
        ml_oos += ml_pdf.max(eps).ln();
        let nx = x1.len() as f64;
        let sx: f64 = submodel
            .t
            .iter()
            .map(|&ti| {
                let c = ti - mean_t;
                c * c
            })
            .sum();
        let sg1 = sigma * ((nx - 1.0) / (nx - 2.0)).sqrt();
        let sg2 = sg1 * (1.0 + 1.0 / nx + t0c * t0c / sx).sqrt();
        let cp_pdf = student_t_pdf((x[i] - mu0) / sg2, nx - 2.0) / sg2;
        cp_oos += cp_pdf.max(eps).ln();
        scored += 1;
    }
    if scored == 0 {
        ml_oos = f64::NAN;
        cp_oos = f64::NAN;
    }
    LogScores {
        ml_oos_logscore: ml_oos,
        cp_oos_logscore: cp_oos,
    }
}

impl DiagnosticsLogScores for crate::models::NormalP1 {
    fn diagnostic_logscores(&self, x: &[f64], _init: &[f64]) -> LogScores {
        normal_p1_logscores(self, x)
    }
}

fn predictor_logscores<M, F>(make_submodel: F, x: &[f64], init: &[f64]) -> LogScores
where
    M: DmgsModel + Clone + Sync,
    F: Fn(usize) -> M,
{
    let eps = f64::EPSILON;
    let mut ml_oos = 0.0;
    let mut cp_oos = 0.0;
    for i in 0..x.len() {
        let mut x1 = x.to_vec();
        x1.remove(i);
        if x1.is_empty() {
            continue;
        }
        let submodel = make_submodel(i);
        let integ = DmgsIntegrator::new(submodel.clone());
        // Warm-start every fold from the full-data initial values. The
        // reference refits from `setics`; for the GEV predictor models those
        // values are ordinary regression/scale starting points, so either
        // choice converges to the same fold MLE and this avoids an unstable
        // zero-valued GEV shape start.
        let mle = crate::mle::fit(&submodel, &x1, init);
        ml_oos += submodel.pdf(x[i], &mle.ml_params).max(eps).ln();
        cp_oos += integ.cp_pdf(&mle.ml_params, &x1, &[x[i]])[0].max(eps).ln();
    }
    LogScores {
        ml_oos_logscore: ml_oos,
        cp_oos_logscore: cp_oos,
    }
}

impl DiagnosticsLogScores for crate::models::GenExtremeP1 {
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        if self.t.is_empty() {
            return logscores(self.clone(), x, init);
        }
        predictor_logscores(
            |i| {
                let mut t = self.t.clone();
                let heldout_t = t.remove(i);
                crate::models::GenExtremeP1::new(t, heldout_t, self.n0)
            },
            x,
            init,
        )
    }
}

impl DiagnosticsLogScores for crate::models::GenExtremeP12 {
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        if self.t1.is_empty() && self.t2.is_empty() {
            return logscores(self.clone(), x, init);
        }
        predictor_logscores(
            |i| {
                let mut t1 = self.t1.clone();
                let mut t2 = self.t2.clone();
                let heldout_t1 = if t1.is_empty() { 0.0 } else { t1.remove(i) };
                let heldout_t2 = if t2.is_empty() { 0.0 } else { t2.remove(i) };
                crate::models::GenExtremeP12::new(
                    t1, t2, heldout_t1, heldout_t2, self.n01, self.n02,
                )
            },
            x,
            init,
        )
    }
}

macro_rules! single_predictor_logscores {
    ($($ty:ident),* $(,)?) => {$(
        impl DiagnosticsLogScores for crate::models::$ty {
            fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
                if self.t.is_empty() {
                    return logscores(self.clone(), x, init);
                }
                predictor_logscores(
                    |i| {
                        let mut t = self.t.clone();
                        let heldout_t = t.remove(i);
                        crate::models::$ty::new(t, heldout_t, self.n0)
                    },
                    x,
                    init,
                )
            }
        }
    )*};
}

single_predictor_logscores!(CauchyP1, ExpP1, GumbelP1, LnormP1, LogisP1, WeibullP2);

macro_rules! single_predictor_known_logscores {
    ($(($ty:ident, $field:ident)),* $(,)?) => {$(
        impl DiagnosticsLogScores for crate::models::$ty {
            fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
                if self.t.is_empty() {
                    return logscores(self.clone(), x, init);
                }
                predictor_logscores(
                    |i| {
                        let mut t = self.t.clone();
                        let heldout_t = t.remove(i);
                        crate::models::$ty::new(t, heldout_t, self.n0, self.$field)
                    },
                    x,
                    init,
                )
            }
        }
    )*};
}

single_predictor_known_logscores!(
    (FrechetP2K1, kloc),
    (GevP1K3, kshape),
    (LstP1K3, kdf),
    (ParetoP1K2, kscale)
);

impl DiagnosticsLogScores for crate::models::NormalP12 {
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        predictor_logscores(
            |i| {
                let mut t1 = self.t1.clone();
                let mut t2 = self.t2.clone();
                let heldout_t1 = t1.remove(i);
                let heldout_t2 = t2.remove(i);
                crate::models::NormalP12::new(t1, t2, heldout_t1, heldout_t2, self.n01, self.n02)
            },
            x,
            init,
        )
    }
}

impl DiagnosticsLogScores for crate::models::GenExtremeP123 {
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        predictor_logscores(
            |i| {
                let mut t1 = self.t1.clone();
                let mut t2 = self.t2.clone();
                let mut t3 = self.t3.clone();
                let heldout_t1 = t1.remove(i);
                let heldout_t2 = t2.remove(i);
                let heldout_t3 = t3.remove(i);
                crate::models::GenExtremeP123::new(
                    t1, t2, t3, heldout_t1, heldout_t2, heldout_t3, self.n01, self.n02, self.n03,
                )
            },
            x,
            init,
        )
    }
}

impl DiagnosticsLogScores for crate::models::GenExtremeP1N {
    fn diagnostic_logscores(&self, x: &[f64], init: &[f64]) -> LogScores {
        predictor_logscores(
            |i| {
                let mut t = self.t.clone();
                let mut t0 = self.t0.clone();
                for j in 0..t.len() {
                    t0[j] = t[j].remove(i);
                }
                crate::models::GenExtremeP1N::new(t, t0, self.n0.clone())
            },
            x,
            init,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Gumbel, Normal};

    fn sample() -> Vec<f64> {
        vec![0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8]
    }

    #[test]
    fn norm_logscores_are_finite() {
        let x = sample();
        let ls = norm_logscores(&x);
        assert!(ls.ml_oos_logscore.is_finite());
        assert!(ls.cp_oos_logscore.is_finite());
    }

    #[test]
    fn norm_logscores_match_manual_leave_one_out() {
        // Reproduce the reference loop explicitly for the normal.
        use crate::special::student_t_pdf;
        let x = sample();
        let nx = x.len();
        let mut ml = 0.0;
        let mut cp = 0.0;
        for i in 0..nx {
            let mut x1: Vec<f64> = Vec::new();
            x1.extend_from_slice(&x[..i]);
            x1.extend_from_slice(&x[i + 1..]);
            let n1 = x1.len() as f64;
            let mean = x1.iter().sum::<f64>() / n1;
            let var1 = x1.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n1 - 1.0);
            let sd1 = var1.sqrt();
            let sigma_ml = ((n1 - 1.0) / n1).sqrt() * sd1;
            let z = (x[i] - mean) / sigma_ml;
            let ml_pdf = (-0.5 * z * z).exp() / (sigma_ml * (2.0 * std::f64::consts::PI).sqrt());
            ml += ml_pdf.ln();
            let sgu = sigma_ml * (n1 / (n1 - 1.0)).sqrt();
            let sg1 = sgu * ((n1 + 1.0) / n1).sqrt();
            let yd = (x[i] - mean) / sg1;
            let rh_pdf = (student_t_pdf(yd, n1 - 1.0) / sg1).max(0.0);
            cp += rh_pdf.ln();
        }
        let ls = norm_logscores(&x);
        assert!((ls.ml_oos_logscore - ml).abs() < 1e-10);
        assert!((ls.cp_oos_logscore - cp).abs() < 1e-10);
    }

    #[test]
    fn dmgs_logscores_are_finite_for_gumbel() {
        let x = sample();
        let ls = logscores(Gumbel, &x, &[0.0, 1.0]);
        assert!(ls.ml_oos_logscore.is_finite(), "ml {}", ls.ml_oos_logscore);
        assert!(ls.cp_oos_logscore.is_finite(), "cp {}", ls.cp_oos_logscore);
    }

    #[test]
    fn dmgs_logscores_ml_matches_manual_for_normal() {
        // The generic DMGS path's MLE score must match the manual MLE
        // leave-one-out for the normal (the CP differs: DMGS vs analytic).
        let x = sample();
        let ls = logscores(Normal, &x, &[0.0, 1.0]);
        let ls_norm = norm_logscores(&x);
        assert!(
            (ls.ml_oos_logscore - ls_norm.ml_oos_logscore).abs() < 1e-6,
            "ml {} vs {}",
            ls.ml_oos_logscore,
            ls_norm.ml_oos_logscore
        );
    }
    #[test]
    fn exponential_logscores_avoid_power_overflow() {
        let mut x = vec![1.0e150; 200];
        x[0] = 2.0e150;
        x[1] = 0.5e150;
        let ls = crate::models::Exponential.diagnostic_logscores(&x, &[1.0]);
        assert!(ls.cp_oos_logscore.is_finite());
    }

    #[test]
    fn gev_predictor_logscores_accept_missing_predictor() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let ls =
            crate::models::GenExtremeP1::default().diagnostic_logscores(&x, &[0.0, 0.0, 1.0, 0.0]);
        assert!(ls.ml_oos_logscore.is_finite());
    }

    #[test]
    fn normal_p1_unscorable_short_series_is_nan() {
        let x = vec![1.0, 2.0, 3.0];
        let model = crate::models::NormalP1::new(vec![0.0, 1.0, 2.0], 1.0, 1.0);
        let ls = model.diagnostic_logscores(&x, &[0.0, 0.0, 1.0]);
        assert!(ls.ml_oos_logscore.is_nan());
        assert!(ls.cp_oos_logscore.is_nan());
    }
    #[test]
    fn gev_p12_logscores_accept_partially_missing_predictor() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let model = crate::models::GenExtremeP12::new(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            Vec::new(),
            5.0,
            0.0,
            1.0,
            1.0,
        );
        let ls = model.diagnostic_logscores(&x, &[0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(ls.ml_oos_logscore.is_finite());
    }
}
