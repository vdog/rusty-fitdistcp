//! Shared centered-predictor helpers for the R2 `_p1` model families.

use crate::models::sample_mean;

/// Mean of a raw predictor, or zero when no predictor is present.
#[inline]
pub(crate) fn mean_t(t: &[f64]) -> f64 {
    if t.is_empty() {
        0.0
    } else {
        sample_mean(t)
    }
}

/// Centered predictor for observation `i`, `t_i - mean(t)`.
#[inline]
pub(crate) fn centered(t: &[f64], i: usize) -> f64 {
    if t.is_empty() {
        0.0
    } else {
        t[i] - mean_t(t)
    }
}

/// Centered prediction point, `t0 - mean(t)`.
#[inline]
pub(crate) fn centered_prediction(t: &[f64], t0: f64) -> f64 {
    if t.is_empty() {
        0.0
    } else {
        t0 - mean_t(t)
    }
}

/// Linear predictor at observation `i` on the centered scale.
#[inline]
//! Shared centered-predictor helpers for the R2 `_p1` model families.

use crate::models::sample_mean;

/// Mean of a raw predictor, or zero when no predictor is present.
#[inline]
pub(crate) fn mean_t(t: &[f64]) -> f64 {
    if t.is_empty() {
        0.0
    } else {
        sample_mean(t)
    }
}

/// Centered predictor for observation `i`, `t_i - mean(t)`.
#[inline]
pub(crate) fn centered(t: &[f64], i: usize) -> f64 {
    if t.is_empty() {
        0.0
    } else {
        t[i] - mean_t(t)
    }
}

/// Centered prediction point, `t0 - mean(t)`.
#[inline]
pub(crate) fn centered_prediction(t: &[f64], t0: f64) -> f64 {
    if t.is_empty() {
        0.0
    } else {
        t0 - mean_t(t)
    }
}

/// Linear predictor at observation `i` on the centered scale.
#[inline]
pub(crate) fn linear_at(t: &[f64], intercept: f64, slope: f64, i: usize) -> f64 {
    intercept + slope * centered(t, i)
}

/// Linear predictor at the centered prediction point.
#[inline]
pub(crate) fn linear_prediction(t: &[f64], t0: f64, intercept: f64, slope: f64) -> f64 {
    intercept + slope * centered_prediction(t, t0)
}

/// Ordinary least squares on the centered predictor, returning
/// `[intercept, slope, residual_scale]`. The residual scale uses denominator
/// `n` when `denominator_n` is true and `n - 1` otherwise, matching the two
/// reference conventions (`sqrt(ss/n)` and R's `sd(residuals)`).
pub(crate) fn ols_start(y: &[f64], t: &[f64], denominator_n: bool) -> Vec<f64> {
    let n = y.len();
    if t.is_empty() || t.len() != n || n < 2 {
        return vec![sample_mean(y), 0.0, 0.0];
    }
    let mt = mean_t(t);
    let my = sample_mean(y);
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let c = t[i] - mt;
        sxx += c * c;
        sxy += c * (yi - my);
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let intercept = my;
    let ss: f64 = y
        .iter()
        .enumerate()
        .map(|(i, &yi)| {
            let r = yi - (intercept + slope * (t[i] - mt));
            r * r
        })
        .sum();
    let denom = if denominator_n {
        n as f64
    } else {
        (n - 1) as f64
    };
    vec![intercept, slope, (ss / denom).sqrt()]
}

/// Standard logistic density helper `exp(-z)/(1+exp(-z))^2` computed stably.
#[inline]
pub(crate) fn logistic_unit_pdf(z: f64) -> f64 {
    if z >= 0.0 {
        let e = (-z).exp();
        e / (1.0 + e).powi(2)
    } else {
        let e = z.exp();
        e / (1.0 + e).powi(2)
    }
}

/// Standard logistic CDF computed stably.
#[inline]
pub(crate) fn logistic_unit_cdf(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}
