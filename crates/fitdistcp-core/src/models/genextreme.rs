//! Generalized extreme value (GEV) distribution model (§3).
//!
//! # Parameterization
//!
//! `params = [location, scale, shape]` with `scale > 0` (the reference
//! `fitdistcp` convention, matching R's `evd::dgev` / `dgenextreme`):
//!
//! ```text
//! f(y; loc, scale, shape) = (1/scale) t^(-1/shape - 1) exp(-t^(-1/shape)),
//!     t = 1 + shape (y - loc)/scale
//! ```
//!
//! with support `1 + shape (y - loc)/scale > 0`. The `shape -> 0` limit is the
//! Gumbel distribution (see [`crate::models::gumbel`]).
//!
//! # Integration path
//!
//! **DMGS** (§3): the GEV is integrated through the DMGS asymptotic expansion
//! (W8). The **negative-shape** case, where DMGS cannot return values beyond the
//! MLE bound and the package derives the density from quantiles, is implemented
//! in W10:
//!
//! - [`GenExtreme::revert2ml`] reproduces the reference `qgev_cp` guard
//!   `abs(v3hat) >= 1`: when the fitted shape magnitude reaches 1 the CP output
//!   reverts to the MLE output.
//! - [`GenExtreme::ml_max`] returns the finite upper support bound
//!   `loc - scale/shape` for a negative shape (the reference `ml_max`).
//! - [`movexiawayfromzero`] reproduces the reference helper that nudges a shape
//!   near zero to `±1e-7` before evaluating the analytic derivative forms.
//! - The quantile-derived CP density itself lives in
//!   [`crate::dmgs::DmgsIntegrator::cp_pdf_quantile_derived`] (the reference
//!   `rh_flat_pdf = -(Δα)/(Δq)`), and the GEV-specific CP entry point is
//!   [`crate::api::predict_gev`].
//!
//! This module provides the standard density/CDF/quantile primitives, the
//! derivatives, and the negative-shape helpers.
//!
//! # Derivatives
//!
//! The score, Hessian, and third derivatives are **analytic** (W9 and Issue #7),
//! transcribed from the reference `gev_logfd`/`gev_logfdd`/`gev_logfddd`. For
//! shapes extremely close to zero the generated third-derivative expression is
//! evaluated at a slightly larger nudged shape than the reference `minxi`; see
//! [`GEV_THIRD_DERIVATIVE_MIN_XI`] for that deliberate numerical divergence. The
//! derivative path is validated in the tests against reference fixed-parameter
//! DMGS values, high-precision near-zero finite differences, and the score
//! vanishing at the MLE.
//!
//! The analytic forms are valid for `shape != 0`; at `shape ≈ 0` the model uses
//! the Gumbel limit for the density, and the analytic score/Hessian are
//! continuous in the limit.

use crate::models::Derivatives;

/// The minimum `|shape|` used by [`movexiawayfromzero`] (reference `minxi`).
///
/// The reference `movexiawayfromzero` (`005_utils.R`) nudges a shape parameter
/// that is too close to zero away from the `1/shape` singularity in the
/// analytic derivative helpers. The threshold is `10^-7`.
pub const MIN_XI: f64 = 1e-7;

/// Lower shape bound used to reject endpoint-dominated GEV likelihood artifacts.
///
/// For every `shape < -1` the GEV likelihood is mathematically unbounded as the
/// finite upper endpoint approaches the sample maximum, so there is no interior
/// global MLE in that regime. The reference nevertheless sometimes terminates
/// at moderate negative shapes; those are retained for compatibility. The `-2`
/// cutoff is a deliberate heuristic calibrated on the fixed-seed hail surrogate:
/// with the cutoff disabled, 30 of 1859 unfiltered fits reached `shape < -2`
/// (down to `-3.66`) through the unbounded endpoint direction, while rejecting
/// those candidates left every corpus region with a finite, non-degenerate fit
/// and kept the moderate reference-like `-2 < shape < -1` terminations (the
/// most negative retained shape was about `-1.961`). It also rejects the Issue
/// #7 repro's `shape ≈ -3.24` endpoint artifact. This is not a claim that the
/// reference imposes such a bound; it is a Rust-only guard against selecting a
/// boundary artifact over the reference-like local maximum.
pub(crate) const GEV_SHAPE_ARTIFACT_FLOOR: f64 = -2.0;

/// Effective minimum `|shape|` for the generated analytic third derivatives.
///
/// This is intentionally larger than the reference's generic `minxi = 1e-7`:
/// at `1e-7` the machine-generated expression catastrophically cancels in f64
/// (the shape-shape-shape derivative can be `O(1e5)` when the true value is
/// `O(1)`). Nudging to `1e-4` is a deliberate Rust-only numerical divergence,
/// not reference-matching symbolic evaluation. The resulting derivative error
/// is first-order in the nudge; on the high-precision regression case in this
/// module (`loc = 1`, `scale = 0.5`, `y = [0.5, 1.0, 1.5]`) the largest shift
/// at the Gumbel limit is about `5.5e-3`, well inside the test's `2e-2` error
/// bound. Away from `|shape| < 1e-4` the exact reference expression and shape
/// are used unchanged.
pub(crate) const GEV_THIRD_DERIVATIVE_MIN_XI: f64 = 1e-4;

/// Move a shape parameter away from zero (reference `movexiawayfromzero`).
///
/// If `|xi| < MIN_XI` the value is replaced by `±MIN_XI` with the **same sign**
/// (a non-negative `xi` becomes `+MIN_XI`, a negative one `-MIN_XI`). This is a
/// direct transcription of the reference helper in `005_utils.R` and is applied
/// before evaluating the analytic GEV/GPD derivative forms, which are singular
/// at `shape = 0`.
///
/// The reference pairs this with `fixgevrange`, which clamps the data to the
/// (slightly shifted) support bound so that nudging `xi` does not push an
/// observation outside the support. The Rust density/CDF already return the
/// correct boundary values, so only the derivative helpers need the nudge.
#[inline]
pub fn movexiawayfromzero(xi: f64) -> f64 {
    if xi.abs() < MIN_XI {
        if xi >= 0.0 {
            MIN_XI
        } else {
            -MIN_XI
        }
    } else {
        xi
    }
}

/// Clamp values to the GEV support (reference `fixgevrange`, `005_utils.R`).
///
/// The reference `fixgevrange(y, v1, v2, v3)` deals with situations in which the
/// user (or the DMGS expansion) produces a value outside the GEV support. It
/// uses the **nudged** shape bound so that a shape moved away from zero by
/// [`movexiawayfromzero`] does not push an observation outside the support:
///
/// - For a **negative** shape (`v3 < 0`) the GEV has a finite upper endpoint
///   `v1 - v2/v3`; values above `v1 - v2/(v3 - minxi)` are clamped down to it.
/// - For a **positive** shape (`v3 > 0`) the GEV has a finite lower endpoint
///   `v1 - v2/v3`; values below `v1 - v2/(v3 + minxi)` are clamped up to it.
/// - For `v3 == 0` (the Gumbel limit) the support is the whole real line and the
///   values are returned unchanged.
///
/// `minxi` is [`MIN_XI`] (`10^-7`), matching the reference. This is a direct
/// transcription of the reference helper.
///
/// **Not applied to the CP quantiles.** The reference applies `fixgevrange` to
/// the **data**, not to the CP quantiles, and [`crate::api::predict_gev`] now
/// leaves the CP quantiles unclamped to match the reference (Issue 2 re-check,
/// item A). The helper is retained for the data path / other callers.
///
/// The input is returned as a new `Vec`; the caller's slice is not modified.
pub fn fixgevrange(y: &[f64], v1: f64, v2: f64, v3: f64) -> Vec<f64> {
    let mut out = y.to_vec();
    if v3 < 0.0 {
        // ximax = v1 - v2/(v3 - minxi)
        let ximax = v1 - v2 / (v3 - MIN_XI);
        for yi in out.iter_mut() {
            if *yi > ximax {
                *yi = ximax;
            }
        }
    }
    if v3 > 0.0 {
        // ximin = v1 - v2/(v3 + minxi)
        let ximin = v1 - v2 / (v3 + MIN_XI);
        for yi in out.iter_mut() {
            if *yi < ximin {
                *yi = ximin;
            }
        }
    }
    out
}

/// Per-observation third derivatives of the GEV log-density.
///
/// This is a direct transcription of the reference `gev_logfddd`
/// (`110c_gev_derivs.R`), row-major `[loc, scale, shape]` in every dimension.
/// Keeping the reference's generated subexpression order avoids hand-simplification
/// drift; the transcription is validated against reference-generated fixtures.
fn gev_logfddd_point(x: f64, v1: f64, v2: f64, v3: f64) -> [f64; 27] {
    let e1 = x - v1;
    let e2 = v3 * e1;
    let e3 = e2 / v2;
    let e4 = 1.0 + e3;
    let e5 = 1.0 / v3;
    let e6 = 1.0 + e5;
    let e7 = (e4).powf(e5);
    let e8 = (e3).ln_1p();
    let e9 = v2 * e4;
    let e10 = (e4).powf(e6);
    let e11 = e5 - 1.0;
    let e12 = (e4).powf(e11);
    let e13 = 2.0 / v3;
    let e14 = (e9).powf(2.0);
    let e15 = 1.0 / e7;
    let e16 = e12 * e1;
    let e17 = e16 / v2;
    let e19 = (e7 * e8) / v3;
    let e20 = v2 * e10;
    let e21 = v3 * e6;
    let e22 = (e4).powf(e13);
    let e23 = e17 - e19;
    let e24 = (v2).powf(2.0);
    let e25 = e5 + 2.0;
    let e26 = (e20).powf(2.0);
    let e27 = e21 - e15;
    let e28 = v3 * e22;
    let e29 = (v3).powf(2.0);
    let e30 = e13 - 1.0;
    let e31 = (e4).powf(e25);
    let e32 = (e4).powf(e30);
    let e33 = e9 * e27;
    let e34 = (v2).powf(3.0);
    let e35 = e15 - 1.0;
    let e36 = v2 * v3;
    let e37 = e6 * e7;
    let e39 = (e8 / e7) - (v3 * e35);
    let e40 = e23 / e28;
    let e41 = e10 * e8;
    let e42 = e41 / e29;
    let e43 = e12 * e8;
    let e44 = (e4).powf(e5 - 2.0);
    let e45 = e1 / e20;
    let e46 = 2.0 * ((e33 * e1) / e14);
    let e47 = e34 * e31;
    let e49 = (e21 * e7) * e1;
    let e50 = e40 + 1.0;
    let e52 = (e37 * e1) / v2;
    let e53 = e10 - (e49 / v2);
    let e54 = 2.0 / e7;
    let e55 = e36 * e4;
    let e56 = e24 * v3;
    let e57 = v3 * e32;
    let e58 = e52 - e42;
    let e59 = e39 / v3;
    let e60 = e24 * e10;
    let e62 = ((e43 + (v3 * e12)) / v3) - (e12 + ((((v3 * e44) * e11) * e1) / v2));
    let e63 = (e4).powf(e13 - 2.0);
    let e64 = (e47).powf(2.0);
    let e65 = (e28).powf(2.0);
    let e67 = (e1 / e60) + (2.0 * (e33 / e14));
    let e68 = v3 * e23;
    let e70 = (e23 * e8) / e57;
    let e71 = e56 * e4;
    let e73 = (e62 / e28) + (2.0 * ((e68 * e32) / e65));
    let e74 = e23 / e22;
    let e75 = e67 / e14;
    let e76 = (e4).powf(1.0 + e13);
    let e77 = e17 + e7;
    let e78 = e7 + e19;
    let e81 = (((e54 - 1.0) * e1) / v2) - e70;
    let e82 = e59 + e15;
    let e83 = 2.0 * ((e55 * e1) / e14);
    let e86 = (e8 / e10) - (2.0 * (v3 / e10));
    let e88 = (v2 * e6) * e4;
    let e89 = e24 * e4;
    let e91 = e50 / e9;
    let e92 = e53 / e26;
    let e95 = ((((((e44 * e11) * e1) / v2) - (e43 / e29)) * e1) / v2)
        - (((((e17 - e78) * e8) / v3) + e17) / v3);
    let e96 = e82 / e14;
    let e100 = (((e10 * e25) * e1) / v2) - ((e31 * e8) / e29);
    let e101 = ((2.0 * ((e55 * e27) / e14)) - (1.0 / e20)) / e14;
    let e102 = (e9).powf(4.0);
    let e103 = ((v2 * e29) * e4).powf(2.0);
    let e104 = (e24 * e31).powf(2.0);
    let e105 = (e71).powf(2.0);
    let e106 = e27 * e1;
    let e107 = (e57).powf(2.0);
    let e109 = (e45 + e21) - e15;
    let e110 = 1.0 / e22;
    let e111 = 2.0 * e59;
    let e112 = v2 * e58;
    let e113 = e88 * e1;
    let e114 = v2 * e31;
    let e115 = e36 * e6;
    let e116 = e34 * e4;
    let e119 = ((v3 * e10) * e25) * e1;
    let e120 = v3 * e63;
    let e121 = ((e73 / e116) + e75) * e1;
    let e122 = (e91 - (e106 / e14)) / v2;
    let e125 = e73 / e89;
    let e127 = (((e95 / e28)
        - ((e23 * ((e22 + (2.0 * ((e32 * e1) / v2))) - (2.0 * ((e22 * e8) / v3)))) / e65))
        / e9)
        - ((((2.0 + (2.0 * e40)) - e46) * e1) / e14);
    let e134 = (e50 - e46) / e14;
    let e135 = e50 / e14;
    let e136 = ((e37 * e8) + e7) / v3;
    let e138 = e75 + (((v2 * ((3.0 * e114) - e119)) * e1) / e64);
    let e139 = e42 + (2.0 * ((((e24 * e58) * e53) * e10) / e26));
    let e140 = e77 - e7;
    let e142 = (e35 * e8) / v3;
    let e143 = (((2.0 * (e1 / (v2 * e7))) + (v3 * e81))
        - ((((e62 * e8) - (e68 / e4)) / e120) + (2.0 / e12)))
        / e4;
    let e144 = e101 + ((((e56 * e10) * e25) * e1) / e64);
    let e146 = (e86 / v3) + (1.0 / e10);
    let e147 = e27 / e14;
    let e148 = ((((v3 * e27) * e1) / e14) - (e109 / e9)) / v2;
    let e150 = (e45 + (v3 * ((((e74 + 2.0) / v3) + 3.0) - e46))) - e54;
    let e152 = (1.0 / e29) + (2.0 * (e113 / e14));
    let e153 = e111 + (((((e29 * e23) * e63) * e30) * e8) / e107);
    let e154 = 2.0 * (((v2 * e53) * e76) / e26);
    let e155 = 2.0 * e9;
    let e156 = e83 - 2.0;
    let e157 = e8 / e28;
    let e159 = (e112 * e1) / e26;
    let e162 = ((e34 * e100) * e1) / e64;
    let e163 = v3 * ((((e74 + 1.0) / v3) + 2.0) - e46);
    let e165 = (v3 * e67) / e14;
    [
        (v3 * (e101 - ((e20 * e25) / e104))),
        ((((v3 * ((e54 + (v3 * (e46 - (2.0 + e13)))) - (2.0 * e45))) / e14)
            - (((e49 / e26) - (2.0 / e20)) / e9))
            / v2),
        (-((((e146 / e89)
            + (v3
                * (e96
                    - ((((((2.0 * ((e115 * (e4).powf(1.0 + (3.0 / v3))) / e26))
                        - (e12 / v2))
                        * e1)
                        - e7)
                        * e6)
                        / e26))))
            / v3)
            + ((e21 * e156) / e14))),
        (-(e144 - (1.0 / e47))),
        (-(((((e144 - (2.0 / e47)) * e1) + e148) - e147) / v2)),
        (-(((((((e86 / ((e34 * v3) * e4))
            + (v3 * (((((e140 / v2) + e154) * e6) / e26) + ((e36 * e39) / e105))))
            / v3)
            - (2.0 * ((e115 * e4) / e102)))
            * e1)
            + (e6 / e14))
            - ((e92 + (e39 / e71)) / v3))),
        (e125 + (((e45 + e163) - e15) / e14)),
        ((((e125 + (e150 / e14)) * e1) - e91) / v2),
        (-(((((((e136 - (e77 * e6)) * e1)
            + (e112 * ((2.0 * (((e115 * e76) * e1) / e26)) - 1.0)))
            / e26)
            + (((e143 + 2.0) - e153) / e55))
            / v3)
            - ((((e6 * e156) / e14) + ((v3).powf(3.0) / e103)) * e1))),
        ((((2.0 * e114) - e119) / e104) - e165),
        (((((((e92 + (1.0 / e60)) / e9) - e165) * e1) + (e109 / e14)) - e148) / v2),
        (-((((((e146 / e116) + (((v3 * ((e16 / e24) + e154)) * e6) / e26)) * e1) - e96) / v3)
            + (((1.0 - e83) * e6) / e14))),
        e138,
        (((e138 * e1) + (2.0 * (((((e106 / e9) - 1.0) / v2) + ((e147 + (e1 / e47)) * e1)) / v2)))
            / v2),
        (-(((((((e86 * e1) / (((v2).powf(4.0) * v3) * e4))
            + ((((((v3 * e140) * e6) * e1) / e24)
                - (2.0 * (((v2 * (e53).powf(2.0)) * e10) / e26)))
                / e26))
            - (((v3 * (e155 - e2)) * e39) / e105))
            / v3)
            + (2.0 * (e88 / e102)))
            * e1)),
        (e121 - e135),
        (((e121 - (e122 + e135)) * e1) / v2),
        (-((((((((((e136 + ((e7 - e77) * e6)) * e1) / v2) - e139) / e26)
            + (((e143 + 1.0) - e153) / e71))
            / v3)
            + (2.0 * (e113 / e102)))
            + (e29 / e103))
            * e1)),
        (((e163 - e15) / e14) + ((e24 * e100) / e104)),
        ((((e150 * e1) / e14) - ((e50 - e159) / e9)) / v2),
        (-((((((((((e23 * (e110 - (e110 + e157))) + e45) + 2.0) - (e111 + e54)) / e9)
            + ((v3 * ((e37 / e26) - (1.0 / e14))) * e1))
            / v3)
            - ((((((e17 - (e19 + (2.0 * (((e56 * e58) * e76) / e26)))) * e6) + e7) / e26)
                + e96)
                * e1))
            / v3)
            + (((e6 * (2.0 - e83)) * e1) / e14))),
        (-(e134 - e162)),
        (-((((e122 + e134) - e162) * e1) / v2)),
        (-((((((((((((e23 * (e110 - e157)) + e45) + 1.0) - e82) / e89) - e92) / v3)
            + (((((((e78 - e17) * e6) - e7) * e1) / v2) - e139) / e26))
            - (((v2 * e39) * (e9 + e2)) / e105))
            / v3)
            + (e152 / e14))
            * e1)),
        e127,
        ((e127 * e1) / v2),
        (-((((((((((((e32
            + (v3 * ((((e63 * e30) * e1) / v2) - (2.0 * ((e32 * e8) / e29)))))
            * e8)
            / e107)
            - (2.0 * (e1 / (e36 * e22))))
            * e23)
            - (((((e95 * e8) + ((e23 * e1) / e9)) / e120) + ((e81 * e1) / v2)) / e4))
            / e4)
            - (((((2.0 * (((((e35 * e1) / v2) - e70) / e4) - e142)) + (2.0 * (e81 / e4)))
                - (4.0 * e142))
                / v3)
                + e159))
            / v3)
            + (((v2
                * (((((((e23 * e6) - (e7 / v3)) * e1) / v2)
                    - ((((e52 - (((e41 / v3) + (2.0 * e10)) / v3)) * e8)
                        + ((e7 * e1) / v2))
                        / v3))
                    / v3)
                    - (2.0 * (((e24 * (e58).powf(2.0)) * e10) / e26))))
                * e1)
                / e26))
            / v3)
            + ((((e152 * e1) / e14) + ((v3 * (e155 + e2)) / e103)) * e1))),
    ]
}

/// The generalized extreme value (GEV) distribution model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenExtreme;

impl GenExtreme {
    /// Create a GEV model.
    pub fn new() -> Self {
        GenExtreme
    }

    /// Log-density `ln f(y; loc, scale, shape)` at a single point.
    ///
    /// Returns `-inf` outside the support.
    pub fn logpdf(&self, y: f64, loc: f64, scale: f64, shape: f64) -> f64 {
        let z = (y - loc) / scale;
        if shape.abs() < 1e-12 {
            // Gumbel limit.
            return -z - (-z).exp() - scale.ln();
        }
        let t = 1.0 + shape * z;
        if t <= 0.0 {
            return f64::NEG_INFINITY;
        }
        -scale.ln() - (1.0 / shape + 1.0) * t.ln() - t.powf(-1.0 / shape)
    }

    /// Density `f(y; loc, scale, shape)` at a single point.
    pub fn pdf(&self, y: f64, loc: f64, scale: f64, shape: f64) -> f64 {
        self.logpdf(y, loc, scale, shape).exp()
    }

    /// CDF `F(y; loc, scale, shape) = exp(-t^(-1/shape))`.
    pub fn cdf(&self, y: f64, loc: f64, scale: f64, shape: f64) -> f64 {
        let z = (y - loc) / scale;
        if shape.abs() < 1e-12 {
            return (-(-z).exp()).exp();
        }
        let t = 1.0 + shape * z;
        if t <= 0.0 {
            // Below the lower support bound (shape > 0) or above the upper
            // bound (shape < 0).
            return if shape > 0.0 { 0.0 } else { 1.0 };
        }
        (-t.powf(-1.0 / shape)).exp()
    }

    /// Quantile `F^{-1}(p; loc, scale, shape)`.
    pub fn quantile(&self, p: f64, loc: f64, scale: f64, shape: f64) -> f64 {
        if shape.abs() < 1e-12 {
            return loc - scale * (-p.ln()).ln();
        }
        loc + (scale / shape) * ((-p.ln()).powf(-shape) - 1.0)
    }

    /// The upper support bound `ml_max` (reference `qgev_cp`).
    ///
    /// For a **negative** shape the GEV has a finite upper endpoint
    /// `loc - scale/shape`; for `shape >= 0` the support is unbounded above and
    /// this returns `+inf`. The reference reports this as `ml_max` and uses it to
    /// detect predictions that fall beyond the MLE bound.
    pub fn ml_max(&self, loc: f64, scale: f64, shape: f64) -> f64 {
        if shape < 0.0 {
            loc - scale / shape
        } else {
            f64::INFINITY
        }
    }

    /// The lower support bound `ml_min` (the positive-shape counterpart of
    /// [`GenExtreme::ml_max`]).
    ///
    /// For a **positive** shape the GEV has a finite lower endpoint
    /// `loc - scale/shape`; for `shape <= 0` the support is unbounded below and
    /// this returns `-inf`. This is the bound the reference `fixgevrange` clamps
    /// to for a positive shape (Issue 4, Phase 4).
    pub fn ml_min(&self, loc: f64, scale: f64, shape: f64) -> f64 {
        if shape > 0.0 {
            loc - scale / shape
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Whether the DMGS expansion must revert to the MLE (reference `revert2ml`).
    ///
    /// The reference `qgev_cp` sets `revert2ml = abs(v3hat) >= 1`: when the
    /// fitted shape magnitude reaches 1 the DMGS expansion is numerically
    /// unreliable (the `1/shape` terms blow up and the CP quantiles can leave the
    /// support), so the CP output is set equal to the MLE output. This is the
    /// reference's guard for the **negative-shape** case (and the symmetric
    /// positive-shape case).
    ///
    /// **Issue #4:** the guard also reverts for a shape **approaching −1 from
    /// above** (`shape <= -0.96`, via [`crate::models::gev_near_minus_one_shape`]).
    /// Although Issue #7's analytic third derivatives remove the original
    /// finite-difference singularity, this conservative guard is retained as a
    /// numerical safety net in the same regime where the DMGS asymptotic
    /// expansion is least reliable.
    pub fn revert2ml(&self, shape: f64) -> bool {
        shape.abs() >= 1.0 || crate::models::gev_near_minus_one_shape(shape)
    }
}

impl Derivatives for GenExtreme {
    fn loglik(&self, params: &[f64], y: &[f64]) -> f64 {
        let loc = params[0];
        let scale = params[1];
        let shape = params[2];
        // W17 (H4/H6): gated parallel reduction over observations.
        crate::models::par_sum(y, |yi| self.logpdf(yi, loc, scale, shape))
    }

    fn n_params(&self) -> usize {
        3
    }

    /// `setics`-style initial conditions (reference `gev_setics`, Phase 3).
    ///
    /// The reference `gev_setics(x, ics)` replaces a sentinel `ics = [0, 0, 0]`
    /// with `[mean(x), sd(x), 0]` (the sample mean and the `n-1` sample SD, R's
    /// `sd`). The Rust multi-start strategy uses this **data-driven** start as an
    /// additional start alongside the caller's `init`, so it is returned
    /// unconditionally (the sentinel check is the reference's way of deciding
    /// *whether* to use the heuristic; the multi-start always wants it).
    fn setics(&self, y: &[f64], _init: &[f64]) -> Vec<f64> {
        vec![
            crate::models::sample_mean(y),
            crate::models::sample_std_ddof1(y),
            0.0,
        ]
    }

    /// Reject the GEV degenerate region (Phase 3, Issue 3; Issue 2 re-check,
    /// item B1).
    ///
    /// The GEV log-likelihood has a **spurious** maximum as `scale -> 0` and
    /// `shape -> +inf` with `loc -> min(y)`: the density concentrates on the
    /// sample minimum and the log-likelihood grows without bound. The reference
    /// `optim` does not find this point, but a multi-start BFGS/Nelder-Mead can.
    ///
    /// The guard rejects a non-positive scale and a runaway shape
    /// (`|shape| >= 10`). It deliberately does **not** reject `|shape| >= 1`:
    /// the reference `optim` legitimately returns `|shape| >= 1` for some short
    /// records (e.g. the symmetric 3-point dataset `[-1, 0, 1]` gives
    /// `shape ~ -1.32`), and the reference `gev_checkmle` bounds are "currently
    /// not used". The degeneracy is characterised by the vanishing scale, so the
    /// shape bound is set generously to catch only the runaway.
    ///
    /// This data-independent form is the fallback; the multi-start selection
    /// path uses [`GenExtreme::valid_params_for`], which adds the **relative**
    /// scale floor that actually rejects the `scale -> 0` spurious maximum.
    fn valid_params(&self, params: &[f64]) -> bool {
        params.len() == 3
            && params[1] > 0.0
            && params[1].is_finite()
            && params[2].is_finite()
            && params[2].abs() < 10.0
    }

    /// Reject the GEV degenerate region **relative to the data** (Issue 2
    /// re-check, item B1).
    ///
    /// In addition to [`GenExtreme::valid_params`], this rejects a fit whose
    /// scale is vanishingly small **relative to the data spread** or whose
    /// location has run away, via
    /// [`crate::models::gev_scale_and_location_ok`]:
    ///
    /// - `scale > GEV_SCALE_FLOOR_REL * spread(y)` (the vanishing-scale guard),
    /// - `|loc| <= GEV_LOCATION_RUNAWAY_REL * spread(y)` (the runaway-location
    ///   guard).
    ///
    /// The spurious `scale -> 0` maximum reaches relative scales of `~1e-5` and
    /// below, while a legitimate GEV fit has a scale of the same order as the
    /// data spread (`>= ~0.13` relative), so the relative floor cleanly
    /// separates the two without rejecting legitimate small-scale fits.
    ///
    /// The shape bound is intentionally **not** tightened to the reference
    /// `maxxi = 1`: the reference legitimately returns `|shape| >= 1` for short
    /// records (e.g. `[-1, 0, 1]` gives `shape ~ -1.32`), so a `maxxi = 1` bound
    /// would reject valid fits. The relative scale/location guard is the primary
    /// guard (see the plan §7 open question 1 resolution).
    fn valid_params_for(&self, params: &[f64], y: &[f64]) -> bool {
        // See `GEV_SHAPE_ARTIFACT_FLOOR`: this is a calibrated Rust-only guard
        // against the unbounded endpoint-likelihood artifact, while retaining
        // moderate negative shapes for reference compatibility.
        self.valid_params(params)
            && params[2] >= GEV_SHAPE_ARTIFACT_FLOOR
            && crate::models::gev_scale_and_location_ok(params[0], params[1], y)
    }

    /// Analytic score (reference `gev_logfd`, summed over observations).
    ///
    /// Returns `[∂ℓ/∂loc, ∂ℓ/∂scale, ∂ℓ/∂shape]`.
    fn score(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let v1 = params[0];
        let v2 = params[1];
        let v3 = params[2];
        if v3.abs() < 1e-12 {
            // At shape ≈ 0 the analytic form is singular (1/shape). Fall back to
            // the numerical derivative, which is well-defined in the Gumbel
            // limit and keeps the shape component non-degenerate.
            let cfg = self.fd_config();
            return crate::models::numerical_score(&|p: &[f64]| self.loglik(p, y), params, &cfg);
        }
        // W17 (H4/H6): gated parallel reduction of the three per-observation sums.
        let (s1, s2, s3) = crate::models::par_reduce3(y, |x| {
            let e1 = x - v1;
            let e3 = v3 * e1 / v2;
            let e4 = 1.0 + e3;
            let e5 = 1.0 / v3;
            let e6 = 1.0 + e5;
            let e8 = 1.0 / e4.powf(e5);
            let e9 = v2 * e4;
            let e11 = v3 * e6 - e8;
            let a1 = e11 / e9;
            let a2 = (e11 * e1 / e9 - 1.0) / v2;
            let a3 =
                -(((e8 - 1.0) * e3.ln_1p() / v3 - e1 / (v2 * e4.powf(e6))) / v3 + e6 * e1 / e9);
            (a1, a2, a3)
        });
        vec![s1, s2, s3]
    }

    /// Analytic Hessian (reference `gev_logfdd`, summed over observations).
    ///
    /// Row-major `3 × 3`: `[loc, scale, shape]`.
    fn hessian(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let v1 = params[0];
        let v2 = params[1];
        let v3 = params[2];
        if v3.abs() < 1e-12 {
            // At shape ≈ 0 the analytic form is singular (1/shape). Fall back to
            // the numerical Hessian, which is well-defined in the Gumbel limit
            // and keeps the shape row/column non-degenerate (so the observed
            // information stays invertible).
            let cfg = self.fd_config();
            return crate::models::numerical_hessian(&|p: &[f64]| self.loglik(p, y), params, &cfg);
        }
        // W17 (H4/H6): gated parallel reduction of the 9-entry per-observation
        // sum. The per-observation contribution is computed by a closure; the
        // reduction is sequential for small `n` (see `PARALLEL_MIN_N`).
        let contrib = |x: f64| -> [f64; 9] {
            let e1 = x - v1;
            let e2 = v3 * e1;
            let e3 = e2 / v2;
            let e4 = 1.0 + e3;
            let e5 = 1.0 / v3;
            let e6 = e4.powf(e5);
            let e7 = 1.0 + e5;
            let e8 = v2 * e4;
            let e9 = 1.0 / e6;
            let e10 = v3 * e7;
            let e11 = e8 * e8;
            let e12 = e3.ln_1p();
            let e13 = e10 - e9;
            let e14 = e4.powf(e7);
            let e15 = v2 * e14;
            let e19 = e4.powf(e5 - 1.0) * e1 / v2 - e6 * e12 / v3;
            let e20 = e4.powf(e5 + 2.0);
            let e21 = e15 * e15;
            let e22 = e13 * e1;
            let e23 = e9 - 1.0;
            let e24 = 2.0 / v3;
            let e26 = (e19 / (v3 * e4.powf(e24)) + 1.0) / e8 - e22 / e11;
            let e28 = e13 / e11 + e1 / (v2 * v2 * v2 * e20);
            let e30 = e12 / e6 - v3 * e23;
            let e31 = v2 * v2;
            let e33 = e10 * e6 * e1;
            let e34 = v3 * e13;
            let e35 = v3 * v3;
            let mut h = [0.0_f64; 9];
            h[0] = e34 / e11 - 1.0 / (e31 * e20);
            h[1] = (e34 * e1 / e11 - (e1 / e15 + e10 - e9) / e8) / v2;
            h[2] = -(((e30 / v3 + e9) / e8 - e33 / e21) / v3 + e7 * (e2 / e11 - 1.0 / e8));
            h[4] = -((e22 / e8 - 1.0) / v2 + e28 * e1) / v2;
            h[5] = -((((e14 - e33 / v2) / e21 + e30 / (e31 * v3 * e4)) / v3 - e7 / e11) * e1);
            h[8] = -(((((2.0 / e6 - 1.0) * e1 / v2 - e19 * e12 / (v3 * e4.powf(e24 - 1.0))) / e4
                - 2.0 * (e23 * e12 / v3))
                / v3
                + v2 * (e7 * e6 * e1 / v2 - e14 * e12 / e35) * e1 / e21)
                / v3
                - (e7 * e1 / e11 + 1.0 / (v2 * e35 * e4)) * e1);
            // Symmetric off-diagonal entries.
            h[3] = -e28;
            h[6] = e26;
            h[7] = e26 * e1 / v2;
            h
        };
        // W17: sequential (see `PARALLEL_MIN_N` for why Rayon is not used for
        // these low-arithmetic-intensity reductions).
        let h = y
            .iter()
            .map(|&x| contrib(x))
            .fold([0.0_f64; 9], |mut a, b| {
                for k in 0..9 {
                    a[k] += b[k];
                }
                a
            });
        vec![h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]]
    }

    /// Analytic third derivatives (reference `gev_logfddd`, summed over observations).
    ///
    /// Row-major `3 × 3 × 3`, index `(i, j, k)` at `i*9 + j*3 + k`. The analytic
    /// expression matters most for shapes just above −1: finite differencing the
    /// likelihood there loses accuracy or crosses the finite support boundary,
    /// which was the source of the Issue #7 CP blow-ups/NaNs.
    fn third_derivatives(&self, params: &[f64], y: &[f64]) -> Vec<f64> {
        let v1 = params[0];
        let v2 = params[1];
        // See `GEV_THIRD_DERIVATIVE_MIN_XI` for why this deliberate numerical
        // divergence uses a wider nudge than the reference `minxi`.
        let v3n = movexiawayfromzero(params[2]);
        let v3 = if v3n.abs() < GEV_THIRD_DERIVATIVE_MIN_XI {
            if v3n >= 0.0 {
                GEV_THIRD_DERIVATIVE_MIN_XI
            } else {
                -GEV_THIRD_DERIVATIVE_MIN_XI
            }
        } else {
            v3n
        };
        let sums = y.iter().map(|&x| gev_logfddd_point(x, v1, v2, v3)).fold(
            [0.0_f64; 27],
            |mut acc, point| {
                for k in 0..27 {
                    acc[k] += point[k];
                }
                acc
            },
        );
        sums.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mle::fit;

    const RTOL: f64 = 1e-8;
    const ATOL: f64 = 1e-10;

    fn assert_close(actual: f64, expected: f64, what: &str) {
        let tol = ATOL + RTOL * expected.abs();
        assert!(
            (actual - expected).abs() <= tol,
            "{what}: actual = {actual:.17e}, expected = {expected:.17e}, \
             |diff| = {:.3e} > tol = {:.3e}",
            (actual - expected).abs(),
            tol
        );
    }

    #[test]
    fn shape_zero_matches_gumbel() {
        let m = GenExtreme;
        let g = crate::models::gumbel::Gumbel;
        for &y in &[-0.5_f64, 0.0, 1.0, 2.5] {
            assert_close(
                m.logpdf(y, 0.5, 1.2, 0.0),
                g.logpdf(y, 0.5, 1.2),
                "gev(shape=0)=gumbel logpdf",
            );
            assert_close(
                m.cdf(y, 0.5, 1.2, 0.0),
                g.cdf(y, 0.5, 1.2),
                "gev(shape=0)=gumbel cdf",
            );
        }
    }

    #[test]
    fn cdf_matches_reference() {
        let m = GenExtreme;
        // F(0; 0, 1, 1) = exp(-1) ≈ 0.36787944117144233
        assert_close(
            m.cdf(0.0, 0.0, 1.0, 1.0),
            0.367_879_441_171_442_33,
            "cdf(0;0,1,1)",
        );
    }

    #[test]
    fn quantile_matches_reference() {
        let m = GenExtreme;
        // q(0.5; 0, 1, 0) = -ln(ln 2)
        assert_close(
            m.quantile(0.5, 0.0, 1.0, 0.0),
            -(2.0_f64.ln()).ln(),
            "q(0.5;0,1,0)",
        );
    }

    #[test]
    fn cdf_quantile_roundtrip() {
        let m = GenExtreme;
        for &p in &[0.01_f64, 0.25, 0.5, 0.75, 0.99] {
            let x = m.quantile(p, 0.5, 1.2, 0.2);
            assert_close(m.cdf(x, 0.5, 1.2, 0.2), p, "cdf(quantile(p))");
        }
    }

    #[test]
    fn fits_synthetic_data() {
        let m = GenExtreme;
        let y = vec![0.5, 1.2, 0.3, 2.1, 0.9, 1.7, 0.4, 1.1, 0.8, 1.5];
        let fit = fit(&m, &y, &[0.5, 1.0, 0.1]);
        assert!(fit.convergence.is_converged());
        // The score must vanish at the optimum.
        let g = m.score(&fit.ml_params, &y);
        for (i, gi) in g.iter().enumerate() {
            assert!(gi.abs() < 1e-6, "score[{i}] at MLE = {gi}");
        }
    }

    // --- W10: negative-shape handling --------------------------------------

    #[test]
    fn movexiawayfromzero_matches_reference() {
        // Reference `movexiawayfromzero` (005_utils.R): |xi| < 1e-7 is nudged to
        // ±1e-7 with the same sign.
        assert_eq!(movexiawayfromzero(0.0), MIN_XI);
        assert_eq!(movexiawayfromzero(1e-9), MIN_XI);
        assert_eq!(movexiawayfromzero(-1e-9), -MIN_XI);
        // Values at or beyond the threshold are unchanged.
        assert_eq!(movexiawayfromzero(0.2), 0.2);
        assert_eq!(movexiawayfromzero(-0.3), -0.3);
        assert_eq!(movexiawayfromzero(MIN_XI), MIN_XI);
        assert_eq!(movexiawayfromzero(-MIN_XI), -MIN_XI);
    }

    #[test]
    fn revert2ml_matches_reference_threshold() {
        // Reference `qgev_cp`: revert2ml = abs(v3hat) >= 1. The Rust guard is
        // the reference threshold **plus** the near-−1 widening (Issue #4), so
        // `-0.99` now reverts (it is inside the near-−1 band); see
        // `revert2ml_fires_near_minus_one` for the band boundaries.
        let m = GenExtreme;
        assert!(!m.revert2ml(0.0));
        assert!(!m.revert2ml(0.5));
        assert!(m.revert2ml(-0.99));
        assert!(m.revert2ml(1.0));
        assert!(m.revert2ml(-1.0));
        assert!(m.revert2ml(1.5));
        assert!(m.revert2ml(-2.0));
    }

    #[test]
    fn revert2ml_fires_near_minus_one() {
        // Issue #4: the near-−1 DMGS blow-up band must revert. The threshold is
        // `shape <= -1 + GEV_NEAR_MINUS_ONE_DELTA` = `-0.96`.
        let m = GenExtreme;
        // Inside the blow-up band (the 9 hail-region fitted shapes span
        // [-0.998, -0.967]).
        assert!(m.revert2ml(-0.998));
        assert!(m.revert2ml(-0.99));
        assert!(m.revert2ml(-0.9767));
        assert!(m.revert2ml(-0.9669));
        // Exactly at the threshold reverts (`<=`).
        assert!(m.revert2ml(-0.96));
        // Just above the threshold does NOT revert (legitimate fits; the
        // nearest legitimate reference shape is -0.9140).
        assert!(!m.revert2ml(-0.959));
        assert!(!m.revert2ml(-0.95));
        assert!(!m.revert2ml(-0.914));
        assert!(!m.revert2ml(-0.5));
        // The GEV helper agrees with the guard, and the GPD helper is unchanged.
        assert!(crate::models::gev_near_minus_one_shape(-0.99));
        assert!(!crate::models::gev_near_minus_one_shape(-0.95));
        assert!(!crate::models::near_minus_one_shape(-0.97));
    }

    #[test]
    fn third_derivatives_near_zero_shape_avoid_cancellation() {
        // High-precision finite-difference reference values at xi = 0 for
        // y = [0.5, 1.0, 1.5], params [1.0, 0.5, 0.0]. Before the wider nudge,
        // entries with multiple shape derivatives were catastrophically wrong
        // (e.g. index 26 was 524288 instead of about -4.365).
        let y = [0.5, 1.0, 1.5];
        let got = GenExtreme.third_derivatives(&[1.0, 0.5, 0.0], &y);
        let expected: [f64; 27] = [
            -32.68929016031283,
            84.18179953580955,
            -29.320186730684604,
            84.18179953580955,
            -117.28074703938815,
            42.36563670392651,
            -29.320186730684604,
            42.36563670392651,
            -13.722400353559657,
            84.18179953580955,
            -117.28074703938815,
            42.36563670392651,
            -117.28074703938815,
            231.7582756678483,
            -47.41108651014055,
            42.36563670392651,
            -47.41108651014055,
            12.864015024472893,
            -29.320186730684604,
            42.36563670392651,
            -13.722400353559657,
            42.36563670392651,
            -47.41108651014055,
            12.864015024472893,
            -13.722400353559657,
            12.864015024472893,
            -4.365414452870833,
        ];
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            let tol = 0.02 + 1e-3 * e.abs();
            assert!(
                (g - e).abs() <= tol,
                "third derivative[{i}]: got {g:.12e}, expected {e:.12e}"
            );
        }
    }

    // --- Issue 2 re-check (item B1): degenerate-fit guard -------------------

    #[test]
    fn valid_params_for_rejects_vanishing_scale() {
        // A ~10-point record with spread ~1. The relative scale floor is
        // GEV_SCALE_FLOOR_REL (1e-3) * spread, so a scale of 1e-6 / 1e-4 is
        // rejected while a legitimate small scale (0.05) is accepted.
        let m = GenExtreme;
        let y = [1.0, 1.2, 0.9, 1.5, 1.1, 1.3, 0.8, 1.4, 1.0, 1.6];
        assert!(m.valid_params_for(&[1.2, 0.3, -0.1], &y), "normal fit");
        assert!(
            !m.valid_params_for(&[1.2, 1e-6, 0.1], &y),
            "scale 1e-6 must be rejected (vanishing)"
        );
        assert!(
            !m.valid_params_for(&[1.2, 1e-4, 0.1], &y),
            "scale 1e-4 must be rejected (below the 1e-3 relative floor)"
        );
        assert!(
            m.valid_params_for(&[1.2, 0.05, 0.1], &y),
            "scale 0.05 is a legitimate small scale and must be accepted"
        );
    }

    #[test]
    fn valid_params_for_rejects_runaway_location() {
        // The constant-record face of the degeneracy: the location runs off to
        // ~1e6 while the spread is ~1. The runaway-location bound is 1e3 *
        // spread, so 1e6 is rejected and a normal location is accepted.
        let m = GenExtreme;
        let y = [1.0, 1.2, 0.9, 1.5, 1.1, 1.3, 0.8, 1.4, 1.0, 1.6];
        assert!(
            !m.valid_params_for(&[1e6, 0.3, 0.1], &y),
            "runaway location 1e6 must be rejected"
        );
        assert!(
            m.valid_params_for(&[1.2, 0.3, 0.1], &y),
            "normal location must be accepted"
        );
    }

    #[test]
    fn valid_params_for_keeps_legitimate_short_record_shapes() {
        // Item B1 / plan §7 open question 1: the reference legitimately returns
        // |shape| >= 1 for short records (e.g. [-1, 0, 1] gives shape ~ -1.32).
        // The guard must NOT reject these (it does not tighten to maxxi = 1).
        let m = GenExtreme;
        let y = [-1.0, 0.0, 1.0];
        assert!(
            m.valid_params_for(&[0.0, 1.0, -1.32], &y),
            "shape -1.32 on [-1, 0, 1] is a legitimate reference fit"
        );
        // The runaway shape bound (|shape| < 10) is still enforced.
        assert!(
            !m.valid_params_for(&[0.0, 1.0, 10.0], &y),
            "|shape| >= 10 must still be rejected"
        );
    }

    #[test]
    fn degenerate_record_fits_to_a_valid_interior_point() {
        // A tight cluster with one outlier is the canonical `scale -> 0`
        // degenerate record. The multi-start must now reject the degenerate
        // candidate and return a valid interior fit (not a vanishing scale).
        let m = GenExtreme;
        let y = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.001];
        let r = fit(&m, &y, &[1.0, 1.0, 0.1]);
        assert!(
            m.valid_params_for(&r.ml_params, &y),
            "the winning fit must be valid (not degenerate): {:?}",
            r.ml_params
        );
        assert!(
            r.ml_params[1] > 1e-3,
            "the winning scale must be above the relative floor: {}",
            r.ml_params[1]
        );
    }

    #[test]
    fn ml_max_is_upper_endpoint_for_negative_shape() {
        // Reference `qgev_cp`: ml_max = loc - scale/shape for shape < 0, else Inf.
        let m = GenExtreme;
        // loc=1.4, scale=0.28, shape=-0.3 => 1.4 - 0.28/(-0.3) = 1.4 + 0.9333...
        let expected = 1.4 - 0.28 / (-0.3);
        assert_close(m.ml_max(1.4, 0.28, -0.3), expected, "ml_max(neg)");
        assert!(m.ml_max(1.4, 0.28, 0.0).is_infinite());
        assert!(m.ml_max(1.4, 0.28, 0.3).is_infinite());
    }

    #[test]
    fn ml_min_is_lower_endpoint_for_positive_shape() {
        // Positive-shape counterpart of ml_max: loc - scale/shape for shape > 0.
        let m = GenExtreme;
        // loc=1.4, scale=0.28, shape=0.3 => 1.4 - 0.28/0.3 = 0.4666...
        let expected = 1.4 - 0.28 / 0.3;
        assert_close(m.ml_min(1.4, 0.28, 0.3), expected, "ml_min(pos)");
        assert!(m.ml_min(1.4, 0.28, 0.0).is_infinite());
        assert!(m.ml_min(1.4, 0.28, -0.3).is_infinite());
    }

    #[test]
    fn fixgevrange_clamps_to_support() {
        // Reference `fixgevrange` (005_utils.R): negative shape clamps down to
        // `v1 - v2/(v3 - minxi)`; positive shape clamps up to `v1 - v2/(v3 + minxi)`.
        let m = GenExtreme;
        let (v1, v2) = (1.4, 0.28);

        // Negative shape: upper bound ~ 1.4 - 0.28/(-0.3) = 2.3333...
        let v3 = -0.3;
        let ximax = v1 - v2 / (v3 - MIN_XI);
        let y = [1.0, 2.0, 2.5, 3.0];
        let out = fixgevrange(&y, v1, v2, v3);
        assert_close(out[0], 1.0, "neg in-support unchanged");
        assert_close(out[1], 2.0, "neg in-support unchanged");
        assert_close(out[2], ximax, "neg above bound clamped");
        assert_close(out[3], ximax, "neg above bound clamped");
        // The clamped value must be within the true (un-nudged) support.
        assert!(out[2] <= m.ml_max(v1, v2, v3));

        // Positive shape: lower bound ~ 1.4 - 0.28/0.3 = 0.4666...
        let v3 = 0.3;
        let ximin = v1 - v2 / (v3 + MIN_XI);
        let y = [0.0, 0.4, 0.5, 1.0];
        let out = fixgevrange(&y, v1, v2, v3);
        assert_close(out[0], ximin, "pos below bound clamped");
        assert_close(out[1], ximin, "pos below bound clamped");
        assert_close(out[2], 0.5, "pos in-support unchanged");
        assert_close(out[3], 1.0, "pos in-support unchanged");
        assert!(out[0] >= m.ml_min(v1, v2, v3));

        // Shape == 0 (Gumbel limit): support is the whole real line, unchanged.
        let y = [-5.0, 0.0, 5.0];
        let out = fixgevrange(&y, v1, v2, 0.0);
        assert_eq!(out, y);
    }

    #[test]
    fn quantile_derived_density_approaches_direct_density_for_large_n() {
        // The quantile-derived density (the reference `rh_flat_pdf`
        // construction) is the reciprocal slope of the CP quantile function. As
        // n grows the DMGS correction is O(1/n), so the CP quantile function
        // tends to the ML quantile function and the quantile-derived density
        // must tend to the direct ML density. This validates the construction
        // against the direct density formula in the regime where they coincide.
        use crate::dmgs::DmgsIntegrator;
        let m = GenExtreme;
        // A large, well-behaved sample (n = 2000).
        let y: Vec<f64> = (0..2000)
            .map(|i| {
                let t = i as f64 / 2000.0;
                // Deterministic pseudo-sample spanning the GEV support.
                0.9 + 0.6 * (t * 8.0 - 4.0) * 0.25
            })
            .collect();
        let params = [0.9, 0.6, 0.15];
        let integ = DmgsIntegrator::new(m);
        let p = [0.25, 0.5, 0.75];
        let alpha: Vec<f64> = p.iter().map(|&pi| 1.0 - pi).collect();
        let qd = integ.cp_pdf_quantile_derived(&params, &y, &alpha, 0.01);
        for (i, &pi) in p.iter().enumerate() {
            let q = m.quantile(pi, params[0], params[1], params[2]);
            let direct = m.pdf(q, params[0], params[1], params[2]);
            // The CP correction is O(1/n) ~ 5e-4; allow a generous relative bound.
            let tol = 1e-2 + 1e-2 * direct.abs();
            assert!(
                (qd[i] - direct).abs() <= tol,
                "quantile-derived density[{i}] = {} vs direct {} (tol {tol})",
                qd[i],
                direct
            );
        }
    }
}
