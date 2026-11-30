//! `fitdistcp-core` — binding-agnostic numerics core.
//!
//! This crate must NOT depend on `extendr-api` or `pyo3`. Both binding crates
//! (`fitdistcp-r`, `fitdistcp-py`) are thin adapters over the API defined here so
//! that numerics are identical across R and Python.
//!
//! Phase 0 provides a trivial entry point used to prove that both bindings can
//! call into the shared core and return identical results. Phase 1a adds the
//! shared API structs, the module skeleton, and the integration/derivative
//! traits (interfaces only).

pub mod analytic_cp;
pub mod api;
pub mod dmgs;
pub mod logscores;
pub mod mle;
pub mod models;
pub mod optional;
pub mod reltest;
pub mod special;
pub mod utils;
pub mod waic;

// Re-export the key shared API types so bindings can `use fitdistcp_core::...`.
pub use api::{
    predict, predict_analytic, predict_gev, predict_gev_p1, predict_invgamma, predict_invgauss,
    predict_norm_p1, AnalyticModel, Convergence, FitResult, MleFit, NormP1Result,
    PredictionRequest,
};
// Phase 1 (Issue 1): exact analytic CP quantiles for norm/lnorm/expon.
pub use analytic_cp::{cp_quantiles_expon, cp_quantiles_lnorm, cp_quantiles_norm};
// A2: WAIC (reference `utils.py::make_waic`).
pub use waic::{make_waic, Waic};
// A3: leave-one-out log-scores (reference `*_logscores`).
pub use logscores::{logscores, norm_logscores, LogScores};
// A4: reliability test (reference `reltest`).
pub use reltest::{reltest, reltest_seeded, RelModel, RelTestResult, DEFAULT_RELTEST_SEED};
// A7: reference utility helpers (`maket0`, `make_maic`).
pub use utils::{make_maic, maket0, Maket0Error};
// Re-export the interface traits defined in the module skeleton.
pub use dmgs::sampling::{theta_samples, PosteriorDensity, PosteriorSampler};
pub use dmgs::{dmgs_cp_pdf, dmgs_cp_quantiles, DmgsIntegrator, DmgsModel, Integrator};
// Derivative interface + analytic-first / numerical-fallback machinery (§4.1).
pub use models::{
    numerical_hessian, numerical_mixed_derivatives, numerical_score, numerical_third_derivatives,
    AnalyticDerivatives, DerivativeMode, Derivatives, FiniteDiffConfig,
};
// Phase 1 distribution models (§3).
pub use models::{
    Exponential, FrechetP2K1, Gamma, GenExtreme, GenExtremeP1, GenPareto, GevP1K3, Gumbel,
    InvGamma, InvGauss, LnormDmgs, LogNormal, NormDmgs, Normal, NormalP1, Weibull, WeibullP2,
};
// W10: negative-shape GEV helper (reference `movexiawayfromzero`).
pub use models::genextreme::movexiawayfromzero;

/// Version string of the core crate, surfaced through both bindings.
pub const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Trivial Phase 0 smoke-test function.
///
/// Returns the element-wise sum of two equal-length slices. This exists purely
/// to validate the FFI path (R and Python must both return the same values).
///
/// # Panics
/// Panics if `a` and `b` have different lengths.
pub fn add_vectors(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(
        a.len(),
        b.len(),
        "add_vectors: length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

/// Trivial Phase 0 smoke-test function returning a scalar.
///
/// Computes the sum of a slice, used to confirm scalar return marshalling.
pub fn sum(values: &[f64]) -> f64 {
    values.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_vectors_works() {
        assert_eq!(
            add_vectors(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]),
            vec![5.0, 7.0, 9.0]
        );
    }

    #[test]
    fn sum_works() {
        assert_eq!(sum(&[1.0, 2.0, 3.0, 4.0]), 10.0);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn add_vectors_length_mismatch_panics() {
        let _ = add_vectors(&[1.0], &[1.0, 2.0]);
    }
}
