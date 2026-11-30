//! Seeded posterior sampling by the generalized ratio-of-uniforms method.
//!
//! This is a Rust port of the algorithm used by the reference through Paul
//! Northrop's `rust` R package: mode relocation, Hessian rotation, construction
//! of the ratio-of-uniforms bounding rectangle, and rejection sampling with
//! `r = 1/2`. Positive parameters are log-transformed before sampling (with the
//! Jacobian included) so the target is unconstrained and posterior tails remain
//! bounded for the ratio-of-uniforms rectangle. The implementation is
//! deterministic because it uses the small dependency-free xorshift64*
//! generator below rather than a process-global RNG.

use nalgebra::DMatrix;

use crate::dmgs::{DmgsModel, Integrator};
use crate::models::extended::{InvGamma, InvGauss, LnormDmgs, NormDmgs};
use crate::models::{
    Cauchy, CauchyP1, ExpP1, Exponential, FrechetK1, FrechetP2K1, Gamma, GammaScale, GenExtreme,
    GenExtremeP1, GenExtremeP12, GenExtremeP123, GenExtremeP1N, GenPareto, GevK3, GevP1K3, GnormK3,
    Gumbel, GumbelP1, HalfNormal, LnormP1, LogNormal, LogisP1, Logistic, LstK3, LstP1K3, Normal,
    NormalP1, NormalP12, ParetoK2, ParetoP1K2, Uniform, Weibull, WeibullP2,
};

/// xorshift64* generator, chosen so posterior sampling adds no crate dependency.
///
/// The generator has a 64-bit state and 53 bits of uniform output precision.
/// It is not cryptographic; it is used only as a reproducible Monte-Carlo stream.
#[derive(Debug, Clone, Copy)]
pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(2_685_821_657_736_338_717)
    }

    /// Uniform on `(0, 1)`, avoiding the exact endpoints.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
    }
}

/// Model-specific log-prior adjustment used by the reference `*_logf` targets.
///
/// The value is added to the model log-likelihood. Implementations return
/// `-inf` outside the prior's positive parameter support.
pub trait PosteriorDensity: DmgsModel {
    fn posterior_log_prior(&self, params: &[f64]) -> f64;

    /// Indexes of parameters constrained to be positive. The sampler logs
    /// these coordinates so the ratio-of-uniforms target is unconstrained and
    /// its tail is exponentially rather than algebraically decaying.
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        Vec::new()
    }

    /// Whether the data yield a normalizable posterior for this model.
    ///
    /// Most independent-error models are treated as proper here; regression
    /// models override this for rank-deficient or zero-residual cases where
    /// the likelihood-only target is not a posterior density.
    ///
    /// For the GEV predictor models this is a conservative structural
    /// identifiability guard, not a proof of necessary-and-sufficient posterior
    /// propriety. Northrop and Attalides establish `n >= 4` for the homogeneous
    /// GEV with independent uniform parameter priors, but no corresponding
    /// theorem is known for the regression models. `GenExtremeP1` therefore
    /// requires a finite, nonempty, nonconstant predictor, `n >= 5`, and a
    /// nonzero exact linear residual sum of squares. `GenExtremeP12` requires
    /// finite, nonempty, nonconstant location and scale predictors, `n >= 6`,
    /// and a nonzero exact residual sum of squares for the location fit. The
    /// two predictors are checked separately because `t1` enters location while
    /// `t2` enters log scale; their mutual collinearity is not a defect.
    fn posterior_is_proper(&self, _y: &[f64]) -> bool {
        true
    }
}

fn positive_log_prior(params: &[f64], indexes: &[usize]) -> f64 {
    let mut out = 0.0;
    for &i in indexes {
        if !(params[i].is_finite() && params[i] > 0.0) {
            return f64::NEG_INFINITY;
        }
        out -= params[i].ln();
    }
    out
}

fn scale2_prior(params: &[f64]) -> f64 {
    positive_log_prior(params, &[1])
}

impl PosteriorDensity for Normal {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        scale2_prior(params)
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![1]
    }
}

impl PosteriorDensity for LogNormal {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        scale2_prior(params)
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![1]
    }
}

impl PosteriorDensity for Gumbel {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        scale2_prior(params)
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![1]
    }
}

impl PosteriorDensity for GenExtreme {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        scale2_prior(params)
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![1]
    }
}

impl PosteriorDensity for GenExtremeP1 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[2])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![2]
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // Conservative structural guard: the homogeneous GEV needs at least four
        // observations under a uniform shape prior, and the location slope adds
        // one more parameter. A missing or constant predictor leaves a location
        // coefficient unidentified; an exactly linear record leaves the scale
        // unidentified.
        if self.t.is_empty()
            || self.t.len() != y.len()
            || y.len() < 5
            || !self.t.iter().chain(y.iter()).all(|v| v.is_finite())
        {
            return false;
        }
        if crate::models::centered_sum_of_squares(&self.t) <= 0.0 {
            return false;
        }
        !crate::models::exactly_linear_in(&self.t, y)
    }
}

impl PosteriorDensity for GenExtremeP1N {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[self.scale_index()])
    }

    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![self.scale_index()]
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // Conservative structural guard. All location slopes enter the same
        // mean equation, so this model needs a full-rank joint predictor design
        // (unlike models whose predictors enter separate parameter equations).
        let nt = self.nt();
        if self.t.iter().any(|tj| tj.len() != y.len())
            || y.len() < nt + 4
            || !self
                .t
                .iter()
                .flat_map(|tj| tj.iter())
                .chain(y.iter())
                .all(|v| v.is_finite())
        {
            return false;
        }
        if !self.predictor_design_full_rank() {
            return false;
        }
        let rss = self.location_residual_rss(y);
        rss.is_finite() && rss > 0.0
    }
}

impl PosteriorDensity for GenExtremeP12 {
    fn posterior_log_prior(&self, _params: &[f64]) -> f64 {
        // The reference `gev_p12_logf` uses the likelihood with a flat adjustment:
        // scale positivity is already guaranteed by its exp(log-scale) parameterization.
        0.0
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // The five-parameter model has location coefficients (a1,b1) driven by
        // t1 and log-scale coefficients (a2,b2) driven by t2. Each predictor is
        // checked only for its own slope's identifiability; collinearity between
        // t1 and t2 does not make the coefficients unidentified because they
        // enter different parameter equations.
        if self.t1.is_empty()
            || self.t2.is_empty()
            || self.t1.len() != y.len()
            || self.t2.len() != y.len()
            || y.len() < 6
            || !self
                .t1
                .iter()
                .chain(self.t2.iter())
                .chain(y.iter())
                .all(|v| v.is_finite())
        {
            return false;
        }
        if crate::models::centered_sum_of_squares(&self.t1) <= 0.0
            || crate::models::centered_sum_of_squares(&self.t2) <= 0.0
        {
            return false;
        }
        !crate::models::exactly_linear_in(&self.t1, y)
    }
}

impl PosteriorDensity for GenExtremeP123 {
    fn posterior_log_prior(&self, _params: &[f64]) -> f64 {
        // Reference `gev_p123_logf` is the likelihood with a flat adjustment;
        // scale positivity is guaranteed by its exp(log-scale) parameterization.
        0.0
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // Conservative structural guard for the six-parameter regression. Each
        // predictor is checked separately because t1, t2, and t3 enter the
        // location, log-scale, and shape equations respectively; their mutual
        // collinearity is not itself a defect. A zero location residual leaves
        // the scale unidentified.
        //
        // This is a structural identifiability test only. It does not detect a
        // shape path that reaches the `xi_i <= -1` support boundary; that
        // regime is handled by `GenExtremeP123::revert2ml` in the prediction
        // path, not here.
        if self.t1.is_empty()
            || self.t2.is_empty()
            || self.t3.is_empty()
            || self.t1.len() != y.len()
            || self.t2.len() != y.len()
            || self.t3.len() != y.len()
            || y.len() <= 6
            || !self
                .t1
                .iter()
                .chain(self.t2.iter())
                .chain(self.t3.iter())
                .chain(y.iter())
                .all(|v| v.is_finite())
        {
            return false;
        }
        if crate::models::centered_sum_of_squares(&self.t1) <= 0.0
            || crate::models::centered_sum_of_squares(&self.t2) <= 0.0
            || crate::models::centered_sum_of_squares(&self.t3) <= 0.0
        {
            return false;
        }
        let rss = self.location_residual_rss(y);
        rss.is_finite() && rss > 0.0
    }
}

impl PosteriorDensity for NormalP1 {
    fn posterior_log_prior(&self, _params: &[f64]) -> f64 {
        // The reference `norm_p1_logf` uses a flat adjustment.
        0.0
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![2]
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // With a flat adjustment the marginal scale tail for normal linear
        // regression is integrable only when n exceeds the three-parameter
        // boundary. The predictor also needs nonzero variance and a nonzero
        // residual sum of squares; otherwise a regression coefficient or the
        // scale is unidentified.
        if y.len() <= 3 || self.t.len() != y.len() {
            return false;
        }
        let mean_t = self.mean_t();
        let mut s_tt = 0.0;
        for (i, _) in y.iter().enumerate() {
            let ct = self.t[i] - mean_t;
            s_tt += ct * ct;
        }
        if s_tt <= 0.0 || s_tt.is_nan() {
            return false;
        }
        self.mlparams_ols(y)[2] > 0.0
    }
}

impl PosteriorDensity for FrechetP2K1 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        // Reference `frechet_p2k1_logf`: `-log(lambda)` for the positive shape.
        positive_log_prior(params, &[2])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![2]
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // Three fitted coefficients require n > 3 for a nonzero-information
        // regression posterior. The slope is unidentified when the predictor is
        // missing or constant; observations must be inside the known-location
        // support for the target to be a density.
        if self.t.is_empty()
            || self.t.len() != y.len()
            || y.len() <= 3
            || !self.t.iter().chain(y.iter()).all(|v| v.is_finite())
        {
            return false;
        }
        crate::models::centered_sum_of_squares(&self.t) > 0.0 && y.iter().all(|&v| v >= self.kloc)
    }
}

impl PosteriorDensity for WeibullP2 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        // Reference `weibull_p2_logf` first applies `min(20, shape)` and the
        // positive clamp, then adds `-log(shape)` using that clamped value.
        if !(params[0].is_finite() && params[0] > 0.0) {
            return f64::NEG_INFINITY;
        }
        -WeibullP2::clamped_shape(params[0]).ln()
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0]
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // Same structural regression requirements as the other three-parameter
        // predictor families, plus the Weibull positive-support requirement.
        if self.t.is_empty()
            || self.t.len() != y.len()
            || y.len() <= 3
            || !self.t.iter().chain(y.iter()).all(|v| v.is_finite())
        {
            return false;
        }
        crate::models::centered_sum_of_squares(&self.t) > 0.0 && y.iter().all(|&v| v >= 0.0)
    }
}

impl PosteriorDensity for GevP1K3 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        // Reference `gev_p1k3_logf`: right-Haar `-log(sigma)` adjustment.
        positive_log_prior(params, &[2])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![2]
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // The reference disables posterior sampling in the `kshape <= -1`
        // reversion regime. Otherwise mirror the GEV location-regression guard
        // with three fitted coefficients (`n > 3`), a nonconstant predictor,
        // and a nonzero residual scale.
        if self.revert2ml()
            || self.t.is_empty()
            || self.t.len() != y.len()
            || y.len() <= 3
            || !self.t.iter().chain(y.iter()).all(|v| v.is_finite())
        {
            return false;
        }
        if crate::models::centered_sum_of_squares(&self.t) <= 0.0 {
            return false;
        }
        !crate::models::exactly_linear_in(&self.t, y)
    }
}

impl PosteriorDensity for NormalP12 {
    fn posterior_log_prior(&self, _params: &[f64]) -> f64 {
        // The reference `norm_p12_logf` is the likelihood with a flat adjustment;
        // scale positivity is guaranteed by its exp(log-scale) parameterization.
        0.0
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        // Conservative structural guard. The four-parameter heteroscedastic
        // regression needs more observations than parameters, nonzero variation
        // in each predictor separately (the two enter different parameter
        // equations, so no joint collinearity test), and a nonzero location-fit
        // residual sum of squares.
        if self.t1.is_empty()
            || self.t2.is_empty()
            || self.t1.len() != y.len()
            || self.t2.len() != y.len()
            || y.len() <= 4
            || !self
                .t1
                .iter()
                .chain(self.t2.iter())
                .chain(y.iter())
                .all(|v| v.is_finite())
        {
            return false;
        }
        if crate::models::centered_sum_of_squares(&self.t1) <= 0.0
            || crate::models::centered_sum_of_squares(&self.t2) <= 0.0
        {
            return false;
        }
        let rss = self.location_residual_rss(y);
        rss.is_finite() && rss > 0.0
    }
}

impl PosteriorDensity for GenPareto {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0]
    }
}

impl PosteriorDensity for Weibull {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0, 1])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0, 1]
    }
}

impl PosteriorDensity for Gamma {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0, 1])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0, 1]
    }
}

impl PosteriorDensity for GammaScale {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0, 1])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0, 1]
    }
}

impl PosteriorDensity for Exponential {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0]
    }
}

// --- R2 group A/B posterior targets -----------------------------------------

macro_rules! posterior_scale2 {
    ($ty:ty) => {
        impl PosteriorDensity for $ty {
            fn posterior_log_prior(&self, params: &[f64]) -> f64 {
                scale2_prior(params)
            }
            fn positive_parameter_indexes(&self) -> Vec<usize> {
                vec![1]
            }
        }
    };
}

posterior_scale2!(Cauchy);
posterior_scale2!(Logistic);
posterior_scale2!(GnormK3);
posterior_scale2!(LstK3);
posterior_scale2!(GevK3);

impl PosteriorDensity for FrechetK1 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0, 1])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0, 1]
    }
}

impl PosteriorDensity for HalfNormal {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0]
    }
}

impl PosteriorDensity for ParetoK2 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0]
    }
}

impl PosteriorDensity for Uniform {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        if params.len() != 2 || params[0] >= params[1] {
            return f64::NEG_INFINITY;
        }
        // Reference uniform calibrating prior pi(min,max) ∝ 1/(max-min).
        -(params[1] - params[0]).ln()
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        if y.len() < 2 || !y.iter().all(|v| v.is_finite()) {
            return false;
        }
        let min = y.iter().copied().fold(f64::INFINITY, f64::min);
        let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        min < max
    }
}

// --- R2 single-predictor families -------------------------------------------

fn r2_predictor_ok(t: &[f64], y: &[f64], min_n: usize) -> bool {
    !t.is_empty()
        && t.len() == y.len()
        && y.len() >= min_n
        && t.iter().chain(y.iter()).all(|v| v.is_finite())
        && crate::models::centered_sum_of_squares(t) > 0.0
}

fn r2_location_scale_proper(t: &[f64], y: &[f64]) -> bool {
    r2_predictor_ok(t, y, 4) && !crate::models::exactly_linear_in(t, y)
}

impl PosteriorDensity for ExpP1 {
    fn posterior_log_prior(&self, _params: &[f64]) -> f64 {
        // Reference `exp_p1_logf`: the log-scale coefficients have a flat
        // right-Haar adjustment.
        0.0
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        r2_predictor_ok(&self.t, y, 3) && y.iter().all(|v| *v >= 0.0)
    }
}

impl PosteriorDensity for ParetoP1K2 {
    fn posterior_log_prior(&self, _params: &[f64]) -> f64 {
        // Reference `pareto_p1k2_logf`: flat adjustment in the log-shape
        // regression coefficients.
        0.0
    }

    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        r2_predictor_ok(&self.t, y, 3) && y.iter().all(|v| *v >= self.kscale)
    }
}

macro_rules! impl_r2_scale_posterior {
    ($ty:ident) => {
        impl PosteriorDensity for $ty {
            fn posterior_log_prior(&self, params: &[f64]) -> f64 {
                positive_log_prior(params, &[2])
            }
            fn positive_parameter_indexes(&self) -> Vec<usize> {
                vec![2]
            }
            fn posterior_is_proper(&self, y: &[f64]) -> bool {
                r2_location_scale_proper(&self.t, y)
            }
        }
    };
}

impl PosteriorDensity for LnormP1 {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[2])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![2]
    }
    fn posterior_is_proper(&self, y: &[f64]) -> bool {
        if !r2_predictor_ok(&self.t, y, 4) || !y.iter().all(|v| *v > 0.0) {
            return false;
        }
        let z: Vec<f64> = y.iter().map(|v| v.ln()).collect();
        !crate::models::exactly_linear_in(&self.t, &z)
    }
}

impl_r2_scale_posterior!(LogisP1);
impl_r2_scale_posterior!(CauchyP1);
impl_r2_scale_posterior!(GumbelP1);
impl_r2_scale_posterior!(LstP1K3);

impl PosteriorDensity for NormDmgs {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        scale2_prior(params)
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![1]
    }
}

impl PosteriorDensity for LnormDmgs {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        scale2_prior(params)
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![1]
    }
}

impl PosteriorDensity for InvGamma {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        positive_log_prior(params, &[0, 1])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0, 1]
    }
}

impl PosteriorDensity for InvGauss {
    fn posterior_log_prior(&self, params: &[f64]) -> f64 {
        // Reference invgauss_logf(prior="type 1") subtracts only log(shape);
        // prior="type 2" subtracts both log(mean) and log(shape).
        positive_log_prior(params, &[1])
    }
    fn positive_parameter_indexes(&self) -> Vec<usize> {
        vec![0, 1]
    }
}

/// Seeded posterior sampler.
///
/// `params` passed to [`PosteriorSampler::sample`] are the initial point for
/// the mode optimization (normally the MLE); they are not treated as the exact
/// posterior mode.
#[derive(Debug, Clone, Copy)]
pub struct PosteriorSampler<M> {
    model: M,
    seed: u64,
    nsamples: usize,
}

impl<M> PosteriorSampler<M> {
    pub fn new(model: M, seed: u64, nsamples: usize) -> Self {
        Self {
            model,
            seed,
            nsamples,
        }
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn nsamples(&self) -> usize {
        self.nsamples
    }
}

impl<M: PosteriorDensity + Clone + Sync> PosteriorSampler<M> {
    /// Draw accepted parameter vectors from the model posterior.
    pub fn sample(&self, params: &[f64], y: &[f64]) -> Vec<Vec<f64>> {
        let model = self.model.clone();
        let positive = model.positive_parameter_indexes();
        let to_unconstrained = |theta: &[f64]| {
            let mut z = theta.to_vec();
            for &i in &positive {
                z[i] = z[i].max(f64::MIN_POSITIVE).ln();
            }
            z
        };
        let from_unconstrained = |z: &[f64]| {
            let mut theta = z.to_vec();
            for &i in &positive {
                theta[i] = z[i].exp();
            }
            theta
        };
        let logpost_theta = |theta: &[f64]| {
            if !theta.iter().all(|v| v.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let ll = model.loglik(theta, y);
            if !ll.is_finite() {
                return f64::NEG_INFINITY;
            }
            let lp = model.posterior_log_prior(theta);
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            ll + lp
        };
        // Density in the unconstrained coordinates includes the exp(z_i)
        // Jacobian for every log-transformed positive parameter.
        let logpost_z = |z: &[f64]| {
            if !z.iter().all(|v| v.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let theta = from_unconstrained(z);
            let base = logpost_theta(&theta);
            if !base.is_finite() {
                return f64::NEG_INFINITY;
            }
            base + positive.iter().map(|&i| z[i]).sum::<f64>()
        };
        let z_init = to_unconstrained(params);
        ratio_of_uniforms(&logpost_z, &z_init, self.nsamples, self.seed)
            .into_iter()
            .map(|z| from_unconstrained(&z))
            .collect()
    }

    /// Monte-Carlo predictive density at `x` from already-drawn `samples`.
    pub fn predictive_pdf(&self, samples: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        average_over_samples(samples, x, |m, xi, th| m.pdf(xi, th), &self.model)
    }

    /// Monte-Carlo predictive CDF at `x` from already-drawn `samples`.
    pub fn predictive_cdf(&self, samples: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        average_over_samples(samples, x, |m, xi, th| m.cdf(xi, th), &self.model)
    }

    /// Draw predictive deviates by inverse transformation, one per theta sample.
    ///
    /// This is distributionally equivalent to the reference's conditional random
    /// deviates while keeping the whole core path deterministic for a given seed.
    pub fn predictive_deviates(&self, samples: &[Vec<f64>]) -> Vec<f64> {
        let mut rng = XorShift64Star::new(self.seed ^ 0xfeed_5eed_cafe_beef);
        samples
            .iter()
            .map(|th| {
                if th.iter().all(|v| v.is_finite()) && self.model.valid_params(th) {
                    self.model.quantile(rng.uniform(), th)
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}

fn average_over_samples<M: DmgsModel>(
    samples: &[Vec<f64>],
    x: &[f64],
    eval: impl Fn(&M, f64, &[f64]) -> f64,
    model: &M,
) -> Vec<f64> {
    let valid: Vec<&Vec<f64>> = samples
        .iter()
        .filter(|th| th.iter().all(|v| v.is_finite()) && model.valid_params(th))
        .collect();
    if valid.is_empty() {
        return vec![f64::NAN; x.len()];
    }
    let n = valid.len() as f64;
    x.iter()
        .map(|&xi| valid.iter().map(|th| eval(model, xi, th)).sum::<f64>() / n)
        .collect()
}

impl<M: PosteriorDensity + Clone + Sync> Integrator for PosteriorSampler<M> {
    fn integrate(&self, params: &[f64], y: &[f64], x: &[f64]) -> Vec<f64> {
        let samples = self.sample(params, y);
        self.predictive_pdf(&samples, x)
    }
}

/// Draw theta samples for one model behind a single core entry point.
pub fn theta_samples<M: PosteriorDensity + Clone + Sync>(
    model: M,
    params: &[f64],
    y: &[f64],
    nsamples: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    PosteriorSampler::new(model, seed, nsamples).sample(params, y)
}

const BIG_OBJECTIVE: f64 = 1e100;

fn sanitize(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        BIG_OBJECTIVE
    }
}

/// Nelder-Mead minimization, sufficient for the low-dimensional smooth-ish
/// objectives used by the reference R implementation (`optim` Nelder-Mead).
fn nelder_mead(
    objective: &impl Fn(&[f64]) -> f64,
    init: &[f64],
    initial_step: f64,
    max_iter: usize,
) -> (Vec<f64>, f64) {
    let d = init.len();
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(d + 1);
    simplex.push(init.to_vec());
    for i in 0..d {
        let mut x = init.to_vec();
        let step = initial_step * x[i].abs().max(1.0);
        x[i] += step;
        simplex.push(x);
    }
    let mut values: Vec<f64> = simplex.iter().map(|x| sanitize(objective(x))).collect();

    for _ in 0..max_iter {
        let mut order: Vec<usize> = (0..=d).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        simplex = order.iter().map(|&i| simplex[i].clone()).collect();
        values = order.iter().map(|&i| values[i]).collect();

        let fspread = (values[d] - values[0]).abs();
        let xspread = (0..d)
            .map(|j| {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for x in &simplex {
                    lo = lo.min(x[j]);
                    hi = hi.max(x[j]);
                }
                hi - lo
            })
            .fold(0.0_f64, f64::max);
        if fspread <= 1e-8 * (1.0 + values[0].abs()) && xspread <= 1e-6 {
            break;
        }

        let centroid: Vec<f64> = (0..d)
            .map(|j| simplex[..d].iter().map(|x| x[j]).sum::<f64>() / d as f64)
            .collect();
        let worst = &simplex[d];
        let reflected: Vec<f64> = (0..d)
            .map(|j| centroid[j] + (centroid[j] - worst[j]))
            .collect();
        let fr = sanitize(objective(&reflected));

        if fr < values[0] {
            let expanded: Vec<f64> = (0..d)
                .map(|j| centroid[j] + 2.0 * (reflected[j] - centroid[j]))
                .collect();
            let fe = sanitize(objective(&expanded));
            if fe < fr {
                simplex[d] = expanded;
                values[d] = fe;
            } else {
                simplex[d] = reflected;
                values[d] = fr;
            }
            continue;
        }

        if fr < values[d - 1] {
            simplex[d] = reflected;
            values[d] = fr;
            continue;
        }

        if fr < values[d] {
            let contracted: Vec<f64> = (0..d)
                .map(|j| centroid[j] + 0.5 * (reflected[j] - centroid[j]))
                .collect();
            let fc = sanitize(objective(&contracted));
            if fc <= fr {
                simplex[d] = contracted;
                values[d] = fc;
                continue;
            }
        } else {
            let contracted: Vec<f64> = (0..d)
                .map(|j| centroid[j] + 0.5 * (worst[j] - centroid[j]))
                .collect();
            let fc = sanitize(objective(&contracted));
            if fc < values[d] {
                simplex[d] = contracted;
                values[d] = fc;
                continue;
            }
        }

        // Shrink towards the best point.
        let best = simplex[0].clone();
        for i in 1..=d {
            for (j, bij) in best.iter().enumerate() {
                simplex[i][j] = bij + 0.5 * (simplex[i][j] - bij);
            }
            values[i] = sanitize(objective(&simplex[i]));
        }
    }

    let best_i = values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0);
    (simplex[best_i].clone(), values[best_i])
}

fn numerical_hessian(logpost: impl Fn(&[f64]) -> f64, x: &[f64], scale: f64) -> DMatrix<f64> {
    let d = x.len();
    let mut h = DMatrix::<f64>::zeros(d, d);
    let f0 = -logpost(x);
    for i in 0..d {
        let hi = 1e-4 * (1.0 + x[i].abs());
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += hi;
        xm[i] -= hi;
        h[(i, i)] = ((-logpost(&xp)) - 2.0 * f0 + (-logpost(&xm))) / (hi * hi);
        for j in (i + 1)..d {
            let hj = 1e-4 * (1.0 + x[j].abs());
            let mut xpp = x.to_vec();
            let mut xpm = x.to_vec();
            let mut xmp = x.to_vec();
            let mut xmm = x.to_vec();
            xpp[i] += hi;
            xpp[j] += hj;
            xpm[i] += hi;
            xpm[j] -= hj;
            xmp[i] -= hi;
            xmp[j] += hj;
            xmm[i] -= hi;
            xmm[j] -= hj;
            let v = ((-logpost(&xpp)) - (-logpost(&xpm)) - (-logpost(&xmp)) + (-logpost(&xmm)))
                / (4.0 * hi * hj);
            h[(i, j)] = v;
            h[(j, i)] = v;
        }
    }
    h * scale
}

fn rotation_matrix(logpost: impl Fn(&[f64]) -> f64, mode: &[f64]) -> DMatrix<f64> {
    let d = mode.len();
    if d == 1 {
        return DMatrix::<f64>::identity(1, 1);
    }
    let h = numerical_hessian(logpost, mode, 1.0);
    if let Some(chol) = h.cholesky() {
        if let Some(inv_l) = chol.l().try_inverse() {
            let det = inv_l.determinant();
            if det.is_finite() && det > 0.0 {
                return inv_l / det.powf(1.0 / d as f64);
            }
        }
    }
    DMatrix::<f64>::identity(d, d)
}

fn rho_to_theta(mode: &[f64], rot: &DMatrix<f64>, rho: &[f64]) -> Vec<f64> {
    let d = rho.len();
    (0..d)
        .map(|j| mode[j] + (0..d).map(|i| rho[i] * rot[(i, j)]).sum::<f64>())
        .collect()
}

fn ratio_of_uniforms(
    logpost: &impl Fn(&[f64]) -> f64,
    init: &[f64],
    nsamples: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let d = init.len();
    if nsamples == 0 {
        return Vec::new();
    }

    // Find the posterior mode. The objective is negative log posterior; the
    // division by (d*r+1) in the reference is a positive constant and is omitted.
    let neglog = |theta: &[f64]| {
        let v = logpost(theta);
        if v.is_finite() {
            -v
        } else {
            BIG_OBJECTIVE
        }
    };
    let (mut mode, mut mode_neg) = nelder_mead(&neglog, init, 0.03, 600 * d.max(1));
    if !mode_neg.is_finite() || mode_neg >= BIG_OBJECTIVE || !logpost(&mode).is_finite() {
        mode = init.to_vec();
        mode_neg = neglog(&mode);
    }
    let _ = mode_neg;
    let max_logpost = logpost(&mode);

    let rot = rotation_matrix(logpost, &mode);
    let logf_rho = |rho: &[f64]| {
        if !rho.iter().all(|v| v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let theta = rho_to_theta(&mode, &rot, rho);
        logpost(&theta) - max_logpost
    };

    // Estimate marginal widths from the Hessian diagonal. These are only a
    // fallback for pathological optimizer failures, but keep the rectangle finite.
    let hess = numerical_hessian(logpost, &mode, 1.0);
    let fallback_widths: Vec<f64> = (0..d)
        .map(|i| {
            if hess[(i, i)] > 0.0 && hess[(i, i)].is_finite() {
                4.0 / hess[(i, i)].sqrt()
            } else {
                1.0
            }
        })
        .collect();

    let r = 0.5;
    let power = r / (d as f64 * r + 1.0);
    let mut lower = vec![0.0; d];
    let mut upper = vec![0.0; d];

    let box_limits: Vec<f64> = fallback_widths
        .iter()
        .map(|w| (30.0 * w).max(5.0))
        .collect();

    for j in 0..d {
        let lower_obj = |rho: &[f64]| {
            if rho[j] > 0.0
                || rho
                    .iter()
                    .enumerate()
                    .any(|(k, &v)| v.abs() > box_limits[k])
            {
                return BIG_OBJECTIVE;
            }
            if rho[j] == 0.0 {
                return 0.0;
            }
            let lf = logf_rho(rho);
            if !lf.is_finite() {
                return BIG_OBJECTIVE;
            }
            let scale = (power * lf).exp();
            if scale == 0.0 {
                return BIG_OBJECTIVE;
            }
            rho[j] * scale
        };
        let mut init_lo = vec![0.0; d];
        init_lo[j] = -0.05 * fallback_widths[j].max(0.05);
        let (_, lo_val) = nelder_mead(&lower_obj, &init_lo, 0.5, 500 * d.max(1));
        lower[j] = if lo_val < 0.0 && lo_val.is_finite() {
            lo_val
        } else {
            -fallback_widths[j]
        };

        let upper_obj = |rho: &[f64]| {
            if rho[j] < 0.0
                || rho
                    .iter()
                    .enumerate()
                    .any(|(k, &v)| v.abs() > box_limits[k])
            {
                return BIG_OBJECTIVE;
            }
            if rho[j] == 0.0 {
                return 0.0;
            }
            let lf = logf_rho(rho);
            if !lf.is_finite() {
                return BIG_OBJECTIVE;
            }
            let scale = (power * lf).exp();
            if scale == 0.0 {
                return BIG_OBJECTIVE;
            }
            -rho[j] * scale
        };
        let mut init_hi = vec![0.0; d];
        init_hi[j] = 0.05 * fallback_widths[j].max(0.05);
        let (_, hi_val) = nelder_mead(&upper_obj, &init_hi, 0.5, 500 * d.max(1));
        upper[j] = if hi_val < 0.0 && hi_val.is_finite() {
            -hi_val
        } else {
            fallback_widths[j]
        };

        if !(lower[j].is_finite() && lower[j] < 0.0) {
            lower[j] = -fallback_widths[j].max(1e-3);
        }
        if !(upper[j].is_finite() && upper[j] > 0.0) {
            upper[j] = fallback_widths[j].max(1e-3);
        }
    }

    let mut rng = XorShift64Star::new(seed);
    let dr1 = d as f64 * r + 1.0;
    let widths: Vec<f64> = upper.iter().zip(&lower).map(|(u, l)| u - l).collect();
    let mut out = Vec::with_capacity(nsamples);
    let max_trials = (nsamples.max(1) * 10_000).max(100_000);
    let mut trials = 0usize;
    while out.len() < nsamples && trials < max_trials {
        trials += 1;
        let u = rng.uniform();
        let vs: Vec<f64> = (0..d)
            .map(|j| lower[j] + widths[j] * rng.uniform())
            .collect();
        let ur = u.powf(r);
        let rho: Vec<f64> = vs.iter().map(|v| v / ur).collect();
        let lf = logf_rho(&rho);
        if dr1 * u.ln() < lf {
            out.push(rho_to_theta(&mode, &rot, &rho));
        }
    }

    // A well-formed rectangle is expected to accept long before this point. If a
    // pathological or improper posterior defeats it, expose the failure as NaN
    // rows rather than fabricating draws at the mode.
    while out.len() < nsamples {
        out.push(vec![f64::NAN; d]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{GenExtremeP1, GenExtremeP12, Normal, NormalP1, Weibull};

    fn normal_data() -> Vec<f64> {
        vec![
            0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8, 0.4, 1.3,
        ]
    }

    #[test]
    fn tightly_spaced_regression_predictor_keeps_nonzero_residuals_proper() {
        let t = vec![
            63513899.230812676,
            63513899.230840765,
            63513899.23086885,
            63513899.23089694,
        ];
        let y = vec![
            48396571.25382965,
            48396571.25382634,
            48396571.25382303,
            48396571.25381972,
        ];
        let model = NormalP1::new(t, 0.0, 1.0);
        assert!(model.posterior_is_proper(&y));
    }

    fn gev_p1_case(n: usize) -> (Vec<f64>, Vec<f64>, GenExtremeP1) {
        let t: Vec<f64> = (0..n).map(|i| i as f64 - (n as f64 - 1.0) / 2.0).collect();
        let y: Vec<f64> = t
            .iter()
            .enumerate()
            .map(|(i, &ti)| 0.4 + ti + 0.17 * (i % 3) as f64)
            .collect();
        let model = GenExtremeP1::new(t.clone(), 0.0, 1.0);
        (t, y, model)
    }

    fn gev_p12_case(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, GenExtremeP12) {
        let t1: Vec<f64> = (0..n).map(|i| i as f64 - (n as f64 - 1.0) / 2.0).collect();
        let t2: Vec<f64> = (0..n)
            .map(|i| ((i * 7 + 1) % n) as f64 - (n as f64 - 1.0) / 2.0)
            .collect();
        let y: Vec<f64> = t1
            .iter()
            .enumerate()
            .map(|(i, &ti)| 0.4 + ti + 0.11 * (i % 4) as f64)
            .collect();
        let model = GenExtremeP12::new(t1.clone(), t2.clone(), 0.0, 0.0, 1.0, 1.0);
        (t1, t2, y, model)
    }

    #[test]
    fn gev_p1_below_minimum_n_is_improper() {
        let (_, y, model) = gev_p1_case(4);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p1_constant_predictor_is_improper() {
        let (_, y, _) = gev_p1_case(10);
        let model = GenExtremeP1::new(vec![0.5; 10], 0.0, 1.0);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p1_exactly_linear_fit_is_improper() {
        let t: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let y: Vec<f64> = t.iter().map(|&ti| 1.0 + 2.0 * ti).collect();
        let model = GenExtremeP1::new(t, 0.0, 1.0);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p1_missing_predictor_is_improper() {
        let (_, y, _) = gev_p1_case(10);
        assert!(!GenExtremeP1::without_predictor().posterior_is_proper(&y));
    }

    #[test]
    fn gev_p1_minimum_size_well_formed_is_proper() {
        let (_, y, model) = gev_p1_case(5);
        assert!(model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_below_minimum_n_is_improper() {
        let (_, _, y, model) = gev_p12_case(5);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_constant_location_predictor_is_improper() {
        let (_, t2, y, _) = gev_p12_case(10);
        let model = GenExtremeP12::new(vec![0.5; 10], t2, 0.0, 0.0, 1.0, 1.0);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_constant_scale_predictor_is_improper() {
        let (t1, _, y, _) = gev_p12_case(10);
        let model = GenExtremeP12::new(t1, vec![0.5; 10], 0.0, 0.0, 1.0, 1.0);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_missing_predictor_is_improper() {
        let (t1, t2, y, _) = gev_p12_case(10);
        assert!(
            !GenExtremeP12::new(Vec::new(), t2.clone(), 0.0, 0.0, 1.0, 1.0).posterior_is_proper(&y)
        );
        assert!(!GenExtremeP12::new(t1, Vec::new(), 0.0, 0.0, 1.0, 1.0).posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_exactly_linear_location_fit_is_improper() {
        let (t1, t2, _, _) = gev_p12_case(10);
        let y: Vec<f64> = t1.iter().map(|&ti| 1.0 + 2.0 * ti).collect();
        let model = GenExtremeP12::new(t1, t2, 0.0, 0.0, 1.0, 1.0);
        assert!(!model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_collinear_predictors_can_be_proper() {
        let n = 10;
        let t1: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let t2: Vec<f64> = t1.iter().map(|&ti| 1.0 + 2.0 * ti).collect();
        let y: Vec<f64> = t1
            .iter()
            .enumerate()
            .map(|(i, &ti)| 0.4 + ti + 0.13 * (i % 3) as f64)
            .collect();
        let model = GenExtremeP12::new(t1, t2, 0.0, 0.0, 1.0, 1.0);
        assert!(model.posterior_is_proper(&y));
    }

    #[test]
    fn gev_p12_minimum_size_well_formed_is_proper() {
        let (_, _, y, model) = gev_p12_case(6);
        assert!(model.posterior_is_proper(&y));
    }

    #[test]
    fn same_seed_reproduces_draws() {
        let y = normal_data();
        let s = PosteriorSampler::new(Normal, 42, 50);
        let a = s.sample(&[0.2, 1.2], &y);
        let b = s.sample(&[0.2, 1.2], &y);
        assert_eq!(a, b);
    }

    #[test]
    fn different_seed_changes_draws() {
        let y = normal_data();
        let a = PosteriorSampler::new(Normal, 42, 50).sample(&[0.2, 1.2], &y);
        let b = PosteriorSampler::new(Normal, 43, 50).sample(&[0.2, 1.2], &y);
        assert_ne!(a, b);
    }

    #[test]
    fn normal_draws_are_finite_positive_scale_and_centered() {
        let y = normal_data();
        let samples = PosteriorSampler::new(Normal, 7, 500).sample(&[0.2, 1.2], &y);
        assert_eq!(samples.len(), 500);
        for th in &samples {
            assert_eq!(th.len(), 2);
            assert!(th.iter().all(|v| v.is_finite()));
            assert!(th[1] > 0.0);
        }
        let mean_mu = samples.iter().map(|th| th[0]).sum::<f64>() / samples.len() as f64;
        let mean_sigma = samples.iter().map(|th| th[1]).sum::<f64>() / samples.len() as f64;
        assert!((mean_mu - 0.2).abs() < 0.35, "mean mu {mean_mu}");
        assert!((mean_sigma - 1.2).abs() < 0.8, "mean sigma {mean_sigma}");
    }

    #[test]
    fn short_normal_record_keeps_positive_finite_scale_draws() {
        let y = vec![0.2, 1.1];
        let samples = PosteriorSampler::new(Normal, 19, 200).sample(&[0.65, 0.45], &y);
        assert_eq!(samples.len(), 200);
        assert!(
            samples
                .iter()
                .all(|th| th.iter().all(|v| v.is_finite()) && th[1] > 0.0),
            "bad sample: {:?}",
            samples
                .iter()
                .find(|th| !th.iter().all(|v| v.is_finite()) || th[1] <= 0.0)
        );
    }

    #[test]
    fn predictive_output_respects_nonnegative_supports() {
        use crate::models::{Exponential, LogNormal};
        assert_eq!(LogNormal.pdf(0.0, 0.0, 1.0), 0.0);
        assert_eq!(LogNormal.pdf(-1.0, 0.0, 1.0), 0.0);
        assert_eq!(Exponential.pdf(-1.0, 2.0), 0.0);
        assert_eq!(Exponential.cdf(-1.0, 2.0), 0.0);
    }

    #[test]
    fn invalid_posterior_rows_do_not_panic_predictive_cdf() {
        let samples = vec![vec![f64::NAN, f64::NAN]];
        let cdf =
            PosteriorSampler::new(crate::models::Gamma, 29, 2).predictive_cdf(&samples, &[1.0]);
        assert_eq!(cdf.len(), 1);
        assert!(cdf[0].is_nan());
    }

    #[test]
    fn impossible_lognormal_record_is_not_fabricated_at_the_mode() {
        let y = vec![0.0, 1.1, 2.0];
        let samples =
            PosteriorSampler::new(crate::models::LogNormal, 23, 20).sample(&[0.0, 1.0], &y);
        assert_eq!(samples.len(), 20);
        assert!(samples.iter().any(|th| th.iter().any(|v| v.is_nan())));
    }

    #[test]
    fn weibull_draws_stay_positive() {
        let y = vec![0.4, 1.8, 0.9, 3.1, 0.6, 2.4, 1.1, 0.8, 4.0, 1.5];
        let samples = PosteriorSampler::new(Weibull, 11, 200).sample(&[1.2, 1.5], &y);
        assert_eq!(samples.len(), 200);
        assert!(samples.iter().all(|th| th[0] > 0.0 && th[1] > 0.0));
    }
}
