use fitdistcp_core::dmgs::sampling::PosteriorDensity;
use fitdistcp_core::dmgs::DmgsModel;
use fitdistcp_core::mle::fit;
use fitdistcp_core::models::{
    Derivatives, GenExtreme, GenExtremeP1, GenExtremeP123, GenExtremeP1N, NormalP12,
};

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let tol = tol + tol * expected.abs();
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual={actual:.12e}, expected={expected:.12e}, diff={:.3e}",
        (actual - expected).abs()
    );
}

fn fd_first_pdf<M: DmgsModel>(m: &M, params: &[f64], x: f64) -> Vec<f64> {
    (0..params.len())
        .map(|i| {
            let h = 1e-5 * (1.0 + params[i].abs());
            let mut pp = params.to_vec();
            let mut pm = params.to_vec();
            pp[i] += h;
            pm[i] -= h;
            (m.pdf(x, &pp) - m.pdf(x, &pm)) / (2.0 * h)
        })
        .collect()
}

fn fd_first_cdf<M: DmgsModel>(m: &M, params: &[f64], x: f64) -> Vec<f64> {
    (0..params.len())
        .map(|i| {
            let h = 1e-5 * (1.0 + params[i].abs());
            let mut pp = params.to_vec();
            let mut pm = params.to_vec();
            pp[i] += h;
            pm[i] -= h;
            (m.cdf(x, &pp) - m.cdf(x, &pm)) / (2.0 * h)
        })
        .collect()
}

fn norm_p12_case() -> (NormalP12, Vec<f64>, Vec<f64>) {
    let t1: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let t2: Vec<f64> = (0..10).map(|i| ((i * 3) % 10) as f64).collect();
    let y = vec![0.2, 1.1, 1.8, 3.3, 3.7, 5.2, 5.9, 7.0, 7.9, 9.2];
    (
        NormalP12::new(t1, t2, 5.0, 4.0, 1.0, 1.0),
        vec![0.2, 0.7, 0.15, 0.04],
        y,
    )
}

fn gev_p1n_case() -> (GenExtremeP1N, Vec<f64>, Vec<f64>) {
    let t1: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let t2: Vec<f64> = (0..10).map(|i| ((i * 7) % 10) as f64).collect();
    let y = vec![0.2, 1.1, 1.8, 3.3, 3.7, 5.2, 5.9, 7.0, 7.9, 9.2];
    (
        GenExtremeP1N::new(vec![t1, t2], vec![5.0, 4.0], vec![1.0, 1.0]),
        vec![0.5, 0.7, 0.1, 1.2, 0.2],
        y,
    )
}

fn gev_p123_case() -> (GenExtremeP123, Vec<f64>, Vec<f64>) {
    let t1: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let t2: Vec<f64> = (0..10).map(|i| ((i * 3) % 10) as f64).collect();
    let t3: Vec<f64> = (0..10).map(|i| ((i * 7) % 10) as f64).collect();
    let y = vec![0.2, 1.1, 1.8, 3.3, 3.7, 5.2, 5.9, 7.0, 7.9, 9.2];
    (
        GenExtremeP123::new(t1, t2, t3, 5.0, 4.0, 4.0, 1.0, 1.0, 1.0),
        vec![0.5, 0.7, 0.1, 0.03, 0.15, 0.01],
        y,
    )
}

#[test]
fn norm_p12_density_and_cdf_first_derivatives_match_finite_differences() {
    let (m, params, _) = norm_p12_case();
    let x = 4.7;
    let fd_pdf = fd_first_pdf(&m, &params, x);
    let an_pdf = m.density_first_derivs(&params, x);
    let fd_cdf = fd_first_cdf(&m, &params, x);
    let an_cdf = m.cdf_first_derivs(&params, x);
    for i in 0..4 {
        assert_close(an_pdf[i], fd_pdf[i], 2e-4, "density first derivative");
        assert_close(an_cdf[i], fd_cdf[i], 2e-4, "cdf first derivative");
    }
}

#[test]
fn norm_p12_density_and_cdf_second_derivatives_match_finite_differences() {
    let (m, params, _) = norm_p12_case();
    let x = 4.7;
    let cfg_step = |v: f64| 2e-4 * (1.0 + v.abs());
    for (kind, values, eval) in [
        (
            "density",
            m.density_second_derivs(&params, x),
            Box::new(|q: &[f64]| DmgsModel::pdf(&m, x, q)) as Box<dyn Fn(&[f64]) -> f64>,
        ),
        (
            "cdf",
            m.cdf_second_derivs(&params, x),
            Box::new(|q: &[f64]| DmgsModel::cdf(&m, x, q)) as Box<dyn Fn(&[f64]) -> f64>,
        ),
    ] {
        let f0 = eval(&params);
        for i in 0..4 {
            let hi = cfg_step(params[i]);
            let mut pp = params.to_vec();
            let mut pm = params.to_vec();
            pp[i] += hi;
            pm[i] -= hi;
            let diag = (eval(&pp) - 2.0 * f0 + eval(&pm)) / (hi * hi);
            assert_close(values[i * 4 + i], diag, 5e-2, kind);
            for j in (i + 1)..4 {
                let hj = cfg_step(params[j]);
                let ev = |di: f64, dj: f64| {
                    let mut q = params.to_vec();
                    q[i] += di;
                    q[j] += dj;
                    eval(&q)
                };
                let cross =
                    (ev(hi, hj) - ev(hi, -hj) - ev(-hi, hj) + ev(-hi, -hj)) / (4.0 * hi * hj);
                assert_close(values[i * 4 + j], cross, 5e-2, kind);
                assert_close(values[j * 4 + i], cross, 5e-2, kind);
            }
        }
    }
}

#[test]
fn dmgs_prior_slopes_and_quantile_cdf_inverses_match_reference_parameterization() {
    let (n12, np, _) = norm_p12_case();
    assert_eq!(n12.log_prior_slope(&np), vec![0.0; 4]);
    let q = DmgsModel::quantile(&n12, 0.73, &np);
    assert_close(
        DmgsModel::cdf(&n12, q, &np),
        0.73,
        1e-10,
        "norm_p12 quantile/cdf",
    );

    let (p1n, gp, _) = gev_p1n_case();
    let prior = p1n.log_prior_slope(&gp);
    assert_eq!(prior.len(), 5);
    assert_eq!(prior[0..3], [0.0, 0.0, 0.0]);
    assert_close(prior[3], -1.0 / gp[3], 1e-12, "gev_p1n scale prior");
    assert_eq!(prior[4], 0.0);
    let q = p1n.quantile(0.73, &gp);
    assert_close(p1n.cdf(q, &gp), 0.73, 1e-8, "gev_p1n quantile/cdf");

    let (p123, g6, _) = gev_p123_case();
    assert_eq!(p123.log_prior_slope(&g6), vec![0.0; 6]);
    let q = p123.quantile(0.73, &g6);
    assert_close(p123.cdf(q, &g6), 0.73, 1e-8, "gev_p123 quantile/cdf");
}

#[test]
fn posterior_propriety_is_conservative_and_predictor_specific() {
    let (n12, _, y) = norm_p12_case();
    assert!(n12.posterior_is_proper(&y));
    let mut flat_t2 = n12.clone();
    flat_t2.t2 = vec![1.0; y.len()];
    assert!(!flat_t2.posterior_is_proper(&y));
    let mut collinear_t2 = n12.clone();
    collinear_t2.t2 = collinear_t2.t1.clone();
    // t1 and t2 enter different parameter equations, so collinearity alone is proper.
    assert!(collinear_t2.posterior_is_proper(&y));

    let (p1n, _, y) = gev_p1n_case();
    assert!(p1n.posterior_is_proper(&y));
    let mut collinear = p1n.clone();
    collinear.t[1] = collinear.t[0].clone();
    // For p1n the predictors share the location equation, so exact collinearity is improper.
    assert!(!collinear.posterior_is_proper(&y));

    let (p123, _, y) = gev_p123_case();
    assert!(p123.posterior_is_proper(&y));
    let mut flat_t3 = p123.clone();
    flat_t3.t3 = vec![0.0; y.len()];
    assert!(!flat_t3.posterior_is_proper(&y));
    let mut collinear = p123.clone();
    collinear.t2 = collinear.t1.clone();
    collinear.t3 = collinear.t1.clone();
    // t1, t2 and t3 enter different parameter equations, so collinearity alone is proper.
    assert!(collinear.posterior_is_proper(&y));
    let mut near = p123.clone();
    near.t2 = near
        .t1
        .iter()
        .enumerate()
        .map(|(i, v)| v + 1e-8 * ((i as f64) + 0.5).sin())
        .collect();
    assert!(near.posterior_is_proper(&y));
}

#[test]
fn posterior_prior_adjustments_match_reference_logf_targets() {
    let (n12, np, _) = norm_p12_case();
    assert_eq!(n12.posterior_log_prior(&np), 0.0);
    assert!(n12.positive_parameter_indexes().is_empty());

    let (p1n, gp, _) = gev_p1n_case();
    assert_close(
        p1n.posterior_log_prior(&gp),
        -gp[3].ln(),
        1e-12,
        "gev_p1n posterior prior",
    );
    assert_eq!(p1n.positive_parameter_indexes(), vec![3]);

    let (p123, g6, _) = gev_p123_case();
    assert_eq!(p123.posterior_log_prior(&g6), 0.0);
    assert!(p123.positive_parameter_indexes().is_empty());
}

#[test]
fn gev_mean_derivatives_have_reference_shapes_and_finite_values() {
    let (p1n, gp, _) = gev_p1n_case();
    let (mean, d1, d2) = p1n.mean_derivs(&gp);
    assert!(mean.is_finite());
    assert_eq!(d1.len(), 5);
    assert_eq!(d2.len(), 25);
    assert_eq!(d1[0], 1.0);
    assert!(d1.iter().all(|v| v.is_finite()));
    assert!(d2.iter().all(|v| v.is_finite()));

    let (p123, g6, _) = gev_p123_case();
    let (mean, d1, d2) = p123.mean_derivs(&g6);
    assert!(mean.is_finite());
    assert_eq!(d1.len(), 6);
    assert_eq!(d2.len(), 36);
    assert_eq!(d1[0], 1.0);
    assert!(d1.iter().all(|v| v.is_finite()));
    assert!(d2.iter().all(|v| v.is_finite()));
}

/// Deterministic GEV(loc 3, scale 1.5, shape 0.1) sample with a mild trend in `t`.
fn gev_reduction_sample() -> (Vec<f64>, Vec<f64>) {
    let n = 40;
    let t: Vec<f64> = (0..n).map(|i| i as f64 / 10.0).collect();
    let y = (0..n)
        .map(|i| {
            let u = (((i * 17) % n) as f64 + 0.5) / n as f64;
            3.0 + 0.4 * t[i] + 1.5 / 0.1 * ((-u.ln()).powf(-0.1) - 1.0)
        })
        .collect();
    (t, y)
}

#[test]
fn gev_p1n_with_constant_predictor_reduces_to_gev() {
    let (_, y) = gev_reduction_sample();
    let gev = fit(&GenExtreme, &y, &GenExtreme.setics(&y, &[]));
    let p1n = GenExtremeP1N::new(vec![vec![2.5; y.len()]], vec![2.5], vec![1.0]);
    let init = p1n.setics(&y, &[]);
    let r = fit(&p1n, &y, &init);
    assert_close(r.loglik, gev.loglik, 1e-8, "gev_p1n constant-t loglik");
    assert_close(r.ml_params[0], gev.ml_params[0], 1e-4, "loc");
    // The slope multiplies an identically zero centered predictor.
    assert_eq!(r.ml_params[1], init[1]);
    assert_eq!(init[1], 0.0);
    assert_close(r.ml_params[2], gev.ml_params[1], 1e-4, "scale");
    assert_close(r.ml_params[3], gev.ml_params[2], 1e-4, "shape");
    for &x in &[1.0, 3.0, 6.0] {
        assert_close(
            DmgsModel::pdf(&p1n, x, &r.ml_params),
            GenExtreme.pdf(x, r.ml_params[0], r.ml_params[2], r.ml_params[3]),
            1e-12,
            "pdf",
        );
    }
}

#[test]
fn gev_p123_with_constant_scale_and_shape_predictors_reduces_to_gev_p1() {
    let (t, y) = gev_reduction_sample();
    let p1 = GenExtremeP1::new(t.clone(), 2.0, 1.0);
    let r1 = fit(&p1, &y, &p1.setics(&y, &[]));
    let p123 = GenExtremeP123::new(
        t,
        vec![1.0; y.len()],
        vec![-4.0; y.len()],
        2.0,
        1.0,
        -4.0,
        1.0,
        1.0,
        1.0,
    );
    let init = p123.setics(&y, &[]);
    let r = fit(&p123, &y, &init);
    assert_close(r.loglik, r1.loglik, 1e-8, "gev_p123 constant-t2/t3 loglik");
    assert_close(r.ml_params[0], r1.ml_params[0], 1e-4, "a1");
    assert_close(r.ml_params[1], r1.ml_params[1], 1e-4, "b1");
    assert_close(r.ml_params[2], r1.ml_params[2].ln(), 1e-4, "log scale");
    assert_close(r.ml_params[4], r1.ml_params[3], 1e-4, "shape");
    // Slopes on identically zero centered predictors stay at their start.
    assert_eq!(r.ml_params[3], init[3]);
    assert_eq!(r.ml_params[5], init[5]);
    for &x in &[1.0, 3.0, 6.0] {
        assert_close(
            DmgsModel::pdf(&p123, x, &r.ml_params),
            DmgsModel::pdf(&p1, x, &r1.ml_params),
            1e-5,
            "pdf",
        );
        assert_close(
            DmgsModel::cdf(&p123, x, &r.ml_params),
            DmgsModel::cdf(&p1, x, &r1.ml_params),
            1e-5,
            "cdf",
        );
    }
}

#[test]
fn norm_p12_with_constant_scale_predictor_reduces_to_norm_p1() {
    use fitdistcp_core::models::NormalP1;
    let t1 = vec![-1.0, 0.0, 1.0, 2.0, 3.0];
    let t2 = vec![4.0; 5];
    let p12 = NormalP12::new(t1.clone(), t2, 1.5, 4.0, 1.0, 1.0);
    let p1 = NormalP1::new(t1, 1.5, 1.0);
    let params12 = [0.25, -0.2, 0.1, 99.0];
    let params1 = [0.25, -0.2, 0.1_f64.exp()];
    let x = 0.73;
    assert_close(
        DmgsModel::pdf(&p12, x, &params12),
        DmgsModel::pdf(&p1, x, &params1),
        1e-12,
        "norm_p12 reduction pdf",
    );
    assert_close(
        DmgsModel::cdf(&p12, x, &params12),
        DmgsModel::cdf(&p1, x, &params1),
        1e-12,
        "norm_p12 reduction cdf",
    );
    assert_close(
        DmgsModel::quantile(&p12, 0.63, &params12),
        DmgsModel::quantile(&p1, 0.63, &params1),
        1e-12,
        "norm_p12 reduction quantile",
    );
}

#[test]
fn gev_p123_revert_handles_missing_shape_predictor() {
    let model = GenExtremeP123::without_predictor();
    assert!(model.revert2ml(-1.0, 0.0));
    assert!(model.revert2ml(-0.99, 0.0));
    assert!(!model.revert2ml(-0.5, 0.0));
}
