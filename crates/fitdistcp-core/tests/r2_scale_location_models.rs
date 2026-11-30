use fitdistcp_core::{
    dmgs_cp_quantiles, mle::fit, theta_samples, Derivatives, DmgsModel, FrechetP2K1, GevP1K3,
    PosteriorDensity, WeibullP2,
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "actual {a}, expected {b}");
}

#[test]
fn dmgs_prediction_primitives_use_centered_prediction_point() {
    let t = vec![0.0, 1.0, 2.0];

    // Mean(t) is 1, so t0=1 is the zero of the centered predictor. Large slopes
    // would move the prediction scale/location if centering were wrong.
    let frechet = FrechetP2K1::new(t.clone(), 1.0, 0.0, 0.0);
    let fp = [2.0_f64.ln(), 99.0, 2.5];
    let x = <FrechetP2K1 as DmgsModel>::quantile(&frechet, 0.4, &fp);
    close(<FrechetP2K1 as DmgsModel>::cdf(&frechet, x, &fp), 0.4);
    assert!(<FrechetP2K1 as DmgsModel>::pdf(&frechet, x, &fp) > 0.0);

    let weibull = WeibullP2::new(t.clone(), 1.0, 0.0);
    let wp = [2.0, 2.0_f64.ln(), 99.0];
    let x = <WeibullP2 as DmgsModel>::quantile(&weibull, 0.4, &wp);
    close(<WeibullP2 as DmgsModel>::cdf(&weibull, x, &wp), 0.4);
    assert!(<WeibullP2 as DmgsModel>::pdf(&weibull, x, &wp) > 0.0);

    let gev = GevP1K3::new(t, 1.0, 0.0, 0.1);
    let gp = [1.0, 99.0, 0.5];
    let x = <GevP1K3 as DmgsModel>::quantile(&gev, 0.4, &gp);
    close(<GevP1K3 as DmgsModel>::cdf(&gev, x, &gp), 0.4);
    assert!(<GevP1K3 as DmgsModel>::pdf(&gev, x, &gp) > 0.0);
}

#[test]
fn likelihood_uses_centered_predictors_and_exact_fixed_parameters() {
    let y = [0.5, 1.0, 1.5, 2.0];

    let f1 = FrechetP2K1::new(vec![0.0, 2.0, 4.0, 6.0], 0.0, 0.0, 0.0);
    let f2 = FrechetP2K1::new(vec![10.0, 12.0, 14.0, 16.0], 0.0, 0.0, 0.0);
    close(
        f1.loglik(&[0.0, 0.2, 2.0], &y),
        f2.loglik(&[0.0, 0.2, 2.0], &y),
    );

    let w1 = WeibullP2::new(vec![0.0, 2.0, 4.0, 6.0], 0.0, 0.0);
    let w2 = WeibullP2::new(vec![10.0, 12.0, 14.0, 16.0], 0.0, 0.0);
    close(
        w1.loglik(&[2.0, 0.0, 0.2], &y),
        w2.loglik(&[2.0, 0.0, 0.2], &y),
    );

    let g1 = GevP1K3::new(vec![0.0, 2.0, 4.0, 6.0], 0.0, 0.0, 0.1);
    let g2 = GevP1K3::new(vec![10.0, 12.0, 14.0, 16.0], 0.0, 0.0, 0.1);
    close(
        g1.loglik(&[1.0, 0.2, 0.5], &y),
        g2.loglik(&[1.0, 0.2, 0.5], &y),
    );

    assert_eq!(
        <FrechetP2K1 as DmgsModel>::cdf(&f1, -1e-12, &[0.0, 0.0, 2.0]),
        0.0
    );
    assert!(GevP1K3::new(vec![1.0], 0.0, 0.0, -1.0).revert2ml());
}

#[test]
fn posterior_priors_positive_indexes_and_propriety_are_model_specific() {
    let t = vec![0.0, 1.0, 2.0, 3.0];
    let y = vec![0.7, 1.1, 1.8, 2.6];

    let frechet = FrechetP2K1::new(t.clone(), 2.0, 0.0, 0.0);
    assert_eq!(frechet.positive_parameter_indexes(), vec![2]);
    close(frechet.posterior_log_prior(&[0.0, 0.0, 2.0]), -2.0_f64.ln());
    assert!(frechet.posterior_is_proper(&y));
    assert!(!frechet.posterior_is_proper(&y[..3]));
    assert!(!frechet.posterior_is_proper(&[-1.0, 1.0, 2.0, 3.0]));

    let weibull = WeibullP2::new(t.clone(), 2.0, 0.0);
    assert_eq!(weibull.positive_parameter_indexes(), vec![0]);
    close(weibull.posterior_log_prior(&[2.0, 0.0, 0.0]), -2.0_f64.ln());
    assert!(weibull.posterior_is_proper(&y));
    assert!(!weibull.posterior_is_proper(&[0.0, -1.0, 2.0, 3.0]));

    let gev = GevP1K3::new(t.clone(), 2.0, 0.0, 0.1);
    assert_eq!(gev.positive_parameter_indexes(), vec![2]);
    close(gev.posterior_log_prior(&[0.0, 0.0, 2.0]), -2.0_f64.ln());
    assert!(gev.posterior_is_proper(&y));
    assert!(!gev.posterior_is_proper(&y[..3]));
    assert!(!GevP1K3::new(t, 2.0, 0.0, -1.0).posterior_is_proper(&y));
    assert!(!gev.posterior_is_proper(&[1.0, 2.0, 3.0, 4.0]));
}

#[test]
fn posterior_sampling_produces_finite_positive_parameter_draws() {
    let t: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let y = [0.7, 0.9, 1.1, 1.4, 1.7, 2.0, 2.4, 2.9];

    let frechet = FrechetP2K1::new(t.clone(), 3.5, 0.0, 0.0);
    let fp = fit(&frechet, &y, &[0.0, 0.0, 2.0]).ml_params;
    let fs = theta_samples(frechet, &fp, &y, 8, 123);
    assert_eq!(fs.len(), 8);
    assert!(fs.iter().flatten().all(|v| v.is_finite()));
    assert!(fs.iter().all(|row| row[2] > 0.0));

    let weibull = WeibullP2::new(t.clone(), 3.5, 0.0);
    let wp = fit(&weibull, &y, &[1.0, 0.0, 0.0]).ml_params;
    let ws = theta_samples(weibull, &wp, &y, 8, 123);
    assert_eq!(ws.len(), 8);
    assert!(ws.iter().flatten().all(|v| v.is_finite()));
    assert!(ws.iter().all(|row| row[0] > 0.0));

    let gev = GevP1K3::new(t, 3.5, 0.0, 0.1);
    let gp = fit(&gev, &y, &[1.0, 0.0, 0.5]).ml_params;
    let gs = theta_samples(gev, &gp, &y, 8, 123);
    assert_eq!(gs.len(), 8);
    assert!(gs.iter().flatten().all(|v| v.is_finite()));
    assert!(gs.iter().all(|row| row[2] > 0.0));
}

#[test]
fn numerical_default_dmgs_cp_paths_produce_finite_quantiles() {
    let t: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let y = [0.7, 0.9, 1.1, 1.4, 1.7, 2.0, 2.4, 2.9];
    let p = [0.1, 0.5, 0.9];

    let frechet = FrechetP2K1::new(t.clone(), 3.5, 0.0, 0.0);
    let fp = fit(&frechet, &y, &[0.0, 0.0, 2.0]).ml_params;
    assert!(dmgs_cp_quantiles(frechet, &fp, &y, &p)
        .iter()
        .all(|v| v.is_finite()));

    let weibull = WeibullP2::new(t.clone(), 3.5, 0.0);
    let wp = fit(&weibull, &y, &[1.0, 0.0, 0.0]).ml_params;
    let wq = dmgs_cp_quantiles(weibull, &wp, &y, &p);
    assert!(
        wq.iter().all(|v| v.is_finite()),
        "weibull cp quantiles: {wq:?}, params {wp:?}"
    );

    let gev = GevP1K3::new(t, 3.5, 0.0, 0.1);
    let gp = fit(&gev, &y, &[1.0, 0.0, 0.5]).ml_params;
    assert!(dmgs_cp_quantiles(gev, &gp, &y, &p)
        .iter()
        .all(|v| v.is_finite()));
}

#[test]
fn multistart_fits_improve_likelihood_on_synthetic_regression_data() {
    let t: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let mean_t = 3.5;
    let probs: [f64; 8] = [0.15, 0.35, 0.55, 0.75, 0.9, 0.3, 0.65, 0.85];

    let frechet = FrechetP2K1::new(t.clone(), mean_t, 0.0, 0.0);
    let fy: Vec<f64> = t
        .iter()
        .zip(probs)
        .map(|(&ti, p)| {
            let sigma = (0.2 + 0.1 * (ti - mean_t)).exp();
            sigma * (-p.ln()).powf(-1.0 / 3.0)
        })
        .collect();
    let init = [0.0, 0.0, 2.0];
    let ff = fit(&frechet, &fy, &init);
    assert!(ff.ml_params.iter().all(|v| v.is_finite()));
    assert!(ff.loglik > frechet.loglik(&init, &fy));

    let weibull = WeibullP2::new(t.clone(), mean_t, 0.0);
    let wy: Vec<f64> = t
        .iter()
        .zip(probs)
        .map(|(&ti, p)| {
            let scale = (0.2 + 0.1 * (ti - mean_t)).exp();
            scale * (-(1.0 - p).ln()).powf(1.0 / 2.5)
        })
        .collect();
    let init = [1.0, 0.0, 0.0];
    let wf = fit(&weibull, &wy, &init);
    assert!(wf.ml_params.iter().all(|v| v.is_finite()));
    assert!(wf.loglik > weibull.loglik(&init, &wy));

    let gev = GevP1K3::new(t.clone(), mean_t, 0.0, 0.1);
    let gy: Vec<f64> = t
        .iter()
        .zip(probs)
        .map(|(&ti, p)| {
            let loc = 1.0 + 0.1 * (ti - mean_t);
            let z = -p.ln();
            loc + 0.5 * (z.powf(-0.1) - 1.0) / 0.1
        })
        .collect();
    let init = [1.0, 0.0, 0.5];
    let gf = fit(&gev, &gy, &init);
    assert!(gf.ml_params.iter().all(|v| v.is_finite()));
    assert!(gf.loglik > gev.loglik(&init, &gy));
}

fn close_reduction(a: f64, b: f64, what: &str) {
    let tol = 1e-6 + 1e-6 * b.abs();
    assert!((a - b).abs() <= tol, "{what}: actual={a} expected={b}");
}

#[test]
fn constant_predictor_scale_location_models_reduce_to_nonpredictor_families() {
    use fitdistcp_core::models::{GevK3, Weibull};
    let t = vec![2.0, 2.0, 2.0, 2.0, 2.0];
    let x = 0.73;
    let p = 0.63;

    let wp = WeibullP2::new(t.clone(), 2.0, 0.0);
    let wparams = [2.3, 0.2, 99.0];
    let wb = [2.3, 0.2_f64.exp()];
    close_reduction(
        <WeibullP2 as DmgsModel>::pdf(&wp, x, &wparams),
        <Weibull as DmgsModel>::pdf(&Weibull, x, &wb),
        "weibull pdf",
    );
    close_reduction(
        <WeibullP2 as DmgsModel>::cdf(&wp, x, &wparams),
        <Weibull as DmgsModel>::cdf(&Weibull, x, &wb),
        "weibull cdf",
    );
    close_reduction(
        <WeibullP2 as DmgsModel>::quantile(&wp, p, &wparams),
        <Weibull as DmgsModel>::quantile(&Weibull, p, &wb),
        "weibull quantile",
    );

    let gp = GevP1K3::new(t, 2.0, 0.0, 0.1);
    let gparams = [0.25, 99.0, 0.8];
    let gb = [0.25, 0.8];
    let gev = GevK3::new(0.1);
    close_reduction(
        <GevP1K3 as DmgsModel>::pdf(&gp, x, &gparams),
        <GevK3 as DmgsModel>::pdf(&gev, x, &gb),
        "gev pdf",
    );
    close_reduction(
        <GevP1K3 as DmgsModel>::cdf(&gp, x, &gparams),
        <GevK3 as DmgsModel>::cdf(&gev, x, &gb),
        "gev cdf",
    );
    close_reduction(
        <GevP1K3 as DmgsModel>::quantile(&gp, p, &gparams),
        <GevK3 as DmgsModel>::quantile(&gev, p, &gb),
        "gev quantile",
    );
}

#[test]
fn constant_predictor_scale_location_mle_fits_match_nonpredictor_fits() {
    use fitdistcp_core::models::{GevK3, Weibull};
    let t = vec![2.0; 8];
    let y = vec![1.35, 1.55, 1.30, 1.75, 1.50, 2.05, 1.85, 2.30];

    let wp = WeibullP2::new(t.clone(), 2.0, 0.0);
    let pf = fit(&wp, &y, &wp.setics(&y, &[]));
    let bf = fit(&Weibull, &y, &Weibull.setics(&y, &[1.0, 1.0]));
    close_reduction(pf.ml_params[0], bf.ml_params[0], "weibull shape fit");
    close_reduction(pf.ml_params[1].exp(), bf.ml_params[1], "weibull scale fit");
    close_reduction(pf.loglik, bf.loglik, "weibull loglik fit");

    let gp = GevP1K3::new(t, 2.0, 0.0, 0.1);
    let gb = GevK3::new(0.1);
    let pf = fit(&gp, &y, &gp.setics(&y, &[]));
    let bf = fit(&gb, &y, &gb.setics(&y, &[1.0, 1.0]));
    close_reduction(pf.ml_params[0], bf.ml_params[0], "gev loc fit");
    close_reduction(pf.ml_params[2], bf.ml_params[1], "gev scale fit");
    close_reduction(pf.loglik, bf.loglik, "gev loglik fit");
}
