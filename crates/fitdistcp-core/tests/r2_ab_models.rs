use fitdistcp_core::mle::fit;
use fitdistcp_core::models::{
    Cauchy, FrechetK1, GenExtreme, GevK3, GnormK3, HalfNormal, Logistic, LstK3, Normal, ParetoK2,
    Uniform,
};
use fitdistcp_core::{Derivatives, DmgsIntegrator, DmgsModel, PosteriorDensity};

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol + 1e-12 * expected.abs(),
        "{what}: actual={actual:.17e}, expected={expected:.17e}"
    );
}

fn check_roundtrip<M: DmgsModel>(model: &M, params: &[f64], probs: &[f64], name: &str) {
    for &p in probs {
        let q = model.quantile(p, params);
        let c = model.cdf(q, params);
        assert_close(c, p, 2e-10, &format!("{name} cdf(quantile({p}))"));
        assert!(model.pdf(q, params).is_finite(), "{name} pdf finite");
    }
}

#[test]
fn continuous_family_quantile_roundtrips() {
    let probs = [0.2, 0.5, 0.8];
    check_roundtrip(&Cauchy, &[1.5, 2.2], &probs, "cauchy");
    check_roundtrip(&Logistic, &[0.7, 1.3], &probs, "logis");
    check_roundtrip(&FrechetK1::new(0.25), &[1.4, 2.0], &probs, "frechet_k1");
    check_roundtrip(&HalfNormal, &[1.7], &probs, "halfnorm");
    check_roundtrip(&Uniform, &[-0.5, 3.5], &probs, "unif");
    check_roundtrip(&ParetoK2::new(0.8), &[2.5], &probs, "pareto_k2");
    check_roundtrip(&GnormK3::new(3.0), &[0.4, 1.2], &probs, "gnorm_k3");
    check_roundtrip(&LstK3::new(5.0), &[0.4, 1.2], &probs, "lst_k3");
    check_roundtrip(&GevK3::new(0.2), &[1.0, 1.5], &probs, "gev_k3");
}

#[test]
fn halfnorm_uses_reference_theta_parameterization() {
    // theta = sqrt(pi/2) corresponds to an underlying standard normal.
    let theta = (std::f64::consts::PI / 2.0).sqrt();
    let params = [theta];
    let x = 1.0;
    let expected_pdf = 2.0 * (-0.5_f64).exp() / (2.0 * std::f64::consts::PI).sqrt();
    assert_close(
        HalfNormal.pdf(x, &params),
        expected_pdf,
        1e-14,
        "halfnorm pdf",
    );
    assert_close(
        HalfNormal.cdf(x, &params),
        0.682_689_492_137_085_9,
        5e-11,
        "halfnorm cdf",
    );
    assert_close(
        HalfNormal.quantile(0.9, &params),
        1.644_853_626_951_472_2,
        5e-11,
        "halfnorm quantile",
    );
    assert_close(
        HalfNormal.mean_derivs(&params).0,
        1.0 / theta,
        1e-14,
        "halfnorm mean",
    );
}

#[test]
fn uniform_endpoint_mle_and_support_are_exact() {
    let y = [1.2, 2.4, 1.8, 2.1];
    let ics = Uniform.setics(&y, &[]);
    assert_eq!(ics, vec![1.2, 2.4]);

    let width: f64 = 1.2;
    assert_close(
        Uniform.loglik(&ics, &y),
        -(y.len() as f64) * width.ln(),
        1e-14,
        "uniform endpoint loglik",
    );
    assert_close(
        Uniform.pdf(1.2, &ics),
        1.0 / width,
        1e-14,
        "uniform left endpoint pdf",
    );
    assert_close(
        Uniform.pdf(2.4, &ics),
        1.0 / width,
        1e-14,
        "uniform right endpoint pdf",
    );
    assert_eq!(Uniform.pdf(1.2 - 1e-12, &ics), 0.0);
    assert_eq!(Uniform.pdf(2.4 + 1e-12, &ics), 0.0);
    assert!(!Uniform.valid_params_for(&[1.2000000001, 2.4], &y));
    assert!(Uniform.valid_params_for(&[1.2, 2.4], &y));

    assert_close(
        Uniform.posterior_log_prior(&ics),
        -width.ln(),
        1e-14,
        "uniform posterior prior",
    );
    assert_eq!(
        Uniform.log_prior_slope(&ics),
        vec![1.0 / width, -1.0 / width]
    );
    assert!(Uniform.posterior_is_proper(&y));
    assert!(!Uniform.posterior_is_proper(&[2.0, 2.0]));

    let fitted = fit(&Uniform, &y, &ics);
    assert_close(fitted.ml_params[0], 1.2, 1e-8, "uniform fitted min");
    assert_close(fitted.ml_params[1], 2.4, 1e-8, "uniform fitted max");
}

#[test]
fn one_parameter_closed_form_mles_match_reference_forms() {
    let yh = [0.4, 1.1, 0.8, 1.7, 0.6, 1.3];
    let hinit = HalfNormal.setics(&yh, &[1.0]);
    let hf = fit(&HalfNormal, &yh, &hinit);
    let ss: f64 = yh.iter().map(|v| v * v).sum();
    let theta_mle = (yh.len() as f64 * std::f64::consts::PI / (2.0 * ss)).sqrt();
    assert_close(hf.ml_params[0], theta_mle, 1e-7, "halfnorm theta mle");

    let yp = [1.0, 1.4, 2.0, 1.2, 3.0, 1.1];
    let pareto = ParetoK2::new(1.0);
    let pinit = pareto.setics(&yp, &[1.0]);
    let pf = fit(&pareto, &yp, &pinit);
    let shape_mle = yp.len() as f64 / yp.iter().map(|v| v.ln()).sum::<f64>();
    assert_close(pf.ml_params[0], shape_mle, 1e-9, "pareto shape mle");
}

#[test]
fn fixed_known_parameters_affect_primitives() {
    let x = 1.3;
    let p = [0.2, 1.1];

    let f0 = FrechetK1::new(0.0).pdf(x, &[1.2, 2.0]);
    let f1 = FrechetK1::new(0.5).pdf(x, &[1.2, 2.0]);
    assert_ne!(f0, f1, "frechet fixed location must affect density");
    assert_eq!(FrechetK1::new(2.0).cdf(1.0, &[1.2, 2.0]), 0.0);

    let g2 = GnormK3::new(2.0).pdf(x, &p);
    let g4 = GnormK3::new(4.0).pdf(x, &p);
    assert_ne!(g2, g4, "gnorm known beta must affect density");

    let t5 = LstK3::new(5.0).pdf(x, &p);
    let t30 = LstK3::new(30.0).pdf(x, &p);
    assert_ne!(t5, t30, "lst known df must affect density");

    let e0 = GevK3::new(0.0).pdf(x, &p);
    let epos = GevK3::new(0.3).pdf(x, &p);
    assert_ne!(e0, epos, "gev fixed shape must affect density");

    assert!(GnormK3::new(2.0).dmgs_supported());
    assert!(!GnormK3::new(1.0).dmgs_supported());
    assert!(GevK3::new(-1.0).revert2ml());
    assert!(!GevK3::new(-0.999).revert2ml());

    let pa1 = ParetoK2::new(1.0).pdf(1.5, &[2.0]);
    let pa2 = ParetoK2::new(0.5).pdf(1.5, &[2.0]);
    assert_ne!(pa1, pa2, "pareto known scale must affect density");
}

#[test]
fn right_haar_prior_slopes_match_reference() {
    assert_eq!(Cauchy.log_prior_slope(&[0.0, 2.0]), vec![0.0, -0.5]);
    assert_eq!(Logistic.log_prior_slope(&[0.0, 2.0]), vec![0.0, -0.5]);
    assert_eq!(
        GnormK3::new(3.0).log_prior_slope(&[0.0, 2.0]),
        vec![0.0, -0.5]
    );
    assert_eq!(
        LstK3::new(5.0).log_prior_slope(&[0.0, 2.0]),
        vec![0.0, -0.5]
    );
    assert_eq!(
        GevK3::new(0.1).log_prior_slope(&[0.0, 2.0]),
        vec![0.0, -0.5]
    );
    assert_eq!(
        FrechetK1::new(0.0).log_prior_slope(&[2.0, 4.0]),
        vec![-0.5, -0.25]
    );
    assert_eq!(HalfNormal.log_prior_slope(&[2.0]), vec![-0.5]);
    assert_eq!(ParetoK2::new(1.0).log_prior_slope(&[2.0]), vec![-0.5]);

    assert_eq!(Cauchy.positive_parameter_indexes(), vec![1]);
    assert_eq!(FrechetK1::new(0.0).positive_parameter_indexes(), vec![0, 1]);
    assert_eq!(HalfNormal.positive_parameter_indexes(), vec![0]);
    assert!(Uniform.positive_parameter_indexes().is_empty());
}

#[test]
fn symmetric_location_family_means_are_exact() {
    for (name, mean) in [
        ("logis", Logistic.mean_derivs(&[0.7, 1.3]).0),
        ("gnorm", GnormK3::new(4.0).mean_derivs(&[0.7, 1.3]).0),
        ("lst", LstK3::new(5.0).mean_derivs(&[0.7, 1.3]).0),
    ] {
        assert_close(mean, 0.7, 1e-14, name);
    }
    assert!(Cauchy.mean_derivs(&[0.7, 1.3]).0.is_infinite());
}

#[test]
fn mle_smoke_fits_are_finite_and_valid() {
    let y = [
        9.13, 11.42, 8.77, 10.55, 12.31, 9.88, 7.94, 10.02, 11.77, 9.41, 10.93, 8.21,
    ];
    let check2 = |name: &str, model: &dyn Derivatives, fit: fitdistcp_core::MleFit| {
        assert!(fit.loglik.is_finite(), "{name} loglik finite");
        assert_eq!(fit.ml_params.len(), 2, "{name} fitted dimension");
        assert!(fit.ml_params[1] > 0.0, "{name} positive scale");
        let max_score = model
            .score(&fit.ml_params, &y)
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(max_score < 1e-4, "{name} max score {max_score}");
    };
    check2(
        "cauchy",
        &Cauchy,
        fit(&Cauchy, &y, &Cauchy.setics(&y, &[10.0, 2.0])),
    );
    check2(
        "logis",
        &Logistic,
        fit(&Logistic, &y, &Logistic.setics(&y, &[10.0, 2.0])),
    );
    check2(
        "gnorm_k3",
        &GnormK3::new(3.0),
        fit(
            &GnormK3::new(3.0),
            &y,
            &GnormK3::new(3.0).setics(&y, &[10.0, 2.0]),
        ),
    );
    check2(
        "lst_k3",
        &LstK3::new(5.0),
        fit(
            &LstK3::new(5.0),
            &y,
            &LstK3::new(5.0).setics(&y, &[10.0, 2.0]),
        ),
    );
    check2(
        "gev_k3",
        &GevK3::new(0.1),
        fit(
            &GevK3::new(0.1),
            &y,
            &GevK3::new(0.1).setics(&y, &[10.0, 2.0]),
        ),
    );

    let yf = [1.2, 2.4, 1.8, 3.1, 2.0, 1.5, 2.8, 1.7];
    let fr = FrechetK1::new(0.5);
    let ff = fit(&fr, &yf, &fr.setics(&yf, &[1.0, 1.0]));
    assert!(ff.loglik.is_finite(), "frechet loglik finite");
    assert!(
        ff.ml_params.iter().all(|v| *v > 0.0),
        "frechet positive params"
    );
    let max_score = fr
        .score(&ff.ml_params, &yf)
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(max_score < 1e-4, "frechet_k1 max score {max_score}");
}

#[test]
fn dmgs_expansion_runs_for_location_scale_representatives() {
    let base = [
        9.13, 11.42, 8.77, 10.55, 12.31, 9.88, 7.94, 10.02, 11.77, 9.41, 10.93, 8.21,
    ];
    let y = base.repeat(5);
    let x = [9.0, 10.0, 11.0];

    fn check<M>(name: &str, model: M, y: &[f64], x: &[f64])
    where
        M: DmgsModel + Derivatives + Clone + Sync,
    {
        let fit = fit(&model, y, &model.setics(y, &[10.0, 2.0]));
        let cp = DmgsIntegrator::new(model.clone()).cp_pdf(&fit.ml_params, y, x);
        let ml: Vec<f64> = x.iter().map(|&v| model.pdf(v, &fit.ml_params)).collect();
        for (i, (&cpv, &mlv)) in cp.iter().zip(&ml).enumerate() {
            assert!(cpv.is_finite() && cpv >= 0.0, "{name}[{i}] cp={cpv}");
            assert!(mlv > 0.0, "{name}[{i}] ml={mlv}");
            assert!(
                (cpv - mlv).abs() > 0.0,
                "{name}[{i}] DMGS correction is absent: cp={cpv} ml={mlv}"
            );
            assert!(
                (cpv / mlv - 1.0).abs() < 0.5,
                "{name}[{i}] DMGS correction is implausibly large: cp={cpv} ml={mlv}"
            );
        }
    }

    check("cauchy", Cauchy, &y, &x);
    check("logis", Logistic, &y, &x);
    check("lst_k3", LstK3::new(5.0), &y, &x);
}

#[test]
fn uniform_large_sample_predictions_do_not_overflow() {
    let y: Vec<f64> = (0..400).map(|i| i as f64 / 399.0 * 10.0).collect();
    let x = vec![-1.0, 0.0, 5.0, 10.0, 11.0];
    let req = fitdistcp_core::api::PredictionRequest {
        y: y.clone(),
        x: x.clone(),
        p: vec![0.01, 0.5, 0.99],
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: None,
    };
    let r = fitdistcp_core::api::predict_uniform(&req);
    assert!(r.cp_quantiles.iter().all(|v| v.is_finite()));
    assert!(
        (r.cp_quantiles[1] - 5.0).abs() < 1e-12,
        "median {:?}",
        r.cp_quantiles
    );
    assert!(r.cp_pdf.iter().all(|v| v.is_finite() && *v >= 0.0));
    let (_ml, cp) = fitdistcp_core::api::uniform_analytic_cdfs(&y, &x);
    assert!(
        cp.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "cp={cp:?}"
    );
}

#[test]
fn uniform_single_observation_is_degenerate_not_bogus() {
    let req = fitdistcp_core::api::PredictionRequest {
        y: vec![2.0],
        x: vec![1.0, 2.0, 3.0],
        p: vec![0.1, 0.5, 0.9],
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: None,
    };
    let r = fitdistcp_core::api::predict_uniform(&req);
    assert!(r.degenerate_fit);
    assert!(!r.convergence.is_converged());
    assert!(r.ml_quantiles.iter().all(|v| v.is_nan()));
    assert!(r.cp_quantiles.iter().all(|v| v.is_nan()));
    assert!(r.ml_pdf.iter().all(|v| v.is_nan()));
    assert!(r.cp_pdf.iter().all(|v| v.is_nan()));
    let (ml, cp) = fitdistcp_core::api::uniform_analytic_cdfs(&req.y, &req.x);
    assert!(ml.iter().all(|v| v.is_nan()));
    assert!(cp.iter().all(|v| v.is_nan()));
    assert!(r.aic.is_nan() && r.maic.is_nan());

    let repeated = fitdistcp_core::api::PredictionRequest {
        y: vec![2.0, 2.0, 2.0],
        ..req
    };
    let rr = fitdistcp_core::api::predict_uniform(&repeated);
    assert!(rr.degenerate_fit);
    assert!(!rr.convergence.is_converged());
    assert!(rr.cp_quantiles.iter().all(|v| v.is_nan()));
    assert!(rr.aic.is_nan() && rr.maic.is_nan());
}

#[test]
fn known_parameter_families_reduce_to_exact_special_cases() {
    let x = 1.3;
    for &(mu, sigma, xi) in &[(0.2, 1.1, 0.0), (-0.4, 0.8, 0.25), (0.7, 1.4, -0.2)] {
        let fixed = GevK3::new(xi);
        let free = [mu, sigma, xi];
        let p2 = [mu, sigma];
        for &v in &[x, mu + sigma, mu - 0.2 * sigma] {
            assert_close(
                fixed.pdf(v, &p2),
                <GenExtreme as DmgsModel>::pdf(&GenExtreme, v, &free),
                1e-13,
                "gev_k3 pdf",
            );
            assert_close(
                fixed.cdf(v, &p2),
                <GenExtreme as DmgsModel>::cdf(&GenExtreme, v, &free),
                1e-13,
                "gev_k3 cdf",
            );
        }
        for &prob in &[0.2, 0.5, 0.8] {
            assert_close(
                fixed.quantile(prob, &p2),
                <GenExtreme as DmgsModel>::quantile(&GenExtreme, prob, &free),
                1e-10,
                "gev_k3 quantile",
            );
        }
    }

    let p = [0.2, 1.1];
    assert_close(
        LstK3::new(1.0).pdf(x, &p),
        Cauchy.pdf(x, &p),
        1e-12,
        "lst df1 pdf",
    );
    assert_close(
        LstK3::new(1.0).cdf(x, &p),
        Cauchy.cdf(x, &p),
        1e-12,
        "lst df1 cdf",
    );
    assert_close(
        LstK3::new(1.0).quantile(0.73, &p),
        Cauchy.quantile(0.73, &p),
        1e-10,
        "lst df1 quantile",
    );

    let sigma = 0.8;
    let normal_params = [mu_sigma_pair().0, sigma];
    let gnorm_params = [normal_params[0], sigma * 2.0_f64.sqrt()];
    assert_close(
        GnormK3::new(2.0).pdf(x, &gnorm_params),
        <Normal as DmgsModel>::pdf(&Normal, x, &normal_params),
        1e-12,
        "gnorm beta2 pdf",
    );
    assert_close(
        GnormK3::new(2.0).cdf(x, &gnorm_params),
        <Normal as DmgsModel>::cdf(&Normal, x, &normal_params),
        1e-11,
        "gnorm beta2 cdf",
    );

    assert!(LstK3::new(0.0).cdf(x, &p).is_nan());
    assert!(LstK3::new(0.0).quantile(0.5, &p).is_nan());
}

fn mu_sigma_pair() -> (f64, f64) {
    (0.2, 0.8)
}

#[test]
fn unsupported_known_parameter_expansions_fall_back_to_ml() {
    let y: Vec<f64> = (0..20).map(|i| 8.0 + (i as f64 % 7.0) * 0.4).collect();
    let x = vec![9.0, 10.0, 11.0];
    let p = vec![0.1, 0.5, 0.9];

    fn request(y: &[f64], x: &[f64], p: &[f64]) -> fitdistcp_core::api::PredictionRequest {
        fitdistcp_core::api::PredictionRequest {
            y: y.to_vec(),
            x: x.to_vec(),
            p: p.to_vec(),
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        }
    }

    let gev = GevK3::new(-1.0);
    let req = request(&y, &x, &p);
    let r = fitdistcp_core::api::predict(gev, &req, &GevK3::new(-1.0).setics(&req.y, &[]));
    assert_eq!(r.cp_quantiles, r.ml_quantiles);
    assert_eq!(r.cp_pdf, r.ml_pdf);
    assert_eq!(r.cp_mean, r.ml_mean);

    let gnorm = GnormK3::new(1.0);
    let r = fitdistcp_core::api::predict(gnorm, &req, &GnormK3::new(1.0).setics(&req.y, &[]));
    assert_eq!(r.cp_quantiles, r.ml_quantiles);
    assert_eq!(r.cp_pdf, r.ml_pdf);
    assert_eq!(r.cp_mean, r.ml_mean);
}

#[test]
fn logscores_honor_cp_to_ml_fallback() {
    let y: Vec<f64> = (0..12).map(|i| 8.0 + (i as f64 % 5.0) * 0.3).collect();
    let scores = fitdistcp_core::logscores(GevK3::new(-1.0), &y, &[8.0, 1.0]);
    assert_eq!(scores.cp_oos_logscore, scores.ml_oos_logscore);
}
