use fitdistcp_core::api::{predict, predict_invgamma, predict_invgauss, PredictionRequest};
use fitdistcp_core::dmgs::sampling::PosteriorDensity;
use fitdistcp_core::dmgs::DmgsModel;
use fitdistcp_core::models::{Derivatives, InvGamma, InvGauss, LnormDmgs, NormDmgs};
use fitdistcp_core::special;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol + 1e-4 * b.abs(), "{what}: {a} vs {b}");
}

fn positive_data() -> Vec<f64> {
    vec![
        0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55, 0.33, 2.91, 1.02, 0.69, 3.77,
        1.34, 0.51, 2.18, 0.88, 1.96,
    ]
}

#[test]
fn inverse_gamma_primitives_and_support() {
    let (x, a, b): (f64, f64, f64) = (1.7, 2.4, 3.1);
    let expected = (a * b.ln() - special::gamma(a).ln() - (a + 1.0) * x.ln() - b / x).exp();
    close(InvGamma.pdf(x, &[a, b]), expected, 1e-12, "invgamma pdf");
    assert_eq!(InvGamma.cdf(0.0, &[a, b]), 0.0);
    assert!(InvGamma.cdf(x, &[a, b]) > 0.0 && InvGamma.cdf(x, &[a, b]) < 1.0);
    // shape=2, scale=1 at x=1 is the regularized upper gamma Q(2,1)=2/e.
    close(
        InvGamma.cdf(1.0, &[2.0, 1.0]),
        2.0 / std::f64::consts::E,
        1e-12,
        "invgamma cdf",
    );
    let q = InvGamma.quantile(0.6, &[a, b]);
    close(
        InvGamma.cdf(q, &[a, b]),
        0.6,
        1e-9,
        "invgamma quantile roundtrip",
    );
}

#[test]
fn inverse_gauss_primitives_and_support() {
    let (x, mu, lambda): (f64, f64, f64) = (1.7, 1.2, 2.5);
    let expected = (lambda / (2.0 * std::f64::consts::PI * x.powi(3))).sqrt()
        * (-lambda * (x - mu).powi(2) / (2.0 * mu * mu * x)).exp();
    close(
        InvGauss.pdf(x, &[mu, lambda]),
        expected,
        1e-12,
        "invgauss pdf",
    );
    assert_eq!(InvGauss.cdf(0.0, &[mu, lambda]), 0.0);
    assert!(InvGauss.cdf(x, &[mu, lambda]) > 0.0 && InvGauss.cdf(x, &[mu, lambda]) < 1.0);
    let q = InvGauss.quantile(0.6, &[mu, lambda]);
    close(
        InvGauss.cdf(q, &[mu, lambda]),
        0.6,
        1e-9,
        "invgauss quantile roundtrip",
    );
}

fn check_score_fd<M: Derivatives>(name: &str, model: M) {
    let y = positive_data();
    let p = [1.4, 2.0];
    let score = model.score(&p, &y);
    for i in 0..2 {
        let h = 1e-5 * p[i].abs().max(1.0);
        let mut pp = p;
        let mut pm = p;
        pp[i] += h;
        pm[i] -= h;
        let fd = (model.loglik(&pp, &y) - model.loglik(&pm, &y)) / (2.0 * h);
        close(score[i], fd, 2e-4, &format!("{name} score {i}"));
    }
}

#[test]
fn analytic_loglik_derivatives_match_finite_difference() {
    check_score_fd("invgamma", InvGamma);
    check_score_fd("invgauss", InvGauss);
}

fn check_density_fd<M: DmgsModel>(model: M) {
    let x = 1.7;
    let params = [1.4, 2.0];
    let got1 = model.density_first_derivs(&params, x);
    let got2 = model.density_second_derivs(&params, x);
    for i in 0..2 {
        let h = 1e-5 * params[i];
        let mut pp = params;
        let mut pm = params;
        pp[i] += h;
        pm[i] -= h;
        let fd1 = (model.pdf(x, &pp) - model.pdf(x, &pm)) / (2.0 * h);
        close(got1[i], fd1, 2e-5, "density first");
        let fdd = (model.pdf(x, &pp) - 2.0 * model.pdf(x, &params) + model.pdf(x, &pm)) / (h * h);
        close(got2[i * 2 + i], fdd, 3e-2, "density diagonal second");
    }
}

#[test]
fn density_derivatives_match_finite_difference() {
    check_density_fd(InvGamma);
    check_density_fd(InvGauss);
}

#[test]
fn type1_priors_and_positive_indexes_match_reference() {
    let p = [1.4, 2.0];
    assert_eq!(InvGamma.log_prior_slope(&p), vec![-1.0 / 1.4, -0.5]);
    assert_eq!(InvGauss.log_prior_slope(&p), vec![-1.0 / 1.4, -0.5]);
    assert_eq!(NormDmgs.log_prior_slope(&p), vec![0.0, -0.5]);
    assert_eq!(LnormDmgs.log_prior_slope(&p), vec![0.0, -0.5]);
    assert_eq!(InvGamma.positive_parameter_indexes(), vec![0, 1]);
    assert_eq!(InvGauss.positive_parameter_indexes(), vec![0, 1]);
    close(
        InvGamma.posterior_log_prior(&p),
        -(1.4f64.ln() + 2.0f64.ln()),
        1e-14,
        "invgamma posterior prior",
    );
    close(
        InvGauss.posterior_log_prior(&p),
        -2.0f64.ln(),
        1e-14,
        "invgauss posterior prior",
    );
}

#[test]
fn dmgs_prediction_paths_produce_finite_positive_support_output() {
    let y = positive_data();
    let req = PredictionRequest {
        y: y.clone(),
        x: vec![0.5, 1.5, 3.0],
        p: vec![0.1, 0.5, 0.9],
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: None,
    };
    let ig = predict_invgamma(InvGamma, &req, &[1.0, 1.0]);
    assert!(
        ig.convergence.is_converged(),
        "invgamma convergence {:?}",
        ig.convergence
    );
    assert!(
        ig.ml_quantiles.iter().all(|v| v.is_finite() && *v >= 0.0),
        "invgamma mlq {:?}",
        ig.ml_quantiles
    );
    assert!(
        ig.cp_pdf.iter().all(|v| v.is_finite() && *v >= 0.0),
        "invgamma cp pdf {:?}",
        ig.cp_pdf
    );
    assert_eq!(ig.cp_mean, f64::INFINITY);

    let gauss = predict_invgauss(InvGauss, &req, &[1.0, 1.0]);
    assert!(
        gauss.convergence.is_converged(),
        "invgauss convergence {:?}",
        gauss.convergence
    );
    assert!(
        gauss
            .ml_quantiles
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
        "invgauss mlq {:?}",
        gauss.ml_quantiles
    );
    assert!(
        gauss.cp_pdf.iter().all(|v| v.is_finite() && *v >= 0.0),
        "invgauss cp pdf {:?}",
        gauss.cp_pdf
    );
}

#[test]
fn alternate_normal_variants_reuse_exact_distribution_paths() {
    let p = [0.3, 1.2];
    let x = 0.8;
    assert_eq!(
        NormDmgs.pdf(x, &p),
        <fitdistcp_core::models::Normal as DmgsModel>::pdf(&fitdistcp_core::models::Normal, x, &p)
    );
    assert_eq!(
        NormDmgs.cdf(x, &p),
        <fitdistcp_core::models::Normal as DmgsModel>::cdf(&fitdistcp_core::models::Normal, x, &p)
    );
    assert_eq!(
        NormDmgs.quantile(0.7, &p),
        <fitdistcp_core::models::Normal as DmgsModel>::quantile(
            &fitdistcp_core::models::Normal,
            0.7,
            &p
        )
    );
    assert_eq!(
        LnormDmgs.pdf(x, &p),
        <fitdistcp_core::models::LogNormal as DmgsModel>::pdf(
            &fitdistcp_core::models::LogNormal,
            x,
            &p
        )
    );
    assert_eq!(
        LnormDmgs.cdf(x, &p),
        <fitdistcp_core::models::LogNormal as DmgsModel>::cdf(
            &fitdistcp_core::models::LogNormal,
            x,
            &p
        )
    );
    assert_eq!(
        LnormDmgs.quantile(0.7, &p),
        <fitdistcp_core::models::LogNormal as DmgsModel>::quantile(
            &fitdistcp_core::models::LogNormal,
            0.7,
            &p
        )
    );
}

#[test]
fn alternate_dmgs_prediction_paths_produce_finite_output() {
    let y = positive_data();
    let req = PredictionRequest {
        y: y.clone(),
        x: vec![0.5, 1.5, 3.0],
        p: vec![0.1, 0.5, 0.9],
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: None,
    };
    let normal_ish: Vec<f64> = y.iter().map(|v| v - 1.8).collect();
    let req_norm = PredictionRequest {
        y: normal_ish,
        ..req.clone()
    };
    let nd = predict(NormDmgs, &req_norm, &[0.0, 1.0]);
    assert!(
        nd.convergence.is_converged(),
        "norm_dmgs convergence {:?}",
        nd.convergence
    );
    assert!(
        nd.cp_pdf.iter().all(|v| v.is_finite() && *v >= 0.0),
        "norm cp pdf {:?}",
        nd.cp_pdf
    );
    assert!(
        nd.cp_quantiles.iter().all(|v| v.is_finite()),
        "norm cpq {:?}",
        nd.cp_quantiles
    );

    let ld = predict(LnormDmgs, &req, &[1.0, 1.0]);
    assert!(
        ld.convergence.is_converged(),
        "lnorm_dmgs convergence {:?}",
        ld.convergence
    );
    assert!(
        ld.ml_quantiles.iter().all(|v| v.is_finite() && *v >= 0.0),
        "lnorm mlq {:?}",
        ld.ml_quantiles
    );
    assert!(
        ld.cp_pdf.iter().all(|v| v.is_finite() && *v >= 0.0),
        "lnorm cp pdf {:?}",
        ld.cp_pdf
    );
}

#[test]
fn invgauss_concentrated_cdf_and_quantile_stay_finite() {
    let shape = 1.0e6;
    let mean = 1.0;
    for &x in &[0.5, 0.9, 1.0, 1.1, 2.0] {
        let c = InvGauss.cdf(x, &[mean, shape]);
        assert!(c.is_finite() && (0.0..=1.0).contains(&c), "cdf({x})={c}");
    }
    for &p in &[0.1, 0.5, 0.9] {
        let q = InvGauss.quantile(p, &[mean, shape]);
        assert!(q.is_finite() && q > 0.0, "quantile({p})={q}");
    }
}

#[test]
fn inverse_family_means_and_large_shape_concentration() {
    let (mean, d1, _) = InvGauss.mean_derivs(&[1.7, 2.5]);
    close(mean, 1.7, 1e-12, "invgauss mean");
    assert_eq!(d1[0], 1.0);
    assert_eq!(d1[1], 0.0);

    // With beta = alpha, the mean is near one and the distribution concentrates
    // tightly around one as alpha grows.
    let p = [10_000.0, 10_000.0];
    let mass = InvGamma.cdf(1.1, &p) - InvGamma.cdf(0.9, &p);
    assert!(mass > 0.95, "large-shape invgamma central mass {mass}");
}

#[test]
fn alternate_dmgs_correction_is_present_at_small_n_and_vanishes_at_large_n() {
    fn request(y: Vec<f64>) -> PredictionRequest {
        PredictionRequest {
            y,
            x: vec![0.0],
            p: vec![0.1, 0.5, 0.9],
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        }
    }
    fn max_rel_cp_ml(r: &fitdistcp_core::api::FitResult) -> f64 {
        r.cp_quantiles
            .iter()
            .zip(&r.ml_quantiles)
            .map(|(&c, &m)| ((c - m) / m.abs().max(1e-12)).abs())
            .fold(0.0, f64::max)
    }

    let y20: Vec<f64> = (0..20)
        .map(|i| -1.0 + 2.0 * (i as f64 + 0.5) / 20.0)
        .collect();
    let r20 = predict(NormDmgs, &request(y20), &[0.0, 1.0]);
    assert!(max_rel_cp_ml(&r20) > 1e-6, "n=20 norm correction absent");

    let n = 300;
    let ylarge: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64 + 0.5) / n as f64)
        .collect();
    let rlarge = predict(NormDmgs, &request(ylarge), &[0.0, 1.0]);
    assert!(
        max_rel_cp_ml(&rlarge) < max_rel_cp_ml(&r20) / 3.0,
        "norm correction did not shrink: n20 {} n{} {}",
        max_rel_cp_ml(&r20),
        n,
        max_rel_cp_ml(&rlarge)
    );

    let ly20: Vec<f64> = (0..20)
        .map(|i| (-1.0 + 2.0 * (i as f64 + 0.5) / 20.0).exp())
        .collect();
    let lr20 = predict(LnormDmgs, &request(ly20), &[0.0, 1.0]);
    assert!(max_rel_cp_ml(&lr20) > 1e-6, "n=20 lnorm correction absent");

    let ly: Vec<f64> = (0..n)
        .map(|i| (-1.0 + 2.0 * (i as f64 + 0.5) / n as f64).exp())
        .collect();
    let lrlarge = predict(LnormDmgs, &request(ly), &[0.0, 1.0]);
    assert!(
        max_rel_cp_ml(&lrlarge) < max_rel_cp_ml(&lr20) / 3.0,
        "lnorm correction did not shrink: n20 {} n{} {}",
        max_rel_cp_ml(&lr20),
        n,
        max_rel_cp_ml(&lrlarge)
    );
}

#[test]
fn invgauss_concentrated_cdf_near_mean_matches_integration() {
    // Independent scipy.integrate values for mu=1, lambda=100.
    let cases = [
        (0.999, 0.515_905_264_895_861),
        (1.0, 0.519_897_615_648_327),
        (1.001, 0.523_883_982_511_557),
    ];
    for (x, expected) in cases {
        close(
            InvGauss.cdf(x, &[1.0, 100.0]),
            expected,
            3e-11,
            "concentrated invgauss cdf",
        );
    }
}

#[test]
fn invgauss_cdf_is_monotone_across_log_tail_branches() {
    for shape in [1.0, 10.0, 100.0] {
        let mut prev = 0.0;
        for i in 0..240 {
            let x = 0.02 * (1.04_f64).powi(i);
            let cdf = InvGauss.cdf(x, &[1.0, shape]);
            assert!(
                cdf.is_finite(),
                "nonfinite invgauss cdf shape={shape} x={x}"
            );
            assert!(
                cdf + 2e-13 >= prev,
                "invgauss cdf decreased shape={shape}: x={x} cdf={cdf} prev={prev}"
            );
            prev = cdf;
        }
    }
}
