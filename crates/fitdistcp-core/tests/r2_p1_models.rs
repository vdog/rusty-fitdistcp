use fitdistcp_core::dmgs::sampling::PosteriorDensity;
use fitdistcp_core::dmgs::DmgsModel;
use fitdistcp_core::models::{
    CauchyP1, Derivatives, ExpP1, GumbelP1, LnormP1, LogisP1, LstP1K3, ParetoP1K2,
};

const RTOL: f64 = 2e-10;
const ATOL: f64 = 2e-12;

fn assert_close(actual: f64, expected: f64, what: &str) {
    let tol = ATOL + RTOL * expected.abs();
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual={actual:.17e}, expected={expected:.17e}, diff={:.3e}, tol={:.3e}",
        (actual - expected).abs(),
        tol
    );
}

fn predictor() -> (Vec<f64>, f64) {
    (vec![1.0, 2.0, 3.0, 4.0, 5.0], 7.0)
}

fn positive_y() -> Vec<f64> {
    vec![1.4, 1.7, 2.1, 1.5, 2.4]
}

fn general_y() -> Vec<f64> {
    vec![0.2, -0.4, 0.8, 0.0, 1.1]
}

fn check_dmgs_shapes<M: DmgsModel>(model: &M, params: &[f64], x: f64, name: &str) {
    let p = params.len();
    assert_eq!(
        model.density_first_derivs(params, x).len(),
        p,
        "{name} f1 len"
    );
    assert_eq!(
        model.density_second_derivs(params, x).len(),
        p * p,
        "{name} f2 len"
    );
    let p1 = model.cdf_first_derivs(params, x);
    assert_eq!(p1.len(), p, "{name} p1 len");
    assert!(p1.iter().all(|v| v.is_finite()), "{name} p1 non-finite");
    assert_eq!(
        model.cdf_second_derivs(params, x).len(),
        p * p,
        "{name} p2 len"
    );
    let (_, d1, d2) = model.mean_derivs(params);
    assert_eq!(d1.len(), p, "{name} mean d1 len");
    assert_eq!(d2.len(), p * p, "{name} mean d2 len");
}

#[test]
fn centered_predictor_semantics_are_shared() {
    let (t, t0) = predictor();
    let exp = ExpP1::new(t.clone(), t0, 1.0);
    assert_close(exp.mean_t(), 3.0, "mean predictor");
    assert_close(exp.centered(0), -2.0, "centered first");
    assert_close(exp.centered_prediction(), 4.0, "centered prediction");
    assert_close(
        exp.linear_prediction(0.25, -0.2),
        -0.55,
        "linear prediction",
    );

    // Translating the raw predictor and prediction point by the same constant
    // leaves the centered model invariant, exactly as in the reference.
    let shifted_t: Vec<f64> = t.iter().map(|v| v + 17.0).collect();
    let shifted = ExpP1::new(shifted_t, t0 + 17.0, 1.0);
    let params = [0.25, -0.2];
    let y = positive_y();
    assert_close(
        exp.loglik(&params, &y),
        shifted.loglik(&params, &y),
        "translation-invariant loglik",
    );
    assert_close(
        DmgsModel::quantile(&exp, 0.63, &params),
        DmgsModel::quantile(&shifted, 0.63, &params),
        "translation-invariant quantile",
    );
}

#[test]
fn exp_p1_distribution_and_prior_match_reference_parameterization() {
    let (t, t0) = predictor();
    let model = ExpP1::new(t, t0, 1.0);
    let params = [0.25, -0.2];
    let mu: f64 = -0.55;
    let scale = mu.exp();
    let rate = (-mu).exp();
    let x: f64 = 0.7;

    assert_close(
        model.scale_prediction(params[0], params[1]),
        scale,
        "exp scale",
    );
    assert_close(
        DmgsModel::pdf(&model, x, &params),
        rate * (-rate * x).exp(),
        "exp pdf",
    );
    assert_close(
        DmgsModel::cdf(&model, x, &params),
        1.0 - (-rate * x).exp(),
        "exp cdf",
    );
    let q = DmgsModel::quantile(&model, 0.63, &params);
    assert_close(q, -(1.0_f64 - 0.63).ln() * scale, "exp quantile");
    assert_close(DmgsModel::cdf(&model, q, &params), 0.63, "exp cdf inverse");
    assert_eq!(model.log_prior_slope(&params), vec![0.0, 0.0]);
    assert_eq!(model.posterior_log_prior(&params), 0.0);
    assert!(model.positive_parameter_indexes().is_empty());

    let (mean, d1, d2) = model.mean_derivs(&params);
    assert_close(mean, scale, "exp mean");
    assert_close(d1[0], scale, "exp mean da");
    assert_close(d1[1], 4.0 * scale, "exp mean db");
    assert_close(d2[3], 16.0 * scale, "exp mean dbdb");
    check_dmgs_shapes(&model, &params, x, "exp_p1");
}

#[test]
fn pareto_p1k2_distribution_and_fixed_scale_match_reference() {
    let (t, t0) = predictor();
    let kscale = 1.3;
    let model = ParetoP1K2::new(t, t0, 1.0, kscale);
    let params = [0.25, -0.2];
    let shape = 0.55_f64.exp();
    let x = 2.1;

    assert_close(
        model.shape_prediction(params[0], params[1]),
        shape,
        "pareto shape",
    );
    assert_close(
        DmgsModel::pdf(&model, x, &params),
        shape * kscale.powf(shape) / x.powf(shape + 1.0),
        "pareto pdf",
    );
    assert_close(
        DmgsModel::cdf(&model, x, &params),
        1.0 - (kscale / x).powf(shape),
        "pareto cdf",
    );
    let q = DmgsModel::quantile(&model, 0.63, &params);
    assert_close(
        q,
        kscale * (1.0_f64 - 0.63).powf(-1.0 / shape),
        "pareto quantile",
    );
    assert_close(
        DmgsModel::cdf(&model, q, &params),
        0.63,
        "pareto cdf inverse",
    );
    assert_eq!(DmgsModel::pdf(&model, kscale - 1e-9, &params), 0.0);
    assert_eq!(model.log_prior_slope(&params), vec![0.0, 0.0]);
    assert_eq!(model.posterior_log_prior(&params), 0.0);
    check_dmgs_shapes(&model, &params, x, "pareto_p1k2");
}

#[test]
fn lnorm_p1_distribution_mean_and_prior_are_correct() {
    let (t, t0) = predictor();
    let model = LnormP1::new(t, t0, 1.0);
    let params = [0.25, -0.2, 0.8];
    let mu = -0.55;
    let sigma = 0.8;
    let x: f64 = 0.7;
    let z = (x.ln() - mu) / sigma;

    assert_close(
        DmgsModel::pdf(&model, x, &params),
        (-0.5 * z * z).exp() / (x * sigma * (2.0 * std::f64::consts::PI).sqrt()),
        "lnorm pdf",
    );
    let q = DmgsModel::quantile(&model, 0.63, &params);
    assert_close(
        DmgsModel::cdf(&model, q, &params),
        0.63,
        "lnorm cdf inverse",
    );
    assert_eq!(model.log_prior_slope(&params), vec![0.0, 0.0, -1.25]);
    assert_close(
        model.posterior_log_prior(&params),
        -sigma.ln(),
        "lnorm log prior",
    );
    assert_eq!(model.positive_parameter_indexes(), vec![2]);

    let (mean, d1, d2) = model.mean_derivs(&params);
    let expected = (mu + 0.5 * sigma * sigma).exp();
    assert_close(mean, expected, "lnorm mean");
    assert_close(d1[2], sigma * expected, "lnorm mean dsigma");
    assert_close(
        d2[8],
        (1.0 + sigma * sigma) * expected,
        "lnorm mean dsigma2",
    );
    check_dmgs_shapes(&model, &params, x, "lnorm_p1");
}

fn check_location_scale<M>(model: &M, params: &[f64], x: f64, name: &str)
where
    M: DmgsModel + PosteriorDensity,
{
    assert_eq!(
        model.log_prior_slope(params),
        vec![0.0, 0.0, -1.0 / params[2]]
    );
    assert_close(
        model.posterior_log_prior(params),
        -params[2].ln(),
        "scale posterior prior",
    );
    assert_eq!(model.positive_parameter_indexes(), vec![2]);
    assert_eq!(
        model.posterior_log_prior(&[params[0], params[1], -0.1]),
        f64::NEG_INFINITY
    );
    let q = DmgsModel::quantile(model, 0.63, params);
    assert_close(DmgsModel::cdf(model, q, params), 0.63, "cdf inverse");
    check_dmgs_shapes(model, params, x, name);
}

#[test]
fn logis_p1_distribution_is_correct() {
    let (t, t0) = predictor();
    let model = LogisP1::new(t, t0, 1.0);
    let params = [0.25, -0.2, 0.8];
    let x: f64 = 0.3;
    let z = (x - (-0.55)) / 0.8;
    let ez = (-z).exp();
    assert_close(
        DmgsModel::pdf(&model, x, &params),
        ez / (0.8 * (1.0 + ez).powi(2)),
        "logis pdf",
    );
    assert_close(
        DmgsModel::cdf(&model, x, &params),
        1.0 / (1.0 + ez),
        "logis cdf",
    );
    let (mean, d1, _) = model.mean_derivs(&params);
    assert_close(mean, -0.55, "logis reference mean");
    assert_eq!(d1, vec![0.0, 0.0, 0.0]);
    check_location_scale(&model, &params, x, "logis_p1");
}

#[test]
fn cauchy_p1_distribution_is_correct() {
    let (t, t0) = predictor();
    let model = CauchyP1::new(t, t0, 1.0);
    let params = [0.25, -0.2, 0.8];
    let x = 0.3;
    let z = (x - (-0.55)) / 0.8;
    assert_close(
        DmgsModel::pdf(&model, x, &params),
        1.0 / (std::f64::consts::PI * 0.8 * (1.0 + z * z)),
        "cauchy pdf",
    );
    assert_close(
        DmgsModel::cdf(&model, x, &params),
        0.5 + z.atan() / std::f64::consts::PI,
        "cauchy cdf",
    );
    let (mean, d1, _) = model.mean_derivs(&params);
    assert_close(mean, -0.55, "cauchy reference mean");
    assert_eq!(d1, vec![0.0, 0.0, 0.0]);
    check_location_scale(&model, &params, x, "cauchy_p1");
}

#[test]
fn gumbel_p1_distribution_and_mean_are_correct() {
    let (t, t0) = predictor();
    let model = GumbelP1::new(t, t0, 1.0);
    let params = [0.25, -0.2, 0.8];
    let x = 0.3;
    let z = (x - (-0.55)) / 0.8;
    assert_close(
        DmgsModel::pdf(&model, x, &params),
        (-z - (-z).exp() - 0.8_f64.ln()).exp(),
        "gumbel pdf",
    );
    assert_close(
        DmgsModel::cdf(&model, x, &params),
        (-(-z).exp()).exp(),
        "gumbel cdf",
    );
    let euler = 0.577_215_664_901_532_9;
    let (mean, d1, _) = model.mean_derivs(&params);
    assert_close(mean, -0.55 + 0.8 * euler, "gumbel mean");
    assert_eq!(d1, vec![1.0, 4.0, euler]);
    check_location_scale(&model, &params, x, "gumbel_p1");
}

#[test]
fn lst_p1k3_distribution_and_fixed_df_are_correct() {
    let (t, t0) = predictor();
    let kdf = 7.0;
    let model = LstP1K3::new(t, t0, 1.0, kdf);
    let params = [0.25, -0.2, 0.8];
    let x = 0.3;
    let z = (x - (-0.55)) / 0.8;
    let c = statrs::function::gamma::gamma((kdf + 1.0) / 2.0)
        / ((kdf * std::f64::consts::PI).sqrt() * statrs::function::gamma::gamma(kdf / 2.0));
    assert_close(
        DmgsModel::pdf(&model, x, &params),
        c * (1.0 + z * z / kdf).powf(-(kdf + 1.0) / 2.0) / 0.8,
        "lst pdf",
    );
    let (mean, d1, _) = model.mean_derivs(&params);
    assert_close(mean, -0.55, "lst reference mean");
    assert_eq!(d1, vec![0.0, 0.0, 0.0]);
    check_location_scale(&model, &params, x, "lst_p1k3");
}

#[test]
fn setics_and_propriety_guards_follow_reference_structure() {
    let t = vec![1.0, 2.0, 3.0, 4.0];
    let y = vec![1.2, 1.8, 3.1, 3.8];

    assert_eq!(
        ExpP1::new(t.clone(), 2.0, 1.0).setics(&y, &[9.0, 9.0]),
        vec![0.0, 0.0]
    );
    assert_eq!(
        ParetoP1K2::new(t.clone(), 2.0, 1.0, 1.0).setics(&y, &[9.0, 9.0]),
        vec![0.0, 1.0]
    );

    let lst = LstP1K3::new(t.clone(), 2.0, 1.0, 7.0);
    let ics = lst.setics(&y, &[0.0, 0.0, 0.0]);
    assert_eq!(ics.len(), 3);
    assert!(ics[2] > 0.0);
    assert_eq!(lst.setics(&y, &[1.0, 2.0, 3.0]), vec![1.0, 2.0, 3.0]);

    assert!(ExpP1::new(t.clone(), 2.0, 1.0).posterior_is_proper(&y));
    assert!(!ExpP1::new(vec![2.0; 4], 2.0, 1.0).posterior_is_proper(&y));
    assert!(!LogisP1::new(t.clone(), 2.0, 1.0).posterior_is_proper(&y[..3]));
    assert!(!LnormP1::new(t, 2.0, 1.0).posterior_is_proper(&[1.0, -1.0, 2.0, 3.0]));
}

#[test]
fn numerical_loglik_derivatives_are_finite_at_reference_points() {
    let (t, t0) = predictor();
    let yp = positive_y();
    let yg = general_y();

    let exp = ExpP1::new(t.clone(), t0, 1.0);
    assert!(exp.score(&[0.25, -0.2], &yp).iter().all(|v| v.is_finite()));
    let pareto = ParetoP1K2::new(t.clone(), t0, 1.0, 1.0);
    assert!(pareto
        .score(&[0.25, -0.2], &yp)
        .iter()
        .all(|v| v.is_finite()));
    let lnorm = LnormP1::new(t.clone(), t0, 1.0);
    assert!(lnorm
        .score(&[0.25, -0.2, 0.8], &yp)
        .iter()
        .all(|v| v.is_finite()));
    let logis = LogisP1::new(t.clone(), t0, 1.0);
    assert!(logis
        .score(&[0.25, -0.2, 0.8], &yg)
        .iter()
        .all(|v| v.is_finite()));
    let cauchy = CauchyP1::new(t.clone(), t0, 1.0);
    assert!(cauchy
        .score(&[0.25, -0.2, 0.8], &yg)
        .iter()
        .all(|v| v.is_finite()));
    let gumbel = GumbelP1::new(t.clone(), t0, 1.0);
    assert!(gumbel
        .score(&[0.25, -0.2, 0.8], &yg)
        .iter()
        .all(|v| v.is_finite()));
    let lst = LstP1K3::new(t, t0, 1.0, 7.0);
    assert!(lst
        .score(&[0.25, -0.2, 0.8], &yg)
        .iter()
        .all(|v| v.is_finite()));
}

#[test]
fn mle_smoke_fits_are_finite_for_all_r2_p1_models() {
    use fitdistcp_core::mle::fit;

    let t = vec![-2.0, -1.4, -0.8, -0.2, 0.4, 1.0, 1.6, 2.2];
    let yp = vec![1.35, 1.55, 1.30, 1.75, 1.50, 2.05, 1.85, 2.30];
    let yg = vec![-0.6, -0.1, 0.1, 0.4, 0.5, 0.9, 1.1, 1.6];
    let t0 = 0.7;

    let fits = vec![
        fit(&ExpP1::new(t.clone(), t0, 1.0), &yp, &[0.0, 0.0]).ml_params,
        fit(&ParetoP1K2::new(t.clone(), t0, 1.0, 1.0), &yp, &[0.0, 1.0]).ml_params,
        fit(&LnormP1::new(t.clone(), t0, 1.0), &yp, &[0.0, 0.0, 1.0]).ml_params,
        fit(&LogisP1::new(t.clone(), t0, 1.0), &yg, &[0.0, 0.0, 1.0]).ml_params,
        fit(&CauchyP1::new(t.clone(), t0, 1.0), &yg, &[0.0, 0.0, 1.0]).ml_params,
        fit(&GumbelP1::new(t.clone(), t0, 1.0), &yg, &[0.0, 0.0, 1.0]).ml_params,
        fit(&LstP1K3::new(t, t0, 1.0, 7.0), &yg, &[0.0, 0.0, 1.0]).ml_params,
    ];
    for params in fits {
        assert!(
            params.iter().all(|v| v.is_finite()),
            "non-finite fit: {params:?}"
        );
    }
}

fn assert_family_close(actual: f64, expected: f64, what: &str) {
    let tol = 2e-10 + 2e-10 * expected.abs();
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual={actual} expected={expected}"
    );
}

#[test]
fn constant_predictor_models_reduce_to_nonpredictor_families() {
    use fitdistcp_core::models::{Cauchy, Exponential, Gumbel, LogNormal, Logistic};
    let t = vec![2.0, 2.0, 2.0, 2.0, 2.0];
    let x = 0.73;
    let prob = 0.63;
    let slope = 99.0;

    let exp = ExpP1::new(t.clone(), 2.0, 1.0);
    let ep = [0.25, slope];
    let expp = [(-0.25_f64).exp()];
    assert_family_close(
        DmgsModel::pdf(&exp, x, &ep),
        DmgsModel::pdf(&Exponential, x, &expp),
        "exp pdf",
    );
    assert_family_close(
        DmgsModel::cdf(&exp, x, &ep),
        DmgsModel::cdf(&Exponential, x, &expp),
        "exp cdf",
    );
    assert_family_close(
        DmgsModel::quantile(&exp, prob, &ep),
        DmgsModel::quantile(&Exponential, prob, &expp),
        "exp quantile",
    );

    macro_rules! locscale {
        ($pred:expr, $base:expr, $name:literal) => {{
            let pp = [0.25, slope, 0.8];
            let bp = [0.25, 0.8];
            assert_family_close(
                DmgsModel::pdf(&$pred, x, &pp),
                DmgsModel::pdf(&$base, x, &bp),
                concat!($name, " pdf"),
            );
            assert_family_close(
                DmgsModel::cdf(&$pred, x, &pp),
                DmgsModel::cdf(&$base, x, &bp),
                concat!($name, " cdf"),
            );
            assert_family_close(
                DmgsModel::quantile(&$pred, prob, &pp),
                DmgsModel::quantile(&$base, prob, &bp),
                concat!($name, " quantile"),
            );
        }};
    }
    locscale!(LnormP1::new(t.clone(), 2.0, 1.0), LogNormal, "lnorm");
    locscale!(LogisP1::new(t.clone(), 2.0, 1.0), Logistic, "logis");
    locscale!(CauchyP1::new(t.clone(), 2.0, 1.0), Cauchy, "cauchy");
    locscale!(GumbelP1::new(t.clone(), 2.0, 1.0), Gumbel, "gumbel");

    let lst = LstP1K3::new(t, 2.0, 1.0, 5.0);
    let lp = [0.25, slope, 0.8];
    let lbase = fitdistcp_core::models::LstK3::new(5.0);
    let lbp = [0.25, 0.8];
    assert_family_close(
        DmgsModel::pdf(&lst, x, &lp),
        DmgsModel::pdf(&lbase, x, &lbp),
        "lst pdf",
    );
    assert_family_close(
        DmgsModel::cdf(&lst, x, &lp),
        DmgsModel::cdf(&lbase, x, &lbp),
        "lst cdf",
    );
    assert_family_close(
        DmgsModel::quantile(&lst, prob, &lp),
        DmgsModel::quantile(&lbase, prob, &lbp),
        "lst quantile",
    );
}

#[test]
fn pareto_p1k2_predictive_mean_matches_reference_infinite_mean() {
    let model = ParetoP1K2::new(vec![1.0, 2.0, 3.0], 2.0, 1.0, 1.0);
    let (mean, d1, d2) = model.mean_derivs(&[0.2, -0.1]);
    assert!(mean.is_infinite());
    assert!(d1.iter().chain(d2.iter()).all(|v| *v == 0.0));
}

fn assert_fit_close(actual: f64, expected: f64, what: &str) {
    let tol = 1e-6 + 1e-6 * expected.abs();
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual={actual} expected={expected}"
    );
}

#[test]
fn constant_predictor_mle_fits_match_nonpredictor_fits() {
    use fitdistcp_core::mle::fit;
    use fitdistcp_core::models::{Cauchy, Exponential, Gumbel, LogNormal, Logistic};
    let t = vec![2.0; 8];
    let yp = vec![1.35, 1.55, 1.30, 1.75, 1.50, 2.05, 1.85, 2.30];
    let yg = vec![-0.6, -0.1, 0.1, 0.4, 0.5, 0.9, 1.1, 1.6];

    let pf = fit(&ExpP1::new(t.clone(), 2.0, 1.0), &yp, &[0.0, 0.0]);
    let bf = fit(&Exponential, &yp, &[1.0]);
    assert_fit_close((-pf.ml_params[0]).exp(), bf.ml_params[0], "exp rate");
    assert_fit_close(pf.loglik, bf.loglik, "exp loglik");

    macro_rules! locscale_fit {
        ($pred:expr, $base:expr, $y:expr, $name:literal) => {{
            let pm = $pred;
            let bm = $base;
            let pf = fit(&pm, $y, &pm.setics($y, &[]));
            let bf = fit(&bm, $y, &bm.setics($y, &[0.0, 1.0]));
            assert_fit_close(pf.ml_params[0], bf.ml_params[0], concat!($name, " loc"));
            assert_fit_close(pf.ml_params[2], bf.ml_params[1], concat!($name, " scale"));
            assert_fit_close(pf.loglik, bf.loglik, concat!($name, " loglik"));
        }};
    }
    locscale_fit!(LnormP1::new(t.clone(), 2.0, 1.0), LogNormal, &yp, "lnorm");
    locscale_fit!(LogisP1::new(t.clone(), 2.0, 1.0), Logistic, &yg, "logis");
    locscale_fit!(CauchyP1::new(t.clone(), 2.0, 1.0), Cauchy, &yg, "cauchy");
    locscale_fit!(GumbelP1::new(t.clone(), 2.0, 1.0), Gumbel, &yg, "gumbel");
    locscale_fit!(
        LstP1K3::new(t, 2.0, 1.0, 5.0),
        fitdistcp_core::models::LstK3::new(5.0),
        &yg,
        "lst"
    );
}
