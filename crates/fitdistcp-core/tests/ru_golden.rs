//! Golden fixture for Phase-2 posterior sampling.
//!
//! The reference and the port deliberately use different RNG streams (the
//! reference uses R's global RNG; the port uses an explicit dependency-free
//! seed), so this harness compares predictive Monte-Carlo output and theta
//! summary statistics with Monte-Carlo-aware tolerances, never raw draws.

use fitdistcp_core::api::{
    predict, predict_analytic, predict_gamma, predict_gev, predict_gev_p1, predict_gev_p12,
    predict_gpd, predict_norm_p1, AnalyticModel, FitResult, NormP1Result, PredictionRequest,
    RuConfig,
};
use fitdistcp_core::models::{
    GenExtreme, GenExtremeP1, GenExtremeP12, GenPareto, Gumbel, NormalP1, Weibull,
};
use serde_json::Value;

fn vecf(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn req(case: &Value) -> PredictionRequest {
    PredictionRequest {
        y: vecf(case, "dataset"),
        x: vecf(case, "grid"),
        p: vecf(case, "probabilities"),
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: Some(RuConfig {
            // Use fewer port-side draws than the fixture: the reference fixture uses
            // 10k draws to suppress reference-side Monte-Carlo noise, while the
            // distributional comparisons do not require equal sample sizes.
            nsamples: 1000,
            // The binding-level fixed seed. The fixture's `seed` is the R seed;
            // streams intentionally differ, so only distributional output is compared.
            seed: 0x5eed_c0de,
        }),
    }
}

enum RuFit {
    Full(FitResult),
    NormP1(NormP1Result),
}

impl RuFit {
    fn ru_quantiles(&self) -> &Vec<f64> {
        match self {
            Self::Full(r) => r.ru_quantiles.as_ref().unwrap(),
            Self::NormP1(r) => r.ru_quantiles.as_ref().unwrap(),
        }
    }
    fn ru_pdf(&self) -> &Vec<f64> {
        match self {
            Self::Full(r) => r.ru_pdf.as_ref().unwrap(),
            Self::NormP1(r) => r.ru_pdf.as_ref().unwrap(),
        }
    }
    fn ru_cdf(&self) -> &Vec<f64> {
        match self {
            Self::Full(r) => r.ru_cdf.as_ref().unwrap(),
            Self::NormP1(r) => r.ru_cdf.as_ref().unwrap(),
        }
    }
    fn theta_samples(&self) -> &Vec<Vec<f64>> {
        match self {
            Self::Full(r) => r.theta_samples.as_ref().unwrap(),
            Self::NormP1(r) => r.theta_samples.as_ref().unwrap(),
        }
    }
}

fn run_case(case: &Value) -> RuFit {
    let req = req(case);
    match case["model"].as_str().unwrap() {
        "norm" => RuFit::Full(predict_analytic(
            AnalyticModel::Norm,
            &req,
            &[0.0, 1.0],
            false,
        )),
        "expon" => RuFit::Full(predict_analytic(AnalyticModel::Expon, &req, &[1.0], false)),
        "lnorm" => RuFit::Full(predict_analytic(
            AnalyticModel::Lnorm,
            &req,
            &[0.0, 1.0],
            false,
        )),
        "gumbel" => RuFit::Full(predict(Gumbel, &req, &[0.0, 1.0])),
        "weibull" => RuFit::Full(predict(Weibull, &req, &[1.0, 1.0])),
        "gamma" => RuFit::Full(predict_gamma(&req, &[1.0, 1.0])),
        "gev" => RuFit::Full(predict_gev(GenExtreme, &req, &[0.0, 1.0, 0.0], 0.01)),
        "gpd_k1" => {
            let init = GenPareto.setics(&req.y, &[0.0, 0.0]);
            RuFit::Full(predict_gpd(GenPareto, &req, &init))
        }
        "norm_p1" => {
            let t = vecf(case, "t");
            let model = NormalP1::new(t, case["t0"].as_f64().unwrap(), 1.0);
            RuFit::NormP1(predict_norm_p1(&model, &req))
        }
        "gev_p1" => {
            let t = vecf(case, "t");
            let model = GenExtremeP1::new(t, case["t0"].as_f64().unwrap(), 1.0);
            RuFit::Full(predict_gev_p1(&model, &req, &[0.0, 0.0, 1.0, 0.0], 0.01))
        }
        "gev_p12" => {
            let t1 = vecf(case, "t1");
            let t2 = vecf(case, "t2");
            let model = GenExtremeP12::new(
                t1,
                t2,
                case["t01"].as_f64().unwrap(),
                case["t02"].as_f64().unwrap(),
                1.0,
                1.0,
            );
            RuFit::Full(predict_gev_p12(
                &model,
                &req,
                &[0.0, 0.0, 0.0, 0.0, 0.0],
                0.01,
            ))
        }
        other => panic!("unknown model {other}"),
    }
}

fn assert_close_vec(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let tol = atol + rtol * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a} expected={e} tol={tol}"
        );
    }
}

fn theta_column(samples: &[Vec<f64>], j: usize) -> Vec<f64> {
    samples.iter().map(|row| row[j]).collect()
}

fn numeric_vec(v: &Value) -> Vec<f64> {
    if let Some(a) = v.as_array() {
        a.iter().map(|x| x.as_f64().unwrap()).collect()
    } else {
        vec![v.as_f64().unwrap()]
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn sd(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

fn quantile_type7(v: &[f64], p: f64) -> f64 {
    let mut x = v.to_vec();
    x.sort_by(|a, b| a.total_cmp(b));
    let h = (x.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(x.len() - 1);
    x[lo] + (x[hi] - x[lo]) * (h - lo as f64)
}

#[test]
fn posterior_sampling_matches_reference_summary_statistics() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/ru_golden.json"
    );
    let root: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for (_, case) in root["cases"].as_object().unwrap() {
        let model = case["model"].as_str().unwrap();
        let fit = run_case(case);
        let (ruq, rupdf, rucdf, theta) = (
            fit.ru_quantiles(),
            fit.ru_pdf(),
            fit.ru_cdf(),
            fit.theta_samples(),
        );

        assert_close_vec(
            ruq,
            &vecf(case, "ru_quantiles"),
            5e-2,
            0.08,
            &format!("{model} ru_quantiles"),
        );
        assert_close_vec(
            rupdf,
            &vecf(case, "ru_pdf"),
            8e-2,
            0.03,
            &format!("{model} ru_pdf"),
        );
        assert_close_vec(
            rucdf,
            &vecf(case, "ru_cdf"),
            5e-2,
            0.035,
            &format!("{model} ru_cdf"),
        );

        let stats = &case["theta_summary"];
        for (key, q, atol, rtol) in [
            ("mean", None, 0.12, 0.10),
            ("sd", None, 0.12, 0.20),
            ("q10", Some(0.1), 0.15, 0.10),
            ("q50", Some(0.5), 0.12, 0.10),
            ("q90", Some(0.9), 0.15, 0.10),
        ] {
            let expected = numeric_vec(&stats[key]);
            for (j, ev) in expected.iter().enumerate() {
                let col = theta_column(theta, j);
                let av = match key {
                    "mean" => mean(&col),
                    "sd" => sd(&col),
                    _ => quantile_type7(&col, q.unwrap()),
                };
                let e = *ev;
                let tol = atol + rtol * e.abs();
                assert!(
                    (av - e).abs() <= tol,
                    "{model} theta {key}[{j}]: actual={av} expected={e} tol={tol}"
                );
            }
        }
    }
}
