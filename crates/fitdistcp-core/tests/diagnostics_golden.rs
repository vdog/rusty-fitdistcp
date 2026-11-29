//! Golden regression for roadmap R1 WAIC/log-score diagnostics.
//!
//! Log-score fixtures are null for GEV/GPD/GEV-predictor families because the
//! reference does not implement them. The port computes generic DMGS values for
//! those families; binding tests assert finiteness rather than reference equality.

use fitdistcp_core::api::{
    predict, predict_analytic, predict_gamma, predict_gev, predict_gev_p1, predict_gev_p12,
    predict_gpd, predict_norm_p1, AnalyticModel, DiagnosticsRequest, FitResult, NormP1Result,
    PredictionRequest,
};
use fitdistcp_core::models::{
    Exponential, GammaScale, GenExtreme, GenExtremeP1, GenExtremeP12, GenPareto, Gumbel, LogNormal,
    Normal, NormalP1, Weibull,
};
use serde_json::Value;

fn vecv(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn req(y: Vec<f64>) -> PredictionRequest {
    PredictionRequest {
        y,
        x: Vec::new(),
        p: vec![0.1, 0.5, 0.9],
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: None,
    }
}

fn close(a: f64, e: f64, rtol: f64, atol: f64, label: &str) {
    let tol = atol + rtol * e.abs();
    assert!(
        (a - e).abs() <= tol,
        "{label}: actual={a} expected={e} tol={tol}"
    );
}

fn check_fit(case: &Value, r: &FitResult, wr: f64, wa: f64, lr: f64, la: f64) {
    let model = case["model"].as_str().unwrap();
    for (key, actual) in [("waic1", r.waic1), ("waic2", r.waic2)] {
        let exp = vecv(case, key);
        let got = actual.unwrap_or_else(|| panic!("{model} missing {key}"));
        for i in 0..3 {
            close(got[i], exp[i], wr, wa, &format!("{model} {key}[{i}]"));
        }
    }
    for (key, actual) in [
        ("ml_oos_logscore", r.ml_oos_logscore),
        ("cp_oos_logscore", r.cp_oos_logscore),
    ] {
        if let Some(e) = case[key].as_f64() {
            close(
                actual.unwrap_or_else(|| panic!("{model} missing {key}")),
                e,
                lr,
                la,
                &format!("{model} {key}"),
            );
        } else if key == "cp_oos_logscore" && model == "gpd_k1" {
            assert!(actual.unwrap().is_nan(), "gpd cp log-score must remain NaN");
        } else {
            assert!(
                actual.unwrap().is_finite(),
                "{model} generic {key} must be finite"
            );
        }
    }
}

fn check_normp1(case: &Value, r: &NormP1Result, wr: f64, wa: f64, lr: f64, la: f64) {
    for (key, actual) in [("waic1", r.waic1), ("waic2", r.waic2)] {
        let exp = vecv(case, key);
        let got = actual.unwrap();
        for i in 0..3 {
            close(got[i], exp[i], wr, wa, &format!("norm_p1 {key}[{i}]"));
        }
    }
    close(
        r.ml_oos_logscore.unwrap(),
        case["ml_oos_logscore"].as_f64().unwrap(),
        lr,
        la,
        "norm_p1 ml_oos_logscore",
    );
    close(
        r.cp_oos_logscore.unwrap(),
        case["cp_oos_logscore"].as_f64().unwrap(),
        lr,
        la,
        "norm_p1 cp_oos_logscore",
    );
}

#[test]
fn diagnostics_match_reference_golden() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/diagnostics_golden.json"
    );
    let root: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tol = &root["tolerance"];
    let (wr, wa, lr, la) = (
        tol["waic_rtol"].as_f64().unwrap(),
        tol["waic_atol"].as_f64().unwrap(),
        tol["logscore_rtol"].as_f64().unwrap(),
        tol["logscore_atol"].as_f64().unwrap(),
    );
    let cfg = DiagnosticsRequest {
        waic: true,
        logscores: true,
    };
    for case in root["cases"].as_array().unwrap() {
        let y = vecv(case, "dataset");
        let request = req(y);
        let model = case["model"].as_str().unwrap();
        match model {
            "norm" => {
                let r = predict_analytic(AnalyticModel::Norm, &request, &[0.0, 1.0], false)
                    .with_diagnostics(&Normal, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "expon" => {
                let r = predict_analytic(AnalyticModel::Expon, &request, &[1.0], false)
                    .with_diagnostics(&Exponential, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "lnorm" => {
                let r = predict_analytic(AnalyticModel::Lnorm, &request, &[0.0, 1.0], false)
                    .with_diagnostics(&LogNormal, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "gumbel" => {
                let r = predict(Gumbel, &request, &[0.0, 1.0])
                    .with_diagnostics(&Gumbel, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "weibull" => {
                let r = predict(Weibull, &request, &[1.0, 1.0])
                    .with_diagnostics(&Weibull, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "gamma" => {
                let r = predict_gamma(&request, &[1.0, 1.0]);
                let sp = vec![r.ml_params[0], 1.0 / r.ml_params[1]];
                let r = r.with_diagnostics_at_params(&GammaScale, &request, &cfg, &sp, &[1.0, 1.0]);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "gev" => {
                let r = predict_gev(GenExtreme, &request, &[0.0, 1.0, 0.0], 0.01).with_diagnostics(
                    &GenExtreme,
                    &request,
                    &cfg,
                );
                check_fit(case, &r, wr, wa, lr, la);
            }
            "gpd_k1" => {
                let init = GenPareto.setics(&request.y, &[0.0, 0.0]);
                let r = predict_gpd(GenPareto, &request, &init)
                    .with_diagnostics(&GenPareto, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "norm_p1" => {
                let t = vecv(case, "t");
                let m = NormalP1::new(t, case["t0"].as_f64().unwrap(), 1.0);
                let r = predict_norm_p1(&m, &request).with_diagnostics(&m, &request, &cfg);
                check_normp1(case, &r, wr, wa, lr, la);
            }
            "gev_p1" => {
                let t = vecv(case, "t");
                let m = GenExtremeP1::new(t, case["t0"].as_f64().unwrap(), 1.0);
                let r = predict_gev_p1(&m, &request, &[0.0, 0.0, 1.0, 0.0], 0.01)
                    .with_diagnostics(&m, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            "gev_p12" => {
                let t1 = vecv(case, "t1");
                let t2 = vecv(case, "t2");
                let m = GenExtremeP12::new(
                    t1,
                    t2,
                    case["t01"].as_f64().unwrap(),
                    case["t02"].as_f64().unwrap(),
                    1.0,
                    1.0,
                );
                let r = predict_gev_p12(&m, &request, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.01)
                    .with_diagnostics(&m, &request, &cfg);
                check_fit(case, &r, wr, wa, lr, la);
            }
            other => panic!("unknown model {other}"),
        }
    }
}
