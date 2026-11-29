//! Golden regression for the two-predictor GEV (`genextreme_p12`).
//!
//! The model was implemented before Phase 2; this harness is verification-only
//! hardening against the reference R implementation. It must not drive numeric
//! changes to `models/genextreme_p12.rs`.

use fitdistcp_core::api::{predict_gev_p12, PredictionRequest};
use fitdistcp_core::dmgs::DmgsModel;
use fitdistcp_core::models::GenExtremeP12;
use serde_json::Value;

fn vecv(v: &Value, key: &str) -> Vec<f64> {
    match &v[key] {
        Value::Array(a) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
        x => vec![x.as_f64().unwrap()],
    }
}

fn assert_close(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let tol = atol + rtol * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a} expected={e} tol={tol}"
        );
    }
}

#[test]
fn gev_p12_matches_reference_cp_golden() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/gev_p12_golden.json"
    );
    let root: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tol = &root["tolerance"];
    let param_rtol = tol["param_rtol"].as_f64().unwrap();
    let param_atol = tol["param_atol"].as_f64().unwrap();
    let cp_rtol = tol["cp_rtol"].as_f64().unwrap();
    let cp_atol = tol["cp_atol"].as_f64().unwrap();

    for (name, case) in root["cases"].as_object().unwrap() {
        let t1 = vecv(case, "t1");
        let t2 = vecv(case, "t2");
        let mean1 = t1.iter().sum::<f64>() / t1.len() as f64;
        let mean2 = t2.iter().sum::<f64>() / t2.len() as f64;
        let t01 = if case["t01"].as_f64().is_none() {
            t1[case["n01"].as_u64().unwrap() as usize - 1]
        } else {
            case["t01"].as_f64().unwrap()
        };
        let t02 = if case["t02"].as_f64().is_none() {
            t2[case["n02"].as_u64().unwrap() as usize - 1]
        } else {
            case["t02"].as_f64().unwrap()
        };
        let model = GenExtremeP12::new(t1, t2, t01, t02, 1.0, 1.0);
        let req = PredictionRequest {
            y: vecv(case, "dataset"),
            x: Vec::new(),
            p: vecv(case, "probabilities"),
            t: None,
            t0: None,
            n0: None,
            means: None,
            ru: None,
        };
        let tt1 = vecv(case, "t1");
        let yy = vecv(case, "dataset");
        let tm = tt1.iter().sum::<f64>() / tt1.len() as f64;
        let ym = yy.iter().sum::<f64>() / yy.len() as f64;
        let mut cov = 0.0;
        let mut var = 0.0;
        for (&ti, &yi) in tt1.iter().zip(&yy) {
            cov += (ti - tm) * (yi - ym);
            var += (ti - tm) * (ti - tm);
        }
        let slope = cov / var;
        let init = [ym, slope, 0.0, 0.0, 0.0];
        let fit = predict_gev_p12(&model, &req, &init, 0.01);

        // Reference `ml_params` are reported decentered; the core fit is in the
        // centered parameterization documented on `GenExtremeP12`.
        let mut decentered = fit.ml_params.clone();
        decentered[0] -= decentered[1] * mean1;
        decentered[2] -= decentered[3] * mean2;
        println!(
            "{} core={:?} ref={:?}",
            name,
            decentered,
            vecv(case, "ml_params")
        );
        assert_close(
            &decentered,
            &vecv(case, "ml_params"),
            param_rtol,
            param_atol,
            &format!("{name} ml_params"),
        );

        assert_eq!(
            model.revert2ml(fit.ml_params[4]),
            case["revert2ml"].as_bool().unwrap(),
            "{name} revert2ml"
        );
        assert_close(
            &fit.ml_quantiles,
            &vecv(case, "ml_quantiles"),
            cp_rtol,
            cp_atol,
            &format!("{name} ml_quantiles"),
        );
        assert_close(
            &fit.cp_quantiles,
            &vecv(case, "cp_quantiles"),
            cp_rtol,
            cp_atol,
            &format!("{name} cp_quantiles"),
        );
        assert_close(
            &fit.cp_pdf,
            &vecv(case, "cp_pdf"),
            cp_rtol,
            cp_atol,
            &format!("{name} cp_pdf"),
        );

        // Reference `ml_pdf` is the density at the ML quantiles, not at a
        // user-supplied density grid. Evaluate the core model at the same
        // quantiles directly.
        let ml_pdf: Vec<f64> = fit
            .ml_quantiles
            .iter()
            .map(|&x| DmgsModel::pdf(&model, x, &fit.ml_params))
            .collect();
        assert_close(
            &ml_pdf,
            &vecv(case, "ml_pdf"),
            param_rtol,
            param_atol,
            &format!("{name} ml_pdf"),
        );
    }
}
