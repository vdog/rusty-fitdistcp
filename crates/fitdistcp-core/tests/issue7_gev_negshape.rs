//! Issue #7 regression: GEV shapes just above -1 must not make the DMGS
//! correction diverge, and the exact repro must find the boundary-type MLE.

use fitdistcp_core::api::{predict_gev, PredictionRequest};
use fitdistcp_core::dmgs::DmgsIntegrator;
use fitdistcp_core::models::GenExtreme;

const Y: [f64; 10] = [
    1.122544, 0.803342, 0.584234, 1.619395, 1.649827, 0.406124, 0.776492, 1.165968, 1.508761,
    0.915663,
];
const P: [f64; 6] = [0.5, 0.9, 0.98, 0.99, 0.995, 0.999];

fn request() -> PredictionRequest {
    PredictionRequest {
        y: Y.to_vec(),
        x: vec![],
        p: P.to_vec(),
        t: None,
        t0: None,
        n0: None,
        means: None,
        ru: None,
    }
}

#[test]
fn issue7_exact_repro_reverts_to_bounded_ml_curve() {
    let fit = predict_gev(GenExtreme, &request(), &[0.0, 1.0, 0.0], 0.01);

    assert!(
        fit.ml_params[2] <= -0.96,
        "expected the boundary-type near-minus-one MLE, got {:?}",
        fit.ml_params
    );
    assert!(fit.cp_quantiles.iter().all(|v| v.is_finite()));
    assert!(!fit.degenerate_fit);
    assert!(!fit.cp_monotone_clamped);
    assert_eq!(fit.cp_quantiles, fit.ml_quantiles);

    // The exact boundary MLE is optimizer-dependent, but the curve must be
    // bounded by the finite endpoint and the upper tail must remain close to
    // the reference's revert-to-ML tail (~1.64).
    assert!(fit.cp_quantiles[0].is_finite());
    assert!((fit.cp_quantiles[1] - 1.57).abs() < 0.12);
    assert!(fit.cp_quantiles.windows(2).all(|w| w[0] <= w[1]));
    assert!(fit.cp_quantiles.iter().all(|&q| q < 1.67));
}

#[test]
fn issue7_dmgs_correction_matches_reference_at_identical_params() {
    // The Rust v0.0.7 MLE for the repro. Pinning the parameters isolates the
    // DMGS correction from small-n optimizer differences; this was the case
    // where the numerical third derivative produced a flat/huge curve.
    let params = [1.0738605650113036, 0.5505816664991293, -0.9498556674679072];
    let got = DmgsIntegrator::new(GenExtreme).cp_quantiles(&params, &Y, &P);

    // Reference `qgev_cp` internals (`gev_lddda` + `dmgs`) at the same params.
    let expected: [f64; 6] = [
        1.7382759369285488,
        1.80029597167513,
        1.6551056505183381,
        1.625219698217177,
        1.6077500942315859,
        1.5892347689650053,
    ];
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let tol = 1e-10 + 1e-10 * e.abs();
        assert!(
            (g - e).abs() <= tol,
            "cp quantile {i}: got {g:.17e}, reference {e:.17e}"
        );
    }
}
