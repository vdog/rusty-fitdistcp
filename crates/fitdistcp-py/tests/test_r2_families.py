"""Smoke coverage for the 26 roadmap-R2 family binding surfaces."""

import numpy as np
import pytest

import rusty_fitdistcp as fd

GRID = np.linspace(0.0, 1.0, 20)
YG = np.linspace(8.0, 12.0, 20) + 0.35 * np.sin(17.0 * GRID) + 0.11 * np.cos(31.0 * GRID)
YP = np.linspace(0.35, 4.0, 20)
T = np.linspace(-1.0, 1.0, 20)
T2 = T + 0.2 * T * T + 0.17 * np.sin(9.0 * T)

HOMOGENEOUS = {
    "cauchy": YG,
    "logis": YG,
    "frechet_k1": YP,
    "halfnorm": YP,
    "unif": YP,
    "pareto_k2": YP + 1.1,
    "gnorm_k3": YG,
    "lst_k3": YG,
    "gev_k3": YG,
    "invgamma": YP,
    "invgauss": YP,
    "norm_dmgs": YG,
    "lnorm_dmgs": YP,
}

PREDICTOR = {
    "exp_p1": YP,
    "pareto_p1k2": YP + 1.1,
    "lnorm_p1": YP,
    "logis_p1": YG,
    "cauchy_p1": YG,
    "gumbel_p1": YG,
    "frechet_p2k1": YP,
    "weibull_p2": YP,
    "gev_p1k3": YG,
    "lst_p1k3": YG,
}


@pytest.mark.parametrize("name", sorted(HOMOGENEOUS))
def test_r2_homogeneous_ppf_surface(name):
    out = getattr(fd, name).ppf(HOMOGENEOUS[name], [0.5])
    assert np.all(np.isfinite(out["ml_quantiles"]))
    assert np.all(np.isfinite(out["cp_quantiles"]))


@pytest.mark.parametrize("name", sorted(PREDICTOR))
def test_r2_predictor_ppf_surface(name):
    out = getattr(fd, name).ppf(PREDICTOR[name], T, t0=float(np.max(T)), p=[0.5])
    assert np.all(np.isfinite(out["ml_quantiles"]))
    assert np.all(np.isfinite(out["cp_quantiles"]))


def test_r2_multi_predictor_ppf_surfaces():
    out = fd.norm_p12.ppf(YG, T, T2, t01=1.0, t02=2.0, p=[0.5])
    assert np.all(np.isfinite(out["cp_quantiles"]))
    out = fd.gev_p123.ppf(YG, T, T2, T - 1.0, t01=1.0, t02=2.0, t03=0.0, p=[0.5])
    assert "cp_quantiles" in out
    out = fd.gev_p1n.ppf(YG, np.column_stack([T, T2]), t0=[1.0, 2.0], p=[0.5])
    assert np.all(np.isfinite(out["cp_quantiles"]))


def test_r2_posterior_theta_surface():
    out = fd.cauchy.theta(25, YG)
    assert "theta_samples" in out
    assert np.asarray(out["theta_samples"]).shape[1] == 2


def test_gev_k3_revert2ml_is_surfaced_and_falls_back_to_ml():
    out = fd.gev_k3.ppf(YG, [0.1, 0.5, 0.9], kshape=-1.0)
    assert out["revert2ml"]
    np.testing.assert_allclose(out["cp_quantiles"], out["ml_quantiles"], rtol=0.0, atol=0.0)
    out = fd.gev_k3.ppf(YG, [0.5], kshape=0.0)
    assert not out["revert2ml"]
