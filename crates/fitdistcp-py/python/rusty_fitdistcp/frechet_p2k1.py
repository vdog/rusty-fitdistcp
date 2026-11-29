"""R2 frechet_p2k1 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, t, t0=None, n0=None, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000, kloc=0.0):
    return _fitdistcp.ppf_frechet_p2k1_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, p=np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples, kloc=kloc)


def pdf(x, t, t0=None, n0=None, y=None, ru=False, ru_nsamples=1000, kloc=0.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_frechet_p2k1_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, y=y, ru=ru, ru_nsamples=ru_nsamples, kloc=kloc)


def cdf(x, t, t0=None, n0=None, y=None, ru=False, ru_nsamples=1000, kloc=0.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_frechet_p2k1_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, y=y, ru=ru, ru_nsamples=ru_nsamples, kloc=kloc)


def rvs(n, x, t, t0=None, n0=None, ru=False, mlcp=True, kloc=0.0):
    return _fitdistcp.rvs_frechet_p2k1_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, ru=ru, mlcp=mlcp, kloc=kloc)


def theta(n, x, t, kloc=0.0):
    return _fitdistcp.theta_frechet_p2k1_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), kloc=kloc)
