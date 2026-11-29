"""R2 frechet_k1 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000, kloc=0.0):
    return _fitdistcp.ppf_frechet_k1_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples, kloc=kloc)


def pdf(x, y=None, ru=False, ru_nsamples=1000, kloc=0.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_frechet_k1_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples, kloc=kloc)


def cdf(x, y=None, ru=False, ru_nsamples=1000, kloc=0.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_frechet_k1_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples, kloc=kloc)


def rvs(n, x, ru=False, mlcp=True, kloc=0.0):
    return _fitdistcp.rvs_frechet_k1_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), ru=ru, mlcp=mlcp, kloc=kloc)


def theta(n, x, kloc=0.0):
    return _fitdistcp.theta_frechet_k1_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), kloc=kloc)
