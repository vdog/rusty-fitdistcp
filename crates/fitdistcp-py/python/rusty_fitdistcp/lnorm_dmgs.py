"""R2 lnorm_dmgs calibrating-prior predictions.

Experimental reference-parity/testing family; prefer the first-class analytic normal/lognormal APIs."""

import numpy as np

from . import _fitdistcp


def ppf(x, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000):
    return _fitdistcp.ppf_lnorm_dmgs_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples)


def pdf(x, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_lnorm_dmgs_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples)


def cdf(x, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_lnorm_dmgs_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples)


def rvs(n, x, ru=False, mlcp=True):
    return _fitdistcp.rvs_lnorm_dmgs_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), ru=ru, mlcp=mlcp)


def theta(n, x):
    return _fitdistcp.theta_lnorm_dmgs_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)))
