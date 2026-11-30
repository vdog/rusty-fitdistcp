"""R2 pareto_k2 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000, kscale=1.0):
    return _fitdistcp.ppf_pareto_k2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples, kscale=kscale)


def pdf(x, y=None, ru=False, ru_nsamples=1000, kscale=1.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_pareto_k2_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples, kscale=kscale)


def cdf(x, y=None, ru=False, ru_nsamples=1000, kscale=1.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_pareto_k2_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples, kscale=kscale)


def rvs(n, x, ru=False, mlcp=True, kscale=1.0):
    return _fitdistcp.rvs_pareto_k2_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), ru=ru, mlcp=mlcp, kscale=kscale)


def theta(n, x, kscale=1.0):
    return _fitdistcp.theta_pareto_k2_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), kscale=kscale)
