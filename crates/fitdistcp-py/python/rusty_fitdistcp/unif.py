"""R2 unif calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000):
    """Uniform CP quantiles.

    The uniform predictive is analytic, so ``ru``/``ru_nsamples`` are accepted
    for API parity but are deliberate no-ops.
    """
    return _fitdistcp.ppf_unif_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples)


def pdf(x, y=None, ru=False, ru_nsamples=1000):
    """Uniform CP densities; ``ru`` is a no-op for the analytic path."""
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_unif_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples)


def cdf(x, y=None, ru=False, ru_nsamples=1000):
    """Uniform CP CDFs; ``ru`` is a no-op for the analytic path."""
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_unif_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples)


def rvs(n, x, ru=False, mlcp=True):
    return _fitdistcp.rvs_unif_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), ru=ru, mlcp=mlcp)


def theta(n, x):
    return _fitdistcp.theta_unif_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)))
