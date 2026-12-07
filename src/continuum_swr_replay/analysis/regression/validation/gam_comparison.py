"""The shared fitter's fit of the mgcv comparison's data sets, and its agreement
with ``gam`` (``scripts/checks/compare_regression_to_mgcv.py`` runs mgcv and
prints the agreement; ``tests/analysis/regression/test_reml.py`` compares with
the stored fits).

mgcv scales each penalty matrix before it estimates the strength, so its
``sp`` multiplies its own matrix: the strength on the shared fitter's matrix is
``sp * tr(S_mgcv) / tr(S)``. The shared fitter's score leaves out the constants
the likelihood leaves out; for the Poisson, ``score + sum(log y!)`` is mgcv's
``gcv.ubre``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln

from continuum_swr_replay.analysis.regression.likelihoods import (
    Bernoulli,
    Gaussian,
    Likelihood,
    Poisson,
)
from continuum_swr_replay.analysis.regression.penalty_search import (
    select_penalties,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import (
    SessionData,
    in_null_space,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    GRID,
    HI,
    LO,
    N_BASIS,
    SMOOTHS,
    smooth_design,
)


def fit_ours(name: str, frame: pd.DataFrame) -> dict:
    """The shared fitter's REML fit of data set ``name``.

    Returns
    -------
    dict
        ``log_penalty`` and ``edf`` (shape ``(n_smooths,)``), ``trace_S`` (the
        trace of each smooth's penalty matrix), ``reml`` (the score plus the
        constants mgcv's score keeps: ``sum log y!`` for the Poisson),
        ``curve_<v>`` and ``se_curve_<v>`` on ``GRID`` for each smooth ``v``,
        ``coef_rew`` and ``se_rew`` for the Poisson sets, ``scale`` and
        ``in_null_space`` (the search raises when it does not converge).
    """
    basis = PSplineBasis(LO, HI, N_BASIS)
    y = frame["y"].to_numpy(dtype=float)
    poisson = name.startswith("poisson")
    X, blocks, constraints = smooth_design(name, frame)
    lik: Likelihood
    if poisson:
        lik, data = Poisson(), SessionData(X, y, np.log(frame["expo"].to_numpy()))
    elif name == "bernoulli_one_smooth":
        lik, data = Bernoulli(), SessionData(X, y)
    else:
        lik, data = Gaussian(), SessionData(X, y)
    result = select_penalties(lik, [data], blocks)
    session = result.sessions[0]
    out = {
        "log_penalty": result.rho,
        "edf": session.edf,
        "trace_S": np.array([np.trace(block.S) for block in blocks]),
        "reml": result.score + (float(gammaln(y + 1.0).sum()) if poisson else 0.0),
        "scale": session.scale,
        "in_null_space": in_null_space(session, blocks),
    }
    grid_basis = basis.design(GRID)
    for variable, block, Z in zip(SMOOTHS[name], blocks, constraints, strict=True):
        C = grid_basis @ Z
        cols = block.columns
        out[f"curve_{variable}"] = C @ session.fit.beta[cols]
        covariance = session.covariance[np.ix_(cols, cols)]
        out[f"se_curve_{variable}"] = np.sqrt(
            np.einsum("ij,jk,ik->i", C, covariance, C)
        )
    if poisson:
        out["coef_rew"] = float(session.fit.beta[1])
        out["se_rew"] = float(np.sqrt(session.covariance[1, 1]))
    return out


def agreement(name: str, ours: dict, mgcv: dict) -> dict[str, float]:
    """The differences between the shared fitter's fit and mgcv's.

    Returns
    -------
    dict[str, float]
        ``log_penalty`` (largest absolute difference of the log strengths on
        the shared fitter's penalty matrices), ``edf`` (largest absolute),
        ``reml`` (absolute), ``curve`` and ``se_curve`` (largest absolute over
        the grid and the smooths), and, where they exist, ``coef_rew``,
        ``se_rew`` and ``scale`` (relative).
    """
    sp = np.atleast_1d(mgcv["sp"])
    trace_mgcv = np.atleast_1d(mgcv["trace_S"])
    mgcv_log_penalty = np.log(sp * trace_mgcv / ours["trace_S"])
    out = {
        "log_penalty": float(np.max(np.abs(ours["log_penalty"] - mgcv_log_penalty))),
        "edf": float(np.max(np.abs(ours["edf"] - np.atleast_1d(mgcv["edf"])))),
        "reml": abs(ours["reml"] - mgcv["reml"]),
        "curve": max(
            float(np.max(np.abs(ours[f"curve_{v}"] - np.asarray(mgcv[f"curve_{v}"]))))
            for v in SMOOTHS[name]
        ),
        "se_curve": max(
            float(
                np.max(
                    np.abs(ours[f"se_curve_{v}"] - np.asarray(mgcv[f"se_curve_{v}"]))
                )
            )
            for v in SMOOTHS[name]
        ),
    }
    if "coef_rew" in mgcv:
        out["coef_rew"] = abs(ours["coef_rew"] / mgcv["coef_rew"] - 1.0)
        out["se_rew"] = abs(ours["se_rew"] / mgcv["se_rew"] - 1.0)
    if name == "gaussian_one_smooth":
        out["scale"] = abs(ours["scale"] / mgcv["scale"] - 1.0)
    return out
