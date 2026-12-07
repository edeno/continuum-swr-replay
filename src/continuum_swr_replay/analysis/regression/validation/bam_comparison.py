"""The interleaved iteration's fit of the mgcv comparison's Poisson data sets,
and its agreement with ``bam`` (``scripts/checks/compare_interleaved_to_bam.py``
runs mgcv and prints the agreement; ``tests/analysis/regression/test_interleaved.py``
and ``test_per_response.py`` compare with the stored fits).

The log penalty of ``bam``'s smoothing parameter is ``log(sp / S.scale)``:
``bam`` and the shared fitter penalize a smooth's coefficients before its
sum-to-zero constraint by the same difference penalty, which mgcv multiplies
by ``S.scale``. (``gam``'s conversion ``sp * tr(S_mgcv) / tr(S)`` in
``gam_comparison.agreement`` gives the same number there; ``bam``
stores the penalty after the constraint in another basis of the constrained
coefficients, whose trace is not the shared fitter's, while the fit is the
same. For the same reason the linear predictor is compared, not the centered
curves: the discrete fit centers a smooth otherwise.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    GRID,
    HI,
    LO,
    N_BASIS,
    smooth_design,
)


def fit_interleaved(name: str, frame: pd.DataFrame, epsilon: float) -> dict:
    """The interleaved iteration alone on data set ``name``, one response.

    Returns
    -------
    dict
        ``log_penalty`` and ``edf`` (shape ``(n_smooths,)``), ``eta`` and
        ``se_eta`` on ``GRID`` (every smooth's variable at the grid value,
        ``rew = 0``, unit exposure), ``coef_rew`` and ``se_rew``,
        ``n_iterations`` and ``stop``.
    """
    basis = PSplineBasis(LO, HI, N_BASIS)
    y = frame["y"].to_numpy(dtype=float)
    X, blocks, constraints = smooth_design(name, frame)
    grid_columns = [np.ones((GRID.size, 1)), np.zeros((GRID.size, 1))]
    grid_columns += [basis.design(GRID) @ Z for Z in constraints]
    fit = select_response_penalties(
        Poisson(),
        X,
        y[None, :],
        np.log(frame["expo"].to_numpy()),
        blocks,
        search="interleaved",
        finish=False,
        control=InterleavedControl(epsilon=epsilon, max_iterations=1000),
    )
    beta, covariance = fit.responses.beta[0], fit.responses.covariance[0]
    G = np.hstack(grid_columns)
    return {
        "log_penalty": fit.rho,
        "edf": fit.responses.edf[0],
        "eta": G @ beta,
        "se_eta": np.sqrt(np.einsum("ij,jk,ik->i", G, covariance, G)),
        "coef_rew": float(beta[1]),
        "se_rew": float(np.sqrt(covariance[1, 1])),
        "n_iterations": fit.interleaved.n_iterations,
        "stop": fit.interleaved.stop,
    }


def agreement(ours: dict, bam: dict) -> dict[str, float]:
    """The differences between the interleaved answer and ``bam``'s.

    Returns
    -------
    dict[str, float]
        ``log_penalty``, ``edf``, ``eta`` and ``se_eta`` (largest absolute),
        ``coef_rew`` and ``se_rew`` (relative).
    """
    log_penalty = np.log(np.atleast_1d(bam["sp"]) / np.atleast_1d(bam["S_scale"]))
    return {
        "log_penalty": float(np.max(np.abs(ours["log_penalty"] - log_penalty))),
        "edf": float(np.max(np.abs(ours["edf"] - np.atleast_1d(bam["edf"])))),
        "eta": float(np.max(np.abs(ours["eta"] - np.asarray(bam["eta"])))),
        "se_eta": float(np.max(np.abs(ours["se_eta"] - np.asarray(bam["se_eta"])))),
        "coef_rew": abs(ours["coef_rew"] / bam["coef_rew"] - 1.0),
        "se_rew": abs(ours["se_rew"] / bam["se_rew"] - 1.0),
    }
