"""The synthetic data sets of the mgcv comparisons, shared by
``compare_regression_to_mgcv.py``, ``compare_interleaved_to_bam.py`` and the tests:
each is built from a fixed seed (:func:`make_data`), and the shared fitter fits
it on one design (:func:`smooth_design`)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import PenaltyBlock

RSCRIPT_ENV = "CSR_MGCV_RSCRIPT"
"""The environment variable that names the ``Rscript`` of an R environment with
mgcv (the reference environment is in
``docs/design/2026-11-20-regression-convention-and-figure04.md``, in the git history before `38f03a702`)."""


def find_rscript() -> Path:
    """The ``Rscript`` the mgcv comparisons run, read when called.

    ``$CSR_MGCV_RSCRIPT`` when it is set, else the ``Rscript`` on ``PATH``.

    Raises
    ------
    FileNotFoundError
        When the variable names no file, or it is unset and ``PATH`` has no
        ``Rscript``.
    """
    named = os.environ.get(RSCRIPT_ENV)
    if named:
        path = Path(named)
        if not path.is_file():
            msg = f"${RSCRIPT_ENV} names {named}, which is not a file."
            raise FileNotFoundError(msg)
        return path
    found = shutil.which("Rscript")
    if found is None:
        msg = (
            f"No Rscript: set ${RSCRIPT_ENV} to the Rscript of an R environment "
            "with mgcv, or put one on PATH, or pass --rscript."
        )
        raise FileNotFoundError(msg)
    return Path(found)


N_BASIS = 15
LO, HI = 0.0, 4.0
GRID = np.round(np.arange(0.05, 3.951, 0.05), 2)
BIN_S = 0.015
N_STOPS = 350

#: Data set name -> its seed.
DATA_SETS: dict[str, int] = {
    "poisson_one_smooth": 1,
    "poisson_two_smooths": 3,
    "bernoulli_one_smooth": 5,
    "gaussian_one_smooth": 7,
}
#: The smooths of each data set, in the order of mgcv's terms.
SMOOTHS: dict[str, tuple[str, ...]] = {
    "poisson_one_smooth": ("s",),
    "poisson_two_smooths": ("s", "u"),
    "bernoulli_one_smooth": ("s",),
    "gaussian_one_smooth": ("s",),
}


def stop_bins(
    rng: np.random.Generator, until_end_max_s: float = np.inf
) -> pd.DataFrame:
    """15 ms bins of ``N_STOPS`` synthetic stops, over their first ``HI`` s.

    Stop durations are lognormal (sigma 1, median 1 s when rewarded, 0.3 s
    when not, half rewarded); bins run from each stop's start, the last one
    partial. The tests' simulated rate data use the same bins.

    Parameters
    ----------
    rng : np.random.Generator
    until_end_max_s : float
        Keep only the bins less than this long before their stop ends.

    Returns
    -------
    pd.DataFrame, shape (n_bins, 5)
        ``s`` (time since the stop began, s), ``u`` (time until it ends, s),
        ``expo`` (the bin's length, s), ``rew`` (0/1) and ``k`` (the bin's
        index in its stop), for the bins with ``s`` below ``HI`` and ``u``
        below ``until_end_max_s``.
    """
    rewarded = rng.random(N_STOPS) < 0.5
    duration = np.where(rewarded, 1.0, 0.3) * np.exp(rng.normal(size=N_STOPS))
    stop, k, s, u, expo = bins_of(np.maximum(duration, BIN_S))
    keep = (s < HI) & (u < until_end_max_s)
    return pd.DataFrame(
        {
            "s": s[keep],
            "u": u[keep],
            "expo": expo[keep],
            "rew": rewarded[stop][keep].astype(float),
            "k": k[keep],
        }
    )


def bins_of(
    duration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``BIN_S`` bins of stops of the given durations, each from its stop's
    start, the last one partial.

    Parameters
    ----------
    duration : np.ndarray, shape (n_stops,)
        Each stop's duration (s).

    Returns
    -------
    stop, k : np.ndarray of int, shape (n_bins,)
        Each bin's stop and its index in the stop.
    s, u, expo : np.ndarray, shape (n_bins,)
        The time since the stop began at the bin's middle, the time until it
        ends from there, and the bin's length (s).
    """
    n_bins = np.ceil(duration / BIN_S).astype(int)
    stop = np.repeat(np.arange(duration.size), n_bins)
    k = np.arange(n_bins.sum()) - np.repeat(np.cumsum(n_bins) - n_bins, n_bins)
    start = k * BIN_S
    end = np.minimum(start + BIN_S, duration[stop])
    s = 0.5 * (start + end)
    return stop, k, s, duration[stop] - s, end - start


def make_data(name: str) -> pd.DataFrame:
    """The data set ``name``, built from its seed in ``DATA_SETS``.

    The Poisson sets have about 300 events with a log rate that rises fourfold
    over the first second of a stop (``log 4 (1 - exp(-s / 0.5))``), a reward
    log rate ratio of 0.26 and, for two smooths, a halving over the last 0.3 s
    before the stop ends. The Bernoulli set has 800 rows with ``logit p =
    1.2 sin(1.5 s) - 0.3``, the Gaussian 400 rows with mean ``sin(2 s)`` and
    noise SD 0.5, ``s`` uniform on [0, 4).

    Returns
    -------
    pd.DataFrame, shape (n_rows, 5)
        Columns ``s``, ``u``, ``expo``, ``rew`` and ``y``.
    """
    rng = np.random.default_rng(DATA_SETS[name])
    if name.startswith("poisson"):
        frame = stop_bins(rng, until_end_max_s=HI).drop(columns="k")
        s, u = frame["s"].to_numpy(), frame["u"].to_numpy()
        log_rate = np.log(4.0) * (1.0 - np.exp(-s / 0.5)) + 0.26 * frame["rew"]
        if name == "poisson_two_smooths":
            log_rate += np.log(0.5) / (1.0 + np.exp(-(0.3 - u) / 0.03))
        expected = frame["expo"] * np.exp(log_rate)
        frame["y"] = rng.poisson(300.0 * expected / expected.sum()).astype(float)
        return frame
    n_rows = 800 if name == "bernoulli_one_smooth" else 400
    s = rng.uniform(LO, HI, size=n_rows)
    if name == "bernoulli_one_smooth":
        p = 1.0 / (1.0 + np.exp(-(1.2 * np.sin(1.5 * s) - 0.3)))
        y = (rng.uniform(size=n_rows) < p).astype(float)
    else:
        y = np.sin(2.0 * s) + rng.normal(scale=0.5, size=n_rows)
    zeros = np.zeros(n_rows)
    return pd.DataFrame({"s": s, "u": s, "expo": zeros + 1.0, "rew": zeros, "y": y})


def smooth_design(
    name: str, frame: pd.DataFrame
) -> tuple[np.ndarray, list[PenaltyBlock], list[np.ndarray]]:
    """The design of data set ``name`` that the shared fitter fits, as mgcv's
    formula has it: an intercept, the 0/1 covariate ``rew`` for the Poisson
    sets, and each smooth of ``SMOOTHS[name]``, a P-spline on ``N_BASIS``
    basis functions over ``[LO, HI]`` with its sum-to-zero constraint.

    Returns
    -------
    X : np.ndarray, shape (n_rows, n_columns)
    blocks : list of PenaltyBlock
        Each smooth's columns of ``X`` and its penalty, in ``SMOOTHS`` order.
    constraints : list of np.ndarray
        Each smooth's constraint ``Z`` (its columns are ``basis @ Z``).
    """
    basis = PSplineBasis(LO, HI, N_BASIS)
    columns = [np.ones((len(frame), 1))]
    if name.startswith("poisson"):
        columns.append(frame[["rew"]].to_numpy(dtype=float))
    blocks, constraints = [], []
    start = len(columns)
    for variable in SMOOTHS[name]:
        design, penalty, Z = basis.constrained(frame[variable].to_numpy(dtype=float))
        constraints.append(Z)
        columns.append(design)
        blocks.append(PenaltyBlock(np.arange(start, start + Z.shape[1]), penalty))
        start += Z.shape[1]
    return np.hstack(columns), blocks, constraints
