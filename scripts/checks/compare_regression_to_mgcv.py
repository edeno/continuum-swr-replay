#!/usr/bin/env python
"""Compare the shared regression fitter with mgcv on small synthetic data sets.

Four data sets, each built from a fixed seed (:func:`make_data`):

- ``poisson_one_smooth``: Poisson counts in 15 ms bins of synthetic stops, a
  smooth of the time since the stop began and a 0/1 covariate (the stop was
  rewarded), with a log(exposure) offset;
- ``poisson_two_smooths``: the same with a second smooth, of the time until the
  stop ends;
- ``bernoulli_one_smooth``: 0/1 outcomes with one smooth;
- ``gaussian_one_smooth``: a continuous outcome with one smooth (its scale
  profiled).

Every smooth is a cubic P-spline on 15 basis functions over [0, 4] with a
second-order difference penalty and a sum-to-zero constraint. mgcv fits them
with ``gam(..., bs = "ps", method = "REML")`` and the same knots
(``compare_regression_to_mgcv.R``, run with the ``csr-mgcv`` environment's
Rscript); the shared fitter selects the penalties with
:func:`~continuum_swr_replay.analysis.regression.penalty_search.select_penalties`. The
script prints, for each data set, the agreement in the log penalty, the edf,
the REML score, the centered curve and its standard error on a grid, the 0/1
coefficient and its standard error, and the Gaussian scale, and writes mgcv's
outputs to ``tests/analysis/regression/data/mgcv/<name>.json``, the fixtures
``tests/analysis/regression/test_reml.py`` compares with (the suite does not
need R: it rebuilds the data from the same seeds).

mgcv scales each penalty matrix before it estimates the strength, so its
``sp`` multiplies its own matrix: the strength on the shared fitter's matrix is
``sp * tr(S_mgcv) / tr(S)``. The shared fitter's score leaves out the constants
the likelihood leaves out; for the Poisson, ``score + sum(log y!)`` is mgcv's
``gcv.ubre``.

Usage:
    python scripts/checks/compare_regression_to_mgcv.py
    python scripts/checks/compare_regression_to_mgcv.py --out-dir /tmp/mgcv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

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
    PenaltyBlock,
    SessionData,
    in_null_space,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (  # noqa: F401
    BIN_S,
    DATA_SETS,
    GRID,
    HI,
    LO,
    N_BASIS,
    N_STOPS,
    RSCRIPT_ENV,
    SMOOTHS,
    bins_of,
    find_rscript,
    make_data,
    stop_bins,
)
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.io import write_json

FIXTURE_DIR = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "analysis"
    / "regression"
    / "data"
    / "mgcv"
)
"""Where the comparison's outputs are stored: the tests' fixtures."""

R_SCRIPT = Path(__file__).with_suffix(".R")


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
    columns = [np.ones((len(frame), 1))]
    poisson = name.startswith("poisson")
    if poisson:
        columns.append(frame[["rew"]].to_numpy(dtype=float))
    blocks, constraints = [], []
    start = len(columns)
    for variable in SMOOTHS[name]:
        design, penalty, Z = basis.constrained(frame[variable].to_numpy(dtype=float))
        constraints.append(Z)
        columns.append(design)
        blocks.append(PenaltyBlock(np.arange(start, start + Z.shape[1]), penalty))
        start += Z.shape[1]
    X = np.hstack(columns)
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


def run_mgcv(name: str, frame: pd.DataFrame, rscript: Path, work: Path) -> dict:
    """mgcv's fit of data set ``name``, read from the R script's JSON."""
    data_path, grid_path = work / f"{name}.csv", work / "grid.csv"
    out_path = work / f"{name}.json"
    frame.to_csv(data_path, index=False, float_format="%.17g")
    pd.DataFrame({"x": GRID}).to_csv(grid_path, index=False, float_format="%.17g")
    subprocess.run(
        [
            str(rscript),
            str(R_SCRIPT),
            str(data_path),
            name,
            str(N_BASIS),
            str(LO),
            str(HI),
            str(grid_path),
            str(out_path),
        ],
        check=True,
    )
    return json.loads(out_path.read_text())


def main(argv: Sequence[str] | None = None) -> int:
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIXTURE_DIR,
        help="Where mgcv's outputs are written (default: the test fixtures).",
    )
    parser.add_argument(
        "--rscript",
        type=Path,
        default=None,
        help=f"The Rscript of an R environment with mgcv (default: ${RSCRIPT_ENV}, else the Rscript on PATH).",
    )
    args = parser.parse_args(argv)
    args.rscript = args.rscript or find_rscript()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for name in DATA_SETS:
            frame = make_data(name)
            mgcv = run_mgcv(name, frame, args.rscript, Path(work))
            write_json(
                args.out_dir / f"{name}.json", mgcv, indent=1, final_newline=True
            )
            ours = fit_ours(name, frame)
            diff = agreement(name, ours, mgcv)
            print(
                f"{name}: {len(frame)} rows, y total {frame['y'].sum():.0f}; "
                f"mgcv converged {mgcv['converged']} in {mgcv['outer_iterations']} "
                "outer steps"
            )
            print(
                f"  log penalty ours {np.round(ours['log_penalty'], 6)}, "
                f"edf ours {np.round(ours['edf'], 6)}, "
                f"mgcv {np.round(np.atleast_1d(mgcv['edf']), 6)}"
            )
            print("  " + ", ".join(f"{k} {v:.1e}" for k, v in diff.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
