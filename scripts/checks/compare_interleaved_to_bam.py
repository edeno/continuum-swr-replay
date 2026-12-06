#!/usr/bin/env python
"""Compare the interleaved search of the responses fitter with mgcv's ``bam``.

One response with no own block: the interleaved iteration alone
(``select_response_penalties(search="interleaved", finish=False)``) is the
iteration of ``bam``'s ``bgam.fitd`` with ``Sl.fitChol`` on that response.
The data sets are the two Poisson sets of ``compare_regression_to_mgcv.py``
(:func:`make_data`: one smooth and a 0/1 covariate, or two smooths and the
covariate, with a log(exposure) offset). mgcv fits them with
``compare_interleaved_to_bam.R`` (``method = "fREML"``) in the variants of
:data:`VARIANTS`, and the interleaved iteration runs at the same tolerance:

- ``discrete = FALSE`` at ``bam``'s default ``epsilon = 1e-7`` and at
  ``1e-10``: ``bam`` then fits by ``bgam.fit``, which runs ``fast.REML.fit``
  on the working model to its own tolerance at every iteration (the gradient
  below ``sqrt(eps)`` times the score's size), not one Newton step; its fixed
  point is the same, reached to that tolerance;
- ``discrete = TRUE`` on the one-smooth set: ``bam`` fits by ``bgam.fitd``,
  the algorithm the interleaved iteration reproduces. Its covariate ``s``
  has 604 values, fewer than the discretization keeps, so the data are not
  rounded (on the two-smooth set ``u`` has 20,540 values and would be).

The script prints the agreement (log penalties, edf, the linear predictor
and its standard error on a grid at ``rew = 0`` and unit exposure, the 0/1
coefficient and its standard error) and writes mgcv's outputs to
``tests/analysis/regression/data/mgcv/bam_<variant>.json``, the fixtures
``tests/analysis/regression/test_interleaved.py`` compares with (the suite
does not need R).

The log penalty of ``bam``'s smoothing parameter is ``log(sp / S.scale)``:
``bam`` and the shared fitter penalize a smooth's coefficients before its
sum-to-zero constraint by the same difference penalty, which mgcv multiplies
by ``S.scale``. (``gam``'s conversion ``sp * tr(S_mgcv) / tr(S)`` in
``compare_regression_to_mgcv.py`` gives the same number there; ``bam``
stores the penalty after the constraint in another basis of the constrained
coefficients, whose trace is not the shared fitter's, while the fit is the
same. For the same reason the linear predictor is compared, not the centered
curves: the discrete fit centers a smooth otherwise.)

Usage:
    python scripts/checks/compare_interleaved_to_bam.py
    python scripts/checks/compare_interleaved_to_bam.py --out-dir /tmp/bam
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

from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import PenaltyBlock
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    GRID,
    HI,
    LO,
    N_BASIS,
    RSCRIPT_ENV,
    SMOOTHS,
    find_rscript,
    make_data,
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
#: Variant name -> (data set, ``epsilon``, ``discrete``).
VARIANTS: dict[str, tuple[str, float, bool]] = {
    "poisson_one_smooth_default": ("poisson_one_smooth", 1e-7, False),
    "poisson_one_smooth_tight": ("poisson_one_smooth", 1e-10, False),
    "poisson_two_smooths_default": ("poisson_two_smooths", 1e-7, False),
    "poisson_two_smooths_tight": ("poisson_two_smooths", 1e-10, False),
    "poisson_one_smooth_default_discrete": ("poisson_one_smooth", 1e-7, True),
    "poisson_one_smooth_tight_discrete": ("poisson_one_smooth", 1e-10, True),
}


def fixture_path(variant: str, out_dir: Path = FIXTURE_DIR) -> Path:
    """Where ``bam``'s fit of ``variant`` is stored."""
    return out_dir / f"bam_{variant}.json"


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
    columns = [np.ones((len(frame), 1)), frame[["rew"]].to_numpy(dtype=float)]
    blocks, grid_columns, start = (
        [],
        [np.ones((GRID.size, 1)), np.zeros((GRID.size, 1))],
        2,
    )
    for variable in SMOOTHS[name]:
        design, penalty, Z = basis.constrained(frame[variable].to_numpy(dtype=float))
        columns.append(design)
        grid_columns.append(basis.design(GRID) @ Z)
        blocks.append(PenaltyBlock(np.arange(start, start + Z.shape[1]), penalty))
        start += Z.shape[1]
    fit = select_response_penalties(
        Poisson(),
        np.hstack(columns),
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


def run_bam(
    name: str,
    frame: pd.DataFrame,
    epsilon: float,
    discrete: bool,
    rscript: Path,
    work: Path,
) -> dict:
    """``bam``'s fit of data set ``name``, read from the R script's JSON."""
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
            repr(epsilon),
            "TRUE" if discrete else "FALSE",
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
        help="Where bam's outputs are written (default: the test fixtures).",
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
        for variant, (name, epsilon, discrete) in VARIANTS.items():
            frame = make_data(name)
            bam = run_bam(name, frame, epsilon, discrete, args.rscript, Path(work))
            write_json(
                fixture_path(variant, args.out_dir), bam, indent=1, final_newline=True
            )
            ours = fit_interleaved(name, frame, epsilon)
            diff = agreement(ours, bam)
            print(
                f"{variant}: bam converged {bam['converged']} in {bam['iterations']} "
                f"iterations; ours {ours['stop']} in {ours['n_iterations']}"
            )
            print("  " + ", ".join(f"{k} {v:.1e}" for k, v in diff.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
