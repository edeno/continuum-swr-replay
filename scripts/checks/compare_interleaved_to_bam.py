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

How the log penalties and the linear predictor are compared is in
``regression.validation.bam_comparison``.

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

import pandas as pd

from continuum_swr_replay.analysis.regression.validation.bam_comparison import (
    agreement,
    fit_interleaved,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    GRID,
    HI,
    LO,
    N_BASIS,
    RSCRIPT_ENV,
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
