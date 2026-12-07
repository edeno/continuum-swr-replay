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
:func:`~continuum_swr_replay.analysis.regression.penalty_search.select_penalties`
(``regression.validation.gam_comparison``: ``fit_ours`` and ``agreement``). The
script prints, for each data set, the agreement in the log penalty, the edf,
the REML score, the centered curve and its standard error on a grid, the 0/1
coefficient and its standard error, and the Gaussian scale, and writes mgcv's
outputs to ``tests/analysis/regression/data/mgcv/<name>.json``, the fixtures
``tests/analysis/regression/test_reml.py`` compares with (the suite does not
need R: it rebuilds the data from the same seeds).

How the penalties and the scores are compared is in
``regression.validation.gam_comparison``.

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

from continuum_swr_replay.analysis.regression.validation.gam_comparison import (
    agreement,
    fit_ours,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    DATA_SETS,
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
