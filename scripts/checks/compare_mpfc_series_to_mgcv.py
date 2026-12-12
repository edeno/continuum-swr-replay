#!/usr/bin/env python
"""Compare the mPFC series' fits with mgcv on one synthetic recording day.

The synthetic day, its constants and the comparison's functions (every name
below without a prefix: :func:`make_day`, :data:`MODELS`, :data:`LINE`, ...)
are in ``analysis/replay_models/mpfc/validation/mgcv_comparison.py`` of the
package; this script runs them and prints the tables.

The day (:func:`make_day`, simulation only) is built from a fixed seed with
the series' own functions: two epochs of 2 ms rows over well visits
(``tests/analysis/replay_models/mpfc/mpfc_days.day_rows``), SWR and No SWR
events, and five cells of different rates whose spikes are drawn row by row
with planted kernels on both event sets, a planted arrival and reward effect,
and a planted refractory own history (:data:`OWN_PLANTED`). mgcv fits the same
models from the rows and the events alone
(``compare_mpfc_series_to_mgcv.R``, run with the ``csr-mgcv`` environment's
Rscript; that file states how each term is written in mgcv). The models
(:data:`MODELS`): ``Q-kinds on B0`` (the epochs' baselines and the two
kernels), :data:`OWN_MODEL` (the baselines, the own history and the two
kernels: B6's terms without the clocks, the reward and the wells) and
``Q-kinds`` (the full base B6 and the two kernels, at fixed penalties only:
the shared fitter's pooled REML search of it takes more than ten minutes on
this day).

Three checks, each printed as a table:

1. At fixed penalties (our log penalties chosen by REML pooled over the
   cells, ``fit.fit_day``; for Q-kinds :func:`fixed_log_penalties`;
   mgcv's ``sp`` set from them): per cell, the curves and their standard errors on the readings' grids (mgcv's
   ``Vp``, the Bayesian covariance, as ours), the epochs' baselines, the
   linear predictor on every row, the deviance, the edf and the REML score,
   and for Q-kinds ``rew`` and the wells' levels.
2. REML for one cell alone: ``fit_day`` on a day holding only that cell
   against ``gam(method = "REML")``: the log penalties, the edf per term, the
   REML score, the curves and their standard errors.
3. The pooled choice: on a line through our pooled log penalties for each
   block in turn (:data:`LINE`), mgcv's REML score at fixed ``sp`` summed over
   the cells, against ours (``responses.fit_responses``) on the same line:
   the sum must be smallest at the middle, unless the block is at the search's
   boundary, where it must fall toward the boundary.

mgcv scales each penalty matrix, so its ``sp`` multiplies its own matrix: the
log penalty on the shared fitter's matrix is ``log(sp tr(S_mgcv) / tr(S))``.
The weak prior on a curve's null space (the shared fitter's held block on the
null-space coordinate, :data:`models.NULL_SPACE_SUFFIX`) is mgcv's
``select = TRUE`` penalty ``U U'`` with its ``sp`` fixed at the weak sp: both
are the squared length of the B-spline coefficients' projection on the null
space (the constraints of both are orthonormal and remove the same
direction), which :func:`null_checks` checks on test vectors.
The shared fitter's REML score leaves out ``sum(log y!)``, which mgcv's
``gcv.ubre`` keeps. The script writes mgcv's outputs (the linear predictor on
every :data:`FIXTURE_ROW_STEP`-th row only) to
``tests/analysis/replay_models/mpfc/data/mgcv/mgcv_fits.json``, the fixture
``tests/analysis/replay_models/mpfc/test_mpfc_mgcv.py`` compares with.

Usage (from the repository root, with ``src`` and the root on ``PYTHONPATH``)::

    python scripts/checks/compare_mpfc_series_to_mgcv.py
    python scripts/checks/compare_mpfc_series_to_mgcv.py --out-dir /tmp/mgcv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    find_rscript,
)
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc.validation.mgcv_comparison import (
    MODELS,
    SETTINGS,
    export,
    fit_ours,
    fixed_agreement,
    fixture,
    job_id,
    jobs_of,
    make_day,
    pooled_lines,
    reml_agreement,
    setup,
    stacked_agreement,
)
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.io import write_json

REPO = Path(__file__).resolve().parents[2]
R_SCRIPT = Path(__file__).with_suffix(".R")
FIXTURE_DIR = REPO / "tests" / "analysis" / "replay_models" / "mpfc" / "data" / "mgcv"
FIXTURE = FIXTURE_DIR / "mgcv_fits.json"


def prepared_day() -> mpfc_design.PreparedDay:
    """The synthetic day made ready with the comparison's settings
    (:data:`SETTINGS`: the arrival clock over 0 to 20 s, no cap), the
    settings the committed fixture was made with and the tests compare on
    (``tests/analysis/replay_models/mpfc/test_mpfc_mgcv.py``). The series'
    default settings would make a fixture on the 60 s basis, which the tests
    would then compare at 20 s."""
    return mpfc_design.prepare_day(make_day(), SETTINGS)


def run_mgcv(
    prepared: mpfc_design.PreparedDay, jobs: list[dict], rscript: Path, work: Path
) -> dict:
    """mgcv's fits of the jobs, read from the R script's JSON; ``jobs`` by id."""
    export(prepared, work)
    (work / "setup.json").write_text(json.dumps(setup(prepared, jobs)))
    subprocess.run([str(rscript), str(R_SCRIPT), str(work)], check=True)
    out = json.loads((work / "mgcv.json").read_text())
    out["jobs"] = {job["id"]: job for job in out["jobs"]}
    return out


def _table(title: str, rows: dict[str, dict[str, float]]) -> None:
    print(title)
    for name, diff in rows.items():
        print(f"  {name}: " + ", ".join(f"{k} {v:.1e}" for k, v in diff.items()))


def main(argv: Sequence[str] | None = None) -> int:
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIXTURE_DIR,
        help="Where mgcv's outputs are written (default: the test fixtures).",
    )
    parser.add_argument("--rscript", type=Path, default=None)
    args = parser.parse_args(argv)
    args.rscript = args.rscript or find_rscript()
    prepared = prepared_day()
    print(
        f"simulated day: {len(prepared.rows)} rows, spikes per cell "
        f"{prepared.counts.sum(axis=0).tolist()}"
    )
    started = time.time()
    ours = fit_ours(prepared)
    print(f"the shared fitter: {time.time() - started:.0f} s")
    jobs = jobs_of(prepared, ours)
    started = time.time()
    with tempfile.TemporaryDirectory() as work:
        mgcv = run_mgcv(prepared, jobs, args.rscript, Path(work))
    print(f"mgcv: {len(jobs)} fits in {time.time() - started:.0f} s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = fixture(mgcv, prepared)
    write_json(args.out_dir / FIXTURE.name, out, indent=1, final_newline=True)
    for job in mgcv["jobs"].values():
        if job["method"] != "score":
            job["linear_predictor_rows"] = list(range(len(prepared.rows)))
    by_id = mgcv["jobs"]
    seconds = {
        method: np.median(
            [j["seconds"] for j in by_id.values() if j["method"] == method]
        )
        for method in ("fixed", "reml", "score", "pooled")
    }
    print(
        "mgcv's median seconds per fit: "
        + ", ".join(f"{k} {v:.1f}" for k, v in seconds.items())
    )
    print("0. the null-space penalty's quadratic form at test vectors (ours, mgcv's)")
    for check in out["null_checks"]:
        print(
            f"  {check['label']}: {check['ours']:.12g}, {check['mgcv']:.12g} "
            f"(relative {abs(check['mgcv'] / check['ours'] - 1):.1e}; b's part on "
            f"the constraint {check['residual']:.1e})"
        )
    _table(
        "1. at fixed penalties (largest over the cells)",
        {
            name: fixed_agreement(name, ours["fixed"][name], prepared, by_id)
            for name in MODELS
        },
    )
    _table(
        "2. each cell's own REML choice in the day's fit (largest over the cells)",
        {
            name: reml_agreement(name, ours["alone"][name], prepared, by_id)
            for name in ours["alone"]
        },
    )
    _table(
        "3a. the pooled choice against mgcv's stacked fit (sp tied by id)",
        {
            name: stacked_agreement(name, fit, prepared, by_id)
            for name, fit in ours["pooled"].items()
        },
    )
    for name, fit in ours["pooled"].items():
        job = by_id[job_id(name, -1, "pooled")]
        print(
            f"  {name}: at the boundary, ours "
            f"{dict(zip(fit.design.block_names, fit.at_boundary[0].tolist(), strict=True))}; "
            f"mgcv's stacked fit {job['n_rows']} rows in {job['seconds']:.0f} s"
        )
    print("3b. the pooled choice: summed REML scores on a line through it")
    for name, fit in ours["pooled"].items():
        for line in pooled_lines(name, fit, prepared, by_id):
            print(
                f"  {name}, {line['block']} (log penalty {line['rho']:.3f}, at "
                f"boundary {line['at_boundary']}): mgcv's smallest at step "
                f"{line['argmin']:+.1f}; curvature mgcv {line['curvature_mgcv']:.4f}, "
                f"ours {line['curvature_ours']:.4f}; largest |ours - mgcv| "
                f"{line['difference']:.1e}"
            )
            rise = line["mgcv"] - line["mgcv"].min()
            print(
                "    mgcv's sum less its smallest: "
                + " ".join(f"{v:.4f}" for v in rise)
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
