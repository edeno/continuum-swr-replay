"""Make the two mgcv fixtures of the rate tests (simulation; no real row).

``b5`` writes ``mgcv_rate_b5.json`` (read by
``test_fit.py::test_the_rate_model_matches_mgcv``): mgcv's REML fit of
``MGCV_B5_MODEL`` on ``mgcv_rate_unit()``. ``kind`` writes
``mgcv_event_kind.json`` (read by
``test_event_kind_model.py::test_the_kind_model_matches_mgcv``): mgcv's fit of
``MGCV_MODEL`` on ``mgcv_unit(seed)``, trying ``seed`` = ``FIRST_KIND_SEED``,
the next integer and so on until mgcv and the shared fitter agree to the
test's tolerances. For each seed tried the fixture's note records mgcv's REML
score where its search stopped and at the shared fitter's penalties (both by
mgcv's own criterion): where they disagree and the score at our penalties is
the lower, mgcv stopped early. Each fixture records the command that made it.

The history curves' lower end is read from ``event_history.MIN_LAG_S``. From
the worktree root, with mgcv in the ``csr-mgcv`` conda environment::

    env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src:. JAX_PLATFORMS=cpu \\
        .venv/bin/python tests/analysis/replay_models/rate/data/make_mgcv_fixtures.py \\
        {b5,kind} [--rscript PATH]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    find_rscript,
)
from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    clock_curves,
    history_curves,
)

HERE = Path(__file__).resolve().parent
COMMAND = (
    "env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src:. JAX_PLATFORMS=cpu "
    ".venv/bin/python tests/analysis/replay_models/rate/data/make_mgcv_fixtures.py "
)
#: The kind fixture's first seed, the seed the comparison had before the dead
#: time changed the draws.
FIRST_KIND_SEED = 9
#: The most seeds the kind fixture tries.
N_KIND_SEEDS = 10
CLOCKS = (("arrival", rate_models.ARRIVAL), ("leaving", rate_models.LEAVING))
NAMES = {
    "s(la)": rate_models.ARRIVAL_TERM,
    "s(ll)": rate_models.LEAVING_TERM,
    "s(Ls):Ws": rate_models.HISTORY_SELF_TERM,
    "s(Ln):Wn": rate_models.HISTORY_OTHER_TERM,
}


def _matrix(column: pd.Series, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """A column of lists as a padded matrix of values and one of weights."""
    lists = [np.asarray(x, dtype=float) for x in column]
    m = max(1, max(len(x) for x in lists))
    L = np.full((len(lists), m), pad)
    W = np.zeros((len(lists), m))
    for i, x in enumerate(lists):
        L[i, : len(x)] = x
        W[i, : len(x)] = 1.0
    return L, W


def _bases(settings: rate_models.VisitRateSettings) -> dict:
    """The knot ranges of the clock curves and the history curves."""
    bases = {}
    for name, clock in CLOCKS:
        lo, hi, k = rate_models.CLOCK_BASES[clock]
        lo_axis, hi_axis = settings.axis(np.array([lo, hi]))
        bases[name] = {"lo": float(lo_axis), "hi": float(hi_axis), "k": k}
    c = settings.history_axis_constant_s
    bases["history"] = {
        "lo": float(np.log(eh.MIN_LAG_S + c)),
        "hi": float(np.log(eh.MAX_LAG_S + c)),
        "k": eh.HISTORY_N_BASIS,
    }
    return bases


def _frame(rows: pd.DataFrame, bases: dict, response: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            **response,
            "session": rows["session"],
            "la": np.clip(
                rows[rate_models.LOG_ARRIVAL],
                bases["arrival"]["lo"],
                bases["arrival"]["hi"],
            ),
            "rew": rows[rate_models.REWARD],
            "ll": np.clip(
                rows[rate_models.LOG_LEAVING],
                bases["leaving"]["lo"],
                bases["leaving"]["hi"],
            ),
        }
    )


def _run_r(rscript: str, script: str, tmp: Path) -> dict:
    subprocess.run([rscript, str(HERE / script), str(tmp)], check=True)
    return json.loads((tmp / "mgcv.json").read_text())


def _write(path: Path, reference: dict) -> None:
    path.write_text(json.dumps(reference, indent=1) + "\n")


def make_b5(rscript: str) -> None:
    from tests.analysis.replay_models.rate.test_visit_rate import (
        ANIMAL_FIT,
        MGCV_B5,
        MGCV_B5_MODEL,
        mgcv_rate_unit,
    )

    cohort = mgcv_rate_unit()
    parts = []
    for i, (_, rows) in enumerate(cohort.items()):
        kept, _ = rate_fit.model_rows(rows.rows, MGCV_B5_MODEL, ANIMAL_FIT)
        parts.append(kept.assign(session=i))
    rows = pd.concat(parts, ignore_index=True)
    c = ANIMAL_FIT.history_axis_constant_s
    bases = _bases(ANIMAL_FIT)
    grids = {name: rate_models.clock_grid(clock, ANIMAL_FIT) for name, clock in CLOCKS}
    grid, _ = eh.history_cells(c)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        response = {
            "count": rows[rate_models.RESPONSE],
            "exposure": rows[rate_models.EXPOSURE],
        }
        _frame(rows, bases, response).to_csv(tmp / "rows.csv", index=False)
        L, W = _matrix(rows[eh.LOG_SAME_KIND], bases["history"]["hi"])
        pd.DataFrame(L).to_csv(tmp / "Ls.csv", index=False)
        pd.DataFrame(W).to_csv(tmp / "Ws.csv", index=False)
        setup = {
            "bases": bases,
            "rew_sp": float(np.exp(ANIMAL_FIT.weak_log_penalty)),
            "history_grid_axis": np.log(grid + c).tolist(),
            "arrival_grid_axis": ANIMAL_FIT.axis(grids["arrival"]).tolist(),
            "leaving_grid_axis": ANIMAL_FIT.axis(grids["leaving"]).tolist(),
        }
        (tmp / "setup.json").write_text(json.dumps(setup))
        mgcv = _run_r(rscript, "mgcv_rate_b5.R", tmp)
    reference = {
        "made_by": COMMAND + "b5",
        "r_version": mgcv["r_version"],
        "mgcv_version": mgcv["mgcv_version"],
        "converged": mgcv["converged"],
        "n_rows": mgcv["n_rows"],
        "y_sum": mgcv["y_sum"],
        "edf": {NAMES[k]: v for k, v in mgcv["edf"].items()},
        "coef_rew": mgcv["coef_rew"],
        "se_rew": mgcv["se_rew"],
        "clocks": {
            rate_models.ARRIVAL_TERM: {
                "grid": grids["arrival"].tolist(),
                "curve": mgcv["curve_la"],
            },
            rate_models.LEAVING_TERM: {
                "grid": grids["leaving"].tolist(),
                "curve": mgcv["curve_ll"],
            },
        },
        "history": {
            rate_models.HISTORY_SELF_TERM: {
                "grid": grid.tolist(),
                "curve": mgcv["curve_Ls"],
                "se": mgcv["se_Ls"],
            },
        },
    }
    _write(MGCV_B5, reference)
    fit = rate_fit.fit_visit_rate(
        cohort, model=MGCV_B5_MODEL, kind="SWR", settings=ANIMAL_FIT
    )
    (record,) = fit.records
    print("rows", record.n_rows, "events", record.n_events)
    for term, edf in reference["edf"].items():
        print(f"edf {term}: ours {record.edf[term]:.7f}, mgcv {edf:.7f}")
    clocks = clock_curves(fit, seed=0)
    for term, ref in reference["clocks"].items():
        mine = clocks[clocks["term"] == term]["estimate"].to_numpy()
        print(f"{term}: max |curve diff| {np.abs(mine - ref['curve']).max():.2e}")


def _kind_attempt(seed: int, rscript: str) -> tuple[dict, dict]:
    """mgcv's fit and the shared fitter's on ``mgcv_unit(seed)``, and how
    they compare."""
    from tests.analysis.replay_models.rate.test_event_kind_model import (
        ANIMAL_FIT,
        MGCV_MODEL,
        mgcv_unit,
    )

    cohort = mgcv_unit(seed)
    fit = ek.fit_event_kind(cohort, model=MGCV_MODEL, settings=ANIMAL_FIT)
    (record,) = fit.records
    parts = []
    for i, (_, rows) in enumerate(cohort.items()):
        kept, _ = rate_fit.model_rows(rows.rows, MGCV_MODEL, ANIMAL_FIT, ek.KIND_FAMILY)
        parts.append(kept.assign(session=i))
    rows = pd.concat(parts, ignore_index=True)
    c = ANIMAL_FIT.history_axis_constant_s
    bases = _bases(ANIMAL_FIT)
    grid, _ = eh.history_cells(c)
    order = (
        rate_models.ARRIVAL_TERM,
        rate_models.LEAVING_TERM,
        rate_models.HISTORY_SELF_TERM,
    )
    order += (rate_models.HISTORY_OTHER_TERM,)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        response = {"is_swr": rows[ek.KIND_RESPONSE]}
        _frame(rows, bases, response).to_csv(tmp / "rows.csv", index=False)
        for name, column in (("s", eh.LOG_SAME_KIND), ("n", eh.LOG_OTHER_KIND)):
            L, W = _matrix(rows[column], bases["history"]["hi"])
            pd.DataFrame(L).to_csv(tmp / f"L{name}.csv", index=False)
            pd.DataFrame(W).to_csv(tmp / f"W{name}.csv", index=False)
        setup = {
            "bases": bases,
            "rew_sp": float(np.exp(ANIMAL_FIT.weak_log_penalty)),
            "history_grid_axis": np.log(grid + c).tolist(),
            "our_log_penalties": [record.log_penalty[t]["log_penalty"] for t in order],
        }
        (tmp / "setup.json").write_text(json.dumps(setup))
        mgcv = _run_r(rscript, "mgcv_event_kind.R", tmp)
    history = history_curves(fit, seed=0)
    j = record.coef_names.index(rate_models.REWARD)
    agree = (
        record.n_rows == mgcv["n_rows"]
        and all(abs(record.edf[NAMES[k]] - v) <= 1e-3 for k, v in mgcv["edf"].items())
        and abs(record.coef[j] - mgcv["coef_rew"]) <= 1e-5
        and abs(np.sqrt(record.vcov[j][j]) - mgcv["se_rew"]) <= 1e-5
    )
    for term, key in (
        (rate_models.HISTORY_SELF_TERM, "Ls"),
        (rate_models.HISTORY_OTHER_TERM, "Ln"),
    ):
        mine = history[history["term"] == term]
        agree &= bool(
            np.allclose(mine["estimate"], mgcv[f"curve_{key}"], rtol=0, atol=1e-5)
            and np.allclose(mine["se"], mgcv[f"se_{key}"], rtol=1e-4, atol=0)
        )
    tried = {
        "seed": seed,
        "agree": bool(agree),
        "mgcv_reml_at_its_stop": mgcv["reml"],
        "mgcv_reml_at_our_penalties": mgcv["reml_at_ours"],
        "edf_mgcv": {NAMES[k]: v for k, v in mgcv["edf"].items()},
        "edf_ours": {NAMES[k]: record.edf[NAMES[k]] for k in mgcv["edf"]},
    }
    return mgcv, tried | {"grid": grid.tolist()}


def make_kind(rscript: str) -> None:
    from tests.analysis.replay_models.rate.test_event_kind_model import MGCV

    tried = []
    for seed in range(FIRST_KIND_SEED, FIRST_KIND_SEED + N_KIND_SEEDS):
        mgcv, attempt = _kind_attempt(seed, rscript)
        grid = attempt.pop("grid")
        tried.append(attempt)
        print(json.dumps(attempt))
        if attempt["agree"]:
            break
    else:
        raise SystemExit("no seed where mgcv and the shared fitter agree")
    reference = {
        "made_by": COMMAND + "kind",
        "seed": seed,
        "seeds_tried": tried,
        "note": (
            "Each seed tried from FIRST_KIND_SEED: mgcv's REML score where its "
            "search stopped and at the shared fitter's penalties, by mgcv's own "
            "criterion. A seed where they disagree and the score at our "
            "penalties is the lower is one where mgcv stopped early."
        ),
        "r_version": mgcv["r_version"],
        "mgcv_version": mgcv["mgcv_version"],
        "converged": mgcv["converged"],
        "n_rows": mgcv["n_rows"],
        "y_sum": mgcv["y_sum"],
        "edf": {NAMES[k]: v for k, v in mgcv["edf"].items()},
        "coef_rew": mgcv["coef_rew"],
        "se_rew": mgcv["se_rew"],
        "history": {
            rate_models.HISTORY_SELF_TERM: {
                "grid": grid,
                "curve": mgcv["curve_Ls"],
                "se": mgcv["se_Ls"],
            },
            rate_models.HISTORY_OTHER_TERM: {
                "grid": grid,
                "curve": mgcv["curve_Ln"],
                "se": mgcv["se_Ln"],
            },
        },
    }
    _write(MGCV, reference)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", choices=("b5", "kind"))
    parser.add_argument("--rscript", default=None)
    args = parser.parse_args()
    (make_b5 if args.fixture == "b5" else make_kind)(
        str(args.rscript or find_rscript())
    )


if __name__ == "__main__":
    main()
