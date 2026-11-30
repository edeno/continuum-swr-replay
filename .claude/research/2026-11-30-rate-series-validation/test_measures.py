"""The measures on hand-made stored readings, with counts worked by hand.

Run from the worktree root::

    PYTHONPATH=src python -m pytest .claude/research/2026-11-30-rate-series-validation/test_measures.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "measures", Path(__file__).with_name("measures.py")
)
measures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measures)

UNIT = {"animal": "j16", "session_date": "", "epoch": "", "fit_by": "animal"}
Z = measures.Z


def _run(root: Path, seed: int, value: float, drift_low: list, drift_pw: list) -> Path:
    """A run folder: one value (se 0.2) and a drift curve of three points."""
    run = root / f"r__response-simulated-nothing_planted-{seed}"
    piece = run / "readings" / "j16__swr__Q-value__animal"
    piece.mkdir(parents=True)
    (run / "truth").mkdir()
    (run / "run.json").write_text(
        json.dumps({"response": f"simulated:nothing_planted:{seed}", "run_id": "r"})
    )
    common = {**UNIT, "kind": "SWR", "model": "Q-value", "why_no_value": ""}
    pd.DataFrame(
        [
            {**common, "estimand_id": "value", "scale": s, "estimate": value, "se": 0.2}
            for s in ("per_bin_sd", "per_raw_unit")
        ]
    ).to_parquet(piece / "values.parquet")
    point = [0.0, 10.0, 20.0]
    pd.DataFrame(
        {
            **{k: [v] * 3 for k, v in common.items()},
            "point": point,
            "estimate": [0.1, 0.1, 0.1],
            "low": drift_low,
            "high": [0.3, 0.3, 0.3],
            "pointwise_low": drift_pw,
            "pointwise_high": [0.2, 0.2, 0.2],
        }
    ).to_parquet(piece / "drift_curves.parquet")
    truth = [
        {
            **UNIT,
            "kind": "SWR",
            "reading": "values",
            "name": "value",
            "past_kind": "",
            "point": np.nan,
            "truth": 0.0,
        },
        *(
            {
                **UNIT,
                "kind": "SWR",
                "reading": "drift_curves",
                "name": "s(trial)",
                "past_kind": "",
                "point": p,
                "truth": 0.0,
            }
            for p in point
        ),
    ]
    pd.DataFrame(truth).to_parquet(run / "truth" / "j16.parquet")
    return run


def test_the_measures_give_the_counts_worked_by_hand(tmp_path):
    runs = [
        # value 0.5 +/- 0.392 excludes 0; drift: the pointwise band excludes 0
        # at one point of three, the simultaneous band nowhere
        _run(tmp_path, 1, 0.5, [-0.1, -0.1, -0.1], [-0.05, 0.05, -0.05]),
        # value 0.1 +/- 0.392 holds 0; drift: the simultaneous band excludes 0
        # at the first point, the pointwise band at every point
        _run(tmp_path, 2, 0.1, [0.01, -0.1, -0.1], [0.02, 0.02, 0.02]),
    ]
    joined = pd.concat(
        [
            measures.with_truth(
                measures.unit_readings(run),
                pd.read_parquet(run / "truth" / "j16.parquet"),
            ).assign(**measures.run_record(run))
            for run in runs
        ]
    )
    curves = measures.per_curve(joined)
    null = measures.exclusion(curves).set_index("reading")
    assert null.loc["values", "n"] == 2
    assert null.loc["values", "n_excl_sim"] == 1
    assert null.loc["drift_curves", "n_excl_sim"] == 1
    assert null.loc["drift_curves", "n_excl_pointwise"] == 2
    assert null.loc["drift_curves", "mean_pointwise_share"] == pytest.approx(
        (1 / 3 + 1) / 2
    )
    low, high = measures.wilson(np.array([1]), np.array([2]))
    assert null.loc["values", "share_excl_sim_low"] == pytest.approx(low[0])
    rec = measures.recovery(curves).set_index("reading")
    assert rec.loc["values", "bias"] == pytest.approx(0.3)
    assert rec.loc["values", "rmse"] == pytest.approx(np.sqrt((0.25 + 0.01) / 2))
    assert rec.loc["values", "n_cover_whole"] == 1
    assert rec.loc["drift_curves", "bias"] == pytest.approx(0.1)
    assert rec.loc["drift_curves", "n_cover_whole"] == 1
    # the 95 % interval of a value is estimate +/- z se
    assert 0.5 - Z * 0.2 > 0 > 0.1 - Z * 0.2
