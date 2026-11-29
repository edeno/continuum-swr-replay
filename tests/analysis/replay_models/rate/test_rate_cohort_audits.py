"""Cohort-audit records for the rate runners (Family A/B + swr-contrast).

C3 regression guard for C1: the per-bin / contrast audits must attribute
`immobility<=0` and NaN stop-level-predictor drops to `n_drop_own_predictor_missing`
(model-specific), not silently fold them into `n_modeled`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.cohort_audit import DROP_FIELDS

SC = ["animal", "session_date", "epoch"]


def _reconciles(rec: dict) -> bool:
    return rec["n_in"] - sum(rec[f] for f in DROP_FIELDS) == rec["n_modeled"]


def _stop_table(n_per_session=20, n_immobility_bad=2, n_rewardbasis_nan=3, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for animal, session_date in [("a", 1), ("b", 2)]:
        n = n_per_session
        df = pd.DataFrame(
            {
                "animal": animal,
                "session_date": session_date,
                "epoch": "e",
                "immobility_duration_s": rng.uniform(5, 30, n),
                **{f"reward_history_rcos_{k}": rng.uniform(0, 1, n) for k in range(3)},
                "reward_history_incomplete": 0.0,
            }
        )
        frames.append(df)
    stop = pd.concat(frames, ignore_index=True)
    stop.loc[: n_immobility_bad - 1, "immobility_duration_s"] = (
        0.0  # immobility<=0 own-drop
    )
    stop.loc[
        n_immobility_bad : n_immobility_bad + n_rewardbasis_nan - 1,
        "reward_history_rcos_0",
    ] = np.nan  # basis-feature NaN own-drop (only reward-using models)
    return stop


def test_per_bin_records_attribute_own_drops():
    from continuum_swr_replay.analysis.replay_models.rate import (
        per_bin_rate_ladder as mod,
    )

    stop = _stop_table()
    total = len(stop)
    # Synthetic models: M0_const and M1_rew fit on 'non_local' for both sessions.
    models = pd.DataFrame(
        [
            {
                "model": m,
                "outcome": "non_local",
                "animal": a,
                "session_date": d,
                "epoch": "e",
                "n_stops": 15,
                "converged": True,
                "separated": False,
            }
            for m in ("M0_const", "M1_rew")
            for a, d in [("a", 1), ("b", 2)]
        ]
    )
    recs = mod.per_bin_cohort_records(models, stop)
    assert all(_reconciles(r) for r in recs)

    by = {(r["model"], r["population"]): r for r in recs}
    m0 = by[("M0_const", "non_local")]
    m1 = by[("M1_rew", "non_local")]
    # Const rung uses no reward history -> own drops are only the immobility<=0 stops.
    assert m0["n_drop_own_predictor_missing"] == 2
    # Reward rung additionally drops the NaN basis-feature stops.
    assert m1["n_drop_own_predictor_missing"] == 5
    # n_modeled is the fitter's stop count (2 sessions x 15), not "all stops of session".
    assert m0["n_modeled"] == 30
    assert m0["n_in"] == total


def test_per_stop_hierarchy_records_reconcile():
    from continuum_swr_replay.analysis.replay_models.rate import (
        per_stop_rate_model as mod,
    )

    rng = np.random.default_rng(1)
    frames = []
    for si, (a, d) in enumerate([("a", 1), ("b", 2)]):
        n = 60
        frames.append(
            pd.DataFrame(
                {
                    "animal": a,
                    "session_date": d,
                    "epoch": "e",
                    "stop_id": np.arange(si * n, (si + 1) * n),
                    "n_selected_events": rng.poisson(2, n).astype(float),
                    "immobility_duration_s": rng.uniform(5, 30, n),
                    **{
                        f"reward_history_rcos_{k}": rng.uniform(0, 1, n)
                        for k in range(3)
                    },
                    "reward_history_incomplete": 0.0,
                    "is_after_omission": rng.integers(0, 2, n).astype(float),
                    "did_last_completed_trip_switch_patch": rng.integers(
                        0, 2, n
                    ).astype(float),
                    "recent_trial_reward_rate": rng.uniform(0, 1, n),
                }
            )
        )
    stop = pd.concat(frames, ignore_index=True)
    stop.loc[0:1, "immobility_duration_s"] = 0.0
    _, _, recs = mod.fit_per_stop_rate_hierarchy(
        stop, {"non_local": "n_selected_events"}, run_cv=False
    )
    assert recs and all(_reconciles(r) for r in recs)
    # immobility<=0 stops are attributed as own drops.
    assert any(r["n_drop_own_predictor_missing"] >= 2 for r in recs)
