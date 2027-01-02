"""The behavior summary's rate values, read from a tiny made-up rate series run:
each value from its table, row and scale; a missing table, a partial run or a
held-out stage of other fits refuses; every value is pending as a draft."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate.models import ALL_MODELS
from continuum_swr_replay.analysis.replay_models.series_form import (
    DRAWN_CLOCK_ENDS_S,
)
from continuum_swr_replay.reported.behavior import rate
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.questions import tag_problems

ANIMALS = "a1,a2"
WHOLE = {"partial": False, "animals_planned": ANIMALS, "animals_read": ANIMALS}
SCALE_FILLER = {"per_bin_sd": 7.0, "per_raw_unit": 0.5, "per_visit_sd": 0.6}
"""Every value row not set by a test has its scale's number, so a value read
at the wrong scale shows."""
GRIDS = {
    "point": [0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 2.0, 3.0, 8.0],
    "time_since_arrival_s": [0.1, 0.2, 0.3, 0.4, 0.5],
    "lag_s": [0.01, 0.1, 1.0],
    "lag": list(range(1, 11)),
    "trials_since_block_change": [0, 1, 2, 4, 8],
    "visits_since_patch_entry": [0, 1, 2, 4, 8],
    "visits_until_patch_switch": [0, 1, 2, 4, 8],
}
DRIFT_GRID = [0, 30, 60, 90, 120, 150, 180, 210]
PLAN = {
    "sessions": {
        "a1": [["a1", "20200101", "02_r1"]],
        "a2": [["a2", "20200102", "02_r1"], ["a2", "20200103", "04_r2"]],
    },
    "kinds": ["swr", "no_swr", "kind"],
    "models": ["B7", "joint"],
    "model_terms": {m: list(ALL_MODELS[m].terms) for m in ("B7", "joint")},
    "settings": {"weak_prior_sd": 2.0},
    "fit_bys": ["animal"],
    "response": "real",
    "inputs": {"event_table": {"sha256": "abc", "hashed_at": "t"}},
    "n_draws": 200,
    "seed": 0,
    "not_analyzed": {"FIRST_EXPOSURE": [["a1", "20191231", "02_r1"]]},
}


def _summary_row(estimate: float, **extra) -> dict:
    return {
        "estimate": estimate,
        "low": estimate - 0.1,
        "high": estimate + 0.2,
        "n_animals": 2,
        "n_animals_same_sign": 2,
        "n_units_without_value": 0,
        "n_without_value_fit_not_kept": 0,
        **WHOLE,
        **extra,
    }


def _value_tables() -> dict[str, pd.DataFrame]:
    rows: dict[str, list[dict]] = {}
    for c in rate.COEFFICIENTS:
        for fit_by in ("animal",):
            name = f"values__over_animals__{fit_by}__{c.model}"
            for scale, filler in SCALE_FILLER.items():
                for tested in rate.TESTED.values():
                    key = (c.estimand, scale, tested)
                    if any(
                        (r["estimand_id"], r["scale"], r["tested"]) == key
                        for r in rows.get(name, [])
                    ):
                        continue
                    rows.setdefault(name, []).append(
                        {
                            "estimand_id": c.estimand,
                            "scale": scale,
                            "tested": tested,
                            **_summary_row(filler),
                        }
                    )
    # the reward coefficient read only as a ratio (rate.RATIO_COEFFICIENTS)
    for scale, filler in SCALE_FILLER.items():
        for tested in rate.TESTED.values():
            rows["values__over_animals__animal__joint"].append(
                {
                    "estimand_id": "rew",
                    "scale": scale,
                    "tested": tested,
                    **_summary_row(filler),
                }
            )
    return {name: pd.DataFrame(r) for name, r in rows.items()}


def _curve_tables() -> dict[str, pd.DataFrame]:
    rows: dict[str, list[dict]] = {}
    for curve in rate.CURVES:
        name = f"{curve.table}__over_animals__animal"
        grid = DRIFT_GRID if curve.table == "drift_curves" else GRIDS[curve.point]
        for where in curve.lines.values():
            for model, fit_by in ((curve.model, "animal"), ("B7", "animal")):
                for x in grid:
                    row = {
                        "model": model,
                        "fit_by": fit_by,
                        "term": "t",
                        "past_kind": "",
                        **where,
                        curve.point: float(x),
                        **_summary_row(0.5 if model == curve.model else 8.0),
                    }
                    if curve.clock is not None:
                        # the band of a clock curve is simultaneous over the
                        # clock's drawn range (series_readings.DRAWN_END)
                        row["drawn_end_s"] = DRAWN_CLOCK_ENDS_S[curve.clock]
                    if row not in rows.get(name, []):
                        rows.setdefault(name, []).append(row)
    return {name: pd.DataFrame(r) for name, r in rows.items()}


def _set(table: pd.DataFrame, values: dict, **where) -> None:
    """Set ``values`` on the one row of ``table`` with the columns ``where``."""
    mask = np.ones(len(table), dtype=bool)
    for column, wanted in where.items():
        mask &= (table[column] == wanted).to_numpy()
    assert mask.sum() == 1, where
    for column, value in values.items():
        table.loc[mask, column] = value


def _gains(difference: bool = True) -> pd.DataFrame:
    """The held-out summary of every term, each kind and (without
    ``difference``, as a summary made before it existed, not) SWR less No
    SWR."""
    kinds = ("SWR", "No SWR", "SWR minus No SWR")[: 3 if difference else 2]
    comparisons = [
        c
        for _, c in (
            *rsc.HELDOUT_TERMS,
            *rsc.SUPPLEMENT_HELDOUT_TERMS,
            *rsc.PATCH_SWITCH_HELDOUT_TERMS,
        )
    ] + [rate.RIVAL]
    return pd.DataFrame(
        [
            {
                "fit_by": fit_by,
                "comparison": comparison,
                "kind": kind,
                "n_folds": 5,
                "block_visits": 5,
                "n_animals_positive": 1,
                **_summary_row(0.01 if fit_by == "animal" else 5.0),
            }
            for fit_by in ("animal", "day")
            for comparison in comparisons
            for kind in kinds
        ]
    )


def tables() -> dict[str, pd.DataFrame]:
    """A whole run's summary tables, each row of a reading set by hand where a
    test checks it."""
    found = {
        "units": pd.DataFrame(
            {
                "status": ["converged", "converged", "max_iter"],
                "no_fit": ["", "one_kind_only", ""],
                **{k: [v] * 3 for k, v in WHOLE.items()},
            }
        ),
        "plain_rates": pd.DataFrame(
            [
                {
                    "animal": animal,
                    "fit_by": "animal",
                    "kind": kind,
                    "at_risk_s": 100.0,
                    "rate": rate,
                    **WHOLE,
                }
                for animal, kind, rate in (
                    ("ana", "SWR", 0.2),
                    ("ana", "No SWR", 0.8),
                    ("bob", "SWR", 0.3),
                    ("bob", "No SWR", 0.3),
                )
            ]
        ),
        "plain_rates__over_animals__session": pd.DataFrame(
            [
                {
                    "kind": kind,
                    "n_animals": 2,
                    "n_days": 3,
                    "n_sessions": 3,
                    "events": events,
                    "at_risk_s": 1200.5,
                    "visits": 40,
                    "bins": 80000,
                    **WHOLE,
                }
                for kind, events in (("SWR", 300), ("No SWR", 410))
            ]
        ),
        "plain_rates__over_animals__animal": pd.DataFrame(
            [
                {"kind": "SWR", **_summary_row(0.25)},
                {"kind": "No SWR", **_summary_row(0.34)},
            ]
        ),
        **_value_tables(),
        **_curve_tables(),
    }
    joint = found["values__over_animals__animal__joint"]
    _set(
        joint,
        {"estimate": 0.31, "low": 0.11, "high": 0.52, "n_animals_same_sign": 1},
        estimand_id="rew_at_event_times",
        scale="per_raw_unit",
        tested="SWR",
    )
    _set(
        found["values__over_animals__animal__B7"],
        {"estimate": 0.21},
        estimand_id="rew_at_event_times",
        scale="per_raw_unit",
        tested="SWR",
    )
    _set(
        found["values__over_animals__animal__joint"],
        {"estimate": 0.41},
        estimand_id="rew_at_event_times",
        scale="per_raw_unit",
        tested="SWR minus No SWR",
    )
    _set(
        found["values__over_animals__animal__Q-value"],
        {"estimate": -0.12, "low": -0.3, "high": 0.05},
        estimand_id="reward_belief_mean_chosen_arm_preoutcome",
        scale="per_visit_sd",
        tested="SWR minus No SWR",
    )
    clock = found["clock_curves__over_animals__animal"]
    for x in GRIDS["point"]:
        _set(
            clock,
            {"estimate": -x, "low": -x - 1, "high": -x + 1},
            model="joint",
            kind="SWR",
            term=rate.LEAVING_TERM,
            point=x,
        )
    history = found["history_curves__over_animals__animal"]
    _set(
        history,
        {"estimate": 1.7},
        model="joint",
        kind="SWR",
        past_kind="other",
        lag_s=0.1,
    )
    _set(
        history,
        {"estimate": 2.9},
        model="joint",
        kind="SWR",
        past_kind="same",
        lag_s=0.1,
    )
    lags = found["lag_curves__over_animals__animal"]
    _set(lags, {"estimate": -0.05}, model="joint", kind="No SWR", lag=5.0)
    _set(
        found["values__over_animals__animal__joint:unc"],
        {"estimate": 0.07},
        estimand_id="reward_belief_variance_chosen_arm_preoutcome",
        scale="per_visit_sd",
        tested="No SWR",
    )
    return _with_observed(found)


def _without_variants(
    found: dict[str, pd.DataFrame], gains: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """A run made before 2026-12-03: no variant of the joint model fitted."""
    variants = {
        c for _, c in (*rsc.SUPPLEMENT_HELDOUT_TERMS, *rsc.PATCH_SWITCH_HELDOUT_TERMS)
    }
    return (
        {
            k: v
            for k, v in found.items()
            if not k.endswith(("__joint:unc", "__joint:first-visit"))
        },
        gains[~gains["comparison"].isin(variants)],
    )


def write_run(root: Path, found: dict[str, pd.DataFrame], gains: pd.DataFrame):
    """The run folder and its held-out stage, from the tables ``found``."""
    run_dir = root / "run"
    (run_dir / "summaries").mkdir(parents=True)
    for name, table in found.items():
        table.to_parquet(run_dir / "summaries" / f"{name}.parquet")
    (run_dir / "run.json").write_text(json.dumps(PLAN))
    (run_dir / "manifest.json").write_text(
        json.dumps({"stages": {"fit": {"planned": 6, "ok": 5}}})
    )
    heldout = root / "earlier" / "heldout" / "folds5"
    (heldout / "summary").mkdir(parents=True)
    gains.to_parquet(heldout / "summary" / "gain_summary.parquet")
    (root / "earlier" / "run.json").write_text(json.dumps(PLAN))
    return run_dir, heldout


def build(tmp_path, found=None, gains=None) -> dict:
    run_dir, heldout = write_run(
        tmp_path,
        tables() if found is None else found,
        _gains() if gains is None else gains,
    )
    values = rate.rate_values(rate.read_rate_run(run_dir, heldout))
    return {v.key: v for v in values}


def test_each_value_is_read_from_its_table_row_and_scale(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    # the reward at the events' times: the model, the unit of the fit and the
    # kind each pick their row; the scale is the raw unit's
    assert got["rate_reward_at_events_joint_animal_swr"] == 0.31
    assert got["rate_reward_at_events_joint_animal_swr_low"] == 0.11
    assert got["rate_reward_at_events_joint_animal_swr_high"] == 0.52
    assert got["rate_reward_at_events_joint_animal_swr_animals_same_sign"] == 1
    assert got["rate_reward_at_events_joint_animal_swr_animals"] == 2
    assert got["rate_reward_at_events_base_animal_swr"] == 0.21
    assert got["rate_reward_at_events_joint_animal_difference"] == 0.41
    assert got["rate_reward_at_events_joint_animal_no_swr"] == 0.5
    # the value-only slope per SD of value over the visits
    assert got["rate_value_only_animal_difference"] == -0.12
    assert got["rate_value_only_animal_difference_low"] == -0.3
    # the series are fitted by animal (the lead's decision of 2026-12-11): no
    # value of the day fits is read
    assert not [k for k in got if "_day_" in k]
    # the uncertainty slope of joint:unc (it left the joint model, 2026-12-03)
    assert got["rate_uncertainty_animal_swr"] == SCALE_FILLER["per_visit_sd"]
    assert got["rate_uncertainty_animal_no_swr"] == 0.07
    assert got["rate_coefficients_not_stored"] == 0
    assert got["rate_well_sd_animal_swr"] == SCALE_FILLER["per_raw_unit"]
    # a clock curve read at the first, middle and last stored point of the
    # joint model inside its drawn range (0 to 3 s before leaving)
    assert got["rate_leaving_point_first"] == 0.1
    assert got["rate_leaving_point_middle"] == 0.5
    assert got["rate_leaving_point_last"] == 3.0
    assert got["rate_leaving_swr_last"] == -3.0
    assert got["rate_leaving_swr_middle_low"] == pytest.approx(-1.5)
    assert got["rate_leaving_no_swr_first"] == 0.5
    # after a No SWR event, the SWR rate is the SWR model's other-kind curve
    assert got["rate_after_no_swr_swr_middle"] == 1.7
    assert got["rate_after_swr_swr_middle"] == 2.9
    # the reward history at the declared lags; the drift at its declared visits
    assert got["rate_reward_history_point_five"] == 5.0
    assert got["rate_reward_history_no_swr_five"] == -0.05
    assert got["rate_drift_point_middle"] == 90.0
    assert "rate_reward_history_no_swr_three" not in got


def test_the_cohort_and_the_fits_health_are_counted_from_the_run(tmp_path):
    got = {k: v.value for k, v in build(tmp_path).items()}
    assert got["rate_animals"] == 2
    assert got["rate_sessions"] == 3
    assert got["rate_days"] == 3
    assert got["rate_visits"] == 40
    assert got["rate_at_risk_seconds"] == 1200.5
    assert (got["rate_events_swr"], got["rate_events_no_swr"]) == (300, 410)
    assert got["rate_sessions_left_out"] == 1
    assert (got["rate_fit_pieces_planned"], got["rate_fit_pieces_done"]) == (6, 5)
    # a fit with a cause of no fit, or not converged, is not counted converged
    assert (got["rate_unit_fits"], got["rate_unit_fits_converged"]) == (3, 1)
    assert (got["rate_plain_swr"], got["rate_plain_no_swr"]) == (0.25, 0.34)
    # the geometric mean of the animals' own ratios, 4 and 1
    assert got["rate_ratio_plain_no_swr_over_swr"] == pytest.approx(2.0)
    assert got["rate_ratio_plain_no_swr_over_swr_animals"] == 2


def test_the_heldout_gains_are_the_animal_fits_of_each_term_and_the_rival(tmp_path):
    gains = _gains()
    _set(
        gains,
        {"estimate": 0.002, "n_animals_positive": 2},
        fit_by="animal",
        comparison="Q-value against B7",
        kind="SWR",
    )
    _set(
        gains,
        {"estimate": -0.004, "n_animals_positive": 0},
        fit_by="animal",
        comparison=rate.RIVAL,
        kind="No SWR",
    )
    got = {k: v.value for k, v in build(tmp_path, gains=gains).items()}
    assert got["rate_heldout_value_swr"] == 0.002
    assert got["rate_heldout_value_swr_animals_positive"] == 2
    assert got["rate_heldout_value_against_history_no_swr"] == -0.004
    assert got["rate_heldout_value_against_history_no_swr_animals_positive"] == 0
    # the uncertainty left Figure 4j's terms (the lead's decision of
    # 2026-12-03): its gain is joint:unc against joint, with the other
    # variants' (rate.comparison.SUPPLEMENT_HELDOUT_TERMS, Figure S4i)
    assert got["rate_heldout_terms_not_stored"] == 0
    assert got["rate_heldout_variants_not_stored"] == 0
    words = {
        rate.HELDOUT_WORDS[c][0]
        for _, c in (*rsc.HELDOUT_TERMS, *rsc.SUPPLEMENT_HELDOUT_TERMS)
    }
    assert {"uncertainty", "value_smooth", "evidence"} <= words
    assert all(f"rate_heldout_{w}_swr" in got for w in words)


def test_the_heldout_difference_is_read_from_its_own_row(tmp_path):
    gains = _gains()
    _set(
        gains,
        {"estimate": -0.003, "n_animals_positive": 1},
        fit_by="animal",
        comparison="Q-value against B7",
        kind="SWR minus No SWR",
    )
    values = build(tmp_path, gains=gains)
    value = values["rate_heldout_value_difference"]
    assert value.value == -0.003
    assert values["rate_heldout_value_difference_animals_positive"].value == 1
    assert "each animal's difference in held-out gain" in value.description
    assert value.questions == values["rate_heldout_value_swr"].questions
    assert "rate_heldout_value_against_history_difference" in values
    assert values["rate_heldout_differences_not_stored"].value == 0


def test_a_summary_without_the_difference_counts_and_names_it(tmp_path):
    values = build(tmp_path, gains=_gains(difference=False))
    missing = values["rate_heldout_differences_not_stored"]
    assert "Value against reward history" in missing.description
    assert missing.value == len(
        [k for k in values if k.startswith("rate_heldout_") and k.endswith("_no_swr")]
    )
    assert "rate_heldout_value_swr" in values
    assert not [k for k in values if k.startswith("rate_heldout_value_difference")]


def test_the_variants_gains_and_slope_are_read_from_their_own_rows(tmp_path):
    gains = _gains()
    _set(
        gains,
        {"estimate": 0.003},
        fit_by="animal",
        comparison="joint:unc against joint",
        kind="SWR",
    )
    _set(
        gains,
        {"estimate": -0.002},
        fit_by="animal",
        comparison="joint:evidence against joint",
        kind="No SWR",
    )
    values = build(tmp_path, gains=gains)
    assert values["rate_heldout_uncertainty_swr"].value == 0.003
    assert values["rate_heldout_evidence_no_swr"].value == -0.002
    assert (
        "joint:unc against joint" in values["rate_heldout_uncertainty_swr"].description
    )
    assert values["rate_heldout_uncertainty_swr"].questions == ("3.19", "3.21")
    assert values["rate_heldout_value_smooth_swr"].figures == ("S4i",)
    assert "joint:unc" in values["rate_uncertainty_animal_swr"].description
    assert values["rate_uncertainty_animal_swr"].figures == ("S4e",)


def test_a_run_without_the_variants_counts_and_names_what_it_lacks(tmp_path):
    """A run made before 2026-12-03 has no variant: the builder reads every
    other value, and counts and names the uncertainty slope and the four
    variants' gains it cannot read."""
    found, gains = _without_variants(tables(), _gains())
    values = build(tmp_path, found=found, gains=gains)
    missing = values["rate_coefficients_not_stored"]
    assert missing.value == 2 and "uncertainty (joint:unc)" in missing.description
    assert "patch_first_visit (joint:first-visit)" in missing.description
    assert values["rate_heldout_patch_switch_not_stored"].value == len(
        rsc.PATCH_SWITCH_HELDOUT_TERMS
    )
    variants = values["rate_heldout_variants_not_stored"]
    assert variants.value == len(rsc.SUPPLEMENT_HELDOUT_TERMS) == 4
    assert "Uncertainty (joint:unc against joint)" in variants.description
    assert values["rate_heldout_terms_not_stored"].value == 0
    assert not [k for k in values if k.startswith("rate_uncertainty_")]
    assert not [k for k in values if k.startswith("rate_ratio_first_visit_")]
    assert not [
        k
        for k in values
        if k.startswith(("rate_heldout_uncertainty", "rate_heldout_evidence"))
    ]
    assert "rate_reward_at_events_joint_animal_swr" in values
    assert "rate_heldout_value_swr" in values


def test_a_term_the_heldout_summary_lacks_is_counted_and_named(tmp_path):
    gains = _gains()
    gains = gains[gains["comparison"] != "B3 against B1"]
    values = build(tmp_path, gains=gains)
    missing = values["rate_heldout_terms_not_stored"]
    assert missing.value == 1
    assert "Reward on this visit (B3 against B1)" in missing.description
    assert "rate_heldout_reward_swr" not in values
    assert "rate_heldout_reward_history_swr" in values


def test_a_rate_value_is_pending_for_its_tables_not_as_a_draft(tmp_path):
    values = build(tmp_path)
    assert len(values) > 600
    assert not hasattr(rate, "DRAFT_NOTE")
    assert not any("draft" in (v.pending or "") for v in values.values())
    # the made-up tables have no provenance record: stale, named
    assert "has no provenance record" in values["rate_animals"].pending


def test_a_row_with_units_without_a_value_makes_its_values_pending(tmp_path):
    found = tables()
    _set(
        found["values__over_animals__animal__joint"],
        {"n_units_without_value": 1, "n_without_value_fit_not_kept": 1},
        estimand_id="well_sd",
        scale="per_raw_unit",
        tested="No SWR",
    )
    values = build(tmp_path, found=found)
    note = values["rate_well_sd_animal_no_swr_high"].pending
    assert "1 units of the fit have no value (fit not kept 1)" in note
    assert "units of the fit" not in values["rate_well_sd_animal_swr"].pending


def test_a_missing_table_refuses_naming_it(tmp_path):
    found = tables()
    del found["drift_curves__over_animals__animal"]
    with pytest.raises(FileNotFoundError, match="drift_curves__over_animals__animal"):
        build(tmp_path, found=found)


def test_a_partial_run_refuses(tmp_path):
    found = tables()
    found["units"].loc[0, "partial"] = True
    with pytest.raises(ValueError, match="'units' is partial"):
        build(tmp_path, found=found)


def test_a_summary_over_fewer_animals_than_planned_refuses(tmp_path):
    gains = _gains()
    gains["animals_read"] = "a1"
    with pytest.raises(ValueError, match="'gain_summary' is over the animals a1"):
        build(tmp_path, gains=gains)


def test_a_heldout_stage_of_other_fits_refuses(tmp_path):
    run_dir, heldout = write_run(tmp_path, tables(), _gains())
    other = {**PLAN, "models": ["B7"]}
    (tmp_path / "earlier" / "run.json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="differ in models"):
        rate.read_rate_run(run_dir, heldout)


def test_a_declared_reading_point_off_the_stored_grid_refuses(tmp_path):
    found = tables()
    drift = found["drift_curves__over_animals__animal"]
    found["drift_curves__over_animals__animal"] = drift[drift["point"] != 90]
    with pytest.raises(ValueError, match=r"reading points \[90.0\]"):
        build(tmp_path, found=found)


def _past_the_drawn_end(table: pd.DataFrame, point: str, **where) -> pd.DataFrame:
    """``table`` with the rows ``where`` moved off 8 s onto 7.5 s and copied
    onto 8.4, 20 and 56 s: a stored arrival grid that runs past the drawn end
    (8 s), as a run with the 60 s arrival range has."""
    mask = np.ones(len(table), dtype=bool)
    for column, wanted in where.items():
        mask &= (table[column] == wanted).to_numpy()
    at_end = mask & (table[point] == 8.0).to_numpy()
    moved = table.copy()
    moved.loc[at_end, point] = 7.5
    copies = [table[at_end].assign(**{point: x}) for x in (8.4, 20.0, 56.0)]
    return pd.concat([moved, *copies], ignore_index=True)


def test_a_clock_curve_is_read_inside_its_drawn_range(tmp_path):
    """A stored arrival grid past the drawn end (8 s): the last reading point
    is the last grid point at or before 8 s, and a reading nearest 8 s takes
    the nearest point of the drawn range, not 8.4 s."""
    found = tables()
    name = "clock_curves__over_animals__animal"
    found[name] = _past_the_drawn_end(found[name], "point", term=rate.ARRIVAL_TERM)
    name = "reward_effect_curves__over_animals__animal"
    table = found[name]
    found[name] = pd.concat(
        [
            table,
            *(
                table[table["time_since_arrival_s"] == 0.5].assign(
                    time_since_arrival_s=x
                )
                for x in (3.0, 7.5, 8.4, 20.0, 56.0)
            ),
        ],
        ignore_index=True,
    )
    values = build(tmp_path, found=found)
    got = {k: v.value for k, v in values.items()}
    assert got["rate_visit_time_point_last"] == 7.5
    assert got["rate_reward_curve_point_last"] == 7.5
    assert got["rate_visit_time_point_first"] == 0.1
    assert got["rate_kind_clock_arrival_point_late"] == 7.5
    assert got["rate_clock_difference_arrival_point_late"] == 7.5
    assert "of the drawn range (0 to 8 s" in (
        values["rate_visit_time_point_last"].description
    )
    # the leaving curve: its grid's last point inside 0 to 3 s
    assert got["rate_leaving_point_last"] == 3.0


def test_a_curve_on_another_axis_keeps_its_stored_grid_s_ends(tmp_path):
    """A curve that is not on a visit clock (the rate after a past event, by
    its lag) is read at its stored grid's ends, however far they run."""
    found = tables()
    name = "history_curves__over_animals__animal"
    table = found[name]
    found[name] = pd.concat(
        [table, table[table["lag_s"] == 1.0].assign(lag_s=30.0)], ignore_index=True
    )
    got = {k: v.value for k, v in build(tmp_path, found=found).items()}
    assert got["rate_after_swr_point_first"] == 0.01
    assert got["rate_after_swr_point_middle"] == 1.0
    assert got["rate_after_swr_point_last"] == 30.0


def test_a_clock_curve_banded_over_another_range_refuses(tmp_path):
    """A run summarized before the rule of 2026-12-10 (no ``drawn_end_s``:
    its clock bands are simultaneous over the whole stored grid) refuses."""
    found = tables()
    name = "clock_curves__over_animals__animal"
    found[name] = found[name].drop(columns="drawn_end_s")
    with pytest.raises(ValueError, match="not simultaneous over the drawn range"):
        build(tmp_path, found=found)


def test_the_run_s_epochs_are_named_as_the_register_names_them():
    assert rate.run_epoch_ids(PLAN) == [
        "a120200101_02_r1_HPC",
        "a220200102_02_r1_HPC",
        "a220200103_04_r2_HPC",
    ]


def test_the_heldout_terms_are_the_figure_s_and_their_tags_are_known():
    assert rate.HELDOUT_TERMS is rsc.HELDOUT_TERMS
    # a word for each term of S4p and each variant of Figure S4i, and
    # for no other comparison (the uncertainty's old adjusted reading left
    # with it, the lead's decision of 2026-12-03)
    assert set(rate.HELDOUT_WORDS) == {
        c
        for _, c in (
            *rsc.HELDOUT_TERMS,
            *rsc.SUPPLEMENT_HELDOUT_TERMS,
            *rsc.PATCH_SWITCH_HELDOUT_TERMS,
        )
    }
    rate_tags = {k: t for k, t in TAGS.items() if k.startswith("rate_")}
    assert rate_tags
    for tags in rate_tags.values():
        assert tag_problems(tags.questions, tags.figures) == []


def _observed_rows() -> pd.DataFrame:
    """Each animal's observed rates, every visit together: arrival cells of
    0.5 s to 8.5 s, leaving cells of 0.25 s to 2.25 s."""
    rows = []
    for kind, scale in (("SWR", 1.0), ("No SWR", 2.0)):
        for animal, factor in (("a1", 1.0), ("a2", 3.0)):
            for j in range(17):
                start = 0.5 * j
                events = scale * factor * (8 if j == 6 else (9 if j == 16 else 1))
                rows.append(
                    {"animal": animal, "kind": kind, "axis": "arrival", "state": "all",
                     "cell": j, "point": start + 0.25, "cell_start_s": start,
                     "visits": 160 - 10 * j,
                     "cell_end_s": start + 0.5, "events": events, "at_risk_s": 2.0,
                     "rate": events / 2.0}
                )  # fmt: skip
            for j in range(9):
                start = 0.25 * j
                events = {0: 1.0, 7: 4.0 * factor}.get(j, 2.0)
                rows.append(
                    {"animal": animal, "kind": kind, "axis": "leaving", "state": "all",
                     "cell": j, "point": start + 0.125, "cell_start_s": start,
                     "visits": 10,
                     "cell_end_s": start + 0.25, "events": events, "at_risk_s": 1.0,
                     "rate": events}
                )  # fmt: skip
    return pd.DataFrame(rows).assign(**WHOLE)


def _observed_summary(rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["kind", "axis", "state", "cell", "point", "cell_start_s", "cell_end_s"]
    out = rows.groupby(keys, as_index=False)["rate"].mean()
    out = out.rename(columns={"rate": "estimate"})
    return out.assign(low=out["estimate"] - 0.1, high=out["estimate"] + 0.1, **WHOLE)


#: Each animal's slope of the per-unit clock curves: the curve at a point
#: ``x`` is ``slope * x`` (a hand-checkable contrast).
SLOPES = {
    ("a1", "SWR"): 0.1,
    ("a2", "SWR"): 0.3,
    ("a1", "No SWR"): 0.2,
    ("a2", "No SWR"): 0.2,
    ("a1", rate.KIND_MODEL): 0.2,
    ("a2", rate.KIND_MODEL): 0.4,
}


def _unit_clock_curves() -> pd.DataFrame:
    rows = [
        {
            "animal": animal,
            "session_date": "",
            "epoch": "",
            "fit_by": "animal",
            "kind": kind,
            "model": model,
            "settings": "s",
            "term": term,
            "point": x,
            "estimate": slope * x,
            "why_no_value": "",
        }  # fmt: skip
        for (animal, kind), slope in SLOPES.items()
        for model in ("joint", "B7")
        for term in (rate.ARRIVAL_TERM, rate.LEAVING_TERM)
        for x in GRIDS["point"]
    ]
    return pd.DataFrame(rows).assign(**WHOLE)


def _event_rule_drop() -> pd.DataFrame:
    rows = [
        {
            "animal": animal,
            "fit_by": "animal",
            "kind": kind,
            "centered": True,
            "point": x,
            "log_rate_drop": {0.2: -0.1 * k, 2.0: 0.05}.get(x, 0.0),
        }  # fmt: skip
        for k, animal in enumerate(("a1", "a2"), start=1)
        for kind in ("SWR", "No SWR")
        for x in GRIDS["point"]
    ]
    return pd.DataFrame(rows).assign(**WHOLE)


def _observed_count_rows() -> pd.DataFrame:
    """Each animal's observed rates on the first three visits since a patch
    switch (read with the content shares, ``test_content_rates.py``)."""
    rows = [
        {"animal": animal, "kind": kind, "count": "visits_since_patch_entry",
         "n": float(n), "at_risk_s": 10.0, "visits": 5, "events": 2.0,
         "rate": 0.2, "why_no_rate": ""}
        for kind in ("SWR", "No SWR")
        for animal in ("a1", "a2")
        for n in range(3)
    ]  # fmt: skip
    return pd.DataFrame(rows).assign(**WHOLE)


def _with_observed(found: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    rows = _observed_rows()
    return {
        **found,
        rate.OBSERVED_COUNT_RATES: _observed_count_rows(),
        "clock_curves": _unit_clock_curves(),
        "event_rule_drop": _event_rule_drop(),
        "observed_rates": rows,
        "observed_rates__over_animals__animal": _observed_summary(rows),
    }


def test_the_observed_rates_are_read_in_their_cells(tmp_path):
    got = {k: v.value for k, v in build(tmp_path).items()}
    # the first second: each animal 2 events over 4 s, 6 over 4 s; the mean
    assert got["rate_observed_first_second_swr"] == pytest.approx(1.0)
    assert got["rate_observed_first_second_no_swr"] == pytest.approx(2.0)
    assert got["rate_observed_first_second_swr_animals"] == 2
    # the highest cell drawn is 3 to 3.5 s; the cell at 8 to 8.5 s is higher
    # but not drawn
    assert got["rate_observed_peak_swr"] == pytest.approx((8 + 24) / 2 / 2)
    assert got["rate_observed_peak_swr_time"] == 3.25
    assert got["rate_observed_peak_swr_low"] == pytest.approx(8 - 0.1)
    assert got["rate_observed_last_drawn_swr"] == pytest.approx(1.0)
    # before leaving: a1 1 / 4, a2 1 / 12
    assert got["rate_observed_leaving_ratio_swr_lowest"] == pytest.approx(1 / 12)
    assert got["rate_observed_leaving_ratio_swr_highest"] == pytest.approx(1 / 4)
    assert got["rate_observed_leaving_ratio_no_swr_animals"] == 2


def test_the_text_s_ratios_are_exp_of_the_stored_log_values(tmp_path):
    found = tables()
    history = found["history_curves__over_animals__animal"]
    _set(
        history,
        {"estimate": 3.0, "low": 2.0, "high": 4.0},
        model="joint",
        kind="No SWR",
        past_kind="same",
        lag_s=0.1,
    )
    _set(
        history,
        {"estimate": -0.5, "low": -0.9, "high": -0.1},
        model="joint",
        kind="No SWR",
        past_kind="same",
        lag_s=1.0,
    )
    _set(
        history,
        {"estimate": np.log(3.0), "low": 0.0, "high": np.log(6.0)},
        model="joint",
        kind=rate.KIND_MODEL,
        past_kind="SWR",
        lag_s=0.01,
    )
    values = build(tmp_path, found=found)
    got = {k: v.value for k, v in values.items()}
    assert got["rate_ratio_reward_at_events_joint_swr"] == pytest.approx(np.exp(0.31))
    assert got["rate_ratio_reward_at_events_joint_swr_low"] == pytest.approx(
        np.exp(0.11)
    )
    assert got["rate_ratio_reward_at_events_joint_swr_animals_same_sign"] == 1
    assert got["rate_ratio_reward_plain_joint_no_swr"] == pytest.approx(np.exp(0.5))
    # the highest point of the SWR rate after a SWR event (2.9 at 0.1 s)
    assert got["rate_ratio_after_swr_swr_peak"] == pytest.approx(np.exp(2.9))
    assert got["rate_ratio_after_swr_swr_peak_lag"] == pytest.approx(100.0)
    assert values["rate_ratio_after_swr_swr_peak_lag"].unit == "ms"
    # No SWR after No SWR: its highest point (0.1 s), and its lowest point
    # after it (1 s), not the first lag's before it
    assert got["rate_ratio_after_no_swr_no_swr_peak"] == pytest.approx(np.exp(3.0))
    assert got["rate_ratio_after_no_swr_no_swr_peak_high"] == pytest.approx(np.exp(4))
    assert got["rate_ratio_after_no_swr_no_swr_trough"] == pytest.approx(np.exp(-0.5))
    assert got["rate_ratio_after_no_swr_no_swr_trough_low"] == pytest.approx(
        np.exp(-0.9)
    )
    assert got["rate_ratio_after_no_swr_no_swr_trough_high"] == pytest.approx(
        np.exp(-0.1)
    )
    assert got["rate_ratio_after_no_swr_no_swr_trough_lag"] == pytest.approx(1000.0)
    assert values["rate_ratio_after_no_swr_no_swr_trough"].figures == ("6b",)
    # the kind model at its first lag
    assert got["rate_ratio_next_kind_after_swr_first"] == pytest.approx(3.0)
    assert got["rate_ratio_next_kind_after_swr_first_high"] == pytest.approx(6.0)
    assert got["rate_ratio_next_kind_after_swr_first_lag"] == pytest.approx(10.0)
    assert values["rate_ratio_next_kind_after_swr_first"].figures == ("6c",)
    assert values["rate_observed_peak_swr"].figures == ("4a",)


def test_the_kind_model_s_clock_curves_are_read_as_ratios_at_the_nearest_points(
    tmp_path,
):
    found = tables()
    clock = found["clock_curves__over_animals__animal"]
    _set(
        clock,
        {"estimate": np.log(2.0), "low": 0.0, "high": np.log(4.0)},
        model="joint",
        kind=rate.KIND_MODEL,
        term=rate.ARRIVAL_TERM,
        point=3.0,
    )
    values = build(tmp_path, found=found)
    got = {k: v.value for k, v in values.items()}
    # 3 s is read at 3 s, 8 s at 8 s; 0.25 s at 0.2 s (a tie)
    assert got["rate_kind_clock_arrival_point_middle"] == 3.0
    assert got["rate_kind_clock_arrival_kind_model_middle"] == pytest.approx(2.0)
    assert got["rate_kind_clock_arrival_kind_model_middle_high"] == pytest.approx(4.0)
    assert got["rate_kind_clock_leaving_point_quarter_second"] == 0.2
    assert got["rate_clock_difference_leaving_point_two_seconds"] == 2.0
    assert values["rate_kind_clock_arrival_kind_model_middle"].unit == "odds ratio"
    assert "fixed settings" in values["rate_kind_clock_arrival_point_late"].description


def test_the_clock_contrasts_are_each_animal_fit_s_then_the_mean(tmp_path):
    got = {k: v.value for k, v in build(tmp_path).items()}
    # late against middle: slope * (8 - 3); SWR 0.5 and 1.5, mean 1
    assert got["rate_clock_late_against_middle_swr"] == pytest.approx(np.exp(1.0))
    assert got["rate_clock_late_against_middle_kind_model"] == pytest.approx(
        np.exp(5 * 0.3)
    )
    # SWR minus No SWR, animal by animal: (0.1 - 0.2) * 5 and (0.3 - 0.2) * 5
    assert got["rate_clock_late_against_middle_difference"] == pytest.approx(1.0)
    assert got["rate_clock_late_against_middle_swr_animals_same_sign"] == 2
    # before leaving: slope * (0.2 - 2.0)
    assert got["rate_clock_leaving_against_earlier_no_swr"] == pytest.approx(
        np.exp(0.2 * -1.8)
    )
    # the event rule alone: a1 -0.1 - 0.05, a2 -0.2 - 0.05
    assert got["rate_rule_drop_leaving_against_earlier_swr"] == pytest.approx(
        np.exp(-0.2)
    )
    assert got["rate_rule_drop_leaving_against_earlier_swr_lowest"] == pytest.approx(
        np.exp(-0.25)
    )
    # the visits still at risk from 3 s: 100 of 160 in each animal; from 7 s 20
    assert got["rate_observed_visits_at_risk_three"] == pytest.approx(100 / 160)
    assert got["rate_observed_visits_at_risk_seven"] == pytest.approx(20 / 160)


def test_the_value_slopes_are_read_as_rate_ratios(tmp_path):
    found = tables()
    _set(
        found["values__over_animals__animal__Q-value"],
        {"estimate": np.log(0.9), "low": np.log(0.8), "high": 0.0},
        estimand_id="reward_belief_mean_chosen_arm_preoutcome",
        scale="per_visit_sd",
        tested="SWR",
    )
    values = build(tmp_path, found=found)
    got = {k: v.value for k, v in values.items()}
    assert got["rate_ratio_value_only_swr"] == pytest.approx(0.9)
    assert got["rate_ratio_value_only_swr_low"] == pytest.approx(0.8)
    assert got["rate_ratio_value_only_swr_high"] == pytest.approx(1.0)
    # the joint model's value in unrewarded time, per SD of value over visits
    assert got["rate_ratio_value_unrewarded_time_joint_no_swr"] == pytest.approx(
        np.exp(SCALE_FILLER["per_visit_sd"])
    )
    assert values["rate_ratio_value_only_swr"].figures == ("S4d",)
    assert values["rate_ratio_value_only_swr"].questions == ("3.18",)
    assert values["rate_ratio_value_rewarded_time_joint_swr"].figures == ()
