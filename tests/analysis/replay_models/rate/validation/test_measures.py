"""The validation's measures on hand-made stored readings, with the counts
worked by hand (``measures``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate.validation import measures as vm

Z = vm.Z


def _unit(animal: str, fit_by: str = "animal", day: str = "") -> dict:
    return {"animal": animal, "session_date": day, "epoch": "", "fit_by": fit_by}


def _run(
    root: Path,
    seed: int,
    values: dict,
    drift: dict | None = None,
    truth_value: float = 0.0,
    summary: dict | None = None,
) -> Path:
    """A run folder. ``values``: (animal, model) -> (estimate per raw unit,
    why_no_value), se 0.2 (the per-SD estimate is 10 times it); ``drift``:
    (animal, model) -> (low, pointwise_low, visits) at three points (high 0.3,
    pointwise high 0.2, estimate 0.1); ``summary``: model -> (estimate, low,
    high) of the value over the animals."""
    run = root / f"r__response-simulated-nothing_planted-{seed}"
    (run / "truth").mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps({"response": f"simulated:nothing_planted:{seed}", "run_id": "r"})
    )
    truth = []
    for (animal, model), (estimate, why) in values.items():
        piece = run / "readings" / f"{animal}__swr__{model}__animal"
        piece.mkdir(parents=True, exist_ok=True)
        common = {**_unit(animal), "kind": "SWR", "model": model, "why_no_value": why}
        pd.DataFrame(
            [
                {
                    **common,
                    "estimand_id": "value",
                    "scale": scale,
                    "estimate": estimate * factor,
                    "se": 0.2 * factor,
                }
                for scale, factor in (("per_bin_sd", 10.0), ("per_raw_unit", 1.0))
            ]
        ).to_parquet(piece / "values.parquet")
        if drift and (animal, model) in drift:
            low, pointwise_low, visits = drift[animal, model]
            pd.DataFrame(
                {
                    **{k: [v] * 3 for k, v in common.items()},
                    "point": [0.0, 10.0, 20.0],
                    "estimate": [0.1] * 3,
                    "low": low,
                    "high": [0.3] * 3,
                    "pointwise_low": pointwise_low,
                    "pointwise_high": [0.2] * 3,
                    "visits_omission": visits,
                }
            ).to_parquet(piece / "drift_curves.parquet")
    for animal in {a for a, _ in values}:
        truth.append(
            {
                **_unit(animal),
                "kind": "SWR",
                "reading": "values",
                "name": "value",
                "past_kind": "",
                "point": np.nan,
                "truth": truth_value,
            }
        )
        truth += [
            {
                **_unit(animal),
                "kind": "SWR",
                "reading": "drift_curves",
                "name": "s(trial)",
                "past_kind": "",
                "point": p,
                "truth": 0.0,
            }
            for p in (0.0, 10.0, 20.0)
        ]
    pd.DataFrame(truth).to_parquet(run / "truth" / "all.parquet")
    if summary:
        (run / "summaries").mkdir()
        for model, (estimate, low, high) in summary.items():
            pd.DataFrame(
                {
                    "estimand_id": ["value"] * 2,
                    "scale": ["per_raw_unit", "per_bin_sd"],
                    "tested": ["SWR"] * 2,
                    "estimate": [estimate, 99.0],
                    "low": [low, 98.0],
                    "high": [high, 100.0],
                }
            ).to_parquet(
                run / "summaries" / f"values__over_animals__animal__{model}.parquet"
            )
    return run


def test_the_measures_give_the_counts_worked_by_hand(tmp_path):
    runs = [
        # data set 1: value 0.5 +/- 0.392 excludes 0 (both models); drift: the
        # pointwise band excludes 0 at one point of three, the simultaneous
        # band nowhere; the third point has no data
        _run(
            tmp_path / "a",
            1,
            {("rat", "M1"): (0.5, ""), ("rat", "M2"): (0.5, "")},
            {("rat", "M1"): ([-0.1, -0.1, 0.05], [-0.05, 0.05, 0.05], [3, 3, 0])},
        ),
        # data set 2: value 0.1 holds 0; M2 has no value (left out); drift:
        # the simultaneous band excludes 0 only at the point without data
        _run(
            tmp_path / "b",
            2,
            {("rat", "M1"): (0.1, ""), ("rat", "M2"): (np.nan, "fit not kept: x")},
            {("rat", "M1"): ([-0.1, -0.1, 0.01], [-0.05, -0.05, 0.02], [3, 3, 0])},
        ),
    ]
    out = vm.tables(runs)
    null = out["exclusion"].set_index(["model", "reading"])
    # counted per model: n is data sets x units of that model, never pooled
    assert null.loc[("M1", "values"), "n"] == 2
    assert null.loc[("M1", "values"), "n_excl_sim"] == 1
    assert null.loc[("M2", "values"), "n"] == 1  # the unit without a value is out
    assert null.loc[("M2", "values"), "n_excl_sim"] == 1
    # on the points with data: data set 1 excludes 0 pointwise at one of two
    assert null.loc[("M1", "drift_curves"), "n_excl_sim"] == 0
    assert null.loc[("M1", "drift_curves"), "n_excl_pointwise"] == 1
    assert null.loc[("M1", "drift_curves"), "mean_pointwise_share"] == pytest.approx(
        (1 / 2 + 0) / 2
    )
    # on the whole grid both data sets exclude 0 at the point without data
    assert null.loc[("M1", "drift_curves"), "grid_n_excl_sim"] == 2
    low, high = vm.wilson(np.array([1]), np.array([2]))
    assert null.loc[("M1", "values"), "share_excl_sim_low"] == pytest.approx(low[0])
    rec = out["recovery"].set_index(["model", "reading"])
    # bias is signed, from the per-raw-unit scale (not the per-SD one)
    assert rec.loc[("M1", "values"), "bias"] == pytest.approx(0.3)
    assert rec.loc[("M1", "values"), "rmse"] == pytest.approx(
        np.sqrt((0.25 + 0.01) / 2)
    )
    assert rec.loc[("M1", "values"), "n_cover_whole"] == 1
    assert np.isnan(rec.loc[("M1", "values"), "detection"])  # the truth is zero
    no_value = out["no_value"].set_index(["model", "reading", "reason"])
    assert no_value.loc[("M2", "values", "fit not kept"), "n"] == 1
    # the 95 % interval of a value is estimate +/- z se
    assert Z == pytest.approx(1.959964, abs=1e-6)


def test_detection_is_counted_where_the_effect_is_planted(tmp_path):
    runs = [
        _run(tmp_path / f"s{s}", s, {("rat", "M1"): (e, "")}, truth_value=0.4)
        for s, e in ((1, 0.9), (2, 0.5), (3, 0.1))
    ]
    rec = vm.tables(runs)["recovery"].set_index("reading").loc["values"]
    assert rec["n_detect"] == 2  # 0.9 and 0.5 exclude 0 with se 0.2; 0.1 does not
    assert rec["detection"] == pytest.approx(2 / 3)
    assert rec["truth_mean"] == pytest.approx(0.4)
    assert rec["bias"] == pytest.approx(np.mean([0.5, 0.1, -0.3]))
    assert vm.tables(runs)["exclusion"].empty


def test_a_truth_below_the_tolerance_is_zero(tmp_path):
    tiny = vm.tables(
        [_run(tmp_path / "t", 1, {("rat", "M1"): (0.5, "")}, truth_value=1e-13)]
    )
    assert len(tiny["exclusion"]) == 1
    small = vm.tables(
        [_run(tmp_path / "s", 1, {("rat", "M1"): (0.5, "")}, truth_value=1e-3)]
    )
    assert small["exclusion"].empty


def test_a_reading_without_a_truth_is_refused(tmp_path):
    run = _run(tmp_path, 1, {("rat", "M1"): (0.5, "")})
    truth = pd.read_parquet(run / "truth" / "all.parquet")
    truth[truth["reading"] != "values"].to_parquet(run / "truth" / "all.parquet")
    with pytest.raises(ValueError, match="no truth"):
        vm.tables([run])


def test_the_truth_over_animals_is_over_the_units_with_a_value(tmp_path):
    """Three animals with planted values 0.2, 0.4 and 0.9; the third has no
    value, so the summary's truth is the mean of the first two, 0.3; a
    summary interval that holds 0.3 and excludes 0 covers and detects."""
    runs = []
    for seed in (1, 2):
        run = _run(
            tmp_path / f"o{seed}",
            seed,
            {
                ("a1", "M1"): (0.2, ""),
                ("a2", "M1"): (0.4, ""),
                ("a3", "M1"): (np.nan, "fit not kept: x"),
            },
            summary={"M1": (0.3, 0.1, 0.5) if seed == 1 else (0.0, -0.2, 0.2)},
        )
        truth = pd.read_parquet(run / "truth" / "all.parquet")
        planted = {"a1": 0.2, "a2": 0.4, "a3": 0.9}
        mine = truth["reading"] == "values"
        truth.loc[mine, "truth"] = truth.loc[mine, "animal"].map(planted)
        truth.to_parquet(run / "truth" / "all.parquet")
        runs.append(run)
    out = vm.tables(runs)
    rec = out["over_animals_recovery"].set_index("reading").loc["values"]
    assert rec["n"] == 2  # data sets
    assert rec["bias"] == pytest.approx(np.mean([0.0, -0.3]))
    assert rec["n_cover"] == 1
    assert rec["n_detect"] == 1
    assert out["over_animals_exclusion"].empty


def test_the_exclusion_over_animals_counts_data_sets(tmp_path):
    runs = [
        _run(
            tmp_path / f"e{s}",
            s,
            {("a1", "M1"): (0.1, ""), ("a2", "M1"): (0.1, "")},
            summary={"M1": interval},
        )
        for s, interval in (
            (1, (0.3, 0.1, 0.5)),
            (2, (0.0, -0.2, 0.2)),
            (3, (0.0, -0.1, 0.1)),
        )
    ]
    null = vm.tables(runs)["over_animals_exclusion"].set_index("reading").loc["values"]
    assert null["n"] == 3 and null["n_excl"] == 1


def test_a_reading_with_no_point_with_data_is_counted_not_dropped(tmp_path):
    """A drift curve whose band excludes 0 everywhere but has no point with
    data: counted in ``n_no_points_with_data`` and in the whole-grid
    measures, not left out of the tables; a reading without a value is
    counted beside ``n`` (``n_no_value``)."""
    run = _run(
        tmp_path,
        1,
        {("rat", "M1"): (0.5, ""), ("rat", "M2"): (np.nan, "fit not kept: x")},
        {("rat", "M1"): ([0.05, 0.05, 0.05], [0.05, 0.05, 0.05], [0, 0, 0])},
    )
    out = vm.tables([run])
    null = out["exclusion"].set_index(["model", "reading"])
    drift = null.loc[("M1", "drift_curves")]
    assert drift["n_readings"] == 1 and drift["n"] == 0
    assert drift["n_no_points_with_data"] == 1
    assert drift["grid_n"] == 1 and drift["grid_n_excl_sim"] == 1
    m2 = null.loc[("M2", "values")]
    assert (m2["n_readings"], m2["n_no_value"], m2["n"]) == (1, 1, 0)
    rec = out["recovery"].set_index(["model", "reading"])
    assert rec.loc[("M1", "drift_curves"), "n_no_points_with_data"] == 1
    axis = out["along_axis"]
    assert (axis["n_with_data"] == 0).all() and (axis["n"] == 1).all()


def test_the_summaries_over_animals_are_refused_without_truth_and_say_why(tmp_path):
    run = _run(
        tmp_path / "one",
        1,
        {("a1", "M1"): (0.2, "")},
        summary={"M1": (0.2, np.nan, np.nan)},
    )
    out = vm.tables([run])
    rec = out["over_animals_recovery"].set_index("reading").loc["values"]
    assert rec["reason"] == vm.ONE_ANIMAL
    assert (rec["n_readings"], rec["n_no_interval"], rec["n"]) == (1, 1, 0)
    # no summary at all is said, not an empty table
    bare = _run(tmp_path / "bare", 2, {("a1", "M1"): (0.2, "")})
    none = vm.tables([bare])["over_animals_recovery"]
    assert list(none["reason"]) == [vm.NO_SUMMARY]
    # a summary row of a model with no unit reading has no truth: refused
    other = _run(
        tmp_path / "other",
        3,
        {("a1", "M1"): (0.2, "")},
        summary={"M9": (0.2, 0.1, 0.3)},
    )
    with pytest.raises(ValueError, match="no truth"):
        vm.tables([other])


@pytest.mark.parametrize(
    ("reading", "name", "point"),
    [("values", "value", np.nan), ("reward_effect_curves", "", 0.5)],
)
def test_the_difference_of_the_kinds_truth_is_over_the_units_with_both(
    reading, name, point
):
    """Of a value, and of a curve at a point: the difference SWR minus No SWR over the animals takes the units where
    both kinds have a value: animal a1 has days d1 (SWR 1, No SWR 0) and d2
    (SWR 3, No SWR without a value); the difference is 1 (d1 only), not
    mean(1, 3) - 0 = 2."""
    rows = []
    for day, kind, truth, why in (
        ("d1", "SWR", 1.0, ""),
        ("d1", "No SWR", 0.0, ""),
        ("d2", "SWR", 3.0, ""),
        ("d2", "No SWR", 0.0, "fit not kept: x"),
    ):
        rows.append(
            {
                **_unit("a1", "day", day),
                "kind": kind,
                "model": "M1",
                "reading": reading,
                "name": name,
                "past_kind": "",
                "point": point,
                "truth": truth,
                "why_no_value": why,
            }
        )
    truth = vm._summary_truth(pd.DataFrame(rows))
    diff = truth[truth["kind"] == vm.DIFFERENCE]["truth"]
    assert list(diff) == [pytest.approx(1.0)]


def _joined_level(truths: dict) -> pd.DataFrame:
    """Hand joined readings of the level after a rule change, one unit per
    animal: animal -> its truth (NaN: no bin where the level applies)."""
    return pd.DataFrame(
        [
            {
                "response": "simulated:nothing_planted:1",
                "run_id": "r",
                "seed": 1,
                "scenario": "nothing_planted",
                "model": "M1",
                "kind": "SWR",
                **_unit(animal),
                "reading": "values",
                "name": "rule_change_curve_applies",
                "past_kind": "",
                "point": np.nan,
                "estimate": 0.5,
                "low": 0.1,
                "high": 0.9,
                "pointwise_low": 0.1,
                "pointwise_high": 0.9,
                "why_no_value": "",
                "has_data": True,
                "truth": truth,
            }
            for animal, truth in truths.items()
        ]
    )


def test_a_null_term_reading_without_a_truth_is_counted():
    joined = _joined_level({"a1": 0.0, "a2": np.nan})
    null = vm.exclusion(vm.per_curve(joined)).iloc[0]
    assert (null["n_readings"], null["n_no_truth"], null["n"], null["n_excl_sim"]) == (
        2,
        1,
        1,
        1,
    )


def test_the_value_slope_in_rewarded_time_is_measured_on_its_own(tmp_path):
    """The value slope in rewarded time is a value of its own name: it is
    joined to its own truth and measured apart from the value slope (by
    hand: estimate 0.5 per raw unit, se 0.2, truth 0.4 against the value's
    truth 0); without its truth it is refused."""
    name = "value_in_rewarded_time"
    run = _run(tmp_path, 1, {("rat", "M1"): (0.5, "")})
    piece = run / "readings" / "rat__swr__M1__animal" / "values.parquet"
    values = pd.read_parquet(piece)
    pd.concat([values, values.assign(estimand_id=name)], ignore_index=True).to_parquet(
        piece
    )
    truth_path = run / "truth" / "all.parquet"
    truth = pd.read_parquet(truth_path)
    value_truth = truth[truth["name"] == "value"]
    pd.concat(
        [truth, value_truth.assign(name=name, truth=0.4)], ignore_index=True
    ).to_parquet(truth_path)
    out = vm.tables([run])
    rec = out["recovery"].set_index(["reading", "name"]).loc[("values", name)]
    assert rec["bias"] == pytest.approx(0.1)
    assert rec["n_cover_whole"] == 1 and rec["detection"] == 1.0
    null = out["exclusion"].set_index(["reading", "name"])
    assert ("values", name) not in null.index
    assert null.loc[("values", "value"), "n_excl_sim"] == 1
    truth.to_parquet(truth_path)
    with pytest.raises(ValueError, match="no truth"):
        vm.tables([run])
