#!/usr/bin/env python
"""Measure the rate series' validation runs, write its report tables and,
with ``--figures``, its figures (SIMULATION numbers). Nothing is fitted.

Per scenario, in ``<out>/<scenario>/``: the tables of
``continuum_swr_replay.analysis.replay_models.rate.validation_measures``
(``exclusion``, ``recovery``, ``along_axis``, ``no_value``, ``per_data_set``,
``over_animals_exclusion``, ``over_animals_recovery``) as CSV, and three
intermediate tables the report reads: ``readings.parquet`` (one row per
data set, unit and term: the per-data-set measures with the mean standard
error of the reading and its bias in standard errors),
``over_animals_rows.parquet`` (the summaries over the animals with their
truth) and ``history_points.parquet`` (per data set, the mean fitted and
true history curve over the units, at each lag).

Over the scenarios, in ``<out>/``: ``event_rule_drop.csv`` (the drawn events
that leave their piece, by reward state and time to the piece's end),
``event_rule_paired.csv`` (rule on less off on the same seeds: ``rew`` per
unit and the history curves per lag), ``history_gap.csv`` and
``history_gap_at_lags.csv`` (the fitted history curves over their truth),
``refused.csv`` and ``runs.json``.

The report, in ``<out>/report/``, as CSV and as aligned text:
``false_positives``, ``planted_effects``, ``history``, ``event_rule``,
``kind_difference``, ``counts``, ``calibration`` (z of the scalar readings,
over all and within a unit), ``reward_bias_by_animal`` and
``slope_bias_by_animal`` (:func:`report_tables`).

The runs: folders (``--runs``), or run lists and status folders
(``--run-list`` and ``--status``, each one or more; a line ``<scenario>
<seed> <models...>`` of a list is a finished run when a status folder has
``<scenario>-<seed>`` saying ``ok``), under ``--root`` with ``--run-id``. A
run whose outputs the measures refuse is listed with the reason in
``refused.csv``, and the others are measured.

Usage (the whole report, on whatever is finished)::

    python measures.py --run-list <main runs.txt> <drop-off runs.txt> \\
        --status <main status> <drop-off status> \\
        --root <models_rate_series> --run-id validation-core \\
        --out core_outputs/core --figures
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import validation_measures as vm

#: The cells of the time from an event's start to its piece's end (s).
TO_END_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]
#: The paired scenarios: the event rule on, and off.
RULE_ON, RULE_OFF = "nothing_planted", "nothing_planted_no_event_rule"
#: The lags (s) of the history's short tables.
GAP_LAGS_S = (0.1, 0.3, 1.0, 3.0)
#: Below this planted size (log rate ratio) a level is reported as estimate
#: less truth, not as a ratio.
SMALL_SIZE = 0.1
#: The keys of one reading of one data set.
READING = [*vm.GROUP, "seed", "animal", "session_date", "epoch"]

#: Each term: (reading, name) -> plain name and unit.
TERMS = {
    ("values", "rew"): ("reward", "log rate ratio"),
    ("values", "reward_belief_mean_chosen_arm_preoutcome"): (
        "value",
        "log ratio per unit of probability",
    ),
    ("values", "reward_belief_variance_chosen_arm_preoutcome"): (
        "uncertainty",
        "log ratio per unit of variance",
    ),
    ("values", "reward_this_visit_x_value_centered"): (
        "reward x value",
        "log ratio per unit of probability",
    ),
    ("values", "rule_change_curve_applies"): (
        "level after a rule change",
        "log rate ratio",
    ),
    ("values", "patch_switch_curve_applies"): (
        "level after a patch switch",
        "log rate ratio",
    ),
    ("lag_curves", ""): ("reward-history curve", "log rate ratio"),
    ("drift_curves", ""): ("drift over the session (curve)", "log rate ratio"),
    ("count_effect_curves_trials_since_block_change", ""): (
        "trials since a rule change (curve)",
        "log rate ratio",
    ),
    ("count_effect_curves_visits_since_patch_entry", ""): (
        "visits since a patch switch (curve)",
        "log rate ratio",
    ),
    ("reward_effect_curves", ""): ("reward effect over time (curve)", "log rate ratio"),
    ("history_curves", ""): ("event history (curve)", "log rate ratio"),
}
#: The model that adds only each term (the base model holds the reward).
ONLY_MODEL = {
    ("values", "rew"): "B6",
    ("reward_effect_curves", ""): "B6",
    ("values", "reward_belief_mean_chosen_arm_preoutcome"): "Q-value",
    ("values", "reward_this_visit_x_value_centered"): "Q-surprise",
    ("values", "reward_belief_variance_chosen_arm_preoutcome"): "Q-uncertainty",
    ("lag_curves", ""): "Q-history",
    ("drift_curves", ""): "Q-drift",
    ("count_effect_curves_trials_since_block_change", ""): "Q-rule-change",
    ("values", "rule_change_curve_applies"): "Q-rule-change",
    ("count_effect_curves_visits_since_patch_entry", ""): "Q-patch-switch",
    ("values", "patch_switch_curve_applies"): "Q-patch-switch",
}
#: Each planted effect: its alone scenario and its readings.
EFFECTS = {
    "reward history": ("alone_reward_history", [("lag_curves", "")]),
    "value": ("alone_value", [("values", "reward_belief_mean_chosen_arm_preoutcome")]),
    "reward x value": (
        "alone_surprise",
        [("values", "reward_this_visit_x_value_centered")],
    ),
    "drift over the session": ("alone_drift", [("drift_curves", "")]),
    "uncertainty": (
        "alone_uncertainty",
        [("values", "reward_belief_variance_chosen_arm_preoutcome")],
    ),
    "rule change": (
        "alone_rule_change",
        [
            ("count_effect_curves_trials_since_block_change", ""),
            ("values", "rule_change_curve_applies"),
        ],
    ),
    "patch switch": (
        "alone_patch_switch",
        [
            ("count_effect_curves_visits_since_patch_entry", ""),
            ("values", "patch_switch_curve_applies"),
        ],
    ),
}
KIND_MODEL = "SWR given an event"


def term_name(reading: str, name: str, unit: bool = False) -> str:
    plain, its_unit = TERMS.get((reading, name), (f"{reading} {name}", ""))
    return f"{plain} ({its_unit})" if unit and its_unit else plain


# --- The runs ------------------------------------------------------------------------


def listed_runs(
    run_lists: list[Path], statuses: list[Path], root: Path, run_id: str
) -> list[Path]:
    """The finished runs of the run lists (module docstring), each once."""
    out = []
    for run_list in run_lists:
        for line in run_list.read_text().splitlines():
            if not line.strip():
                continue
            scenario, seed = line.split()[:2]
            for status in statuses:
                flag = status / f"{scenario}-{seed}"
                if flag.exists() and flag.read_text().strip() == "ok":
                    run = root / f"{run_id}__response-simulated-{scenario}-{seed}"
                    if run not in out:
                        out.append(run)
                    break
    return out


def _truth_of(run: Path) -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in sorted((Path(run) / "truth").glob("*.parquet"))]
    )


def _read_run(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A run's readings joined to their truth, and its summaries over the
    animals joined to theirs (``validation_measures``; raises on a refusal)."""
    record = vm.run_record(run)
    joined = vm.with_truth(vm.unit_readings(run), _truth_of(run)).assign(**record)
    over = vm.over_animals(run, record, joined)
    return joined, over


# --- The intermediate tables -----------------------------------------------------------


def _reading_errors(joined: pd.DataFrame) -> pd.DataFrame:
    """Per reading (data set, unit, term): the mean standard error over its
    points with data (a value: its se; a curve: the pointwise half width
    over z) and the mean bias in standard errors."""
    j = joined[
        (joined["why_no_value"] == "") & joined["has_data"] & joined["truth"].notna()
    ]
    se = (j["pointwise_high"] - j["pointwise_low"]) / (2 * vm.Z)
    j = j.assign(se=se, z=(j["estimate"] - j["truth"]) / se)
    return (
        j.groupby(READING, dropna=False)
        .agg(se_mean=("se", "mean"), z_mean=("z", "mean"))
        .reset_index()
    )


def _history_points(joined: pd.DataFrame) -> pd.DataFrame:
    """Per data set, model, kind, unit of the fit, past kind and lag: the mean
    fitted and true history curve over the units with a value."""
    h = joined[(joined["reading"] == "history_curves") & (joined["why_no_value"] == "")]
    keys = ["scenario", "seed", "model", "kind", "fit_by", "past_kind", "point"]
    return (
        h.groupby(keys, dropna=False)
        .agg(
            estimate=("estimate", "mean"),
            truth=("truth", "mean"),
            n_units=("estimate", "size"),
        )
        .reset_index()
    )


def measure_scenario(runs: list[Path], folder: Path) -> tuple[list[Path], list[dict]]:
    """Every table of one scenario (module docstring); returns the runs
    measured and those refused."""
    joined, overs, good, refused = [], [], [], []
    for run in runs:
        try:
            j, o = _read_run(run)
        except Exception as error:  # listed with its reason; the others go on
            refused.append(
                {"run": str(run), "reason": f"{type(error).__name__}: {error}"}
            )
            continue
        joined.append(j)
        if len(o):
            overs.append(o)
        good.append(run)
    if not good:
        return good, refused
    joined = pd.concat(joined, ignore_index=True)
    curves = vm.per_curve(joined)
    over = pd.concat(overs, ignore_index=True) if overs else pd.DataFrame()
    null, rec = vm.over_animals_measures(over)
    tables = {
        "exclusion": vm.exclusion(curves),
        "recovery": vm.recovery(curves),
        "along_axis": vm.along_axis(joined),
        "no_value": vm.no_value(joined),
        "per_data_set": curves,
        "over_animals_exclusion": null,
        "over_animals_recovery": rec,
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if "response" not in table:  # a table over data sets: all simulated
            table = table.assign(response="simulated (every data set)")
        table.to_csv(folder / f"{name}.csv", index=False)
    readings = curves.merge(_reading_errors(joined), on=READING, how="left")
    readings.to_parquet(folder / "readings.parquet", index=False)
    if len(over):
        over.to_parquet(folder / "over_animals_rows.parquet", index=False)
    _history_points(joined).to_parquet(folder / "history_points.parquet", index=False)
    return good, refused


def event_rule_drop(runs: list[Path]) -> pd.DataFrame:
    """Per data set, kind, reward state at the start and cell of the time to
    the piece's end (and over the cells, ``all``): the drawn events, those
    that leave their piece (``crosses_piece_end``) and their share."""
    parts = []
    for run in runs:
        record = vm.run_record(run)
        for path in sorted((Path(run) / "truth").glob("*.events.pkl")):
            for events in pd.read_pickle(path).values():
                cell = pd.cut(events["time_to_piece_end_s"], TO_END_EDGES, right=False)
                parts.append(
                    events.assign(
                        animal=path.name.split(".")[0],
                        kind=np.where(events["is_swr"], "SWR", "No SWR"),
                        to_piece_end_s=cell.astype(str),
                        **record,
                    )
                )
    if not parts:
        return pd.DataFrame()
    events = pd.concat(parts, ignore_index=True)
    keys = [
        "response",
        "scenario",
        "seed",
        "animal",
        "kind",
        "rew_at_start",
        "visit_rewarded",
    ]
    out = []
    for by in (keys, [*keys, "to_piece_end_s"]):
        table = (
            events.groupby(by, dropna=False)
            .agg(
                n_drawn=("crosses_piece_end", "size"),
                n_leave=("crosses_piece_end", "sum"),
            )
            .reset_index()
        )
        out.append(table.assign(share_leave=table["n_leave"] / table["n_drawn"]))
    return pd.concat(out, ignore_index=True).fillna({"to_piece_end_s": "all"})


def _scenario_table(out: Path, scenario: str, name: str) -> pd.DataFrame:
    path = out / scenario / name
    if not path.exists():
        return pd.DataFrame()
    if path.suffix == ".parquet":
        table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for column in ("name", "past_kind"):
        if column in table:
            table[column] = table[column].fillna("")
    return table


def event_rule_paired(out: Path) -> pd.DataFrame:
    """Rule on less off on the seeds both scenarios have: ``rew`` (each data
    set's mean over its units of the difference, then the mean and SD over
    the data sets) and the history curves at each lag (each data set's mean
    curve)."""
    on = _scenario_table(out, RULE_ON, "readings.parquet")
    off = _scenario_table(out, RULE_OFF, "readings.parquet")
    if on.empty or off.empty:
        return pd.DataFrame()
    unit = ["model", "kind", "fit_by", "seed", "animal", "session_date", "epoch"]
    parts = []
    for table in (on, off):
        r = table[
            (table["reading"] == "values")
            & (table["name"] == "rew")
            & table["has_value"].astype(bool)
        ]
        parts.append(
            r.assign(estimate=r["bias"] + r["truth_mean"]).set_index(unit)["estimate"]
        )
    diff = (parts[0] - parts[1]).dropna().rename("diff").reset_index()
    per = diff.groupby(["model", "kind", "fit_by", "seed"]).agg(
        mean=("diff", "mean"), n_units=("diff", "size")
    )
    rew = (
        per.groupby(level=["model", "kind", "fit_by"])
        .agg(
            n_data_sets=("mean", "size"),
            n_units=("n_units", "sum"),
            mean_on_minus_off=("mean", "mean"),
            sd_over_data_sets=("mean", "std"),
        )
        .reset_index()
        .assign(reading="values", name="rew", past_kind="", point=np.nan)
    )
    h_on = _scenario_table(out, RULE_ON, "history_points.parquet")
    h_off = _scenario_table(out, RULE_OFF, "history_points.parquet")
    keys = ["model", "kind", "fit_by", "past_kind", "point", "seed"]
    both = h_on.assign(point=h_on["point"].round(9)).merge(
        h_off.assign(point=h_off["point"].round(9)), on=keys, suffixes=("_on", "_off")
    )
    both["diff"] = both["estimate_on"] - both["estimate_off"]
    hist = (
        both.groupby(keys[:-1])
        .agg(
            n_data_sets=("diff", "size"),
            n_units=("n_units_on", "sum"),
            mean_on_minus_off=("diff", "mean"),
            sd_over_data_sets=("diff", "std"),
        )
        .reset_index()
        .assign(reading="history_curves", name="")
    )
    return pd.concat([rew, hist], ignore_index=True)


def history_gap(out: Path, scenarios: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fitted history curves less their truth: each data set's mean over
    its units, then the mean and SD over the data sets, on the log scale and
    as a rate ratio; and read at :data:`GAP_LAGS_S` (linear on log lag)."""
    parts = [_scenario_table(out, s, "history_points.parquet") for s in scenarios]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    table = pd.concat(parts, ignore_index=True)
    table["gap"] = table["estimate"] - table["truth"]
    keys = ["scenario", "model", "kind", "fit_by", "past_kind", "point"]
    curve = (
        table.groupby(keys, dropna=False)
        .agg(
            n_data_sets=("seed", "size"),
            n_units=("n_units", "sum"),
            mean_gap=("gap", "mean"),
            sd_gap_over_data_sets=("gap", "std"),
        )
        .reset_index()
    )
    curve["rate_ratio_of_gap"] = np.exp(curve["mean_gap"])
    rows = []
    for key, part in curve.groupby(keys[:-1], dropna=False):
        part = part.sort_values("point")
        x = np.log(part["point"].to_numpy())
        for lag in GAP_LAGS_S:
            gap = float(np.interp(np.log(lag), x, part["mean_gap"]))
            sd = float(
                np.interp(np.log(lag), x, part["sd_gap_over_data_sets"].fillna(0))
            )
            rows.append(
                {
                    **dict(zip(keys[:-1], key, strict=True)),
                    "lag_s": lag,
                    "mean_gap": gap,
                    "sd_gap_over_data_sets": sd,
                    "rate_ratio_of_gap": float(np.exp(gap)),
                    "n_data_sets": int(part["n_data_sets"].max()),
                    "n_units": int(part["n_units"].max()),
                }
            )
    return curve, pd.DataFrame(rows)


# --- The report tables -------------------------------------------------------------------


def _k_of_n(k: float, n: float) -> str:
    if not n or np.isnan(n):
        return "no run"
    return f"{int(k)} of {int(n)} ({k / n:.2f})"


def _mean_se(values: pd.Series) -> str:
    values = values.dropna()
    if values.empty:
        return "no run"
    if len(values) == 1:
        return f"{values.mean():.3f} (1 data set)"
    se = values.std(ddof=1) / np.sqrt(len(values))
    return f"{values.mean():.3f} +/- {se:.3f} ({len(values)} data sets)"


def _over_per_data_set(over: pd.DataFrame) -> pd.DataFrame:
    """Per data set and summary reading: whether the band over the animals
    excludes zero anywhere and holds the whole truth (points with data), and
    the mean estimate over and less the truth."""
    columns = [*vm.GROUP, "seed", "excl", "cover", "ratio", "diff"]
    if over.empty:
        return pd.DataFrame(columns=columns)
    for column in ("name", "past_kind"):
        over[column] = over[column].fillna("")
    o = over[
        np.isfinite(over["estimate"].astype(float))
        & np.isfinite(over["low"].astype(float))
        & over["has_data"].astype(bool)
        & over["truth"].notna()
    ]
    o = o.assign(
        excl=(o["low"] > 0) | (o["high"] < 0),
        cover=(o["low"] <= o["truth"]) & (o["truth"] <= o["high"]),
        ratio=o["estimate"] / o["truth"],
        diff=o["estimate"] - o["truth"],
    )
    return (
        o.groupby([*vm.GROUP, "seed"], dropna=False)
        .agg(
            excl=("excl", "any"),
            cover=("cover", "all"),
            ratio=("ratio", "mean"),
            diff=("diff", "mean"),
        )
        .reset_index()
    )


def _select(table, model, kind, reading, name, fit_by=None, past_kind=""):
    if table.empty:
        return table
    mask = (
        (table["model"] == model)
        & (table["kind"] == kind)
        & (table["reading"] == reading)
        & (table["name"] == name)
        & (table["past_kind"] == past_kind)
    )
    if fit_by is not None:
        mask &= table["fit_by"] == fit_by
    return table[mask]


def _with_value(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["n_points"].notna()] if len(table) else table


def false_positives(out: Path) -> pd.DataFrame:
    """One row per null term and kind: the share of animal fits and of day
    fits whose band or interval excludes zero, and of data sets whose band
    over the animals does, for the model that adds only the term and for the
    model with every term."""
    readings = _scenario_table(out, "nothing_planted", "readings.parquet")
    over = _over_per_data_set(
        _scenario_table(out, "nothing_planted", "over_animals_rows.parquet")
    )
    if readings.empty:
        return pd.DataFrame({"note": ["no nothing-planted run yet"]})
    null = readings[
        readings["truth_zero"].astype(bool) & readings["truth_known"].astype(bool)
    ]
    rows = []
    for (kind, reading, name, past), _ in null.groupby(
        ["kind", "reading", "name", "past_kind"]
    ):
        only = ONLY_MODEL.get((reading, name))
        if only is None or past:
            continue
        row = {"term": term_name(reading, name), "kind": kind}
        for label, model in (("adds only it", only), ("every term", "joint")):
            for fit_by in ("animal", "day"):
                r = _with_value(_select(readings, model, kind, reading, name, fit_by))
                row[f"{label}: {fit_by} fits"] = (
                    _k_of_n(r["excl_sim"].sum(), len(r)) if len(r) else "no run"
                )
            o = _select(over, model, kind, reading, name, "animal")
            row[f"{label}: over animals"] = (
                _k_of_n(o["excl"].sum(), len(o))
                if len(o)
                else "no summary over animals"
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["term", "kind"])


def _planted_cell(table, over, model, kind, reading, name, as_ratio) -> dict:
    r = _with_value(_select(table, model, kind, reading, name, "animal"))
    keys = (
        "estimate vs truth",
        "coverage, animal fits",
        "detection, animal fits",
        "coverage, over animals",
        "detection, over animals",
    )
    if r.empty:
        return dict.fromkeys(keys, "no run")
    per = (1 + r["bias"] / r["truth_mean"]) if as_ratio else r["bias"]
    o = _select(over, model, kind, reading, name, "animal")
    return dict(
        zip(
            keys,
            (
                _mean_se(per.groupby(r["seed"]).mean()),
                _k_of_n(r["cover_whole"].sum(), len(r)),
                _k_of_n(r["excl_sim"].sum(), len(r)),
                _k_of_n(o["cover"].sum(), len(o)) if len(o) else "no summary",
                _k_of_n(o["excl"].sum(), len(o)) if len(o) else "no summary",
            ),
            strict=True,
        )
    )


def planted_effects(out: Path) -> pd.DataFrame:
    """One row per planted effect, term and kind: the planted size, and for
    the effect planted alone (the model that adds only it, and the model with
    every term) and every effect planted (the model with every term): the
    estimate over (or less) the truth with its SE over data sets, coverage and
    detection at the animal fits and over the animals."""
    rows = []
    all_r = _scenario_table(out, "all_planted", "readings.parquet")
    all_o = _over_per_data_set(
        _scenario_table(out, "all_planted", "over_animals_rows.parquet")
    )
    for effect, (scenario, readings_of) in EFFECTS.items():
        alone_r = _scenario_table(out, scenario, "readings.parquet")
        alone_o = _over_per_data_set(
            _scenario_table(out, scenario, "over_animals_rows.parquet")
        )
        only = None
        for reading, name in readings_of:
            only = ONLY_MODEL[(reading, name)]
            for kind in ("SWR", "No SWR"):
                source = alone_r if len(alone_r) else all_r
                truth = _select(source, "joint", kind, reading, name, "animal")
                size = truth["truth_mean"].mean() if len(truth) else np.nan
                curve = reading != "values"
                as_ratio = not curve and not (abs(size) < SMALL_SIZE)
                unit = TERMS[(reading, name)][1]
                row = {
                    "effect": effect,
                    "term": term_name(reading, name),
                    "kind": kind,
                    "planted size": (
                        "curve, largest size |log 1.25| = 0.223 log rate ratio"
                        if curve
                        else f"{size:.3g} {unit}"
                        if np.isfinite(size)
                        else "no run"
                    ),
                    "estimate vs truth shown as": (
                        "estimate less truth, mean over the curve"
                        if curve
                        else "estimate over truth"
                        if as_ratio
                        else "estimate less truth (planted size under 0.1)"
                    ),
                }
                models = [("alone, adds only it", alone_r, alone_o, only)]
                if only == "Q-uncertainty":
                    models.append(
                        (
                            "alone, adds drift and it",
                            alone_r,
                            alone_o,
                            "Q-uncertainty-drift",
                        )
                    )
                models += [
                    ("alone, every term", alone_r, alone_o, "joint"),
                    ("all planted, every term", all_r, all_o, "joint"),
                ]
                for label, table, overs, model in models:
                    cells = _planted_cell(
                        table, overs, model, kind, reading, name, as_ratio
                    )
                    row |= {f"{label}: {k}": v for k, v in cells.items()}
                rows.append(row)
    return pd.DataFrame(rows)


def history_table(out: Path, gap_at: pd.DataFrame) -> pd.DataFrame:
    """Per kind, past event's kind and model (the base model, every term):
    the fitted over true rate ratio at :data:`GAP_LAGS_S` (mean and SD over
    data sets), pointwise and whole-curve coverage at the animal fits and
    over the animals."""
    readings = _scenario_table(out, "nothing_planted", "readings.parquet")
    rows_over = _scenario_table(out, "nothing_planted", "over_animals_rows.parquet")
    over = _over_per_data_set(rows_over.copy() if len(rows_over) else rows_over)
    if readings.empty or gap_at.empty:
        return pd.DataFrame({"note": ["no nothing-planted run yet"]})
    rows = []
    g = gap_at[
        (gap_at["scenario"] == "nothing_planted") & (gap_at["fit_by"] == "animal")
    ]
    for (kind, past, model), part in g.groupby(["kind", "past_kind", "model"]):
        if model not in ("B6", "joint"):
            continue
        row = {
            "kind": kind,
            "past event": past,
            "model": "base model" if model == "B6" else "every term",
        }
        for lag_row in part.itertuples():
            row[f"fitted over true at {lag_row.lag_s:g} s"] = (
                f"{lag_row.rate_ratio_of_gap:.3f} "
                f"(SD {lag_row.sd_gap_over_data_sets:.3f} log, {lag_row.n_data_sets} data sets)"
            )
        r = _with_value(
            _select(readings, model, kind, "history_curves", "", "animal", past)
        )
        row["pointwise coverage, animal fits"] = f"{r['cover_pointwise'].mean():.2f}"
        row["whole-curve coverage, animal fits"] = _k_of_n(
            r["cover_whole"].sum(), len(r)
        )
        ro = _select(rows_over, model, kind, "history_curves", "", "animal", past)
        if len(ro):
            ro = ro[np.isfinite(ro["low"].astype(float)) & ro["has_data"].astype(bool)]
            inside = (ro["low"] <= ro["truth"]) & (ro["truth"] <= ro["high"])
            row["pointwise coverage, over animals"] = f"{inside.mean():.2f}"
        o = _select(over, model, kind, "history_curves", "", "animal", past)
        row["whole-curve coverage, over animals"] = (
            _k_of_n(o["cover"].sum(), len(o)) if len(o) else "no summary"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def event_rule_table(
    out: Path, paired: pd.DataFrame, drop: pd.DataFrame
) -> pd.DataFrame:
    """The reward with the event rule on less off (mean and SD over the paired
    data sets) and each side's bias against log 1.5, per kind and model; and
    the share of drawn events the rule drops, by kind and reward state."""
    rows = []
    if not paired.empty:
        rew = paired[(paired["reading"] == "values") & (paired["fit_by"] == "animal")]
        sides = {
            s: _scenario_table(out, s, "readings.parquet") for s in (RULE_ON, RULE_OFF)
        }
        for r in rew.itertuples():
            row = {
                "kind": r.kind,
                "model": "base model" if r.model == "B6" else "every term",
                "reward: rule on less off, animal fits": (
                    f"{r.mean_on_minus_off:.3f} (SD {r.sd_over_data_sets:.3f}, "
                    f"{r.n_data_sets} data sets)"
                ),
            }
            for side, label in ((RULE_ON, "rule on"), (RULE_OFF, "rule off")):
                s = _with_value(
                    _select(sides[side], r.model, r.kind, "values", "rew", "animal")
                )
                row[f"reward bias vs log 1.5, {label}"] = _mean_se(
                    s["bias"].groupby(s["seed"]).mean()
                )
            rows.append(row)
    else:
        rows.append(
            {
                "kind": "",
                "model": "",
                "reward: rule on less off, animal fits": "no paired runs yet",
            }
        )
    table = pd.DataFrame(rows)
    if not drop.empty:
        d = drop[(drop["to_piece_end_s"] == "all") & (drop["scenario"] == RULE_ON)]
        share = (
            d.groupby(["kind", "visit_rewarded"])
            .agg(drawn=("n_drawn", "sum"), dropped=("n_leave", "sum"))
            .reset_index()
        )
        share["events dropped by the rule (nothing planted)"] = [
            _k_of_n(a, b) for a, b in zip(share["dropped"], share["drawn"], strict=True)
        ]
        share["visit"] = np.where(
            share["visit_rewarded"] == 1, "rewarded visit", "unrewarded visit"
        )
        table = pd.concat(
            [
                table,
                share[
                    ["kind", "visit", "events dropped by the rule (nothing planted)"]
                ],
            ],
            ignore_index=True,
        ).fillna("")
    return table


def kind_difference(out: Path) -> pd.DataFrame:
    """Every effect planted for SWR only: per term, the planted SWR less No SWR
    size, the kind model's estimate against it, coverage and detection (animal
    fits, over animals), and the difference of the two rate models over the
    animals."""
    readings = _scenario_table(out, "kind_difference", "readings.parquet")
    rows_over = _scenario_table(out, "kind_difference", "over_animals_rows.parquet")
    over = _over_per_data_set(rows_over.copy() if len(rows_over) else rows_over)
    if readings.empty:
        return pd.DataFrame({"note": ["no kind_difference run yet"]})
    rows = []
    kind_rows = readings[
        (readings["kind"] == KIND_MODEL) & (readings["model"] == "joint")
    ]
    for (reading, name, past), part in kind_rows.groupby(
        ["reading", "name", "past_kind"]
    ):
        if reading == "history_curves":
            continue
        a = part[(part["fit_by"] == "animal") & part["n_points"].notna()]
        size = a["truth_mean"].mean()
        as_ratio = reading == "values" and abs(size) >= SMALL_SIZE
        row = {
            "term": term_name(reading, name),
            "planted SWR less No SWR": (
                f"{size:.3g} {TERMS.get((reading, name), ('', ''))[1]}"
                if reading == "values"
                else "curve"
            ),
            "estimate vs truth shown as": (
                "estimate over truth" if as_ratio else "estimate less truth"
            ),
        }
        per = (1 + a["bias"] / a["truth_mean"]) if as_ratio else a["bias"]
        row["kind model: estimate vs truth, animal fits"] = _mean_se(
            per.groupby(a["seed"]).mean()
        )
        row["kind model: coverage, animal fits"] = _k_of_n(
            a["cover_whole"].sum(), len(a)
        )
        row["kind model: detection, animal fits"] = (
            _k_of_n(a["excl_sim"].sum(), len(a)) if abs(size) > 1e-12 else "truth 0"
        )
        o = _select(over, "joint", KIND_MODEL, reading, name, "animal", past)
        row["kind model: coverage, over animals"] = (
            _k_of_n(o["cover"].sum(), len(o)) if len(o) else "no summary"
        )
        row["kind model: detection, over animals"] = (
            _k_of_n(o["excl"].sum(), len(o)) if len(o) else "no summary"
        )
        d = _select(over, "joint", vm.DIFFERENCE, reading, name, "animal")
        if len(d):
            row["two rate models' difference: estimate vs truth, over animals"] = (
                _mean_se(d["ratio"] if as_ratio else d["diff"])
            )
            row["two rate models' difference: coverage, over animals"] = _k_of_n(
                d["cover"].sum(), len(d)
            )
            row["two rate models' difference: detection, over animals"] = _k_of_n(
                d["excl"].sum(), len(d)
            )
        rows.append(row)
    return pd.DataFrame(rows).fillna("not a value over animals")


def counts(out: Path, scenarios: dict, refused: list[dict]) -> pd.DataFrame:
    """Per scenario: the data sets measured, the unit fits, the readings and
    those without a value by reason, the runs refused."""
    rows = []
    names = sorted(
        {
            *scenarios,
            *(
                vm.run_record(Path(r["run"]))["scenario"]
                for r in refused
                if "__response-" in r["run"]
            ),
        }
    )
    for scenario in names:
        readings = (
            _scenario_table(out, scenario, "readings.parquet")
            if scenario in scenarios
            else pd.DataFrame()
        )
        no_value = (
            _scenario_table(out, scenario, "no_value.csv")
            if scenario in scenarios
            else pd.DataFrame()
        )
        fits = (
            readings[["seed", "model", "kind", "fit_by", "animal", "session_date"]]
            .drop_duplicates()
            .shape[0]
            if len(readings)
            else 0
        )
        reasons = (
            no_value[no_value["reason"] != "has value"]
            .groupby("reason")["n"]
            .sum()
            .to_dict()
            if len(no_value)
            else {}
        )
        rows.append(
            {
                "scenario": scenario,
                "data sets measured": len(scenarios.get(scenario, [])),
                "unit fits (model x kind x unit)": fits,
                "readings": int(no_value["n"].sum()) if len(no_value) else 0,
                "readings with no value": int(sum(reasons.values())),
                "no value by reason": "; ".join(f"{k}: {v}" for k, v in reasons.items())
                or "none",
                "runs refused": sum(1 for r in refused if f"-{scenario}-" in r["run"]),
            }
        )
    return pd.DataFrame(rows)


#: The unit of a fit at each level: the animal, or the day.
UNIT_KEYS = {"animal": ["animal"], "day": ["animal", "session_date", "epoch"]}
MODEL_NAMES = {"B6": "base model", "joint": "every term"}
CALIBRATION_NOTE = (
    "Scalar readings only (a value with its standard error). Curves are left out: "
    "the tables hold a curve's pointwise SE but not the SE of its mean over the "
    "points, so its z cannot be formed.\n"
    "z = (estimate - truth) / SE. sd_z: over every reading. sd_z_within_unit: the "
    "SD over data sets within one unit (an animal, or a day), averaged over units. "
    "mean_abs_mean_z: |mean z over data sets| of a unit, averaged over units (a "
    "unit's fixed error, in SE). Coverage: the 95 % interval holds the truth."
)


def _scalar_readings(out: Path, scenario: str) -> pd.DataFrame:
    """The scalar readings (``values``) of a scenario that have a value, a
    known truth and a standard error, with their z."""
    r = _scenario_table(out, scenario, "readings.parquet")
    if r.empty:
        return r
    r = r[
        (r["reading"] == "values")
        & r["has_value"].astype(bool)
        & r["truth_known"].astype(bool)
        & r["n_points"].notna()
        & r["se_mean"].notna()
    ]
    terms = [term_name(a, b) for a, b in zip(r["reading"], r["name"], strict=True)]
    return r.assign(z=r["bias"] / r["se_mean"], term=terms)


def calibration(out: Path, scenarios: list[str]) -> pd.DataFrame:
    """Per scenario, level of fit, kind, term and model: the bias, SE and z of
    the scalar readings (:data:`CALIBRATION_NOTE`)."""
    rows = []
    for scenario in scenarios:
        r = _scalar_readings(out, scenario)
        if r.empty:
            continue
        for (fit_by, kind, term, model), part in r.groupby(
            ["fit_by", "kind", "term", "model"]
        ):
            per_unit = part.groupby(UNIT_KEYS[fit_by])["z"].agg(["std", "mean"])
            rows.append(
                {
                    "scenario": scenario,
                    "fit level": fit_by,
                    "kind": kind,
                    "term": term,
                    "model": MODEL_NAMES.get(model, model),
                    "n readings": len(part),
                    "n units": len(per_unit),
                    "data sets": part["seed"].nunique(),
                    "mean bias": round(part["bias"].mean(), 4),
                    "mean SE": round(part["se_mean"].mean(), 4),
                    "sd_z": round(part["z"].std(ddof=1), 3),
                    "sd_z_within_unit": round(per_unit["std"].mean(), 3),
                    "mean_abs_mean_z": round(per_unit["mean"].abs().mean(), 3),
                    "coverage": _k_of_n(part["cover_whole"].sum(), len(part)),
                }
            )
    return pd.DataFrame(rows)


def _per_animal(r: pd.DataFrame) -> pd.DataFrame:
    """Per model, kind and animal: the mean bias over data sets, its SD and SE
    over data sets, and the mean SE of one fit."""
    out = (
        r.groupby(["model", "kind", "animal"])
        .agg(
            mean=("bias", "mean"),
            sd=("bias", "std"),
            n=("bias", "size"),
            se_one_fit=("se_mean", "mean"),
        )
        .reset_index()
    )
    out["se_of_mean"] = out["sd"] / np.sqrt(out["n"])
    return out


def reward_bias_by_animal(out: Path) -> pd.DataFrame:
    """The reward's bias per animal, kind and model (base, every term) at the
    animal fits: nothing planted over every data set (rule on), and, where the
    drop-off runs exist, the paired seeds with the rule on, off, and on less
    off."""
    on = _scalar_readings(out, RULE_ON)
    if on.empty:
        return pd.DataFrame({"note": ["no nothing-planted run yet"]})

    def keep(r):
        return r[
            (r["fit_by"] == "animal")
            & (r["name"] == "rew")
            & r["model"].isin(["B6", "joint"])
        ]

    on = keep(on)
    parts = [_per_animal(on).assign(design="rule on, every data set")]
    off = _scalar_readings(out, RULE_OFF)
    if not off.empty:
        off = keep(off)
        seeds = sorted(set(off["seed"]) & set(on["seed"]))
        on_p, off_p = on[on["seed"].isin(seeds)], off[off["seed"].isin(seeds)]
        unit = ["model", "kind", "animal", "seed"]
        diff = (on_p.set_index(unit)["bias"] - off_p.set_index(unit)["bias"]).dropna()
        d = diff.rename("bias").reset_index().assign(se_mean=np.nan)
        parts += [
            _per_animal(on_p).assign(design="rule on, paired seeds"),
            _per_animal(off_p).assign(design="rule off, paired seeds"),
            _per_animal(d).assign(design="rule on less off, paired seeds"),
        ]
    table = pd.concat(parts, ignore_index=True)
    table["model"] = table["model"].map(MODEL_NAMES)
    table = table.rename(
        columns={
            "mean": "mean bias",
            "sd": "SD over data sets",
            "n": "data sets",
            "se_of_mean": "SE of the mean",
            "se_one_fit": "mean SE of one fit",
        }
    )
    columns = [
        "design",
        "kind",
        "model",
        "animal",
        "data sets",
        "mean bias",
        "SE of the mean",
        "SD over data sets",
        "mean SE of one fit",
    ]
    return table[columns].round(4)


def slope_bias_by_animal(out: Path) -> pd.DataFrame:
    """Nothing planted, animal fits: per question slope (the model that adds
    only it, and the model with every term), kind and animal, the mean z over
    data sets, its SE, and whether it is more than 2 SE from zero."""
    r = _scalar_readings(out, RULE_ON)
    if r.empty:
        return pd.DataFrame({"note": ["no nothing-planted run yet"]})
    r = r[
        (r["fit_by"] == "animal") & (r["name"] != "rew") & r["truth_zero"].astype(bool)
    ]
    wanted = [
        m in (ONLY_MODEL.get((a, b)), "joint")
        for m, a, b in zip(r["model"], r["reading"], r["name"], strict=True)
    ]
    t = (
        r[wanted]
        .groupby(["term", "kind", "model", "animal"])["z"]
        .agg(mean="mean", sd="std", n="size")
        .reset_index()
    )
    t["se"] = t["sd"] / np.sqrt(t["n"])
    t["beyond 2 SE"] = np.where(t["mean"].abs() > 2 * t["se"], "yes", "")
    t["model"] = np.where(t["model"] == "joint", "every term", "adds only it")
    t = t.rename(
        columns={"mean": "mean bias in SE", "se": "SE of the mean", "n": "data sets"}
    )
    columns = [
        "term",
        "kind",
        "model",
        "animal",
        "data sets",
        "mean bias in SE",
        "SE of the mean",
        "beyond 2 SE",
    ]
    return t[columns].round(3)


def _write_table(folder: Path, name: str, table: pd.DataFrame, note: str) -> None:
    table.to_csv(folder / f"{name}.csv", index=False)
    with pd.option_context(
        "display.max_colwidth", 90, "display.width", 1000, "display.max_rows", 100000
    ):
        text = table.to_string(index=False)
    (folder / f"{name}.txt").write_text(
        f"{name} (SIMULATION; 'k of n (share)': n = animal or day fits pooled over "
        "data sets, or data sets for 'over animals')\n"
        + (f"{note}\n" if note else "")
        + f"\n{text}\n"
    )


def report_tables(
    out: Path, scenarios: dict, refused: list[dict], paired, drop, gap_at
) -> None:
    """The report tables (module docstring), as CSV and aligned text."""
    folder = out / "report"
    folder.mkdir(parents=True, exist_ok=True)
    tables = {
        "false_positives": false_positives(out),
        "planted_effects": planted_effects(out),
        "history": history_table(out, gap_at),
        "event_rule": event_rule_table(out, paired, drop),
        "kind_difference": kind_difference(out),
        "counts": counts(out, scenarios, refused),
    }
    tables |= {
        "calibration": calibration(out, sorted(scenarios)),
        "reward_bias_by_animal": reward_bias_by_animal(out),
        "slope_bias_by_animal": slope_bias_by_animal(out),
    }
    notes = {
        "calibration": CALIBRATION_NOTE,
        "reward_bias_by_animal": (
            "The reward (rew) at the animal fits, estimate less truth (log rate ratio; "
            "the kind model: log odds), mean over data sets."
        ),
        "slope_bias_by_animal": (
            "Nothing planted, animal fits: each question slope's mean z = (estimate - "
            "truth) / SE over data sets, per animal; 'yes' when it is more than 2 SE of "
            "that mean from zero."
        ),
    }
    for name, table in tables.items():
        _write_table(folder, name, table, notes.get(name, ""))
    print(f"report tables {sorted(tables)} in {folder}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="*", type=Path, default=[])
    parser.add_argument("--run-list", nargs="*", type=Path, default=[])
    parser.add_argument("--status", nargs="*", type=Path, default=[])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run-id", default="validation-core")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", action="store_true", help="Also draw the figures.")
    args = parser.parse_args()
    runs = list(args.runs)
    if args.run_list:
        runs += listed_runs(args.run_list, args.status, args.root, args.run_id)
    by_scenario: dict[str, list[Path]] = {}
    for run in runs:
        by_scenario.setdefault(vm.run_record(run)["scenario"], []).append(run)
    args.out.mkdir(parents=True, exist_ok=True)
    refused, measured = [], {}
    for scenario, members in sorted(by_scenario.items()):
        good, bad = measure_scenario(members, args.out / scenario)
        refused += bad
        if good:
            measured[scenario] = good
        print(f"{scenario}: {len(good)} data sets, {len(bad)} refused", flush=True)
    usable = [run for good in measured.values() for run in good]
    drop = event_rule_drop(usable)
    paired = event_rule_paired(args.out)
    gap, gap_at = history_gap(args.out, list(measured))
    for name, table in (
        ("event_rule_drop", drop),
        ("event_rule_paired", paired),
        ("history_gap", gap),
        ("history_gap_at_lags", gap_at),
    ):
        table.to_csv(args.out / f"{name}.csv", index=False)
    pd.DataFrame(refused, columns=["run", "reason"]).to_csv(
        args.out / "refused.csv", index=False
    )
    (args.out / "runs.json").write_text(
        json.dumps([str(r) for r in usable], indent=1) + "\n"
    )
    report_tables(args.out, measured, refused, paired, drop, gap_at)
    print(f"{len(usable)} runs measured, {len(refused)} refused; wrote {args.out}")
    if args.figures:
        spec = importlib.util.spec_from_file_location(
            "plot_measures", Path(__file__).with_name("plot_measures.py")
        )
        plots = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plots)
        plots.draw_all(args.out, args.out / "figures")


if __name__ == "__main__":
    main()
