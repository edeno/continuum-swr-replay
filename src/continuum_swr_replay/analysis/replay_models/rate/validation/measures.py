"""The measures of the rate series' validation, read from stored data sets.

Every number these functions give is a SIMULATION number: each data set is a
run of the rate series runner with a simulated response
(``--response simulated:<scenario>:<seed>``, ``simulation``), whose
planted truth is stored beside it (``truth/<animal>.parquet``). Nothing is
fitted here: the functions read a run's stored readings (``readings/<piece>/``,
the two rates and the kind given an event) and its summaries over the animals
(``summaries/``), and join them to the truth. The truth is that of the planted
hazard before the event rule (``simulation.TRUTH_OF``).

The measures (D4: both), each per scenario, model, kind, unit of the fit and
term, never pooled over models; ``n`` counts data sets x units (a unit's
reading) or data sets (a reading over the animals), as ``n_counts`` says:

- :func:`exclusion`: for the terms whose truth is zero everywhere, how many
  readings have an interval (a value: estimate +/- z se, :data:`Z`) or a band
  (a curve) that excludes zero, with a Wilson 95 % interval of the share. A
  curve "excludes zero" anywhere along its axis by its simultaneous band
  (``excl_sim``) and by its pointwise band (``excl_pointwise``); the pointwise
  share along the axis is ``pointwise_share``. The readings name no rule for
  curves ("Shown, not tested"); the simultaneous band anywhere is what a
  reader would use to say that a curve differs from zero.
- :func:`recovery`: for every term with a truth: bias (signed), root-mean-
  square error, the largest absolute bias, the pointwise coverage along the
  axis, the share of readings whose simultaneous band holds the whole true
  curve (a value: the interval holds the truth), and, where the truth is not
  zero, the detection: the share of readings whose band or interval
  excludes zero (power at the planted size), each share with its Wilson
  interval.
- :func:`along_axis`: for a curve, at each point: bias, RMSE and pointwise
  coverage, with whether the point has data.
- :func:`no_value`: the readings without a value, by reason; every table also
  counts beside ``n`` the readings it does not measure (``n_no_value``,
  ``n_no_truth``, ``n_no_points_with_data``; over the animals
  ``n_no_estimate``, ``n_no_interval`` with a ``reason``), so no reading
  leaves a table uncounted.
- :func:`over_animals` and :func:`over_animals_measures`: the same for the
  summaries over the animals (values of each kind and of their difference,
  and the curves), against the mean of the animals' truths over the units
  the summary used (the units with a value).

A curve's measures are made on the points with data (:func:`has_data`) and,
beside them under ``grid_`` names, on the whole grid. A reading without a
truth is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from continuum_swr_replay.analysis.replay_models.declared_tests import (
    DIFFERENCE,
    KINDS,
)
from continuum_swr_replay.analysis.replay_models.rate.models import FIRST_VISIT
from continuum_swr_replay.analysis.replay_models.series_readings import (
    count_effect_table,
    count_shape_table,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
)

__all__ = [
    "CURVES",
    "DIFFERENCE",
    "GROUP",
    "NO_SUMMARY",
    "ONE_ANIMAL",
    "UNIT",
    "Z",
    "along_axis",
    "exclusion",
    "has_data",
    "no_value",
    "over_animals",
    "over_animals_measures",
    "per_curve",
    "recovery",
    "run_record",
    "tables",
    "unit_readings",
    "wilson",
    "with_truth",
]

#: The normal quantile of a 95 % interval of a value (estimate +/- Z se).
Z = float(norm.ppf(0.975))
#: A unit's key columns in the readings and the truth.
UNIT: list[str] = ["animal", "session_date", "epoch", "fit_by"]
#: The curve tables and their point column.
CURVES: dict[str, str] = {
    "reward_effect_curves": "time_since_arrival_s",
    "lag_curves": "lag",
    "history_curves": "lag_s",
    "drift_curves": "point",
    "value_curves": "point",
    "recency_curves": "point",
    count_effect_table(SINCE_RULE_CHANGE): SINCE_RULE_CHANGE,
    count_effect_table(SINCE_PATCH_SWITCH): SINCE_PATCH_SWITCH,
    count_shape_table(SINCE_RULE_CHANGE): SINCE_RULE_CHANGE,
    count_shape_table(SINCE_PATCH_SWITCH): SINCE_PATCH_SWITCH,
    count_effect_table(UNTIL_PATCH_SWITCH): UNTIL_PATCH_SWITCH,
    count_shape_table(UNTIL_PATCH_SWITCH): UNTIL_PATCH_SWITCH,
}
#: What one measure is made per (never pooled over models).
GROUP: list[str] = [
    "scenario",
    "model",
    "kind",
    "fit_by",
    "reading",
    "name",
    "past_kind",
]
#: The kinds of the readings: the two rates and the kind given an event.
_PIECE_KINDS = {"swr", "no_swr", "kind"}
#: A truth below this is zero (the truths of terms not planted are exact
#: zeros; a planted one is far from it).
_ZERO = 1e-12


def wilson(k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Wilson 95 % interval of ``k`` successes in ``n`` trials (NaN for
    ``n`` 0)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        center = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
        half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return center - half, center + half


def run_record(run: Path) -> dict:
    """The run's response, run id, scenario and data-set seed (``run.json``).

    Raises
    ------
    ValueError
        For a run that is not a simulated response.
    """
    plan = json.loads((Path(run) / "run.json").read_text())
    parts = plan["response"].split(":")
    if parts[0] != "simulated":
        raise ValueError(f"{run} is not a simulated response: {plan['response']}")
    return {
        "response": plan["response"],
        "run_id": plan["run_id"],
        "scenario": parts[1],
        "seed": int(parts[2]),
    }


def has_data(table: pd.DataFrame, reading: str) -> np.ndarray:
    """Whether each point of a reading has data: a value always; the reward
    effect where the point's cell has visits after a pump onset and visits of
    the other states; every other curve where its cell has visits (the
    ``visits*`` count columns of the readings)."""
    if reading == "values":
        return np.ones(len(table), dtype=bool)
    if reading == "reward_effect_curves":
        rewarded = table["visits_rewarded_after_pump"].fillna(0.0)
        other = table[["visits_omission", "visits_rewarded_before_pump"]].fillna(0.0)
        return ((rewarded > 0) & (other.sum(axis=1) > 0)).to_numpy()
    visits = table[[c for c in table.columns if c.startswith("visits")]]
    return (visits.fillna(0.0).sum(axis=1) > 0).to_numpy()


def _point(frame: pd.DataFrame) -> pd.Series:
    return frame["point"].astype(float).fillna(-1.0).round(9)


def unit_readings(run: Path) -> pd.DataFrame:
    """Every piece's values (per raw unit) and curves, one row per unit, term
    and point: ``estimate``, ``low``/``high`` (the simultaneous band of a
    curve; the 95 % interval of a value), ``pointwise_low``/``pointwise_high``,
    ``why_no_value`` and ``has_data``."""
    parts = []
    for folder in sorted((Path(run) / "readings").glob("*__*__*__*")):
        if folder.name.split("__")[1] not in _PIECE_KINDS:
            continue
        values = folder / "values.parquet"
        if values.exists():
            v = pd.read_parquet(values)
            v = v[v["scale"] == "per_raw_unit"].copy()
            v["low"] = v["estimate"] - Z * v["se"]
            v["high"] = v["estimate"] + Z * v["se"]
            v["pointwise_low"], v["pointwise_high"] = v["low"], v["high"]
            v = v.rename(columns={"estimand_id": "name"})
            parts.append(
                v.assign(reading="values", past_kind="", point=np.nan, has_data=True)
            )
        for reading, point in CURVES.items():
            path = folder / f"{reading}.parquet"
            if not path.exists():
                continue
            c = pd.read_parquet(path).rename(columns={point: "point"})
            if "past_kind" not in c:
                c["past_kind"] = ""
            parts.append(
                c.assign(reading=reading, name="", has_data=has_data(c, reading))
            )
    columns = [
        *UNIT,
        "kind",
        "model",
        "reading",
        "name",
        "past_kind",
        "point",
        "estimate",
        "low",
        "high",
        "pointwise_low",
        "pointwise_high",
        "why_no_value",
        "has_data",
    ]
    return pd.concat([p[columns] for p in parts], ignore_index=True)


def _no_exact_truth(out: pd.DataFrame) -> pd.Series:
    """The values whose truth can be NaN: a count curve's level (a unit with
    no row where the curve applies), and the indicator of the first visit
    after a patch switch where a curve over the visits is planted."""
    return (out["reading"] == "values") & (
        out["name"].str.endswith("_applies") | (out["name"] == FIRST_VISIT)
    )


def with_truth(readings: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """The readings joined to their truth (a curve on its reading, past kind
    and point; a value on its estimand id).

    Raises
    ------
    ValueError
        If a reading has no truth, or the truth is not one to one.
    """
    truth = truth[[*UNIT, "kind", "reading", "name", "past_kind", "point", "truth"]]
    truth = truth.assign(
        name=truth["name"].where(truth["reading"] == "values", ""), key=_point(truth)
    )
    readings = readings.assign(key=_point(readings))
    on = [*UNIT, "kind", "reading", "name", "past_kind", "key"]
    out = readings.merge(truth.drop(columns="point"), on=on, how="left")
    if len(out) != len(readings):
        raise ValueError("the truth is not one to one with the readings")
    missing = out["truth"].isna() & ~_no_exact_truth(out)
    if missing.any():
        first = out.loc[missing].iloc[0]
        raise ValueError(
            f"{int(missing.sum())} reading(s) have no truth, the first "
            f"{first['kind']} {first['model']} {first['reading']} {first['name']} "
            f"{first['past_kind']} at {first['point']}"
        )
    return out.drop(columns="key")


def _shares(out: pd.DataFrame, k: str, n: str, name: str) -> None:
    with np.errstate(invalid="ignore", divide="ignore"):
        out[name] = out[k] / out[n]
    out[f"{name}_low"], out[f"{name}_high"] = wilson(out[k], out[n])


#: The keys of one reading of one data set: a unit's curve or value.
_READING = ["response", "run_id", "seed", *GROUP, "animal", "session_date", "epoch"]


def per_curve(joined: pd.DataFrame) -> pd.DataFrame:
    """One row per data set, unit, model, kind and term (a value is a curve of
    one point), every reading kept: ``has_value`` (no ``why_no_value``),
    ``truth_known`` (every point has a truth), ``truth_zero``, and what each
    measure reads on the points with data (NaN for a reading with no point
    with data: ``n_points`` NaN) and, in the ``grid_`` columns, on the whole
    grid (NaN for a reading without a value)."""
    base = (
        joined.groupby(_READING, dropna=False)
        .agg(
            why_no_value=("why_no_value", "first"),
            truth_known=("truth", lambda t: bool(t.notna().all())),
            truth_zero=("truth", lambda t: bool(np.all(np.abs(t) < _ZERO))),
            truth_mean=("truth", "mean"),
        )
        .reset_index()
    )
    base["has_value"] = base["why_no_value"] == ""
    j = joined[(joined["why_no_value"] == "") & joined["truth"].notna()].copy()
    j["err"] = j["estimate"] - j["truth"]
    j["excl_sim"] = (j["low"] > 0) | (j["high"] < 0)
    j["excl_pw"] = (j["pointwise_low"] > 0) | (j["pointwise_high"] < 0)
    j["cover_sim"] = (j["low"] <= j["truth"]) & (j["truth"] <= j["high"])
    j["cover_pw"] = (j["pointwise_low"] <= j["truth"]) & (
        j["truth"] <= j["pointwise_high"]
    )

    def measures(part: pd.DataFrame) -> pd.DataFrame:
        return part.groupby(_READING, dropna=False).agg(
            n_points=("truth", "size"),
            excl_sim=("excl_sim", "any"),
            excl_pointwise=("excl_pw", "any"),
            pointwise_share=("excl_pw", "mean"),
            cover_whole=("cover_sim", "all"),
            cover_pointwise=("cover_pw", "mean"),
            bias=("err", "mean"),
            abs_bias_max=("err", lambda e: float(np.max(np.abs(e)))),
            sq_err=("err", lambda e: float(np.mean(e**2))),
        )

    with_data = measures(j[j["has_data"]])
    grid = measures(j).add_prefix("grid_")
    out = base.join(grid, on=_READING).join(with_data, on=_READING)
    for column in ("excl_sim", "excl_pointwise", "cover_whole"):
        out[column] = out[column].astype(float)
        out[f"grid_{column}"] = out[f"grid_{column}"].astype(float)
    return out


def _counts(part: pd.DataFrame) -> pd.Series:
    """Every reading of a group, counted by what it lacks: ``n_readings``;
    ``n_no_value`` (a ``why_no_value``, also in :func:`no_value`);
    ``n_no_truth`` (a value without a truth: a level whose unit has no bin
    where it applies); ``n_no_points_with_data`` (a value with a truth and no
    point with data: its ``grid_`` measures are kept); ``n`` (the readings
    the measures are made on) and ``grid_n``."""
    valued = part["has_value"]
    return pd.Series(
        {
            "n_readings": len(part),
            "n_no_value": int((~valued).sum()),
            "n_no_truth": int((valued & ~part["truth_known"]).sum()),
            "n_no_points_with_data": int(
                (valued & part["truth_known"] & part["n_points"].isna()).sum()
            ),
            "n": int(part["n_points"].notna().sum()),
            "grid_n": int(part["grid_n_points"].notna().sum()),
        }
    )


def _grouped(curves: pd.DataFrame, extra: dict) -> pd.DataFrame:
    if curves.empty:
        counts = ["n_readings", "n_no_value", "n_no_truth", "n_no_points_with_data"]
        return pd.DataFrame(columns=[*GROUP, *counts, "n", "grid_n", *extra])
    groups = curves.groupby(GROUP, dropna=False)
    counts = groups.apply(_counts, include_groups=False)
    measured = groups.agg(**extra)
    return counts.join(measured).reset_index()


def _null_groups(curves: pd.DataFrame, known: str) -> np.ndarray:
    """The rows of the groups (:data:`GROUP`) with a known truth whose known
    truths are all zero: a reading of such a group without a truth is kept,
    to be counted (``n_no_truth``)."""
    frame = curves.assign(
        _zero=curves["truth_zero"] | ~curves[known], _known=curves[known]
    )
    groups = frame.groupby(GROUP, dropna=False)
    all_zero = groups["_zero"].transform("min").astype(bool)
    any_known = groups["_known"].transform("max").astype(bool)
    return (all_zero & any_known).to_numpy()


def exclusion(curves: pd.DataFrame) -> pd.DataFrame:
    """How often a band or an interval excludes zero, for the terms whose
    truth is zero (module docstring); every reading counted (:func:`_counts`)."""
    null = curves[_null_groups(curves, "truth_known")]
    out = _grouped(
        null,
        {
            "n_excl_sim": ("excl_sim", "sum"),
            "n_excl_pointwise": ("excl_pointwise", "sum"),
            "mean_pointwise_share": ("pointwise_share", "mean"),
            "grid_n_excl_sim": ("grid_excl_sim", "sum"),
        },
    )
    _shares(out, "n_excl_sim", "n", "share_excl_sim")
    _shares(out, "n_excl_pointwise", "n", "share_excl_pointwise")
    _shares(out, "grid_n_excl_sim", "grid_n", "grid_share_excl_sim")
    return out.assign(n_counts="data sets x units")


def recovery(curves: pd.DataFrame) -> pd.DataFrame:
    """Bias, RMSE, coverage and, where the truth is not zero, detection, for
    every term (module docstring), with the mean truth over the readings
    (``truth_mean``, over the points of a curve); every reading counted
    (:func:`_counts`)."""
    out = _grouped(
        curves,
        {
            "truth_zero": ("truth_zero", "all"),
            "truth_mean": ("truth_mean", "mean"),
            "bias": ("bias", "mean"),
            "abs_bias_max": ("abs_bias_max", "max"),
            "rmse": ("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
            "coverage_pointwise": ("cover_pointwise", "mean"),
            "n_cover_whole": ("cover_whole", "sum"),
            "n_detect": ("excl_sim", "sum"),
            "grid_bias": ("grid_bias", "mean"),
            "grid_rmse": ("grid_sq_err", lambda s: float(np.sqrt(np.mean(s)))),
            "grid_n_cover_whole": ("grid_cover_whole", "sum"),
        },
    )
    _shares(out, "n_cover_whole", "n", "coverage_whole")
    _shares(out, "grid_n_cover_whole", "grid_n", "grid_coverage_whole")
    _shares(out, "n_detect", "n", "detection")
    zero = out["truth_zero"].to_numpy(dtype=bool)
    for column in ("n_detect", "detection", "detection_low", "detection_high"):
        out.loc[zero, column] = np.nan
    return out.assign(n_counts="data sets x units")


def along_axis(joined: pd.DataFrame) -> pd.DataFrame:
    """For each curve, at each point: the readings without a value
    (``n_no_value``), and over those with one: whether the point has data
    (``n_with_data``), the truth, the mean estimate, bias, RMSE, pointwise
    coverage and the mean half width of the simultaneous band over the data
    sets and units (``n``)."""
    curves = joined[joined["reading"] != "values"]
    no_value = (
        curves.assign(missing=curves["why_no_value"] != "")
        .groupby([*GROUP, "point"], dropna=False)["missing"]
        .sum()
        .rename("n_no_value")
    )
    j = curves[curves["why_no_value"] == ""]
    j = j.assign(
        err=j["estimate"] - j["truth"],
        cover=(j["pointwise_low"] <= j["truth"]) & (j["truth"] <= j["pointwise_high"]),
        half_width=(j["high"] - j["low"]) / 2,
    )
    measured = j.groupby([*GROUP, "point"], dropna=False).agg(
        n=("err", "size"),
        n_with_data=("has_data", "sum"),
        truth=("truth", "mean"),
        estimate=("estimate", "mean"),
        bias=("err", "mean"),
        rmse=("err", lambda e: float(np.sqrt(np.mean(e**2)))),
        coverage_pointwise=("cover", "mean"),
        mean_band_half_width=("half_width", "mean"),
    )
    out = no_value.to_frame().join(measured).reset_index()
    out["n"] = out["n"].fillna(0).astype(int)
    return out.assign(n_counts="data sets x units")


def no_value(joined: pd.DataFrame) -> pd.DataFrame:
    """The readings without a value, by reason (one count per data set, unit
    and term)."""
    j = joined.drop_duplicates(
        ["seed", *GROUP, "animal", "session_date", "epoch", "why_no_value"]
    )
    reason = j["why_no_value"].str.split(":").str[0].replace("", "has value")
    return (
        j.assign(reason=reason)
        .groupby([*GROUP, "reason"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
        .assign(n_counts="data sets x units")
    )


def _summary_truth(joined: pd.DataFrame) -> pd.DataFrame:
    """The truth over the animals of each model, kind, term and point: the
    mean over the animals of each animal's mean truth over its units with a
    value (the units the summaries use); also the difference SWR minus No SWR,
    over the units where both kinds have a value (as the summaries take it,
    of the values and of the curves)."""
    keys = ["model", "fit_by", "kind", "reading", "name", "past_kind"]
    j = joined[joined["why_no_value"] == ""].assign(key=_point(joined))
    per_animal = j.groupby([*keys, "key", "animal"], dropna=False)["truth"].mean()
    out = per_animal.groupby([*keys, "key"], dropna=False).mean().reset_index()
    unit = ["model", "fit_by", "reading", "name", "past_kind", "key", *UNIT[:3]]
    of_kind = j[j["kind"].isin(KINDS)]
    wide = of_kind.pivot_table(index=unit, columns="kind", values="truth")
    if set(KINDS) <= set(wide.columns):
        both = wide.dropna(subset=list(KINDS))
        diff = (both["SWR"] - both["No SWR"]).rename("truth").reset_index()
        diff = (
            diff.groupby([*unit[:-2]], dropna=False)["truth"]
            .mean()
            .groupby(unit[:-3], dropna=False)
            .mean()
            .reset_index()
        )
        out = pd.concat([out, diff.assign(kind=DIFFERENCE)], ignore_index=True)
    return out


def over_animals(run: Path, record: dict, joined: pd.DataFrame) -> pd.DataFrame:
    """The summaries over the animals joined to their truth
    (:func:`_summary_truth`): one row per model, kind (and the difference of
    the kinds' values), term and point, with the units without a value
    (``n_units_without_value``) and the animals (``n_animals``).

    Raises
    ------
    ValueError
        If a summary row with an estimate has no truth (but a level whose
        units have no bin where it applies).
    """
    parts = []
    summaries = Path(run) / "summaries"
    for path in sorted(summaries.glob("values__over_animals__*__*.parquet")):
        v = pd.read_parquet(path)
        v = v[v["scale"] == "per_raw_unit"]
        fit_by, model = path.stem.split("__")[-2:]
        parts.append(
            v.rename(columns={"estimand_id": "name", "tested": "kind"}).assign(
                model=model,
                fit_by=fit_by,
                reading="values",
                past_kind="",
                point=np.nan,
                has_data=True,
            )
        )
    for reading, point in CURVES.items():
        for path in sorted(summaries.glob(f"{reading}__over_animals__*.parquet")):
            c = pd.read_parquet(path).rename(columns={point: "point"})
            if "past_kind" not in c:
                c["past_kind"] = ""
            parts.append(
                c.assign(reading=reading, name="", has_data=has_data(c, reading))
            )
    if not parts:
        return pd.DataFrame()
    columns = [
        "fit_by",
        "kind",
        "model",
        "reading",
        "name",
        "past_kind",
        "point",
        "estimate",
        "low",
        "high",
        "has_data",
        "n_animals",
        "n_units_without_value",
    ]
    s = pd.concat([p.reindex(columns=columns) for p in parts], ignore_index=True)
    s = s.assign(key=_point(s))
    truth = _summary_truth(joined)
    out = s.merge(
        truth,
        on=["model", "fit_by", "kind", "reading", "name", "past_kind", "key"],
        how="left",
    ).drop(columns="key")
    missing = (
        out["truth"].isna()
        & np.isfinite(out["estimate"].astype(float))
        & ~_no_exact_truth(out)
    )
    if missing.any():
        first = out.loc[missing].iloc[0]
        raise ValueError(
            f"{run}: {int(missing.sum())} summary row(s) have no truth, the first "
            f"{first['kind']} {first['model']} {first['fit_by']} {first['reading']} "
            f"{first['name']} {first['past_kind']} at {first['point']}"
        )
    return out.assign(**record)


#: Why a reading over the animals has no measure.
ONE_ANIMAL = "one animal: no interval over animals"
NO_SUMMARY = "no summary row"


def over_animals_measures(s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exclusion of zero (truth zero) and recovery with detection over the
    animals, on the points with data; ``n`` counts data sets. Every summary
    reading is counted: ``n_readings``, ``n_no_estimate`` (no value over the
    animals), ``n_no_interval`` (a value but no interval: one animal),
    ``n_no_points_with_data``, and ``reason`` names why a group has no
    measure (:data:`ONE_ANIMAL`); ``n_units_without_value`` sums the units
    the summaries left out."""
    if s.empty:
        empty = pd.DataFrame({"reason": [NO_SUMMARY], "n": [0]})
        return empty, empty.copy()
    s = s.copy()
    estimate = s["estimate"].astype(float)
    low = s["low"].astype(float)
    s["usable"] = np.isfinite(estimate) & np.isfinite(low) & s["has_data"]
    s["excl"] = (s["low"] > 0) | (s["high"] < 0)
    s["cover"] = (s["low"] <= s["truth"]) & (s["truth"] <= s["high"])
    s["err"] = s["estimate"] - s["truth"]
    keys = ["seed", *GROUP]
    reading = s.groupby(keys, dropna=False).agg(
        has_estimate=("estimate", lambda e: bool(np.isfinite(e.astype(float)).any())),
        has_interval=("low", lambda e: bool(np.isfinite(e.astype(float)).any())),
        has_data=("usable", "any"),
        units_without_value=("n_units_without_value", "max"),
        truth_zero=("truth", lambda t: bool(np.all(np.abs(t) < _ZERO))),
        truth_known=("truth", lambda t: bool(t.notna().all())),
    )
    u = s[s["usable"]]
    measured = u.groupby(keys, dropna=False).agg(
        excl=("excl", "any"),
        cover=("cover", "all"),
        bias=("err", "mean"),
        sq_err=("err", lambda e: float(np.mean(e**2))),
    )
    curve = reading.join(measured).reset_index()
    curve["excl"] = curve["excl"].astype(float)
    curve["cover"] = curve["cover"].astype(float)

    def counted(part: pd.DataFrame) -> pd.Series:
        no_truth = part["has_estimate"] & ~part["truth_known"]
        no_estimate = ~part["has_estimate"]
        no_interval = part["has_estimate"] & ~part["has_interval"]
        n = int(part["excl"].notna().sum())
        return pd.Series(
            {
                "n_readings": len(part),
                "n_no_estimate": int(no_estimate.sum()),
                "n_no_interval": int(no_interval.sum()),
                "n_no_truth": int(no_truth.sum()),
                "n_no_points_with_data": int(
                    (part["has_interval"] & part["excl"].isna()).sum()
                ),
                "n": n,
                "n_units_without_value": float(part["units_without_value"].sum()),
                "reason": ONE_ANIMAL if n == 0 and no_interval.any() else "",
            }
        )

    def grouped(part: pd.DataFrame, extra: dict) -> pd.DataFrame:
        if part.empty:
            return pd.DataFrame(columns=[*GROUP, "n", "reason", *extra])
        groups = part.groupby(GROUP, dropna=False)
        return (
            groups.apply(counted, include_groups=False)
            .join(groups.agg(**extra))
            .reset_index()
        )

    null = grouped(
        curve[_null_groups(curve, "truth_known")], {"n_excl": ("excl", "sum")}
    )
    _shares(null, "n_excl", "n", "share_excl")
    rec = grouped(
        curve,
        {
            "truth_zero": ("truth_zero", "all"),
            "bias": ("bias", "mean"),
            "rmse": ("sq_err", lambda e: float(np.sqrt(np.mean(e)))),
            "n_cover": ("cover", "sum"),
            "n_detect": ("excl", "sum"),
        },
    )
    _shares(rec, "n_cover", "n", "coverage")
    _shares(rec, "n_detect", "n", "detection")
    zero = rec["truth_zero"].to_numpy(dtype=bool)
    for column in ("n_detect", "detection", "detection_low", "detection_high"):
        rec.loc[zero, column] = np.nan
    return null.assign(n_counts="data sets"), rec.assign(n_counts="data sets")


def tables(runs: list[Path]) -> dict[str, pd.DataFrame]:
    """Every measure of a set of stored data sets (module docstring), by
    name; also ``per_data_set`` (:func:`per_curve`)."""
    joined, summaries = [], []
    for run in runs:
        record = run_record(run)
        truth = pd.concat(
            [
                pd.read_parquet(p)
                for p in sorted((Path(run) / "truth").glob("*.parquet"))
            ],
            ignore_index=True,
        )
        one = with_truth(unit_readings(run), truth).assign(**record)
        joined.append(one)
        summaries.append(over_animals(run, record, one))
    joined = pd.concat(joined, ignore_index=True)
    curves = per_curve(joined)
    out = {
        "exclusion": exclusion(curves),
        "recovery": recovery(curves),
        "along_axis": along_axis(joined),
        "no_value": no_value(joined),
        "per_data_set": curves,
    }
    summaries = [s for s in summaries if len(s)]
    null, rec = over_animals_measures(
        pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    )
    out["over_animals_exclusion"] = null
    out["over_animals_recovery"] = rec
    return out
