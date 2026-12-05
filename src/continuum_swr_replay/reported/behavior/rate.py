"""The behavior summary's rate values: what the rate of SWR and No SWR events
follows during the well visits, read from the stored summaries of the rate
series run (``docs/rate_series.md``).

Every number here is read from a table the run already holds: the run's
``summaries/`` (``scripts/replay_models/rate/read_rate_series.py summarize``)
and its held-out stage's ``summary/`` (``assess_rate_series.py
heldout_summary``). Those were computed at the run's stages by the tested
functions of ``analysis.replay_models.rate`` (``visit_rate_statistics``:
``summarize_estimands``, ``curve_over_animals``; ``plain_rates``:
``summarize_plain_rates``; ``rate_series_comparison``: ``gain_summary``). This
module selects rows and counts its inputs; what it reads that no stored table
holds whole is computed at the build by the functions of ``analysis``: the
observed rates' windows and ratios (``plain_rates``), the highest point of a
curve (``series_readings.curve_peak``) and the clock contrasts with their
bootstrap (``series_readings.summarize_curve_contrasts``).

- :func:`cohort_values`: the cohort of the fits, their health and the plain
  rates;
- :func:`coefficient_values`: the reward on this visit at the events' times,
  the value, the uncertainty (of ``joint:unc``, the joint model with the
  uncertainty slope, which left the joint model on 2026-12-03) and the wells,
  over the animals of the animal fits and of the day fits;
- :func:`curve_values`: each curve the figures draw, over the animals of the
  animal fits, at the reading points :data:`CURVES` declares;
- :func:`observed_values`: the observed rates of Figure 3e (every visit
  together): the first second after arrival, the highest cell of the mean
  curve, the last drawn cell and each animal's drop before leaving
  (``plain_rates.window_rates``, ``cell_rate_ratios``;
  ``series_readings.curve_peak``);
- :func:`ratio_values`: the numbers of the text on the ratio scale
  (``series_readings.as_ratio``): the reward on this visit, the highest
  point of each history curve and the kind model's first point;
- :func:`heldout_values`: the held-out gains of Figure S4p's terms
  (``rate_series_comparison.HELDOUT_TERMS``), the rival reading and the
  gains of the variants of the joint model against it (Figure S4i,
  ``SUPPLEMENT_HELDOUT_TERMS``).

A coefficient of a variant of the joint model, or a variant's gain, that the
run does not hold (a run made before 2026-12-03 has no variant) is not read:
it is counted and named (``rate_coefficients_not_stored``,
``rate_heldout_variants_not_stored``).

Every value is pending (:data:`DRAFT_NOTE`): the run is a draft. A value read
from a table made on other tables than the current ones is pending as well
(:func:`~.inputs.fit_staleness`), and so is one whose summary row has a unit of
the fit without a value.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content.content_series_statistics import (
    LEAVING_CONTRAST_TIMES_S,
)
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    drop_contrast,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
    ALL_VISITS,
    cell_rate_ratios,
    visits_at_risk_shares,
    window_rates,
)
from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
    HELDOUT_TERMS,
    SUPPLEMENT_HELDOUT_TERMS,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate import VARIANTS
from continuum_swr_replay.analysis.replay_models.series_readings import (
    as_ratio,
    curve_contrast_units,
    curve_peak,
    nearest_points,
    summarize_curve_contrasts,
)
from continuum_swr_replay.data_loaders.epoch_register import format_epoch_identifier
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.behavior.inputs import fit_staleness
from continuum_swr_replay.reported.formatting import milliseconds
from continuum_swr_replay.reported.values import Tags, Value, pend, rel, value_factory

DRAFT_NOTE = (
    "a draft: the rate series run predates the planned rebuild of the tables "
    "(paths.RATE_SERIES_RUN, a draft run), and its held-out comparison "
    "(paths.RATE_SERIES_HELDOUT) has not been validated on simulated data"
)
"""The pending note every rate value carries until the rebuilt tables are
fitted and the held-out comparison is validated on simulated data."""

BY_ANIMAL, BY_DAY = "animal", "day"
JOINT, BASE, VALUE_ONLY = "joint", "B7", "Q-value"
UNCERTAINTY_MODEL = "joint:unc"
"""The joint model with the uncertainty slope (``visit_rate.VARIANTS``)."""
KIND_MODEL = "SWR given an event"
"""The kind model's ``kind`` in the curve tables (``visit_rate.KIND_GIVEN_AN_EVENT``)."""

COMPLETENESS = ("partial", "animals_planned", "animals_read")
"""The columns every summary table of a run carries that say whether it was
read whole."""

#: The summaries' ``tested`` labels of a value over the animals, by key word.
TESTED = {"swr": "SWR", "no_swr": "No SWR", "difference": "SWR minus No SWR"}
TESTED_TEXT = {
    "swr": "SWR events",
    "no_swr": "No SWR events",
    "difference": "SWR less No SWR (each animal's difference, then summarized)",
}

#: What each line of a curve is, by its key word (:attr:`Curve.lines`).
LINE_TEXT = {
    "swr": "SWR events",
    "no_swr": "No SWR events",
    "after_swr": "after a SWR event",
    "after_no_swr": "after a No SWR event",
    "kind_model": "the kind model (the odds that an event is a SWR event)",
    "difference": (
        "SWR over No SWR (the SWR rate model's curve less the No SWR rate model's)"
    ),
}

#: The units of the fit whose summaries over the animals are read, by key word.
FIT_BYS = {"animal": BY_ANIMAL, "day": BY_DAY}
ESTIMATE_TEXT = {
    BY_ANIMAL: "the mean over the animals of the animal fits' values",
    BY_DAY: "the animal-balanced mean of the day fits' values",
}
FIT_BY_TEXT = {
    BY_ANIMAL: (
        "one fit per animal; the mean over the animals with the t interval on "
        "A - 1 degrees of freedom (95 %)"
    ),
    BY_DAY: (
        "one fit per recording day; the animal-balanced mean over the days with "
        "the 95 % interval of the nested bootstrap (animals, then their days), "
        "t-corrected over the animals"
    ),
}


@dataclass(frozen=True)
class Coefficient:
    """One coefficient the builder reads from the values over the animals.

    Attributes
    ----------
    word : str
        Its key word.
    model : str
        The model of the series it is read from.
    estimand : str
        Its ``estimand_id``.
    scale : str
        Its ``scale``.
    tags : Tags
    text : str
        What it is, for the description.
    unit : str
    """

    word: str
    model: str
    estimand: str
    scale: str
    tags: Tags
    text: str
    unit: str


_REWARD_TEXT = (
    "the reward on this visit at the events' times (rew_at_event_times: rew plus "
    "the reward-effect curve, averaged over the unit's events of the kind at the "
    "time since arrival of the bin each starts in)"
)
_VALUE_UNIT = "log rate ratio per SD of value over the visits"

COEFFICIENTS: tuple[Coefficient, ...] = (
    Coefficient(
        "reward_at_events_joint",
        JOINT,
        "rew_at_event_times",
        "per_raw_unit",
        TAGS["rate_reward"],
        f"{_REWARD_TEXT}, in the model with every term (joint)",
        "log rate ratio",
    ),
    Coefficient(
        "reward_at_events_base",
        BASE,
        "rew_at_event_times",
        "per_raw_unit",
        TAGS["rate_reward"],
        f"{_REWARD_TEXT}, in the base model (B7)",
        "log rate ratio",
    ),
    Coefficient(
        "value_only",
        VALUE_ONLY,
        "reward_belief_mean_chosen_arm_preoutcome",
        "per_visit_sd",
        TAGS["rate_value_only"],
        "the value slope (the value of the visited well) in the value-only model "
        "(Q-value), one slope for all time",
        _VALUE_UNIT,
    ),
    Coefficient(
        "value_rewarded_time",
        JOINT,
        "value_in_rewarded_time",
        "per_visit_sd",
        TAGS["rate_value_joint"],
        "the value slope in rewarded time (value plus reward x value) in the model "
        "with every term (joint): value beyond the last ten rewards",
        _VALUE_UNIT,
    ),
    Coefficient(
        "value_unrewarded_time",
        JOINT,
        "value_in_unrewarded_time",
        "per_visit_sd",
        TAGS["rate_value_joint"],
        "the value slope in unrewarded time (the value coefficient) in the model "
        "with every term (joint)",
        _VALUE_UNIT,
    ),
    Coefficient(
        "value_rewarded_less_unrewarded",
        JOINT,
        "value_rewarded_less_unrewarded",
        "per_visit_sd",
        TAGS["rate_value_joint"],
        "the value slope in rewarded less unrewarded time (the reward x value "
        "coefficient) in the model with every term (joint)",
        _VALUE_UNIT,
    ),
    Coefficient(
        "uncertainty",
        UNCERTAINTY_MODEL,
        "reward_belief_variance_chosen_arm_preoutcome",
        "per_visit_sd",
        TAGS["rate_uncertainty"],
        "the uncertainty slope (the uncertainty about the visited well) in the "
        "joint model with the uncertainty slope (joint:unc; the uncertainty left "
        "the joint model on 2026-12-03): uncertainty beyond time in the patch, "
        "time since a rule change, drift, value and recent rewards",
        "log rate ratio per SD of uncertainty over the visits",
    ),
    Coefficient(
        "well_sd",
        JOINT,
        "well_sd",
        "per_raw_unit",
        TAGS["rate_wells"],
        "the SD of the wells' levels within a unit (each well once, population SD) "
        "in the model with every term (joint); biased upward by estimation noise "
        "(read beside its noise floor)",
        "log rate ratio",
    ),
    Coefficient(
        "well_sd_noise_floor",
        JOINT,
        "well_sd_noise_floor",
        "per_raw_unit",
        TAGS["rate_wells"],
        "the noise floor of the wells' SD within a unit (sqrt of the mean variance "
        "of the wells' levels) in the model with every term (joint)",
        "log rate ratio",
    ),
)
"""The coefficients read, each from the values over the animals of the animal
fits and of the day fits (``values__over_animals__<unit>__<model>``)."""


@dataclass(frozen=True)
class Curve:
    """One curve the builder reads from a curve table over the animals.

    Attributes
    ----------
    word : str
        Its key word.
    table : str
        The curve table (``<table>__over_animals__animal``).
    point : str
        The table's column of the curve's grid.
    lines : dict
        Each line of the curve by its key word: the rows' ``kind`` and any
        other column the line is selected by (``term``, ``past_kind``).
    reading_points : tuple or None
        Where the curve is read: ``(word, grid value)`` pairs, or None for the
        first, the middle and the last point of the stored grid.
    reason : str
        Why these reading points.
    tags : Tags
    text : str
        What the curve is, for the description.
    point_unit : str
        The unit of the grid.
    unit : str
        The unit of the curve.
    nearest : bool
        Whether the reading points are times read at the grid point nearest
        each (``series_readings.nearest_points``) rather than grid values.
    ratio : bool
        Whether the curve's values are given as ratios (``exp`` of the stored
        log values, ``series_readings.as_ratio``) rather than on the log scale.
    """

    word: str
    table: str
    point: str
    lines: Mapping[str, Mapping[str, str]]
    reading_points: tuple[tuple[str, float], ...] | None
    reason: str
    tags: Tags
    text: str
    point_unit: str
    unit: str = "log rate ratio"
    nearest: bool = False
    ratio: bool = False


_ENDS = (
    "the first, the middle and the last point of the stored grid: places to read "
    "the curve, not analysis windows"
)
_RATE_LINES = {"swr": {"kind": "SWR"}, "no_swr": {"kind": "No SWR"}}
ARRIVAL_TERM = "s(log_time_since_visit_start)"
LEAVING_TERM = "s(log_time_until_visit_end)"

CLOCK_READING_S: dict[str, tuple[tuple[str, float], ...]] = {
    "arrival": (("early", 0.75), ("middle", 3.0), ("late", 8.0)),
    "leaving": (
        ("quarter_second", LEAVING_CONTRAST_TIMES_S[0]),
        ("two_seconds", LEAVING_CONTRAST_TIMES_S[1]),
    ),
}
"""The times (s) at which the clock curves of the kind model and of the two
kinds' difference are read, and the clock contrasts made (fixed settings,
read at the nearest stored grid point): after arrival, early, in the middle
and late; before leaving, the last quarter second against 2 s before (the
content series' times, ``content_series_statistics.LEAVING_CONTRAST_TIMES_S``)."""

_CLOCK_TERMS = {"arrival": ARRIVAL_TERM, "leaving": LEAVING_TERM}
_CLOCK_WORDS = {"arrival": "since arrival", "leaving": "until the final poke-out"}


def _clock_curve(
    word: str, clock: str, line: str, kind: str, unit: str, what: str
) -> Curve:
    """A clock curve of the joint model read as a ratio at the grid points
    nearest :data:`CLOCK_READING_S`."""
    times = ", ".join(f"{t:g} s" for _, t in CLOCK_READING_S[clock])
    return Curve(
        f"{word}_{clock}",
        "clock_curves",
        "point",
        {line: {"kind": kind, "term": _CLOCK_TERMS[clock]}},
        CLOCK_READING_S[clock],
        f"the grid points nearest {times}: fixed settings, places to read the "
        "curve, not analysis windows",
        TAGS["rate_kind_clock"],
        f"{what}, by the time {_CLOCK_WORDS[clock]} (a centered curve: a ratio "
        "against the curve's mean over the unit's bins)",
        "s",
        unit=unit,
        nearest=True,
        ratio=True,
    )


CURVES: tuple[Curve, ...] = (
    Curve(
        "visit_time",
        "clock_curves",
        "point",
        {k: {**v, "term": ARRIVAL_TERM} for k, v in _RATE_LINES.items()},
        None,
        _ENDS,
        TAGS["rate_visit_time"],
        "the time course of a visit: the curve over the time since arrival "
        "(summing to zero over the unit's bins)",
        "s",
    ),
    Curve(
        "leaving",
        "clock_curves",
        "point",
        {k: {**v, "term": LEAVING_TERM} for k, v in _RATE_LINES.items()},
        None,
        _ENDS,
        TAGS["rate_leaving"],
        "the rate before leaving: the curve over the time until the final poke-out "
        "(summing to zero over the unit's bins; the event rule's drop is not "
        "taken out)",
        "s",
    ),
    Curve(
        "reward_curve",
        "reward_effect_curves",
        "time_since_arrival_s",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_reward_curve"],
        "the model's reward ratio (rewarded over unrewarded: rew plus the "
        "reward-effect curve) over the time since arrival",
        "s",
    ),
    Curve(
        "reward_history",
        "lag_curves",
        "lag",
        _RATE_LINES,
        (("one", 1.0), ("two", 2.0), ("five", 5.0), ("ten", 10.0)),
        "the visits 1, 2, 5 and 10 back: the visit before, the one before it, and "
        "two further lags to the last visit the curve reaches",
        TAGS["rate_reward_history"],
        "the reward on an earlier visit (a reward against an omission, that many "
        "visits back)",
        "visits back",
    ),
    Curve(
        "after_swr",
        "history_curves",
        "lag_s",
        {
            "swr": {"kind": "SWR", "past_kind": "same"},
            "no_swr": {"kind": "No SWR", "past_kind": "other"},
        },
        None,
        _ENDS,
        TAGS["rate_after_swr"],
        "the rate after a SWR event, by the time since its end (the SWR model's "
        "same-kind history curve, the No SWR model's other-kind curve), against "
        "no past event within 5 s",
        "s",
    ),
    Curve(
        "after_no_swr",
        "history_curves",
        "lag_s",
        {
            "swr": {"kind": "SWR", "past_kind": "other"},
            "no_swr": {"kind": "No SWR", "past_kind": "same"},
        },
        None,
        _ENDS,
        TAGS["rate_after_no_swr"],
        "the rate after a No SWR event, by the time since its end (the No SWR "
        "model's same-kind history curve, the SWR model's other-kind curve), "
        "against no past event within 5 s",
        "s",
    ),
    Curve(
        "next_kind",
        "history_curves",
        "lag_s",
        {
            "after_swr": {"kind": KIND_MODEL, "past_kind": "SWR"},
            "after_no_swr": {"kind": KIND_MODEL, "past_kind": "No SWR"},
        },
        None,
        _ENDS,
        TAGS["rate_next_kind"],
        "the kind of the next event: the odds that an event is a SWR event (the "
        "kind model) after a past event of that kind, by the time since its end, "
        "against no past event within 5 s",
        "s",
        unit="log odds ratio",
    ),
    *(
        _clock_curve(word, clock, line, kind, unit, what)
        for clock in ("arrival", "leaving")
        for word, line, kind, unit, what in (
            (
                "kind_clock",
                "kind_model",
                KIND_MODEL,
                "odds ratio",
                "the kind of an event over the visit",
            ),
            (
                "clock_difference",
                "difference",
                TESTED["difference"],
                "ratio of rate ratios",
                "the two kinds' time courses compared",
            ),
        )
    ),
    Curve(
        "drift",
        "drift_curves",
        "point",
        _RATE_LINES,
        (("first", 0.0), ("middle", 90.0), ("last", 180.0)),
        "visits 0, 90 and 180: the first, middle and last visit of the range "
        "Figure S4o draws; beyond visit 180 four of the five animals have 10 or "
        "fewer visits per point",
        TAGS["rate_drift"],
        "the drift over the session, by the visit number (summing to zero over the "
        "unit's bins)",
        "visit number",
    ),
    Curve(
        "rule_change",
        "count_effect_curves_trials_since_block_change",
        "trials_since_block_change",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_rule_change"],
        "the rate after a rule change, by the trials since it (the level after the "
        "session's first real change plus the curve; nothing before that change)",
        "trials",
    ),
    Curve(
        "patch_stay",
        "count_effect_curves_visits_since_patch_entry",
        "visits_since_patch_entry",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_patch_stay"],
        "the rate during a stay in a patch, by the visits since the patch switch "
        "(the level after the session's first real switch plus the curve)",
        "visits",
    ),
)
"""The curves read, each from the model with every term (joint), fit per
animal, at its declared reading points."""

#: The key word and tags of each term of Figure S4p and of each variant of
#: Figure S4i, by its comparison.
HELDOUT_WORDS: dict[str, tuple[str, Tags]] = {
    "B1 against B0": ("visit_time", TAGS["rate_heldout_visit_time"]),
    "B3 against B1": ("reward", TAGS["rate_heldout_reward"]),
    "B4 against B3": ("leaving", TAGS["rate_heldout_visit_time"]),
    "B5 against B4": ("clustering", TAGS["rate_heldout_clustering"]),
    "B6 against B5": ("other_kind", TAGS["rate_heldout_clustering"]),
    "B7 against B6": ("wells", TAGS["rate_heldout_wells"]),
    "B7 with the slow curves against B7": ("slow_changes", TAGS["rate_heldout_slow"]),
    "Q-history against B7": ("reward_history", TAGS["rate_heldout_reward_history"]),
    "Q-value against B7": ("value", TAGS["rate_heldout_value"]),
    "joint:unc against joint": ("uncertainty", TAGS["rate_heldout_uncertainty"]),
    "joint:value-smooth against joint": (
        "value_smooth",
        TAGS["rate_heldout_value_smooth"],
    ),
    "joint:evidence against joint": ("evidence", TAGS["rate_heldout_evidence"]),
}
RIVAL = "Q-value against Q-history"
"""The rival reading (D39 of the plan): the value-only model against the
reward-history model, not nested."""

FIT_PLAN = ("sessions", "kinds", "models", "settings", "fit_bys", "response")
"""What defines a run's fits in its ``run.json``, beside each input table's
``sha256``; the same keys as ``visualization.rate_series_panels.FIT_PLAN``,
which the figures check."""


OBSERVED_TABLES = ("observed_rates", "observed_rates__over_animals__animal")
"""The ``rates`` stage's observed rates: each animal's cells and their summary
over the animals (``plain_rates.observed_rates``,
``summarize_observed_rates``)."""

CLOCK_UNIT_TABLES = ("clock_curves", "event_rule_drop")
"""The per-unit clock curves (each animal fit's, for the clock contrasts)
and the drop the event rule alone gives (``event_rule_drop.expected_drop``)."""

VISITS_AT_RISK_S: tuple[float, ...] = (3.0, 5.0, 7.0)
"""The starts (s after arrival) of the cells whose share of visits still at
risk is read (fixed settings)."""

ARRIVAL_DRAWN_END_S = 8.0
"""The end (s) of the time since arrival Figure 3e draws
(``visualization.rate_series_panels.VISIT_AXES``; a test holds the two
equal): the highest cell of a mean curve is read over the cells drawn."""
FIRST_SECOND: tuple[float, float] = (0.0, 1.0)
"""The first second after arrival (s): the cells it is made of."""
LAST_DRAWN_CELL: tuple[float, float] = (7.5, 8.0)
"""The last cell Figure 3e draws after arrival (s)."""
LEAVING_CELL: tuple[float, float] = (0.0, 0.25)
"""The last cell before leaving (s until the final poke-out)."""
LEAVING_REFERENCE: tuple[float, float] = (1.75, 2.0)
"""The cell 2 s before leaving: the quarter second that starts 2 s before the
final poke-out (s until it)."""


@dataclass(frozen=True)
class RateRun:
    """What the builder reads of a rate series run.

    Attributes
    ----------
    plan : dict
        The run's ``run.json``.
    manifest : dict
        The run's ``manifest.json``.
    tables : dict of str to pd.DataFrame
        The summary tables read, by name.
    gains : pd.DataFrame
        The held-out stage's ``gain_summary``.
    paths : tuple of Path
        Every file read.
    source : str
        The run's summaries folder, for the values' sources.
    heldout_source : str
        The held-out summary, for the values' sources.
    """

    plan: dict[str, Any]
    manifest: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    gains: pd.DataFrame
    paths: tuple[Path, ...]
    source: str
    heldout_source: str


def _values_tables(models: set[str]) -> list[str]:
    return sorted(
        {
            f"values__over_animals__{fit_by}__{c.model}"
            for c in COEFFICIENTS
            if c.model in models
            for fit_by in FIT_BYS.values()
        }
    )


def table_names() -> list[str]:
    """Every summary table the builder needs (:func:`variant_table_names`
    are read when stored)."""
    names = [
        "units",
        *OBSERVED_TABLES,
        *CLOCK_UNIT_TABLES,
        "plain_rates__over_animals__animal",
        "plain_rates__over_animals__session",
    ]
    names += _values_tables({c.model for c in COEFFICIENTS} - set(VARIANTS))
    names += list(dict.fromkeys(f"{c.table}__over_animals__animal" for c in CURVES))
    return names


def variant_table_names() -> list[str]:
    """The values tables of the variants of the joint model
    (``visit_rate.VARIANTS``) the builder reads when the run holds them."""
    return _values_tables(set(VARIANTS))


def _require_whole(table: pd.DataFrame, name: str) -> None:
    """Refuse a summary table that was not made from every planned piece."""
    missing = [c for c in COMPLETENESS if c not in table.columns]
    if missing:
        raise ValueError(f"The rate summary table {name!r} lacks {missing}.")
    if table["partial"].astype(bool).any():
        raise ValueError(
            f"The rate summary table {name!r} is partial: a planned piece of the "
            "run was not read, so it is not over the whole run."
        )
    for planned, read in (
        table[["animals_planned", "animals_read"]].drop_duplicates().itertuples(False)
    ):
        if planned != read:
            raise ValueError(
                f"The rate summary table {name!r} is over the animals {read}, not "
                f"every planned animal ({planned})."
            )


def _plan_fits(plan: Mapping[str, Any], name: str) -> dict[str, Any]:
    missing = [key for key in (*FIT_PLAN, "inputs") if key not in plan]
    if missing:
        raise ValueError(f"The plan of the rate series run {name!r} lacks {missing}.")
    fits = {key: plan[key] for key in FIT_PLAN}
    fits["inputs"] = {k: entry["sha256"] for k, entry in plan["inputs"].items()}
    return fits


def read_rate_run(run_dir: Path, heldout_dir: Path) -> RateRun:
    """Read the summary tables of the rate series run ``run_dir`` and the gains
    of its held-out stage ``heldout_dir`` (``<run>/heldout/<settings>``).

    Raises
    ------
    FileNotFoundError
        Naming every file the run or the stage lacks.
    ValueError
        If a table is partial or not over every planned animal, or the held-out
        stage's run has other fits than ``run_dir`` (sessions, kinds, models,
        settings, units of the fit, response or input tables).
    """
    run_dir, heldout_dir = Path(run_dir), Path(heldout_dir)
    folder = run_dir / "summaries"
    names = table_names()
    files = {name: folder / f"{name}.parquet" for name in names}
    variants = {name: folder / f"{name}.parquet" for name in variant_table_names()}
    gains_path = heldout_dir / "summary" / "gain_summary.parquet"
    heldout_run = heldout_dir.parents[1]
    needed = [
        run_dir / "run.json",
        run_dir / "manifest.json",
        heldout_run / "run.json",
        *files.values(),
        gains_path,
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "The rate values cannot be read: the rate series run "
            f"{run_dir.name!r} or its held-out stage lacks {', '.join(missing)}."
        )
    plan = json.loads((run_dir / "run.json").read_text())
    other = json.loads((heldout_run / "run.json").read_text())
    fits, other_fits = (
        _plan_fits(plan, run_dir.name),
        _plan_fits(other, heldout_run.name),
    )
    differ = [key for key in fits if fits[key] != other_fits[key]]
    if differ:
        raise ValueError(
            f"The held-out stage's run {heldout_run.name!r} and the rate series run "
            f"{run_dir.name!r} differ in {', '.join(differ)}: they are not the same "
            "fits."
        )
    stored = {name: path for name, path in variants.items() if path.is_file()}
    tables = {name: pd.read_parquet(path) for name, path in {**files, **stored}.items()}
    gains = pd.read_parquet(gains_path)
    for name, table in [*tables.items(), ("gain_summary", gains)]:
        _require_whole(table, name)
    return RateRun(
        plan=plan,
        manifest=json.loads((run_dir / "manifest.json").read_text()),
        tables=tables,
        gains=gains,
        paths=(*needed, *stored.values()),
        source=f"{rel(folder)} (the rate series run's summaries)",
        heldout_source=f"{rel(gains_path)} (the held-out gains over the animals)",
    )


def run_epoch_ids(plan: Mapping[str, Any]) -> list[str]:
    """The epochs a run's plan fits (``{stem}_{epoch}_HPC``), for
    ``epoch_register.require_analyzed_epochs``."""
    return [
        format_epoch_identifier(f"{animal}{date}_.nwb", epoch, "HPC")
        for sessions in plan["sessions"].values()
        for animal, date, epoch in sessions
    ]


def _one_row(table: pd.DataFrame, name: str, **where: object) -> pd.Series:
    """The one row of ``table`` with the columns ``where``; refuse none or many."""
    mask = np.ones(len(table), dtype=bool)
    for column, wanted in where.items():
        mask &= (table[column] == wanted).to_numpy()
    rows = table[mask]
    if len(rows) != 1:
        raise ValueError(
            f"The rate summary table {name!r} has {len(rows)} rows with {where}; "
            "the builder reads exactly one."
        )
    return rows.iloc[0]


def _finite(row: pd.Series, columns: tuple[str, ...], what: str) -> None:
    bad = [c for c in columns if not np.isfinite(float(row[c]))]
    if bad:
        raise ValueError(f"{what}: {bad} not finite in the stored summary.")


def _without_value_note(row: pd.Series, what: str) -> str | None:
    """Why a value read from a summary row with units of the fit without a
    value is pending, or None."""
    n = int(row.get("n_units_without_value", 0))
    if n == 0:
        return None
    reasons = [
        f"{c.removeprefix('n_without_value_').replace('_', ' ')} {int(row[c])}"
        for c in row.index
        if c.startswith("n_without_value_") and row[c] > 0
    ]
    return f"{what}: {n} units of the fit have no value ({', '.join(reasons)})"


def _summary_values(
    make: Callable[..., Value],
    key: str,
    row: pd.Series,
    what: str,
    interval: str,
    unit: str,
    tags: Tags,
    *,
    positive: bool = False,
    ratio: bool = False,
) -> list[Value]:
    """The estimate, the two bounds, the animals with the estimate's sign (with
    ``positive``, the animals with a positive value) and the animals with a
    value of one summary row, each described by ``what``; with ``ratio``, the
    estimate and bounds as ratios (``series_readings.as_ratio``). A row with
    units of the fit without a value makes pending values."""
    _finite(row, ("estimate", "low", "high"), what)
    note = _without_value_note(row, what)
    style = "sig2s"
    if ratio:
        row = pd.Series({**row.to_dict(), **as_ratio(row)})
        style = "sig2"
    if positive:
        counted, column, word = (
            "animals with a positive value (a gain above zero)",
            "n_animals_positive",
            "animals_positive",
        )
    else:
        counted, column, word = (
            "animals whose own value has the estimate's sign"
            + (" (is on the estimate's side of 1)" if ratio else ""),
            "n_animals_same_sign",
            "animals_same_sign",
        )
    shared = {"tags": tags, "pending": note}
    return [
        make(key, row["estimate"], "quantity", style, what, unit, **shared),
        make(
            f"{key}_low",
            row["low"],
            "quantity",
            style,
            f"{what}: lower bound of {interval}",
            unit,
            **shared,
        ),
        make(
            f"{key}_high",
            row["high"],
            "quantity",
            style,
            f"{what}: upper bound of {interval}",
            unit,
            **shared,
        ),
        make(
            f"{key}_{word}",
            row[column],
            "count",
            "count",
            f"{what}: {counted}",
            **shared,
        ),
        make(
            f"{key}_animals",
            row["n_animals"],
            "count",
            "count",
            f"{what}: animals with a value",
            **shared,
        ),
    ]


# --- the cohort and the fits' health ------------------------------------------------


def cohort_values(run: RateRun) -> list[Value]:
    """The cohort of the fits (animals, sessions, recording days, visits, at-risk
    seconds, events of each kind), the sessions the plan leaves out, the fits'
    health (fit pieces planned and done, unit fits made and converged, the
    summary rows read with a unit without a value) and the plain rates."""
    make = value_factory(cohort_values, run.source, TAGS["rate_cohort"])
    sessions = run.tables["plain_rates__over_animals__session"]
    rows = {k: _one_row(sessions, "plain_rates", kind=TESTED[k]) for k in _RATE_LINES}
    for column in ("n_animals", "n_days", "n_sessions", "visits", "at_risk_s"):
        if rows["swr"][column] != rows["no_swr"][column]:
            raise ValueError(
                f"The plain rates of the two kinds differ in {column}: the two "
                "kinds' rows are not the same bins."
            )
    row = rows["swr"]
    rows_text = (
        "in the rows of the rate fits (the in-visit at-risk bins of every session)"
    )
    values = [
        make(
            "rate_animals", row["n_animals"], "count", "count", f"animals {rows_text}"
        ),
        make(
            "rate_sessions",
            row["n_sessions"],
            "count",
            "count",
            f"sessions {rows_text}",
        ),
        make(
            "rate_days", row["n_days"], "count", "count", f"recording days {rows_text}"
        ),
        make(
            "rate_visits", row["visits"], "count", "count", f"well visits {rows_text}"
        ),
        make(
            "rate_at_risk_seconds",
            row["at_risk_s"],
            "quantity",
            "int",
            f"at-risk seconds {rows_text} (the time in which an event start can "
            "be recorded)",
            "s",
        ),
    ]
    values += [
        make(
            f"rate_events_{word}",
            rows[word]["events"],
            "count",
            "count",
            f"{TESTED_TEXT[word]} that start {rows_text}",
        )
        for word in _RATE_LINES
    ]
    left_out = run.plan.get("not_analyzed", {})
    values.append(
        make(
            "rate_sessions_left_out",
            sum(len(v) for v in left_out.values()),
            "count",
            "count",
            "sessions the run's plan leaves out, by reason: "
            + (", ".join(f"{r} {len(v)}" for r, v in left_out.items()) or "none"),
        )
    )
    fit = run.manifest["stages"]["fit"]
    units = run.tables["units"]
    kept = (units["status"] == "converged") & (units["no_fit"].fillna("") == "")
    values += [
        make(
            "rate_fit_pieces_planned",
            fit["planned"],
            "count",
            "count",
            "fit pieces the run planned (an animal, kind and model each: the "
            "animal fit and its day fits)",
        ),
        make(
            "rate_fit_pieces_done",
            fit["ok"],
            "count",
            "count",
            "fit pieces that finished (status ok)",
        ),
        make(
            "rate_unit_fits",
            len(units),
            "count",
            "count",
            "unit fits in the run's units table (each animal, kind and model, at "
            "the animal and at each recording day)",
        ),
        make(
            "rate_unit_fits_converged",
            int(kept.sum()),
            "count",
            "count",
            "unit fits that converged with no cause of no fit",
        ),
    ]
    animals = run.tables["plain_rates__over_animals__animal"]
    for word in _RATE_LINES:
        values += _summary_values(
            make,
            f"rate_plain_{word}",
            _one_row(animals, "plain_rates__over_animals__animal", kind=TESTED[word]),
            f"{TESTED_TEXT[word]}: plain rate (each animal's events over its "
            "at-risk seconds, nothing adjusted), over the animals",
            f"the 95 % interval over the animals ({FIT_BY_TEXT[BY_ANIMAL]})",
            "events per s",
            TAGS["rate_cohort"],
        )
    return values


# --- coefficients -------------------------------------------------------------------


def coefficient_values(run: RateRun) -> list[Value]:
    """Each coefficient of :data:`COEFFICIENTS` over the animals, of the animal
    fits and of the day fits, for SWR, No SWR and SWR less No SWR. A
    coefficient of a variant of the joint model whose values the run does
    not hold is counted and named in ``rate_coefficients_not_stored``."""
    make = value_factory(coefficient_values, run.source, TAGS["rate_reward"])
    missing = [
        c
        for c in COEFFICIENTS
        if any(
            f"values__over_animals__{fit_by}__{c.model}" not in run.tables
            for fit_by in FIT_BYS.values()
        )
    ]
    values = [
        make(
            "rate_coefficients_not_stored",
            len(missing),
            "count",
            "count",
            "coefficients of a variant of the joint model whose values the run "
            "does not hold (a run made before the variants existed): "
            + (", ".join(f"{c.word} ({c.model})" for c in missing) or "none"),
            tags=TAGS["rate_uncertainty"],
        )
    ]
    for c in COEFFICIENTS:
        if c in missing:
            continue
        for fit_word, fit_by in FIT_BYS.items():
            name = f"values__over_animals__{fit_by}__{c.model}"
            table = run.tables[name]
            for word, tested in TESTED.items():
                row = _one_row(
                    table, name, estimand_id=c.estimand, scale=c.scale, tested=tested
                )
                values += _summary_values(
                    make,
                    f"rate_{c.word}_{fit_word}_{word}",
                    row,
                    f"{c.text}; {TESTED_TEXT[word]}; {ESTIMATE_TEXT[fit_by]}",
                    f"the 95 % interval ({FIT_BY_TEXT[fit_by]})",
                    c.unit,
                    c.tags,
                )
    return values


# --- curves -------------------------------------------------------------------------


def _reading_points(curve: Curve, grid: np.ndarray) -> list[tuple[str, float]]:
    """The declared reading points of ``curve`` on its stored ``grid``."""
    if curve.reading_points is None:
        return [
            ("first", grid[0]),
            ("middle", grid[len(grid) // 2]),
            ("last", grid[-1]),
        ]
    if curve.nearest:
        words = [word for word, _ in curve.reading_points]
        times = [t for _, t in curve.reading_points]
        return list(zip(words, nearest_points(grid, times), strict=True))
    off = [value for _, value in curve.reading_points if not np.isin(value, grid)]
    if off:
        raise ValueError(
            f"The reading points {off} of the curve {curve.word!r} are not on its "
            f"stored grid ({curve.table})."
        )
    return list(curve.reading_points)


def curve_values(run: RateRun) -> list[Value]:
    """Each curve of :data:`CURVES`, from the model with every term fit per
    animal: at each declared reading point, the point itself and, for each line,
    the mean over the animals, the simultaneous band, the animals with the mean's
    sign and the animals."""
    make = value_factory(curve_values, run.source, TAGS["rate_leaving"])
    values = []
    for curve in CURVES:
        name = f"{curve.table}__over_animals__animal"
        table = run.tables[name]
        table = table[(table["model"] == JOINT) & (table["fit_by"] == BY_ANIMAL)]
        grids = {}
        for word, where in curve.lines.items():
            mask = np.ones(len(table), dtype=bool)
            for column, wanted in where.items():
                mask &= (table[column] == wanted).to_numpy()
            grids[word] = np.sort(table.loc[mask, curve.point].to_numpy(dtype=float))
        grid = next(iter(grids.values()))
        if len(grid) == 0 or any(not np.array_equal(g, grid) for g in grids.values()):
            raise ValueError(
                f"The lines of the curve {curve.word!r} ({name}) are not on one "
                "stored grid."
            )
        for point_word, point in _reading_points(curve, grid):
            values.append(
                make(
                    f"rate_{curve.word}_point_{point_word}",
                    point,
                    "quantity",
                    "sig2",
                    f"{curve.text}: the {point_word} reading point ({curve.reason})",
                    curve.point_unit,
                    tags=curve.tags,
                )
            )
            for word, where in curve.lines.items():
                row = _one_row(table, name, **where, **{curve.point: point})
                values += _summary_values(
                    make,
                    f"rate_{curve.word}_{word}_{point_word}",
                    row,
                    f"{curve.text}; {LINE_TEXT[word]}; at the {point_word} "
                    f"reading point (rate_{curve.word}_point_{point_word}); the "
                    "mean over the animals of the animal fits' curves (the model "
                    "with every term)",
                    "the simultaneous 95 % band over the animals (simultaneous "
                    "over the curve's points, not pointwise)",
                    curve.unit,
                    curve.tags,
                    ratio=curve.ratio,
                )
    return values


# --- observed rates -----------------------------------------------------------------


def _bounded(
    make: Callable[..., Value],
    key: str,
    numbers: Mapping[str, float],
    what: str,
    interval: str,
    unit: str,
    tags: Tags,
) -> list[Value]:
    """A positive number (a rate or a ratio) and its two bounds, ``sig2``."""
    _finite(pd.Series(numbers), ("estimate", "low", "high"), what)
    return [
        make(key, numbers["estimate"], "quantity", "sig2", what, unit, tags=tags),
        *(
            make(
                f"{key}_{bound}",
                numbers[bound],
                "quantity",
                "sig2",
                f"{what}: {word} bound of {interval}",
                unit,
                tags=tags,
            )
            for bound, word in (("low", "lower"), ("high", "upper"))
        ),
    ]


_OBSERVED_TEXT = (
    "observed rate (events per at-risk second, every visit together; nothing modeled)"
)
_OBSERVED_INTERVAL = "the t interval over the animals (95 %)"


def observed_values(run: RateRun) -> list[Value]:
    """The observed rates of each kind that the text reads off Figure 3e, every
    visit together (``plain_rates.ALL_VISITS``): the rate in the first second
    after arrival, the highest cell of the mean curve after arrival within the
    drawn range and its time, the last drawn cell, and the lowest and highest
    animal's rate in the last cell before leaving over its rate 2 s before."""
    make = value_factory(observed_values, run.source, TAGS["rate_observed"])
    tags = TAGS["rate_observed"]
    rates = run.tables["observed_rates"]
    summary = run.tables["observed_rates__over_animals__animal"]
    values = []
    first = window_rates(rates, "arrival", ALL_VISITS, *FIRST_SECOND).set_index("kind")
    ratios = cell_rate_ratios(
        rates, "leaving", ALL_VISITS, LEAVING_CELL, LEAVING_REFERENCE
    ).set_index("kind")
    for word in _RATE_LINES:
        kind = TESTED[word]
        text = f"{TESTED_TEXT[word]}: {_OBSERVED_TEXT}"
        row = first.loc[kind]
        values += _bounded(
            make,
            f"rate_observed_first_second_{word}",
            row,
            f"{text}, in the first second after arrival (each animal's events "
            "in the cells from 0 to 1 s over its at-risk seconds there, then the "
            "mean over the animals)",
            _OBSERVED_INTERVAL,
            "events per s",
            tags,
        )
        values.append(
            make(
                f"rate_observed_first_second_{word}_animals",
                row["n_animals"],
                "count",
                "count",
                f"{text}, in the first second after arrival: animals with at-risk "
                "time there",
            )
        )
        line = summary[
            (summary["kind"] == kind)
            & (summary["axis"] == "arrival")
            & (summary["state"] == ALL_VISITS)
        ]
        drawn = line[
            np.isfinite(line["point"].to_numpy(dtype=float))
            & (line["cell_end_s"] <= ARRIVAL_DRAWN_END_S + 1e-9)
        ]
        peak = curve_peak(drawn, "point")
        values += _bounded(
            make,
            f"rate_observed_peak_{word}",
            peak,
            f"{text}: the highest cell of the mean over the animals after "
            f"arrival, of the cells drawn (0 to {ARRIVAL_DRAWN_END_S:g} s)",
            _OBSERVED_INTERVAL,
            "events per s",
            tags,
        )
        values.append(
            make(
                f"rate_observed_peak_{word}_time",
                peak["point"],
                "quantity",
                "sig2",
                f"{text}: the middle of the highest cell of the mean over the "
                "animals after arrival (rate_observed_peak)",
                "s",
            )
        )
        last = _one_row(
            line,
            "observed_rates__over_animals__animal",
            cell_start_s=LAST_DRAWN_CELL[0],
            cell_end_s=LAST_DRAWN_CELL[1],
        )
        values += _bounded(
            make,
            f"rate_observed_last_drawn_{word}",
            last,
            f"{text}: the mean over the animals in the last cell drawn after "
            f"arrival, {LAST_DRAWN_CELL[0]:g} to {LAST_DRAWN_CELL[1]:g} s",
            _OBSERVED_INTERVAL,
            "events per s",
            tags,
        )
        ratio = ratios.loc[kind]
        what = (
            f"{text}: each animal's rate in the last cell before leaving "
            f"({LEAVING_CELL[0]:g} to {LEAVING_CELL[1]:g} s before the final "
            "poke-out) over its rate in the cell 2 s before leaving "
            f"({LEAVING_REFERENCE[1]:g} to {LEAVING_REFERENCE[0]:g} s before)"
        )
        values += [
            make(
                f"rate_observed_leaving_ratio_{word}_lowest",
                ratio["lowest"],
                "quantity",
                "sig2",
                f"{what}: the lowest animal's ({ratio['lowest_animal']})",
                "ratio",
            ),
            make(
                f"rate_observed_leaving_ratio_{word}_highest",
                ratio["highest"],
                "quantity",
                "sig2",
                f"{what}: the highest animal's ({ratio['highest_animal']})",
                "ratio",
            ),
            make(
                f"rate_observed_leaving_ratio_{word}_animals",
                ratio["n_animals"],
                "count",
                "count",
                f"{what}: animals with a rate in both cells",
            ),
        ]
    shares = visits_at_risk_shares(rates, "arrival", ALL_VISITS, VISITS_AT_RISK_S)
    by_kind = [g["share"].to_numpy() for _, g in shares.groupby("kind")]
    if any(not np.array_equal(by_kind[0], other) for other in by_kind[1:]):
        raise ValueError(
            "The visits at risk of the two kinds differ: their rows are not the "
            "same bins."
        )
    for row in shares[shares["kind"] == shares["kind"].iloc[0]].itertuples():
        word = {3.0: "three", 5.0: "five", 7.0: "seven"}[row.cell_start_s]
        values.append(
            make(
                f"rate_observed_visits_at_risk_{word}",
                row.share,
                "fraction",
                "pct",
                f"the share of visits still at risk {row.cell_start_s:g} to "
                f"{row.cell_end_s:g} s after arrival (a fixed setting): the visits "
                "with at-risk time in that cell over those in the first cell (0 to "
                "0.5 s), summed over the animals, every visit together "
                f"({int(row.visits)} of {int(row.visits_first_cell)})",
            )
        )
    return values


# --- the clock contrasts --------------------------------------------------------------

CLOCK_CONTRASTS: tuple[tuple[str, str, str, str, Tags], ...] = (
    ("late_against_middle", "arrival", "late", "middle", TAGS["rate_clock_arrival"]),
    (
        "leaving_against_earlier",
        "leaving",
        "quarter_second",
        "two_seconds",
        TAGS["rate_clock_leaving"],
    ),
)
"""The contrasts within a clock curve: key word, clock, the reading point
read (:data:`CLOCK_READING_S`) and the one it is set against."""

_CONTRAST_KINDS = {
    "swr": ("SWR", "the SWR rate model"),
    "no_swr": ("No SWR", "the No SWR rate model"),
    "difference": (TESTED["difference"], "SWR over No SWR (each animal's difference)"),
    "kind_model": (
        KIND_MODEL,
        "the kind model (the odds that an event is a SWR event)",
    ),
}


def clock_contrast_values(run: RateRun) -> list[Value]:
    """Each contrast of :data:`CLOCK_CONTRASTS` within a clock curve of the
    joint model: each animal fit's curve at one reading point less at the
    other (``series_readings.curve_contrast_units``; the centering cancels),
    summarized over the animals by the series' rule of a per-unit value
    (``series_readings.summarize_curve_contrasts``), as a ratio, for each
    rate kind, their difference and the kind model; and, before leaving, the
    ratio the event rule alone gives at the same two points
    (``event_rule_drop.drop_contrast``)."""
    make = value_factory(clock_contrast_values, run.source, TAGS["rate_clock_leaving"])
    units = run.tables["clock_curves"]
    units = units[(units["model"] == JOINT) & (units["fit_by"] == BY_ANIMAL)]
    interval = f"the 95 % interval ({FIT_BY_TEXT[BY_ANIMAL]})"
    values = []
    for word, clock, point_word, against_word, tags in CLOCK_CONTRASTS:
        term = _CLOCK_TERMS[clock]
        grid = np.sort(units.loc[units["term"] == term, "point"].unique())
        times = dict(CLOCK_READING_S[clock])
        point, against = nearest_points(grid, [times[point_word], times[against_word]])
        summary = summarize_curve_contrasts(
            curve_contrast_units(units, term, point, against, word),
            n_draws=int(run.plan["n_draws"]),
            seed=int(run.plan["seed"]),
        )
        setting = (
            f"the clock curve {_CLOCK_WORDS[clock]} at {point:.3g} s (nearest "
            f"{times[point_word]:g} s) over the same curve at {against:.3g} s "
            f"(nearest {times[against_word]:g} s): fixed settings"
        )
        for kind_word, (tested, text) in _CONTRAST_KINDS.items():
            row = _one_row(summary, "clock contrasts", tested=tested)
            values += _summary_values(
                make,
                f"rate_clock_{word}_{kind_word}",
                row,
                f"{setting}; {text}, the model with every term (joint); the mean "
                "over the animals of each animal fit's contrast, as a ratio",
                interval,
                "odds ratio" if kind_word == "kind_model" else "rate ratio",
                tags if kind_word in ("swr", "no_swr") else TAGS["rate_kind_clock"],
                ratio=True,
            )
        if clock != "leaving":
            continue
        for kind_word in ("swr", "no_swr"):
            kind = TESTED[kind_word]
            rule = drop_contrast(run.tables["event_rule_drop"], kind, point, against)
            what = (
                f"{TESTED_TEXT[kind_word]}: the rate ratio the event rule alone "
                f"gives at {point:.3g} s over {against:.3g} s before the final "
                "poke-out (each animal's expected drop, event_rule_drop, a design "
                "count with no fit), the mean over the animals"
            )
            key = f"rate_rule_drop_leaving_against_earlier_{kind_word}"
            values += _bounded(
                make, key, as_ratio(rule), what, "the t interval over the animals",
                "rate ratio", TAGS["rate_clock_leaving"],
            )  # fmt: skip
            values += [
                make(
                    f"{key}_{end}",
                    float(np.exp(rule[end])),
                    "quantity",
                    "sig2",
                    f"{what}: the {end} animal's",
                    "rate ratio",
                    tags=TAGS["rate_clock_leaving"],
                )
                for end in ("lowest", "highest")
            ]
    return values


# --- the text's numbers on the ratio scale ------------------------------------------


@dataclass(frozen=True)
class RatioCoefficient:
    """One coefficient read as a rate ratio (:func:`ratio_values`).

    Attributes
    ----------
    word : str
        Its key word.
    model : str
        The model of the series it is read from (its values over the animals
        of the animal fits).
    estimand : str
        Its ``estimand_id``.
    scale : str
        Its ``scale``.
    tags : Tags
    text : str
        What it is and what its scale means, for the description.
    ratio_text : str
        What the ratio is, for the description.
    """

    word: str
    model: str
    estimand: str
    scale: str
    tags: Tags
    text: str
    ratio_text: str = "as a rate ratio"


_PER_VISIT_SD = (
    "per SD of value over the visits (the rate ratio for a value one SD of the "
    "unit's visits' values higher)"
)

RATIO_COEFFICIENTS: tuple[RatioCoefficient, ...] = (
    RatioCoefficient(
        "reward_at_events_joint",
        JOINT,
        "rew_at_event_times",
        "per_raw_unit",
        TAGS["rate_reward"],
        f"{_REWARD_TEXT}, in the model with every term (joint)",
        "as a rate ratio (rewarded over unrewarded)",
    ),
    RatioCoefficient(
        "reward_plain_joint",
        JOINT,
        "rew",
        "per_raw_unit",
        TAGS["rate_reward"],
        "the reward on this visit's coefficient (rew, at the reward-effect "
        "curve's zero; not averaged over the events' times), in the model with "
        "every term (joint)",
        "as a rate ratio (rewarded over unrewarded)",
    ),
    RatioCoefficient(
        "value_only",
        VALUE_ONLY,
        "reward_belief_mean_chosen_arm_preoutcome",
        "per_visit_sd",
        TAGS["rate_value_only"],
        "the value slope (the value of the visited well: the behavior model's "
        "estimate that it pays) in the value-only model (Q-value, value alone on "
        f"the base model), one slope for all time, {_PER_VISIT_SD}",
    ),
    RatioCoefficient(
        "value_unrewarded_time_joint",
        JOINT,
        "value_in_unrewarded_time",
        "per_visit_sd",
        TAGS["rate_value_joint"],
        "the value slope in unrewarded time (the value coefficient) in the model "
        f"with every term (joint), {_PER_VISIT_SD}",
    ),
    RatioCoefficient(
        "value_rewarded_time_joint",
        JOINT,
        "value_in_rewarded_time",
        "per_visit_sd",
        TAGS["rate_value_joint"],
        "the value slope in rewarded time (value plus reward x value) in the "
        f"model with every term (joint), {_PER_VISIT_SD}",
    ),
)
"""The coefficients read as rate ratios, of the animal fits. The model with
every term has no single value coefficient: value enters it with a reward x
value term, so its value is read in unrewarded and in rewarded time."""

_HISTORY_PEAKS = ("after_swr", "after_no_swr")
"""The curves (:data:`CURVES`) whose highest point the text reads."""
_BAND = (
    "the simultaneous 95 % band over the animals at that lag (simultaneous over "
    "the curve's points, not pointwise)"
)


def _curve_line(run: RateRun, curve: Curve, where: Mapping[str, str]) -> pd.DataFrame:
    """One line of ``curve``: the joint model's animal fits, sorted by point."""
    name = f"{curve.table}__over_animals__animal"
    table = run.tables[name]
    mask = (table["model"] == JOINT) & (table["fit_by"] == BY_ANIMAL)
    for column, wanted in where.items():
        mask &= table[column] == wanted
    rows = table[mask].sort_values(curve.point)
    if rows.empty:
        raise ValueError(f"The curve {curve.word!r} has no line {where} ({name}).")
    return rows


def ratio_values(run: RateRun) -> list[Value]:
    """The text's numbers of the joint model, animal fits, as ratios
    (``series_readings.as_ratio``: ``exp`` of the stored log values and of
    their bounds): the reward on this visit (:data:`RATIO_COEFFICIENTS`) for
    SWR, No SWR and SWR over No SWR; the highest point of each line of the
    rate after a past event (``series_readings.curve_peak``), its lag and its
    band; the kind model's odds ratio at the first lag of its curves."""
    make = value_factory(ratio_values, run.source, TAGS["rate_reward"])
    values = []
    interval = f"the 95 % interval ({FIT_BY_TEXT[BY_ANIMAL]})"
    for c in RATIO_COEFFICIENTS:
        name = f"values__over_animals__{BY_ANIMAL}__{c.model}"
        table = run.tables[name]
        for kind_word, tested in TESTED.items():
            row = _one_row(
                table, name, estimand_id=c.estimand, scale=c.scale, tested=tested
            )
            which = (
                "SWR over No SWR (each animal's log difference, then summarized)"
                if kind_word == "difference"
                else TESTED_TEXT[kind_word]
            )
            what = (
                f"{c.text}, {c.ratio_text}; {which}; {ESTIMATE_TEXT[BY_ANIMAL]}, "
                "exponentiated"
            )
            key = f"rate_ratio_{c.word}_{kind_word}"
            values += _bounded(
                make, key, as_ratio(row), what, interval, "rate ratio", c.tags
            )
            values.append(
                make(
                    f"{key}_animals_same_sign",
                    row["n_animals_same_sign"],
                    "count",
                    "count",
                    f"{what}: animals whose own value is on the estimate's side of 1",
                    tags=c.tags,
                )
            )
    curves = {c.word: c for c in CURVES}
    for curve_word in _HISTORY_PEAKS:
        curve = curves[curve_word]
        for line_word, where in curve.lines.items():
            peak = curve_peak(_curve_line(run, curve, where), curve.point)
            what = (
                f"{curve.text}; {LINE_TEXT[line_word]}; the highest point of the "
                "mean over the animals of the animal fits' curves (the model with "
                "every term), as a rate ratio"
            )
            key = f"rate_ratio_{curve_word}_{line_word}_peak"
            values += _bounded(
                make, key, as_ratio(peak), what, _BAND, "rate ratio", curve.tags
            )
            values.append(
                make(
                    f"{key}_lag",
                    milliseconds(peak["point"]),
                    "quantity",
                    "sig2",
                    f"{what}: its lag after the past event's end",
                    "ms",
                    tags=curve.tags,
                )
            )
    curve = curves["next_kind"]
    for line_word, where in curve.lines.items():
        first = _curve_line(run, curve, where).iloc[0]
        what = (
            f"{curve.text}; {LINE_TEXT[line_word]}; at the curve's first lag, as "
            "an odds ratio (the mean over the animals of the animal fits' curves)"
        )
        key = f"rate_ratio_next_kind_{line_word}_first"
        values += _bounded(
            make, key, as_ratio(first), what, _BAND, "odds ratio", curve.tags
        )
        values.append(
            make(
                f"{key}_lag",
                milliseconds(float(first[curve.point])),
                "quantity",
                "sig2",
                f"{what}: the lag",
                "ms",
                tags=curve.tags,
            )
        )
    return values


# --- held-out prediction ------------------------------------------------------------


def heldout_values(run: RateRun) -> list[Value]:
    """The held-out gain of each term of ``rate_series_comparison.HELDOUT_TERMS``,
    of the rival reading and of each variant of the joint model against it
    (``SUPPLEMENT_HELDOUT_TERMS``), for each kind: the mean over the animals
    of the animal fits' gains, its interval, the animals with a positive gain
    and the animals. A term whose comparison the stored summary does not hold
    is counted and named in ``rate_heldout_terms_not_stored``, a variant in
    ``rate_heldout_variants_not_stored``."""
    make = value_factory(heldout_values, run.heldout_source, TAGS["rate_heldout"])
    gains = run.gains[run.gains["fit_by"] == BY_ANIMAL]
    settings = "5 folds of blocks of 5 visits in a row, every held-out visit scored"
    interval = f"the 95 % interval over the animals ({FIT_BY_TEXT[BY_ANIMAL]})"
    unit = "nats per held-out event"
    stored = set(gains["comparison"])
    values = []
    for key, terms_of, what, tags in (
        ("terms", HELDOUT_TERMS, "terms of Figure S4p", TAGS["rate_heldout"]),
        (
            "variants",
            SUPPLEMENT_HELDOUT_TERMS,
            "variants of the joint model of Figure S4i (none in a run made before "
            "the variants existed)",
            TAGS["rate_heldout_variants"],
        ),
    ):
        not_stored = [(label, c) for label, c in terms_of if c not in stored]
        values.append(
            make(
                f"rate_heldout_{key}_not_stored",
                len(not_stored),
                "count",
                "count",
                f"{what} whose gain the stored held-out summary does not hold: "
                + (", ".join(f"{label} ({c})" for label, c in not_stored) or "none"),
                tags=tags,
            )
        )
    terms = [
        (HELDOUT_WORDS[c][0], label, c, HELDOUT_WORDS[c][1])
        for label, c in (*HELDOUT_TERMS, *SUPPLEMENT_HELDOUT_TERMS)
        if c in stored
    ]
    terms.append(
        (
            "value_against_history",
            "Value against reward history",
            RIVAL,
            TAGS["rate_heldout_rival"],
        )
    )
    for word, label, comparison, tags in terms:
        for kind_word in _RATE_LINES:
            row = _one_row(
                gains, "gain_summary", comparison=comparison, kind=TESTED[kind_word]
            )
            reading = (
                "a positive gain: the value predicts the held-out visits better"
                if comparison == RIVAL
                else "the larger model's held-out log likelihood less the smaller's"
            )
            values += _summary_values(
                make,
                f"rate_heldout_{word}_{kind_word}",
                row,
                f"held-out gain of {label.lower()} ({comparison}; {reading}); "
                f"{TESTED_TEXT[kind_word]}; the mean over the animals of the "
                f"animal fits' gains, {settings}",
                interval,
                unit,
                tags,
                positive=True,
            )
    return values


def rate_values(run: RateRun) -> list[Value]:
    """Every rate value of ``run``, each pending (:data:`DRAFT_NOTE`, and the
    staleness of the tables read)."""
    values = [
        *cohort_values(run),
        *coefficient_values(run),
        *curve_values(run),
        *observed_values(run),
        *ratio_values(run),
        *clock_contrast_values(run),
        *heldout_values(run),
    ]
    stale = fit_staleness(*(p for p in run.paths if p.suffix == ".parquet"))
    return pend(values, DRAFT_NOTE, stale)
