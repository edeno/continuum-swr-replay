"""The behavior summary's rate values: what the rate of SWR and No SWR events
follows during the well visits, read from the stored summaries of the rate
series run (``docs/rate_series.md``).

Every number here is read from a table the run already holds: the run's
``summaries/`` (``scripts/replay_models/rate/read_rate_series.py summarize``)
and its held-out stage's ``summary/`` (``assess_rate_series.py
heldout_summary``). Those were computed at the run's stages by the tested
functions of ``analysis.replay_models.rate`` (``rate.summaries``:
``summarize_estimands``, ``curve_over_animals``; ``plain_rates``:
``summarize_plain_rates``, ``summarize_rate_ratio``; ``rate.comparison``: ``gain_summary``). This
module selects rows and counts its inputs; what it reads that no stored table
holds whole is computed at the build by the functions of ``analysis``: the
observed rates' windows and ratios (``plain_rates``), the highest point of a
curve and its lowest point after it (``series_readings.curve_peak``,
``curve_trough``) and the clock contrasts with their
bootstrap (``series_readings.summarize_curve_contrasts``).

- :func:`cohort_values`: the cohort of the fits, their health and the plain
  rates;
- :func:`coefficient_values`: the reward on this visit at the events' times,
  the value, the uncertainty (of ``joint:unc``, the joint model with the
  uncertainty slope, which left the joint model on 2026-12-03) and the wells,
  over the animals of the animal fits;
- :func:`curve_values`: each curve the figures draw, over the animals of the
  animal fits, at the reading points :data:`CURVES` declares (a curve on a
  visit clock only inside the clock's drawn range,
  ``series_form.in_drawn_range``);
- :func:`observed_values`: the observed rates of Figure 4a (every visit
  together): the first second after arrival, the highest cell of the mean
  curve, the last drawn cell and each animal's drop before leaving
  (``plain_rates.window_rates``, ``cell_rate_ratios``;
  ``series_readings.curve_peak``);
- :func:`ratio_values`: the numbers of the text on the ratio scale
  (``series_readings.as_ratio``): the reward on this visit, the highest
  point of each history curve and its lowest point after it, and the kind
  model's first point;
- :func:`heldout_values`: the held-out gains of Figure S4p's terms
  (``rate.comparison.HELDOUT_TERMS``), the rival reading and the
  gains of the variants of the joint model against it (Figure S4i,
  ``SUPPLEMENT_HELDOUT_TERMS``).

A coefficient of a variant of the joint model, or a variant's gain, that the
run does not hold (a run made before 2026-12-03 has no variant) is not read:
it is counted and named (``rate_coefficients_not_stored``,
``rate_heldout_variants_not_stored``).

A value read from a table made on other tables than the current ones is
pending (:func:`~.inputs.fit_staleness`), and so is one whose summary row has a
unit of the fit without a value. The run itself is no longer marked as a draft:
it is the run of the rebuilt tables (the lead, 2026-12-13).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content.summaries import (
    LEAVING_CONTRAST_TIMES_S,
)
from continuum_swr_replay.analysis.replay_models.rate.comparison import (
    HELDOUT_TERMS,
    PATCH_SWITCH_HELDOUT_TERMS,
    SUPPLEMENT_HELDOUT_TERMS,
)
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    drop_contrast,
)
from continuum_swr_replay.analysis.replay_models.rate.models import (
    ALL_MODELS,
    BEFORE_SWITCH_MODEL,
    FIRST_VISIT,
    FIRST_VISIT_MODEL,
    UNCERTAINTY_MODEL,
    VARIANTS,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
    ALL_VISITS,
    cell_rate_ratios,
    summarize_rate_ratio,
    visits_at_risk_shares,
    window_rates,
)
from continuum_swr_replay.analysis.replay_models.series_form import (
    DRAWN_CLOCK_ENDS_S,
    FIRST_SECOND,
    in_drawn_range,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (
    DRAWN_END,
    as_ratio,
    count_effect_table,
    count_shape_table,
    curve_contrast_units,
    curve_peak,
    curve_trough,
    nearest_points,
    ratio_from_log,
    summarize_curve_contrasts,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    BY_ANIMAL,
    SUMMARIES,
    check_complete,
    check_same_fits,
    model_terms_staleness,
    read_summaries,
    series_run_staleness,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
)
from continuum_swr_replay.data_loaders.epoch_register import format_epoch_identifier
from continuum_swr_replay.reported.behavior.common import (
    ESTIMATE_TEXT,
    FIT_BY_TEXT,
    HELDOUT_TESTED_TEXT,
    JOINT,
    KIND_WORDS,
    TAGS,
    TESTED,
    TESTED_TEXT,
    VALUE_ONLY,
)
from continuum_swr_replay.reported.behavior.inputs import fit_staleness
from continuum_swr_replay.reported.formatting import milliseconds
from continuum_swr_replay.reported.series_values import (
    bounded,
    not_stored_value,
    one_row,
    rows_where,
    summary_values,
)
from continuum_swr_replay.reported.values import Tags, Value, pend, value_factory
from continuum_swr_replay.runs.io import rel

BASE = "B7"
KIND_MODEL = "SWR given an event"
"""The kind model's ``kind`` in the curve tables (``visit_design.KIND_GIVEN_AN_EVENT``)."""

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

#: The units of the fit whose summaries over the animals are read, by key word:
#: the animal only (the series are fitted by animal, the lead's decision of
#: 2026-12-11; a run's day fits, if any, are not read).
FIT_BYS = {"animal": BY_ANIMAL}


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
        "patch_first_visit_only",
        "Q-first-visit",
        FIRST_VISIT,
        "per_raw_unit",
        TAGS["rate_patch_first_visit"],
        "the first visit after a patch switch against every other visit, added "
        "alone to the base model (Q-first-visit)",
        "log rate ratio",
    ),
    Coefficient(
        "patch_first_visit",
        FIRST_VISIT_MODEL,
        FIRST_VISIT,
        "per_raw_unit",
        TAGS["rate_patch_first_visit_joint"],
        "the first visit after a patch switch against every other visit, in the "
        "joint model with this one indicator in place of the curve over the "
        "visits since the switch (joint:first-visit)",
        "log rate ratio",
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
fits (``values__over_animals__animal__<model>``)."""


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
        first, the middle and the last point of the stored grid (of a curve
        on a visit clock, of its points inside the clock's drawn range).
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
    clock : str or None
        The visit clock the curve is on (``"arrival"`` or ``"leaving"``, a key
        of ``series_form.DRAWN_CLOCK_ENDS_S``), or None for a curve on another
        axis: a clock curve is read only at the points of its stored grid
        inside the clock's drawn range (``series_form.in_drawn_range``), and
        its stored band must be the one simultaneous over that range.
    model : str
        The model of the series it is read from.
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
    clock: str | None = None
    model: str = JOINT


_ENDS = (
    "the first, the middle and the last point of the stored grid: places to read "
    "the curve, not analysis windows"
)


def _drawn_ends(clock: str) -> str:
    """The reason of a clock curve read at the ends of its drawn range."""
    return (
        "the first, the middle and the last point of the stored grid of the "
        f"drawn range (0 to {DRAWN_CLOCK_ENDS_S[clock]:g} s, "
        "series_form.DRAWN_CLOCK_ENDS_S; past it many recording days have no "
        "visit): places to read the curve, not analysis windows"
    )


MODEL_TEXT = {JOINT: "the model with every term"}
_RATE_LINES = {word: {"kind": TESTED[word]} for word in KIND_WORDS}
ARRIVAL_TERM = "s(log_time_since_visit_start)"
LEAVING_TERM = "s(log_time_until_visit_end)"

CLOCK_READING_S: dict[str, tuple[tuple[str, float], ...]] = {
    "arrival": (("middle", 3.0), ("late", 8.0)),
    "leaving": (
        ("quarter_second", LEAVING_CONTRAST_TIMES_S[0]),
        ("two_seconds", LEAVING_CONTRAST_TIMES_S[1]),
    ),
}
"""The times (s) at which the clock curves of the kind model and of the two
kinds' difference are read, and the clock contrasts made (fixed settings,
read at the nearest stored grid point): after arrival, in the middle and
late; before leaving, the last quarter second against 2 s before (the
content series' times, ``content.summaries.LEAVING_CONTRAST_TIMES_S``)."""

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
        f"the grid points nearest {times} of the drawn range (0 to "
        f"{DRAWN_CLOCK_ENDS_S[clock]:g} s): fixed settings, places to read the "
        "curve, not analysis windows",
        TAGS["rate_kind_clock"],
        f"{what}, by the time {_CLOCK_WORDS[clock]} (a centered curve: a ratio "
        "against the curve's mean over the unit's bins)",
        "s",
        unit=unit,
        nearest=True,
        ratio=True,
        clock=clock,
    )


CURVES: tuple[Curve, ...] = (
    Curve(
        "visit_time",
        "clock_curves",
        "point",
        {k: {**v, "term": ARRIVAL_TERM} for k, v in _RATE_LINES.items()},
        None,
        _drawn_ends("arrival"),
        TAGS["rate_visit_time"],
        "the time course of a visit: the curve over the time since arrival "
        "(summing to zero over the unit's bins)",
        "s",
        clock="arrival",
    ),
    Curve(
        "leaving",
        "clock_curves",
        "point",
        {k: {**v, "term": LEAVING_TERM} for k, v in _RATE_LINES.items()},
        None,
        _drawn_ends("leaving"),
        TAGS["rate_leaving"],
        "the rate before leaving: the curve over the time until the final poke-out "
        "(summing to zero over the unit's bins; the event rule's drop is not "
        "taken out)",
        "s",
        clock="leaving",
    ),
    Curve(
        "reward_curve",
        "reward_effect_curves",
        "time_since_arrival_s",
        _RATE_LINES,
        None,
        _drawn_ends("arrival"),
        TAGS["rate_reward_curve"],
        "the model's reward ratio (rewarded over unrewarded: rew plus the "
        "reward-effect curve) over the time since arrival",
        "s",
        clock="arrival",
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
        count_effect_table(SINCE_RULE_CHANGE),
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
        count_effect_table(SINCE_PATCH_SWITCH),
        "visits_since_patch_entry",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_patch_stay"],
        "the rate during a stay in a patch, by the visits since the patch switch "
        "(the level after the session's first real switch plus the curve)",
        "visits",
    ),
    Curve(
        "rule_change_shape",
        count_shape_table(SINCE_RULE_CHANGE),
        "trials_since_block_change",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_rule_change_shape"],
        "the rate by the trials since a rule change, against its own mean after the "
        "session's first real change (the curve without its level)",
        "trials",
    ),
    Curve(
        "patch_stay_shape",
        count_shape_table(SINCE_PATCH_SWITCH),
        "visits_since_patch_entry",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_patch_stay_shape"],
        "the rate during a stay in a patch, by the visits since the patch switch, "
        "against its own mean over the stays after the session's first real switch "
        "(the curve without its level)",
        "visits",
    ),
    Curve(
        "patch_before_shape",
        count_shape_table(UNTIL_PATCH_SWITCH),
        "visits_until_patch_switch",
        _RATE_LINES,
        None,
        _ENDS,
        TAGS["rate_patch_before_shape"],
        "the rate by the visits until the next patch switch (0 the last visit in "
        "the patch), against its own mean over the stays that a switch ends (the "
        "curve without its level), in the joint model with this curve beside the "
        "one over the visits since the last switch (joint:before-switch)",
        "visits",
        model=BEFORE_SWITCH_MODEL,
    ),
)
"""The curves read, each from the model with every term (joint) or the variant
it names (``Curve.model``), fit per animal, at its declared reading points."""

#: The key word and tags of each term of Figure S4p, of each variant of
#: Figure S4i and of each comparison about the patch switch (the first drawn in
#: Figure 4f), by its comparison.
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
    "joint:relative-value against joint": (
        "relative_value",
        TAGS["rate_heldout_relative_value"],
    ),
    "joint against joint without Q-patch-switch": (
        "patch_switch",
        TAGS["rate_heldout_patch_switch_curve"],
    ),
    "joint:before-switch against joint": (
        "before_switch",
        TAGS["rate_heldout_patch_switch"],
    ),
    "Q-first-visit against B7": (
        "first_visit_only",
        TAGS["rate_heldout_patch_switch"],
    ),
    "joint:first-visit against joint without Q-patch-switch": (
        "first_visit",
        TAGS["rate_heldout_patch_switch"],
    ),
    "joint:first-visit against joint": (
        "first_visit_against_curve",
        TAGS["rate_heldout_patch_switch"],
    ),
}
RIVAL = "Q-value against Q-history"
"""The rival reading (D39 of the plan): the value-only model against the
reward-history model, not nested."""


OBSERVED_TABLES = ("observed_rates", "observed_rates__over_animals__animal")

OBSERVED_COUNT_RATES = "observed_count_rates"
"""Each animal's observed rate at each value of a visit count: read with the
content series' shares by ``reported.behavior.content_rates``."""
"""The ``rates`` stage's observed rates: each animal's cells and their summary
over the animals (``plain_rates.observed_rates``,
``summarize_observed_rates``)."""

CLOCK_UNIT_TABLES = ("clock_curves", "event_rule_drop")
"""The per-unit clock curves (each animal fit's, for the clock contrasts)
and the drop the event rule alone gives (``event_rule_drop.expected_drop``)."""

VISITS_AT_RISK_S: dict[str, float] = {"three": 3.0, "five": 5.0, "seven": 7.0}
"""The starts (s after arrival) of the cells whose share of visits still at
risk is read (fixed settings), by their key word."""

ARRIVAL_DRAWN_END_S = DRAWN_CLOCK_ENDS_S["arrival"]
"""The end (s) of the time since arrival Figure 4a draws
(``series_form.DRAWN_CLOCK_ENDS_S``): the highest cell of a mean curve is read
over the cells drawn."""
LAST_DRAWN_CELL: tuple[float, float] = (7.5, 8.0)
"""The last cell Figure 4a draws after arrival (s)."""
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
    run_note : str or None
        Why the run's values are pending, or None: stale for the rules of
        the visits, or its fits not verified
        (``series_run_reader.series_run_staleness``).
    """

    plan: dict[str, Any]
    manifest: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    gains: pd.DataFrame
    paths: tuple[Path, ...]
    source: str
    heldout_source: str
    run_note: str | None = None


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
        "plain_rates",
        *OBSERVED_TABLES,
        OBSERVED_COUNT_RATES,
        *CLOCK_UNIT_TABLES,
        "plain_rates__over_animals__animal",
        "plain_rates__over_animals__session",
    ]
    names += _values_tables({c.model for c in COEFFICIENTS} - set(VARIANTS))
    names += list(dict.fromkeys(f"{c.table}__over_animals__animal" for c in CURVES))
    return names


def variant_table_names() -> list[str]:
    """The values tables of the variants of the joint model
    (``rate.models.VARIANTS``) the builder reads when the run holds them."""
    return _values_tables(set(VARIANTS))


def read_rate_run(run_dir: Path, heldout_dir: Path) -> RateRun:
    """Read the summary tables of the rate series run ``run_dir`` and the gains
    of its held-out stage ``heldout_dir`` (``<run>/heldout/<settings>``).

    Raises
    ------
    FileNotFoundError
        Naming every plan the run or the stage lacks, every summary table
        the run lacks, or the stage's gains.
    ValueError
        If a table is partial or not over every planned animal, or the held-out
        stage's run has other fits than ``run_dir`` (sessions, kinds, models,
        settings, units of the fit, response or input tables).
    """
    run_dir, heldout_dir = Path(run_dir), Path(heldout_dir)
    folder = run_dir / SUMMARIES
    gains_path = heldout_dir / "summary" / "gain_summary.parquet"
    heldout_run = heldout_dir.parents[1]
    plans = [run_dir / "run.json", run_dir / "manifest.json", heldout_run / "run.json"]
    missing = [str(p) for p in plans if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "The rate values cannot be read: the rate series run "
            f"{run_dir.name!r} or its held-out stage lacks {', '.join(missing)}."
        )
    plan = json.loads((run_dir / "run.json").read_text())
    gains = pd.read_parquet(gains_path)
    tables = read_summaries(run_dir, table_names(), variant_table_names())
    check_same_fits(run_dir, heldout_run)
    check_complete(gains, "gain_summary")
    needed = [
        *plans,
        *(folder / f"{name}.parquet" for name in table_names()),
        gains_path,
    ]
    variants = [
        folder / f"{name}.parquet" for name in variant_table_names() if name in tables
    ]
    # the models read that the run has (a variant is read when stored)
    read = {"joint", *(c.model for c in COEFFICIENTS)}
    models = {m: ALL_MODELS[m] for m in sorted(read & set(plan["models"]))}
    notes = [
        note
        for note in (
            series_run_staleness(run_dir),
            model_terms_staleness(run_dir, models),
        )
        if note is not None
    ]
    return RateRun(
        plan=plan,
        run_note="; ".join(notes) or None,
        manifest=json.loads((run_dir / "manifest.json").read_text()),
        tables=tables,
        gains=gains,
        paths=(*needed, *variants),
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


# --- the cohort and the fits' health ------------------------------------------------


def cohort_values(run: RateRun) -> list[Value]:
    """The cohort of the fits (animals, sessions, recording days, visits, at-risk
    seconds, events of each kind), the sessions the plan leaves out, the fits'
    health (fit pieces planned and done, unit fits made and converged, the
    summary rows read with a unit without a value), the plain rates and the
    ratio of the two kinds' plain rates within each animal."""
    make = value_factory(cohort_values, run.source, TAGS["rate_cohort"])
    sessions = run.tables["plain_rates__over_animals__session"]
    rows = {k: one_row(sessions, "plain_rates", kind=TESTED[k]) for k in _RATE_LINES}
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
    by_day = "day" in run.plan.get("fit_bys", [])
    kept = (units["status"] == "converged") & (units["no_fit"].fillna("") == "")
    values += [
        make(
            "rate_fit_pieces_planned",
            fit["planned"],
            "count",
            "count",
            "fit pieces the run planned (an animal, kind and model each: the "
            + ("animal fit and its day fits)" if by_day else "animal fit)"),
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
            + ("the animal and at each recording day)" if by_day else "the animal)"),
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
        values += summary_values(
            make,
            f"rate_plain_{word}",
            one_row(animals, "plain_rates__over_animals__animal", kind=TESTED[word]),
            f"{TESTED_TEXT[word]}: plain rate (each animal's events over its "
            "at-risk seconds, nothing adjusted), over the animals",
            f"the 95 % interval over the animals ({FIT_BY_TEXT[BY_ANIMAL]})",
            "events per s",
            TAGS["rate_cohort"],
        )
    values += summary_values(
        make,
        "rate_ratio_plain_no_swr_over_swr",
        pd.Series(summarize_rate_ratio(run.tables["plain_rates"])),
        "the plain rate of No SWR events over that of SWR events within each "
        "animal (each animal's log ratio, then the mean over the animals, "
        "exponentiated; nothing adjusted)",
        "the t interval over the animals",
        "rate ratio",
        TAGS["rate_cohort"],
        ratio=True,
    )
    return values


# --- coefficients -------------------------------------------------------------------


def coefficient_values(run: RateRun) -> list[Value]:
    """Each coefficient of :data:`COEFFICIENTS` over the animals, of the animal
    fits, for SWR, No SWR and SWR less No SWR. A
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
        not_stored_value(
            make,
            "rate_coefficients_not_stored",
            "coefficients of a variant of the joint model whose values the run "
            "does not hold (a run made before the variants existed)",
            [f"{c.word} ({c.model})" for c in missing],
            TAGS["rate_uncertainty"],
        )
    ]
    for c in COEFFICIENTS:
        if c in missing:
            continue
        for fit_word, fit_by in FIT_BYS.items():
            name = f"values__over_animals__{fit_by}__{c.model}"
            table = run.tables[name]
            for word, tested in TESTED.items():
                row = one_row(
                    table, name, estimand_id=c.estimand, scale=c.scale, tested=tested
                )
                values += summary_values(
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
    """The declared reading points of ``curve`` on its stored ``grid``; of a
    curve on a visit clock, on the grid's points inside the clock's drawn
    range (``series_form.in_drawn_range``)."""
    if curve.clock is not None:
        grid = grid[in_drawn_range(grid, DRAWN_CLOCK_ENDS_S[curve.clock])]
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


def _require_drawn_band(table: pd.DataFrame, name: str, clock: str) -> None:
    """Refuse a clock curve table whose band is not the one simultaneous over
    the clock's drawn range (its ``drawn_end_s``, ``series_readings``): a run
    summarized before the rule of 2026-12-10 is an older design."""
    end = DRAWN_CLOCK_ENDS_S[clock]
    stored = table[DRAWN_END].unique() if DRAWN_END in table else []
    if len(stored) != 1 or not np.isclose(float(stored[0]), end):
        raise ValueError(
            f"{name}: the clock curve's band is not simultaneous over the drawn "
            f"range (0 to {end:g} s; {DRAWN_END} {list(stored)}): an older design, "
            "summarize the run again"
        )


def curve_values(run: RateRun) -> list[Value]:
    """Each curve of :data:`CURVES`, from its model (``Curve.model``) fit per
    animal: at each declared reading point, the point itself and, for each line,
    the mean over the animals, the simultaneous band, the animals with the mean's
    sign and the animals."""
    make = value_factory(curve_values, run.source, TAGS["rate_leaving"])
    values = []
    for curve in CURVES:
        name = f"{curve.table}__over_animals__animal"
        table = run.tables[name]
        table = table[(table["model"] == curve.model) & (table["fit_by"] == BY_ANIMAL)]
        grids, lines = {}, []
        for word, where in curve.lines.items():
            line = rows_where(table, **where)
            grids[word] = np.sort(line[curve.point].to_numpy(dtype=float))
            lines.append(line)
        grid = next(iter(grids.values()))
        if len(grid) == 0 or any(not np.array_equal(g, grid) for g in grids.values()):
            raise ValueError(
                f"The lines of the curve {curve.word!r} ({name}) are not on one "
                "stored grid."
            )
        if curve.clock is not None:
            _require_drawn_band(pd.concat(lines), name, curve.clock)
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
                row = one_row(table, name, **where, **{curve.point: point})
                values += summary_values(
                    make,
                    f"rate_{curve.word}_{word}_{point_word}",
                    row,
                    f"{curve.text}; {LINE_TEXT[word]}; at the {point_word} "
                    f"reading point (rate_{curve.word}_point_{point_word}); the "
                    "mean over the animals of the animal fits' curves ("
                    f"{MODEL_TEXT.get(curve.model, curve.model)})",
                    "the simultaneous 95 % band over the animals (simultaneous "
                    "over the curve's points, not pointwise)",
                    curve.unit,
                    curve.tags,
                    ratio=curve.ratio,
                )
    return values


# --- observed rates -----------------------------------------------------------------


_OBSERVED_TEXT = (
    "observed rate (events per at-risk second, every visit together; nothing modeled)"
)
_OBSERVED_INTERVAL = "the t interval over the animals (95 %)"


def observed_values(run: RateRun) -> list[Value]:
    """The observed rates of each kind that the text reads off Figure 4a, every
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
        values += bounded(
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
        values += bounded(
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
        last = one_row(
            line,
            "observed_rates__over_animals__animal",
            cell_start_s=LAST_DRAWN_CELL[0],
            cell_end_s=LAST_DRAWN_CELL[1],
        )
        values += bounded(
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
    shares = visits_at_risk_shares(
        rates, "arrival", ALL_VISITS, tuple(VISITS_AT_RISK_S.values())
    )
    words = {start: word for word, start in VISITS_AT_RISK_S.items()}
    by_kind = [g["share"].to_numpy() for _, g in shares.groupby("kind")]
    if any(not np.array_equal(by_kind[0], other) for other in by_kind[1:]):
        raise ValueError(
            "The visits at risk of the two kinds differ: their rows are not the "
            "same bins."
        )
    for row in shares[shares["kind"] == shares["kind"].iloc[0]].itertuples():
        word = words[row.cell_start_s]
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
        grid = grid[in_drawn_range(grid, DRAWN_CLOCK_ENDS_S[clock])]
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
            f"(nearest {times[against_word]:g} s), of the drawn range (0 to "
            f"{DRAWN_CLOCK_ENDS_S[clock]:g} s): fixed settings"
        )
        for kind_word, (tested, text) in _CONTRAST_KINDS.items():
            row = one_row(summary, "clock contrasts", tested=tested)
            values += summary_values(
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
            values += bounded(
                make, key, as_ratio(rule), what, "the t interval over the animals",
                "rate ratio", TAGS["rate_clock_leaving"],
            )  # fmt: skip
            values += [
                make(
                    f"{key}_{end}",
                    float(ratio_from_log(rule[end])),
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
    RatioCoefficient(
        "first_visit_joint",
        FIRST_VISIT_MODEL,
        FIRST_VISIT,
        "per_raw_unit",
        TAGS["rate_patch_first_visit_joint"],
        "the first visit after a patch switch against every other visit, in the "
        "joint model with this one indicator in place of the curve over the "
        "visits since the switch (joint:first-visit)",
        "as a rate ratio (the first visit over every other visit)",
    ),
)
"""The coefficients read as rate ratios, of the animal fits. The model with
every term has no single value coefficient: value enters it with a reward x
value term, so its value is read in unrewarded and in rewarded time. The step on
the first visit after a patch switch is Figure 4e's (the lead, 2026-12-13)."""

_HISTORY_PEAKS = ("after_swr", "after_no_swr")
"""The curves (:data:`CURVES`) whose highest point, and lowest point after it,
the text reads."""
_BAND = (
    "the simultaneous 95 % band over the animals at that lag (simultaneous over "
    "the curve's points, not pointwise)"
)


def _curve_line(run: RateRun, curve: Curve, where: Mapping[str, str]) -> pd.DataFrame:
    """One line of ``curve``: the joint model's animal fits, sorted by point."""
    name = f"{curve.table}__over_animals__animal"
    rows = rows_where(
        run.tables[name], model=JOINT, fit_by=BY_ANIMAL, **where
    ).sort_values(curve.point)
    if rows.empty:
        raise ValueError(f"The curve {curve.word!r} has no line {where} ({name}).")
    return rows


def ratio_values(run: RateRun) -> list[Value]:
    """The text's numbers of the joint model, animal fits, as ratios
    (``series_readings.as_ratio``: ``exp`` of the stored log values and of
    their bounds): the coefficients of :data:`RATIO_COEFFICIENTS` for
    SWR, No SWR and SWR over No SWR; the highest point of each line of the
    rate after a past event (``series_readings.curve_peak``) and its lowest
    point after the highest (``series_readings.curve_trough``), each with its
    lag and its band; the kind model's odds ratio at the first lag of its curves. A
    coefficient of a variant of the joint model whose values the run does not
    hold is left out, as it is counted and named in
    ``rate_coefficients_not_stored`` (:func:`coefficient_values`)."""
    make = value_factory(ratio_values, run.source, TAGS["rate_reward"])
    values = []
    interval = f"the 95 % interval ({FIT_BY_TEXT[BY_ANIMAL]})"
    for c in RATIO_COEFFICIENTS:
        name = f"values__over_animals__{BY_ANIMAL}__{c.model}"
        if c.model != JOINT and name not in run.tables:
            continue
        table = run.tables[name]
        for kind_word, tested in TESTED.items():
            row = one_row(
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
            values += bounded(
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
            line = _curve_line(run, curve, where)
            for word, read, point_text in (
                ("peak", curve_peak, "the highest point"),
                ("trough", curve_trough, "the lowest point after the highest point"),
            ):
                at = read(line, curve.point)
                what = (
                    f"{curve.text}; {LINE_TEXT[line_word]}; {point_text} of the "
                    "mean over the animals of the animal fits' curves (the model "
                    "with every term), as a rate ratio"
                )
                key = f"rate_ratio_{curve_word}_{line_word}_{word}"
                values += bounded(
                    make, key, as_ratio(at), what, _BAND, "rate ratio", curve.tags
                )
                values.append(
                    make(
                        f"{key}_lag",
                        milliseconds(at["point"]),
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
        values += bounded(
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
    """The held-out gain of each term of ``rate.comparison.HELDOUT_TERMS``,
    of the rival reading and of each variant of the joint model against it
    (``SUPPLEMENT_HELDOUT_TERMS``), for each kind: the mean over the animals
    of the animal fits' gains, its interval, the animals with a positive gain
    and the animals. A term whose comparison the stored summary does not hold
    is counted and named in ``rate_heldout_terms_not_stored``, a variant in
    ``rate_heldout_variants_not_stored``, a comparison about the patch
    switch (``PATCH_SWITCH_HELDOUT_TERMS``) in
    ``rate_heldout_patch_switch_not_stored``. Each term's gain of SWR less No
    SWR (``kind`` ``SWR minus No SWR``: each animal's difference, then
    summarized) is read as a kind's; a term whose difference the stored
    summary does not hold (a summary made before the difference existed) is
    counted and named in ``rate_heldout_differences_not_stored``, as a term
    the summary does not hold is."""
    make = value_factory(heldout_values, run.heldout_source, TAGS["rate_heldout"])
    gains = run.gains[run.gains["fit_by"] == BY_ANIMAL]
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
        (
            "patch_switch",
            PATCH_SWITCH_HELDOUT_TERMS,
            "comparisons about the visits beside a patch switch (none in a run "
            "made before they existed)",
            TAGS["rate_heldout_patch_switch"],
        ),
    ):
        values.append(
            not_stored_value(
                make,
                f"rate_heldout_{key}_not_stored",
                f"{what} whose gain the stored held-out summary does not hold",
                [f"{label} ({c})" for label, c in terms_of if c not in stored],
                tags,
            )
        )
    terms = [
        (HELDOUT_WORDS[c][0], label, c, HELDOUT_WORDS[c][1])
        for label, c in (
            *HELDOUT_TERMS,
            *SUPPLEMENT_HELDOUT_TERMS,
            *PATCH_SWITCH_HELDOUT_TERMS,
        )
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
    differences = set(gains.loc[gains["kind"] == TESTED["difference"], "comparison"])
    values.append(
        not_stored_value(
            make,
            "rate_heldout_differences_not_stored",
            "terms whose gain of SWR less No SWR the stored held-out summary does "
            "not hold (none in a summary made before the difference existed)",
            [f"{label} ({c})" for _, label, c, _ in terms if c not in differences],
        )
    )
    for word, label, comparison, tags in terms:
        read = (*_RATE_LINES, *(("difference",) if comparison in differences else ()))
        for kind_word in read:
            row = one_row(
                gains, "gain_summary", comparison=comparison, kind=TESTED[kind_word]
            )
            reading = (
                "a positive gain: the value predicts the held-out visits better"
                if comparison == RIVAL
                else "a positive gain: the step on the first visit predicts the "
                "held-out visits better than the curve over the visits since the "
                "switch"
                if comparison == f"{FIRST_VISIT_MODEL} against joint"
                else "the larger model's held-out log likelihood less the smaller's"
            )
            values += summary_values(
                make,
                f"rate_heldout_{word}_{kind_word}",
                row,
                f"held-out gain of {label.lower()} ({comparison}; {reading}); "
                f"{HELDOUT_TESTED_TEXT[kind_word]}; the mean over the animals of the "
                f"animal fits' gains, {row['n_folds']} folds of blocks of "
                f"{row['block_visits']} visits in a row, every held-out visit scored",
                interval,
                unit,
                tags,
                positive=True,
            )
    return values


def rate_values(run: RateRun) -> list[Value]:
    """Every rate value of ``run``, pending for the staleness of the tables
    read."""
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
    return pend(values, stale, run.run_note)
