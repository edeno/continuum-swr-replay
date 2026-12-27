"""The behavior summary's content series values: what the content of SWR and
No SWR events is over a visit, read from the stored summaries of the content
series run (``docs/content_series.md``; ``pinned_runs.CONTENT_SERIES_RUN``).

This is the content SERIES of Figures 5 and 6; :mod:`.content` holds the
older content models. Every number is read from a table the run already
holds, its ``summaries/`` (``read_content_series.py summarize``, the ``rates``
stage's observed shares among them), with the run-reading discipline of
:mod:`.rate` (every table whole and over every planned animal). The statistics
are functions of ``analysis.replay_models``: ``content.plain_shares``
(``merge_drawn_first_cells``, ``stacked_class_shares``,
``class_share_in_cell``, ``even_class_share``) and ``series_readings``
(``as_ratio``). This module selects rows and names the values.

- :func:`observed_share_values`: Figure 5b's and 5c's shares of content by class of
  arm (the model's places, ``plain_shares.ARM_CLASSES``) at the cells the
  text reads, every event, the first cells merged as the figure merges them;
  the even share of the four well arms of the other patches (Figure 5b and 5c);
- :func:`model_values`: the joint model's odds ratios, animal fits, per raw
  unit (the scale S5u and Figures 5d and 6f draw), for SWR, No SWR and SWR over
  No SWR; the models by place (the lead, 2026-12-11): the odds of the
  current arm, and of the other well's arm and the trunk arm of the
  current patch (S5u), each against the same arm when it lies in another
  patch (the model gives each arm its own level, ``arm:session``, so a
  place's level compares an arm in that place with the arm as a well, or a
  trunk, of another patch); and the step on the first visit after a patch
  switch on each place (Figure 5a), from the model with the steps in place of
  the patch-switch curves (``joint:first-visit``), and the step on the arms of
  the patch just left, the current well and the other well of its patch from
  the model with the steps alone on the base (``Q-first-visit``), which has
  no recency curve: these wells' recency changes with the switch, so the
  joint model's step is what is left beside the curve;
- :func:`recency_values`: the joint model's recency curve (Figure 5d), animal
  fits, by the visits since the arm's last visit (the model's count less 1,
  ``content.design.visits_since_last_visit``, as the figure draws it): its
  odds ratio at the grid's first point with the pointwise interval
  (``series_readings.curve_at``), for SWR, No SWR and SWR over No SWR, and
  for each kind the points of the drawn range (``content.design.
  RECENCY_DRAWN_END``) at which the simultaneous band excludes 1
  (``series_readings.points_band_excludes``);
- :func:`content_heldout_values`: the held-out gain of each entry of
  ``content.comparison.HELDOUT_ENTRIES`` (S5p, Figure 5's held-out cells and 6g) and of the
  first-visit step (``content.comparison.FIRST_VISIT_STEP``), animal fits, read from the run's one held-out stage
  (``series_run_reader.only_heldout_dir``), for each kind and for SWR less No
  SWR.
- :func:`successive_overlap_values`: Figure 6e's overlap of successive
  events, nothing modeled: the chance overlap of each pairing of kinds
  (``content.checks.successive_overlap_chance``), and for the pairings of one
  kind the difference from chance in the first cell and the cells up to the
  drawn end whose interval lies wholly below or above 0
  (``content.checks.successive_cells_beside_chance``).

The held-out stage may be partial in one way only: its day units not scored
(the content series draft 5 scored the animal folds, 50 of 100 pieces). The
gains of the animal fits are read when every planned animal has a gain for
every entry read and kind, and every summary row is over every planned
animal with no unit without a value; they are then pending, with the
reason (:data:`PARTIAL_STAGE_NOTE`). Anything less is refused.

A value read from a table made on other tables than the current ones is
pending (:func:`~.inputs.fit_staleness`), and so is one whose summary row has a
unit of the fit without a value. The run itself is no longer marked as a draft:
it is the run of the rebuilt tables (the lead, 2026-12-13).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.analysis.replay_models.content.checks import (
    SUCCESSIVE_DRAWN_END_S,
    successive_cells_beside_chance,
    successive_overlap_chance,
)
from continuum_swr_replay.analysis.replay_models.content.design import (
    RECENCY_DRAWN_END,
    visits_since_last_visit,
)
from continuum_swr_replay.analysis.replay_models.content.models import (
    ALL_MODELS,
    FIRST_VISIT_KEYS,
    FIRST_VISIT_MODEL,
)
from continuum_swr_replay.analysis.replay_models.series_form import (
    DRAWN_CLOCK_ENDS_S,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (
    as_ratio,
    curve_at,
    points_band_excludes,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    BY_ANIMAL,
    COMPLETENESS,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    SUMMARIES,
    check_complete,
    model_terms_staleness,
    read_heldout,
    read_summaries,
    series_run_staleness,
)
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
from continuum_swr_replay.reported.series_values import (
    bounded,
    finite,
    not_stored_value,
    one_row,
    rows_where,
    summary_values,
    without_value_note,
)
from continuum_swr_replay.reported.values import Tags, Value, pend, value_factory
from continuum_swr_replay.runs.io import rel

OBSERVED_SHARES = "observed_shares"
OBSERVED_COUNT_SHARES = "observed_count_shares"
WELL_REPLAY_RATES = f"well_replay_rates__over_animals__{BY_ANIMAL}"
WELL_REPLAY_SLOPES = f"well_replay_slopes__over_animals__{BY_ANIMAL}"
PREVIOUS_EVENT = "joint:prev"
FIRST_VISIT_ALONE = "Q-first-visit"
"""The model with the first-visit steps alone on the base: no recency curve."""
VALUE_TABLES = {
    model: f"values__over_animals__{BY_ANIMAL}__{model}"
    for model in (
        JOINT,
        PREVIOUS_EVENT,
        VALUE_ONLY,
        FIRST_VISIT_MODEL,
        FIRST_VISIT_ALONE,
    )
}
RECENCY_TABLE = f"recency_curves__over_animals__{BY_ANIMAL}"
"""The recency curves over the animals, animal fits (Figure 5d)."""
SUCCESSIVE = "successive_overlap"
"""Each animal's overlap of successive events by cell, against chance
(``content.checks.successive_overlap``, Figure 6e), and its summary over the
animals (:data:`SUCCESSIVE_SUMMARY`)."""
SUCCESSIVE_SUMMARY = f"{SUCCESSIVE}__over_animals__{BY_ANIMAL}"
SCALE = "per_raw_unit"
"""The scale S5u and Figure 6f draw (``draw_values(..., "per_raw_unit")``)."""

STATE = "all"
"""Every event, rewarded or not (``plain_shares.STATES``)."""
EARLY_CELL: tuple[float, float] = (1.5, 2.0)
"""The cell early in a visit the text reads (s since arrival)."""
LATER_CELL: tuple[float, float] = (5.5, 6.0)
"""The cell later in a visit the text reads (s since arrival)."""
OTHER_PATCHES, CURRENT = "far_well", "current"

_CLASS_TEXT = {
    OTHER_PATCHES: (
        "the four well arms of the other patches (the place far_well, the "
        "previous well's arm among them on the first visit after a patch switch)"
    ),
    CURRENT: "the arm of the current well",
}


@dataclass(frozen=True)
class Estimand:
    """One estimand of the joint models the builder reads.

    Attributes
    ----------
    word : str
        Its key word.
    model : str
        ``joint`` or ``joint:prev``.
    estimand : str
        Its ``estimand_id``.
    tags : Tags
    text : str
        What it is, for the description.
    scale : str
        Its ``scale`` (:data:`SCALE_TEXT`).
    """

    word: str
    model: str
    estimand: str
    tags: Tags
    text: str
    scale: str = "per_raw_unit"


SCALE_TEXT = {
    "per_raw_unit": "per raw unit",
    "per_row_sd": (
        "per SD (content.summaries.SCALES: per SD of its column over the "
        "unit's rows where it is read)"
    ),
}
"""How each stored scale is named in a description."""

_VALUE_TEXT = (
    "the odds that content is on an arm, by the value of the arm's well "
    "(value_arm: the behavior model's estimate that the well pays)"
)
_VALUE_SCALE_TEXT = {
    "per_raw_unit": "per raw unit: an arm whose well has value 1 against value 0",
    "per_row_sd": "per SD: value one SD higher",
}


#: Each place of the first-visit step (``content.models.FIRST_VISIT_KEYS``)
#: in words, for the descriptions.
_FIRST_VISIT_PLACE_TEXT = {
    "current": "the arm of the current well",
    "near_well": "the arm of the other well of the current (new) patch",
    "near_trunk": "the trunk arm of the current (new) patch",
    "far_trunk": "the trunk arms of the other two patches",
    "left_patch": "the two well arms of the patch just left",
}


def _first_visit_estimands() -> tuple[Estimand, ...]:
    """The first-visit step on each place (Figure 5a): the model with the
    steps in place of the patch-switch curves (``joint:first-visit``)."""
    return tuple(
        Estimand(
            f"first_visit_{place}",
            FIRST_VISIT_MODEL,
            estimand,
            TAGS["content_series_first_visit"],
            "the step on the first visit after a patch switch against every other "
            "visit in the odds that content is on "
            f"{_FIRST_VISIT_PLACE_TEXT[place]}, in the model with every term with "
            "the first-visit steps in place of the curves over the visits since the "
            f"switch ({FIRST_VISIT_MODEL}; {estimand})",
        )
        for place, estimand in FIRST_VISIT_KEYS.items()
    )


_FIRST_VISIT_ALONE_WHY = {
    "current": "the current well has gone unvisited for a while on this visit, "
    "which the recency curve of the model with every term holds",
    "near_well": "the other well has gone unvisited for a while on this visit, "
    "which the recency curve of the model with every term holds",
    "left_patch": "the joint model's recency curve has its first point on the "
    "well just left on this visit, among the rows of this step",
}
"""The places whose step is read also from the model without the recency curve,
and why the two differ."""


def _first_visit_alone_estimands() -> tuple[Estimand, ...]:
    """The whole first-visit step on the wells whose recency changes with the
    switch: the model with the steps alone on the base (``Q-first-visit``),
    which has no recency curve (nor the other questions' terms);
    :func:`_first_visit_estimands` has what is left beside the curve."""
    return tuple(
        Estimand(
            f"first_visit_{place}_alone",
            FIRST_VISIT_ALONE,
            FIRST_VISIT_KEYS[place],
            TAGS["content_series_first_visit_alone"],
            "the step on the first visit after a patch switch against every other "
            f"visit in the odds that content is on {_FIRST_VISIT_PLACE_TEXT[place]}, "
            "in the model with the first-visit steps alone on the base, which has no "
            f"recency curve ({why}) "
            f"({FIRST_VISIT_ALONE}; {FIRST_VISIT_KEYS[place]})",
        )
        for place, why in _FIRST_VISIT_ALONE_WHY.items()
    )


ESTIMANDS: tuple[Estimand, ...] = (
    Estimand(
        "current_arm",
        JOINT,
        "place_current_typical",
        TAGS["content_series_current_level"],
        "the odds that content is on the arm of the current well against the same "
        "arm when its well lies in another patch, for the unit's typical event, "
        "each well visited as long ago as it was at the events "
        "(place_current_typical)",
    ),
    Estimand(
        "current_arm_equal_recency",
        JOINT,
        "place_current",
        TAGS["content_series_equal_recency"],
        "the odds that content is on the arm of the current well against the same "
        "arm when its well lies in another patch, for the unit's typical event, "
        "with how recently and how often each was visited held equal (place_current)",
    ),
    Estimand(
        "near_well",
        JOINT,
        "place_near_well_typical",
        TAGS["content_series_near"],
        "the odds that content is on the arm of the other well of the current "
        "patch against the same arm when its well lies in another patch, for the "
        "unit's typical event, each well visited as long ago as it was at the "
        "events (place_near_well_typical)",
    ),
    Estimand(
        "near_well_equal_recency",
        JOINT,
        "place_near_well",
        TAGS["content_series_equal_recency"],
        "the odds that content is on the arm of the other well of the current "
        "patch against the same arm when its well lies in another patch, for the "
        "unit's typical event, with how recently and how often each was visited held equal "
        "(place_near_well)",
    ),
    Estimand(
        "near_trunk",
        JOINT,
        "place_near_trunk",
        TAGS["content_series_near"],
        "the odds that content is on the trunk arm of the current patch against "
        "the same arm when it is the trunk of another patch, for the unit's "
        "typical event (place_near_trunk)",
    ),
    Estimand(
        "leaving",
        JOINT,
        "leaving_quarter_s_vs_2_s:current",
        TAGS["content_series_current"],
        "the odds on the arm of the current well against the same arm when its "
        "well lies in another patch, in the last 0.25 s before leaving over the same odds 2 s before "
        "leaving (leaving_quarter_s_vs_2_s:current)",
    ),
    Estimand(
        "reward",
        JOINT,
        "rew_at_event_times:current",
        TAGS["content_series_reward"],
        "the reward on this visit's effect on the odds of the arm of the current "
        "well against the same arm when its well lies in another patch, at the "
        "events' times "
        "(rew_at_event_times:current: rewarded over unrewarded)",
    ),
    Estimand(
        "previous_event_same_kind",
        PREVIOUS_EVENT,
        "prev_self_arm",
        TAGS["content_series_successive"],
        "the odds that content is on the arms the previous event of the same kind "
        "represented (prev_self_arm: an arm that held all of its content against "
        "one that held none, in the model with the arms the previous event "
        "represented, joint:prev)",
    ),
    Estimand(
        "previous_event_other_kind",
        PREVIOUS_EVENT,
        "prev_other_arm",
        TAGS["content_series_successive"],
        "the odds that content is on the arms the previous event of the other "
        "kind represented (prev_other_arm: an arm that held all of its content "
        "against one that held none, in the model with the arms the previous "
        "event represented, joint:prev)",
    ),
    Estimand(
        "value_alone",
        VALUE_ONLY,
        "value_arm",
        TAGS["content_series_value"],
        f"{_VALUE_TEXT} in the model with value alone on the base (Q-value), {_VALUE_SCALE_TEXT['per_raw_unit']}",
        "per_raw_unit",
    ),
    Estimand(
        "value_alone_per_sd",
        VALUE_ONLY,
        "value_arm",
        TAGS["content_series_value"],
        f"{_VALUE_TEXT} in the model with value alone on the base (Q-value), {_VALUE_SCALE_TEXT['per_row_sd']}",
        "per_row_sd",
    ),
    Estimand(
        "value_joint",
        JOINT,
        "value_arm",
        TAGS["content_series_value"],
        f"{_VALUE_TEXT} in the model with every term (joint), {_VALUE_SCALE_TEXT['per_raw_unit']}",
        "per_raw_unit",
    ),
    Estimand(
        "value_joint_per_sd",
        JOINT,
        "value_arm",
        TAGS["content_series_value"],
        f"{_VALUE_TEXT} in the model with every term (joint), {_VALUE_SCALE_TEXT['per_row_sd']}",
        "per_row_sd",
    ),
    *_first_visit_estimands(),
    *_first_visit_alone_estimands(),
)
"""The estimands read, of the animal fits, each at its scale."""


@dataclass(frozen=True)
class ContentRun:
    """What the builder reads of a content series run.

    Attributes
    ----------
    plan : dict
        The run's ``run.json``.
    tables : dict of str to pd.DataFrame
        The summary tables read, by name.
    gains, gain_summary : pd.DataFrame
        The held-out stage's animal units' gains and their summary over the
        animals (the animal fits' rows).
    heldout_note : str or None
        Why the held-out values are pending beyond the draft
        (:data:`PARTIAL_STAGE_NOTE`), or None.
    paths : tuple of Path
        Every file read.
    source : str
        The run's summaries folder, for the values' sources.
    heldout_source : str
        The held-out summary, for the values' sources.
    run_note : str or None
        Why the run's values are pending, or None: stale for the rules of
        the visits, its fits not verified
        (``series_run_reader.series_run_staleness``), or a model read made
        of other terms than the table's now (``model_terms_staleness``).
    """

    plan: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    gains: pd.DataFrame
    gain_summary: pd.DataFrame
    heldout_note: str | None
    paths: tuple[Path, ...]
    source: str
    heldout_source: str
    run_note: str | None = None


def content_table_names() -> list[str]:
    """Every summary table the builder reads."""
    return [
        OBSERVED_SHARES,
        OBSERVED_COUNT_SHARES,
        WELL_REPLAY_RATES,
        WELL_REPLAY_SLOPES,
        *VALUE_TABLES.values(),
        RECENCY_TABLE,
        SUCCESSIVE,
        SUCCESSIVE_SUMMARY,
    ]


PARTIAL_STAGE_NOTE = (
    "the held-out stage is partial: its day units were not scored; the animal "
    "fits' gains read here are complete (every planned animal, every entry)"
)
"""Why the held-out values of a stage whose day units were not scored are
pending (the animal fits' gains are whole)."""


def _require_animal_units(gains: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Refuse held-out gains whose animal units are not whole: each stored
    entry of :data:`READ_ENTRIES` and kind has a finite gain for every planned
    animal, and its summary row is over every planned animal with no unit
    without a value."""
    for name, table in (("gains", gains), ("gain_summary", summary)):
        missing = [c for c in COMPLETENESS if c not in table.columns]
        if missing:
            raise ValueError(f"The held-out table {name!r} lacks {missing}.")
    planned = sorted(
        {a for p in gains["animals_planned"].unique() for a in p.split(",")}
    )
    for _, comparison in READ_ENTRIES:
        if not (summary["comparison"] == comparison).any():
            continue
        for kind in (TESTED[word] for word in KIND_WORDS):
            rows = gains[(gains["comparison"] == comparison) & (gains["kind"] == kind)]
            finite = rows[np.isfinite(rows["gain_per_event"].to_numpy(dtype=float))]
            if sorted(finite["animal"]) != planned:
                raise ValueError(
                    f"The held-out gains of {comparison!r} ({kind}) are of the "
                    f"animals {sorted(finite['animal'])}, not every planned animal "
                    f"({planned})."
                )
            row = one_row(summary, "gain_summary", comparison=comparison, kind=kind)
            if row["n_animals"] != len(planned) or row["n_units_without_value"]:
                raise ValueError(
                    f"The held-out summary of {comparison!r} ({kind}) is not over "
                    "every planned animal with a value."
                )


def read_content_run(run_dir: Path, heldout_dir: Path) -> ContentRun:
    """Read the summary tables of the content series run ``run_dir`` and the
    gains of its held-out stage ``heldout_dir`` (``<run>/heldout/<settings>``;
    ``paths.series_heldout_dir("content")``).

    Raises
    ------
    FileNotFoundError
        If the run lacks its plan, a summary table (naming every one it
        lacks) or the stage its gains.
    ValueError
        If a summary table is partial or not over every planned animal, or
        the held-out stage's animal units are not whole
        (:func:`_require_animal_units`).
    """
    run_dir = Path(run_dir)
    folder = run_dir / SUMMARIES
    summary_path = Path(heldout_dir) / "summary" / "gain_summary.parquet"
    needed = [
        run_dir / "run.json",
        *(folder / f"{name}.parquet" for name in content_table_names()),
        summary_path.with_name("gains.parquet"),
        summary_path,
    ]
    plan = json.loads((run_dir / "run.json").read_text())
    stage = read_heldout(heldout_dir)
    tables = read_summaries(run_dir, content_table_names())
    gains, summary = stage[HELDOUT_GAINS], stage[HELDOUT_SUMMARY]
    gains = gains[gains["fit_by"] == BY_ANIMAL]
    summary = summary[summary["fit_by"] == BY_ANIMAL]
    partial = bool(gains["partial"].any() or summary["partial"].any())
    if partial:
        _require_animal_units(gains, summary)
    else:
        for name, table in (("gains", gains), ("gain_summary", summary)):
            check_complete(table, name)
    notes = [
        note
        for note in (
            series_run_staleness(run_dir),
            model_terms_staleness(run_dir, {m: ALL_MODELS[m] for m in VALUE_TABLES}),
        )
        if note is not None
    ]
    return ContentRun(
        plan=plan,
        run_note="; ".join(notes) or None,
        tables=tables,
        gains=gains,
        gain_summary=summary,
        heldout_note=PARTIAL_STAGE_NOTE if partial else None,
        paths=tuple(needed),
        source=f"{rel(folder)} (the content series run's summaries)",
        heldout_source=(
            f"{rel(summary_path)} (the held-out gains over the animals, animal fits)"
        ),
    )


def observed_share_values(run: ContentRun) -> list[Value]:
    """The observed shares the text reads off Figure 5b and 5c, every event: each
    kind's share of content on the arms of wells in the other patches and on
    the arm of the current well in the cell :data:`EARLY_CELL`, and on the arm
    of the current well in :data:`LATER_CELL`, each read in the cell that
    holds it once the first cells are merged as the figure merges them (the
    cell read is a value too); and the even share of the four well arms of the
    other patches (Figure 5b's and 5c's dashed line). The shares are read as
    ``plain_shares.stacked_class_shares`` (an event without the class counting
    0); every event has the arm of a current well and the four well arms of
    the other patches, so for these two classes they are the shares 5b and 5c draw
    (``share_<class>``, the mean over the events that have the class)."""
    make = value_factory(
        observed_share_values, run.source, TAGS["content_series_where"]
    )
    shares = run.tables[OBSERVED_SHARES]
    stacked = ps.stacked_class_shares(
        ps.merge_drawn_first_cells(shares, DRAWN_CLOCK_ENDS_S)
    )
    values = []
    for where, cell, klass in (
        ("early", EARLY_CELL, OTHER_PATCHES),
        ("early", EARLY_CELL, CURRENT),
        ("later", LATER_CELL, CURRENT),
    ):
        read = ps.class_share_in_cell(stacked, klass, STATE, "arrival", cell)
        read = read.set_index("kind")
        class_word = "other_patches" if klass == OTHER_PATCHES else "current_arm"
        for word in KIND_WORDS:
            kind = TESTED[word]
            row = read.loc[kind]
            key = f"content_series_share_{class_word}_{where}_{word}"
            what = (
                f"{kind} events: the share of content on {_CLASS_TEXT[klass]} "
                f"(the mean over the animals of each animal's mean share over the "
                f"cell's events; every event) in the cell after arrival that holds "
                f"{cell[0]:g} to {cell[1]:g} s, the first cells merged as Figure 5c "
                f"merges them (until they hold "
                f"{ps.FIRST_CELL_SHARE:.0%} of the events drawn)"
            )
            values += [
                make(key, row["share"], "fraction", "pct", what),
                make(
                    f"{key}_cell_start",
                    row["cell_start_s"],
                    "quantity",
                    "sig2",
                    f"{what}: the start of the cell read",
                    "s",
                ),
                make(
                    f"{key}_cell_end",
                    row["cell_end_s"],
                    "quantity",
                    "sig2",
                    f"{what}: the end of the cell read",
                    "s",
                ),
                make(
                    f"{key}_animals",
                    row["n_animals"],
                    "count",
                    "count",
                    f"{what}: animals with an event in the cell",
                ),
            ]
    rows = shares[(shares["state"] == STATE) & (shares["axis"] == "arrival")]
    values.append(
        make(
            "content_series_share_other_patches_even",
            ps.even_class_share(rows, OTHER_PATCHES),
            "fraction",
            "pct",
            "the share of content on the four well arms of the other patches if "
            "content were spread evenly over the nine arms: their mean number over "
            "the events (every event of both kinds, on the arrival clock; four for "
            "every event) over nine",
            tags=TAGS["content_series_even"],
        )
    )
    return values


def model_values(run: ContentRun) -> list[Value]:
    """Each estimand of :data:`ESTIMANDS` as an odds ratio
    (``series_readings.as_ratio``) with its interval, the animals on its side
    of 1 and the animals, for SWR, No SWR and SWR over No SWR, of the animal
    fits. A row with units of the fit without a value makes pending values."""
    make = value_factory(model_values, run.source, TAGS["content_series_current"])
    interval = f"the 95 % interval ({FIT_BY_TEXT[BY_ANIMAL]})"
    values = []
    for e in ESTIMANDS:
        name = VALUE_TABLES[e.model]
        for kind_word, tested in TESTED.items():
            row = one_row(
                run.tables[name],
                name,
                estimand_id=e.estimand,
                scale=e.scale,
                tested=tested,
            )
            which = (
                "SWR over No SWR (each animal's log difference, then summarized)"
                if kind_word == "difference"
                else TESTED_TEXT[kind_word]
            )
            what = (
                f"{e.text}; {which}; {ESTIMATE_TEXT[BY_ANIMAL]}, "
                f"{SCALE_TEXT[e.scale]}, "
                "exponentiated: an odds ratio"
            )
            key = f"content_series_{e.word}_{kind_word}"
            note = without_value_note(row, what)
            made = [
                *bounded(
                    make, key, as_ratio(row), what, interval, "odds ratio", e.tags
                ),
                make(
                    f"{key}_animals_same_sign",
                    row["n_animals_same_sign"],
                    "count",
                    "count",
                    f"{what}: animals whose own value is on the estimate's side of 1",
                    tags=e.tags,
                ),
                make(
                    f"{key}_animals",
                    row["n_animals"],
                    "count",
                    "count",
                    f"{what}: animals with a value",
                    tags=e.tags,
                ),
            ]
            values += pend(made, note)
    return values


_RECENCY_TEXT = (
    "the joint model's recency curve, one curve on every visited well arm "
    "(s(log_trials_since_last_visit), Figure 5d): "
    "the odds that content is on such an arm by the visits since its last "
    "visit (the model's count of port experiences less 1: 1 on the arm of the "
    "well visited just before the present visit), against the curve's mean over "
    "the unit's rows of visited wells"
)


def recency_values(run: ContentRun) -> list[Value]:
    """The joint model's recency curve (:data:`RECENCY_TABLE`, the place
    far_well), animal fits: at the grid's first point, the odds ratio
    (``series_readings.curve_at``, ``as_ratio``) with its pointwise 95 %
    interval, the animals on its side of 1 and the point (visits since the
    arm's last visit), for SWR, No SWR and SWR over No SWR; and for each kind
    the grid points within the drawn range (``content.design.RECENCY_DRAWN_END``,
    Figure 5d's axis) and those at which the simultaneous band excludes 1
    (``series_readings.points_band_excludes``). The curve's points are read
    as the visits since the arm's last visit
    (``content.design.visits_since_last_visit``), as Figure 5d draws them. A
    point read with units of the fit without a value makes pending values."""
    make = value_factory(recency_values, run.source, TAGS["content_series_recency"])
    table = run.tables[RECENCY_TABLE]
    interval = (
        "the pointwise 95 % interval over the animals at the point "
        f"({FIT_BY_TEXT[BY_ANIMAL]})"
    )
    values = []
    for kind_word, tested in TESTED.items():
        line = rows_where(table, model=JOINT, kind=tested, place=OTHER_PATCHES)
        if line.empty:
            raise ValueError(
                f"The summary table {RECENCY_TABLE!r} has no recency curve of "
                f"{JOINT} ({tested}, {OTHER_PATCHES})."
            )
        line = line.assign(point=visits_since_last_visit(line["point"]))
        first = float(line["point"].min())
        at = curve_at(line, "point", first)
        which = (
            "SWR over No SWR (each animal's log difference, then summarized)"
            if kind_word == "difference"
            else TESTED_TEXT[kind_word]
        )
        what = (
            f"{_RECENCY_TEXT}; at {first:g} visits since, the grid's first point; "
            f"{which}; the mean over the animals of the animal fits' curves, "
            "exponentiated: an odds ratio"
        )
        key = f"content_series_recency_first_point_{kind_word}"
        note = without_value_note(line[line["point"] == first].iloc[0], what)
        values += pend(
            [
                *bounded(
                    make,
                    key,
                    as_ratio(at),
                    what,
                    interval,
                    "odds ratio",
                    TAGS["content_series_recency"],
                ),  # fmt: skip
                make(
                    f"{key}_animals_same_sign",
                    at["n_animals_same_sign"],
                    "count",
                    "count",
                    f"{what}: animals whose own curve is on the estimate's side of 1",
                ),
                make(
                    f"{key}_visits",
                    at["point"],
                    "quantity",
                    "int",
                    f"{what}: the point read",
                    "visits",
                ),
            ],
            note,
        )
        if kind_word == "difference":
            continue
        drawn = line[line["point"] <= RECENCY_DRAWN_END]
        counts = points_band_excludes(line, "point", 0.0, RECENCY_DRAWN_END)
        what = (
            f"{_RECENCY_TEXT}; {TESTED_TEXT[kind_word]}; the mean over the animals "
            "of the animal fits' curves with its simultaneous 95 % band, at the "
            f"grid's points from {drawn['point'].min():g} to "
            f"{drawn['point'].max():g} visits since (the range Figure 5d draws, "
            f"to {RECENCY_DRAWN_END:g} visits)"
        )
        worst = drawn.loc[drawn["n_units_without_value"].idxmax()]
        values += pend(
            [
                make(
                    f"content_series_recency_band_excludes_one_{kind_word}",
                    counts["n_excluding"],
                    "count",
                    "count",
                    f"{what}: the points at which the band excludes 1 (no change)",
                ),
                make(
                    f"content_series_recency_band_points_{kind_word}",
                    counts["n_points"],
                    "count",
                    "count",
                    f"{what}: the points read",
                ),
            ],
            without_value_note(worst, what),
        )
    return values


#: The held-out entries read: those of ``HELDOUT_ENTRIES`` (S5p), the
#: first-visit step, the joint model with the steps against the joint model
#: without the patch-switch curves (``content.comparison.FIRST_VISIT_STEP``,
#: as the rate series'; ``content.comparison.FIRST_VISIT_ENTRY``, Figure 5a),
#: and the previous event's two terms (:data:`PREVIOUS_EVENT_TERMS`, 6g).
FIRST_VISIT_ENTRY = csc.FIRST_VISIT_ENTRY
#: The previous event's two terms that Figure 6g draws
#: (``content.comparison.PREVIOUS_EVENT_TERM_ENTRIES``), each entry with its
#: key word.
PREVIOUS_EVENT_TERMS: dict[tuple[str, str], str] = {
    entry: f"previous_event_{which}_kind"
    for which, entry in zip(
        ("same", "other"), csc.PREVIOUS_EVENT_TERM_ENTRIES, strict=True
    )
}
READ_ENTRIES: tuple[tuple[str, str], ...] = (
    *csc.HELDOUT_ENTRIES,
    FIRST_VISIT_ENTRY,
    *PREVIOUS_EVENT_TERMS,
)

#: The key word and tags of each entry of :data:`READ_ENTRIES`, by its
#: comparison.
HELDOUT_WORDS: dict[str, tuple[str, Tags]] = {
    "C1 against C0": ("place", TAGS["content_series_heldout_place"]),
    "C2 against C1": ("since_arrival", TAGS["content_series_heldout_since_arrival"]),
    "C5 against C4": ("until_leaving", TAGS["content_series_heldout_until_leaving"]),
    "C4 against C2": ("reward", TAGS["content_series_heldout_reward"]),
    csc.NOT_VISITED_RECENTLY: (
        "not_visited_recently",
        TAGS["content_series_heldout_recency"],
    ),
    "joint without Q-surprise against joint without Q-value": (
        "value",
        TAGS["content_series_heldout"],
    ),
    "joint against joint without Q-history": (
        "reward_history",
        TAGS["content_series_heldout"],
    ),
    "joint against joint without the slow curves": (
        "slow_changes",
        TAGS["content_series_heldout"],
    ),
    "joint:prev against joint": (
        "previous_event",
        TAGS["content_series_heldout_previous_event"],
    ),
    FIRST_VISIT_ENTRY[1]: ("first_visit", TAGS["content_series_heldout_first_visit"]),
    **{
        comparison: (word, TAGS["content_series_heldout_previous_event_terms"])
        for (_, comparison), word in PREVIOUS_EVENT_TERMS.items()
    },
}

_QUESTIONS = {comparison.name: comparison.question for comparison in csc.COMPARISONS}


def content_heldout_values(run: ContentRun) -> list[Value]:
    """The held-out gain of each entry of :data:`READ_ENTRIES` (those of
    ``HELDOUT_ENTRIES``, the first-visit step and the previous event's two
    terms), for each kind:
    the mean over the animals of the animal fits' gains, its interval, the
    animals with a positive gain and the animals. Each comparison's row is
    read where the stored summary holds it with the question the series
    declares for it now (``content.comparison.COMPARISONS``; the rule
    of ``content_series_panels.stored_terms``, which the figure draws); one
    row per comparison and kind (its ``reading``: ``step``, ``adjusted`` or
    ``group``). An entry the summary does not hold is counted and named in
    ``content_series_heldout_entries_not_stored``. Each entry's gain of SWR
    less No SWR (``kind`` ``SWR minus No SWR``: each animal's difference,
    then summarized) is read as a kind's; an entry whose difference the
    stored summary does not hold (a summary made before the difference
    existed) is counted and named in
    ``content_series_heldout_differences_not_stored``, as an entry the
    summary does not hold is."""
    make = value_factory(
        content_heldout_values, run.heldout_source, TAGS["content_series_heldout"]
    )
    summary = run.gain_summary
    stored = set(zip(summary["comparison"], summary["question"], strict=True))
    entries = [(label, c) for label, c in READ_ENTRIES if (c, _QUESTIONS[c]) in stored]
    differences = set(
        summary.loc[summary["kind"] == TESTED["difference"], "comparison"]
    )
    values = [
        not_stored_value(
            make,
            "content_series_heldout_entries_not_stored",
            "entries of the held-out panel (S5p), the first-visit step and the "
            "previous event's two terms (6g), whose gain the stored held-out "
            "summary does not hold with the series' question",
            [
                f"{label} ({c})"
                for label, c in READ_ENTRIES
                if (label, c) not in entries
            ],
        ),
        not_stored_value(
            make,
            "content_series_heldout_differences_not_stored",
            "entries of the held-out panel (S5p), the first-visit step and the "
            "previous event's two terms (6g), whose gain of SWR less No SWR the "
            "stored held-out summary does not hold (none in a summary made before "
            "the difference existed)",
            [f"{label} ({c})" for label, c in entries if c not in differences],
        ),
    ]
    interval = f"the 95 % interval over the animals ({FIT_BY_TEXT[BY_ANIMAL]})"
    for label, comparison in entries:
        word, tags = HELDOUT_WORDS[comparison]
        read = (*KIND_WORDS, *(("difference",) if comparison in differences else ()))
        for kind_word in read:
            row = one_row(
                summary, "gain_summary", comparison=comparison, kind=TESTED[kind_word]
            )
            what = (
                f"held-out gain of {label.lower()} ({comparison}, reading "
                f"{row['reading']}: the larger model's held-out log likelihood less "
                f"the smaller's); {HELDOUT_TESTED_TEXT[kind_word]}; the mean over "
                "the animals of the animal fits' gains (the day fits not scored), "
                f"{row['n_folds']} folds of blocks of {row['block_visits']} visits "
                f"in a row, penalties {row['penalties']}"
            )
            values += summary_values(
                make,
                f"content_series_heldout_{word}_{kind_word}",
                row,
                what,
                interval,
                "nats per held-out event",
                tags,
                positive=True,
            )
    return pend(values, run.heldout_note)


_BOUND_SUFFIXES = {"estimate": "", "low": "_low", "high": "_high"}
"""The suffixes of a summary's interval columns (``observed_cells.interval_columns``)."""
_PAIRING_TEXT = {
    (past, kind): f"{TESTED_TEXT[kind]} after the previous "
    f"{TESTED[past]} event of the visit"
    for past in KIND_WORDS
    for kind in KIND_WORDS
}
"""Each pairing of kinds of Figure 6e, by its key words (past kind, kind)."""


def successive_overlap_values(run: ContentRun) -> list[Value]:
    """Figure 6e's numbers, nothing modeled: for each pairing of kinds, the
    overlap expected by chance (``content.checks.successive_overlap_chance``:
    the mean over the animals of each animal's chance overlap, its t
    interval, the animals and the chance pairs); for the two pairings of one
    kind, the difference from chance in the first cell (as stored, with its
    interval, the cell's end and its pairs), and the cells up to the drawn end
    (``content.checks.SUCCESSIVE_DRAWN_END_S``) whose interval lies wholly
    below or above 0 (``content.checks.successive_cells_beside_chance``)."""
    make = value_factory(
        successive_overlap_values,
        run.source,
        TAGS["content_series_successive_overlap"],
    )
    overlaps, summary = run.tables[SUCCESSIVE], run.tables[SUCCESSIVE_SUMMARY]
    chance = successive_overlap_chance(overlaps)
    beside = successive_cells_beside_chance(summary, SUCCESSIVE_DRAWN_END_S)
    overlap_text = (
        "the overlap of an event's content with the previous event's (the sum "
        "over the arms of the product of their shares)"
    )
    interval = "the 95 % t interval over the animals"
    values = []
    for (past, kind), pairing in _PAIRING_TEXT.items():
        where = {"kind": TESTED[kind], "past_kind": TESTED[past]}
        word = f"{kind}_after_{past}"
        row = one_row(chance, "the chance overlap", **where)
        what = (
            f"{pairing}: {overlap_text} expected by chance, each animal's mean "
            "over the pairs of an event and an event of the past kind from "
            "different visits to the same well in the same session, then the "
            "mean over the animals"
        )
        key = f"content_series_successive_chance_{word}"
        numbers = {b: row[f"chance{s}"] for b, s in _BOUND_SUFFIXES.items()}
        values += bounded(
            make, key, numbers, what, interval, "",
            TAGS["content_series_successive_overlap"],
        )  # fmt: skip
        values += [
            make(
                f"{key}_animals",
                row["n_animals_with_value"],
                "count",
                "count",
                f"{what}: the animals with a chance overlap",
            ),
            make(
                f"{key}_pairs",
                row["n_reference_pairs"],
                "count",
                "count",
                f"{what}: the chance pairs, summed over the animals",
            ),
        ]
        if past != kind:
            continue
        first = one_row(summary, SUCCESSIVE_SUMMARY, cell=0, **where)
        what = (
            f"{pairing}: {overlap_text} less chance, in the first cell of the "
            "time from the previous event's end (the mean over the animals)"
        )
        key = f"content_series_successive_first_cell_{word}"
        finite(first, ("difference", "difference_low", "difference_high"), what)
        values += [
            make(key, first["difference"], "quantity", "sig2", what),
            *(
                make(
                    f"{key}_{bound}",
                    first[f"difference_{bound}"],
                    "quantity",
                    "sig2",
                    f"{what}: {side} bound of {interval}",
                )
                for bound, side in (("low", "lower"), ("high", "upper"))
            ),
            make(
                f"{key}_end",
                first["cell_end_s"],
                "quantity",
                "sig2",
                f"{what}: the cell's end",
                "s",
            ),
            make(
                f"{key}_pairs",
                first["n_pairs"],
                "count",
                "count",
                f"{what}: the pairs, summed over the animals",
            ),
        ]
        cells = one_row(beside, "the cells beside chance", **where)
        what = (
            f"{pairing}: the cells of the time from the previous event's end "
            f"up to {SUCCESSIVE_DRAWN_END_S:g} s (Figure 6e's axis)"
        )
        key = f"content_series_successive_cells_{word}"
        values += [
            make(key, cells["n_cells"], "count", "count", what),
            make(
                f"{key}_below",
                cells["n_below"],
                "count",
                "count",
                f"{what} whose 95 % interval of {overlap_text} less chance "
                "lies wholly below 0",
            ),
            make(
                f"{key}_above",
                cells["n_above"],
                "count",
                "count",
                f"{what} whose 95 % interval of {overlap_text} less chance "
                "lies wholly above 0",
            ),
        ]
    return values


def content_series_values(run: ContentRun) -> list[Value]:
    """Every content series value of ``run``, pending for the staleness of the
    tables read."""
    values = [
        *observed_share_values(run),
        *model_values(run),
        *recency_values(run),
        *content_heldout_values(run),
        *successive_overlap_values(run),
    ]
    stale = fit_staleness(*(p for p in run.paths if p.suffix == ".parquet"))
    return pend(values, stale, run.run_note)
