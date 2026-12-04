"""The behavior summary's content series values: what the content of SWR and
No SWR events is over a visit, read from the stored summaries of the content
series run (``docs/content_series.md``; ``paths.CONTENT_SERIES_RUN``).

This is the content SERIES of Figures 4 and 5; :mod:`.content` holds the
older content models. Every number is read from a table the run already
holds, its ``summaries/`` (``read_content_series.py summarize``, the ``rates``
stage's observed shares among them), with the run-reading discipline of
:mod:`.rate` (every table whole and over every planned animal). The statistics
are functions of ``analysis.replay_models``: ``content.plain_shares``
(``merge_drawn_first_cells``, ``stacked_class_shares``,
``class_share_in_cell``, ``even_class_share``) and ``series_readings``
(``as_ratio``). This module selects rows and names the values.

- :func:`observed_share_values`: Figure 4d's shares of content by class of
  arm at the cells the text reads, every event, the first cells merged as the
  figure merges them; the even share of the arms of wells in the other
  patches (Figure 4e);
- :func:`model_values`: the joint model's odds ratios, animal fits, per raw
  unit (the scale Figures 4f and 5d draw), for SWR, No SWR and SWR over No
  SWR.

Every value is pending (:data:`DRAFT_NOTE`): the run is a draft. A value read
from a table made on other tables than the current ones is pending as well
(:func:`~.inputs.fit_staleness`), and so is one whose summary row has a unit
of the fit without a value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.analysis.replay_models.series_readings import as_ratio
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.behavior.inputs import fit_staleness
from continuum_swr_replay.reported.behavior.rate import (
    BY_ANIMAL,
    ESTIMATE_TEXT,
    FIT_BY_TEXT,
    TESTED,
    TESTED_TEXT,
    _bounded,
    _one_row,
    _require_whole,
    _without_value_note,
)
from continuum_swr_replay.reported.values import Tags, Value, pend, rel, value_factory

DRAFT_NOTE = (
    "a draft: the content series run predates the planned rebuild of the tables "
    "(paths.CONTENT_SERIES_RUN, a draft run)"
)
"""The pending note every content series value carries until the rebuilt
tables are fitted."""

OBSERVED_SHARES = "observed_shares"
JOINT, PREVIOUS_EVENT = "joint", "joint:prev"
VALUE_TABLES = {
    model: f"values__over_animals__{BY_ANIMAL}__{model}"
    for model in (JOINT, PREVIOUS_EVENT)
}
SCALE = "per_raw_unit"
"""The scale Figures 4f and 5d draw (``draw_values(..., "per_raw_unit")``)."""

DRAWN_RANGES = {"arrival": 8.0, "leaving": 3.0}
"""The end (s) of each clock Figure 4d draws
(``visualization.content_series_panels.SHARE_RANGES``; a test holds the two
equal): the first cells are merged over it."""
STATE = "all"
"""Every event, rewarded or not (``plain_shares.STATES``)."""
EARLY_CELL: tuple[float, float] = (1.5, 2.0)
"""The cell early in a visit the text reads (s since arrival)."""
LATER_CELL: tuple[float, float] = (5.5, 6.0)
"""The cell later in a visit the text reads (s since arrival)."""
OTHER_PATCHES, CURRENT = "leaf_other_patches", "current"

_CLASS_TEXT = {
    OTHER_PATCHES: "the arms of wells in the other patches",
    CURRENT: "the arm of the current well",
}
_KIND_WORDS = {"no_swr": "No SWR", "swr": "SWR"}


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
    """

    word: str
    model: str
    estimand: str
    tags: Tags
    text: str


ESTIMANDS: tuple[Estimand, ...] = (
    Estimand(
        "current_arm",
        JOINT,
        "role_current",
        TAGS["content_series_current"],
        "the odds that content is on the arm of the current well against another "
        "well arm, over the whole visit (role_current)",
    ),
    Estimand(
        "previous_arm",
        JOINT,
        "role_previous",
        TAGS["content_series_previous"],
        "the odds that content is on the arm of the previous well against another "
        "well arm (role_previous)",
    ),
    Estimand(
        "leaving",
        JOINT,
        "leaving_quarter_s_vs_2_s",
        TAGS["content_series_current"],
        "the odds on the arm of the current well in the last 0.25 s before leaving "
        "over the same odds 2 s before leaving (leaving_quarter_s_vs_2_s)",
    ),
    Estimand(
        "reward",
        JOINT,
        "rew_at_event_times",
        TAGS["content_series_reward"],
        "the reward on this visit's effect on the odds of the arm of the current "
        "well, at the events' times (rew_at_event_times: rewarded over unrewarded)",
    ),
    Estimand(
        "previous_event_same_kind",
        PREVIOUS_EVENT,
        "prev_self_arm",
        TAGS["content_series_successive"],
        "the odds that content is on the arm the previous event of the same kind "
        "represented (prev_self_arm, in the model with the previous event's arm, "
        "joint:prev)",
    ),
    Estimand(
        "previous_event_other_kind",
        PREVIOUS_EVENT,
        "prev_other_arm",
        TAGS["content_series_successive"],
        "the odds that content is on the arm the previous event of the other kind "
        "represented (prev_other_arm, in the model with the previous event's arm, "
        "joint:prev)",
    ),
)
"""The estimands read, each per raw unit, of the animal fits."""


@dataclass(frozen=True)
class ContentRun:
    """What the builder reads of a content series run.

    Attributes
    ----------
    plan : dict
        The run's ``run.json``.
    tables : dict of str to pd.DataFrame
        The summary tables read, by name.
    paths : tuple of Path
        Every file read.
    source : str
        The run's summaries folder, for the values' sources.
    """

    plan: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    paths: tuple[Path, ...]
    source: str


def content_table_names() -> list[str]:
    """Every summary table the builder reads."""
    return [OBSERVED_SHARES, *VALUE_TABLES.values()]


def read_content_run(run_dir: Path) -> ContentRun:
    """Read the summary tables of the content series run ``run_dir``.

    Raises
    ------
    FileNotFoundError
        Naming every file the run lacks.
    ValueError
        If a table is partial or not over every planned animal.
    """
    run_dir = Path(run_dir)
    folder = run_dir / "summaries"
    files = {name: folder / f"{name}.parquet" for name in content_table_names()}
    needed = [run_dir / "run.json", *files.values()]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "The content series values cannot be read: the run "
            f"{run_dir.name!r} lacks {', '.join(missing)}."
        )
    tables = {name: pd.read_parquet(path) for name, path in files.items()}
    for name, table in tables.items():
        _require_whole(table, name)
    return ContentRun(
        plan=json.loads((run_dir / "run.json").read_text()),
        tables=tables,
        paths=tuple(needed),
        source=f"{rel(folder)} (the content series run's summaries)",
    )


def observed_share_values(run: ContentRun) -> list[Value]:
    """The observed shares the text reads off Figure 4d, every event: each
    kind's share of content on the arms of wells in the other patches and on
    the arm of the current well in the cell :data:`EARLY_CELL`, and on the arm
    of the current well in :data:`LATER_CELL`, each read in the cell that
    holds it once the first cells are merged as the figure merges them (the
    cell read is a value too); and the even share of the arms of wells in the
    other patches (Figure 4e's dashed line)."""
    make = value_factory(
        observed_share_values, run.source, TAGS["content_series_where"]
    )
    shares = run.tables[OBSERVED_SHARES]
    stacked = ps.stacked_class_shares(ps.merge_drawn_first_cells(shares, DRAWN_RANGES))
    values = []
    for where, cell, klass in (
        ("early", EARLY_CELL, OTHER_PATCHES),
        ("early", EARLY_CELL, CURRENT),
        ("later", LATER_CELL, CURRENT),
    ):
        read = ps.class_share_in_cell(stacked, klass, STATE, "arrival", cell)
        read = read.set_index("kind")
        class_word = "other_patches" if klass == OTHER_PATCHES else "current_arm"
        for word, kind in _KIND_WORDS.items():
            row = read.loc[kind]
            key = f"content_series_share_{class_word}_{where}_{word}"
            what = (
                f"{kind} events: the share of content on {_CLASS_TEXT[klass]} "
                f"(the mean over the animals of each animal's mean share over the "
                f"cell's events; every event) in the cell after arrival that holds "
                f"{cell[0]:g} to {cell[1]:g} s, the first cells merged as Figure 4d "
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
            "the share of content on the arms of wells in the other patches if "
            "content were spread evenly over the nine arms: their mean number over "
            "the events (every event of both kinds, on the arrival clock) over nine",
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
            row = _one_row(
                run.tables[name],
                name,
                estimand_id=e.estimand,
                scale=SCALE,
                tested=tested,
            )
            which = (
                "SWR over No SWR (each animal's log difference, then summarized)"
                if kind_word == "difference"
                else TESTED_TEXT[kind_word]
            )
            what = (
                f"{e.text}; {which}; {ESTIMATE_TEXT[BY_ANIMAL]}, per raw unit, "
                "exponentiated: an odds ratio"
            )
            key = f"content_series_{e.word}_{kind_word}"
            note = _without_value_note(row, what)
            made = [
                *_bounded(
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


def content_series_values(run: ContentRun) -> list[Value]:
    """Every content series value of ``run``, each pending (:data:`DRAFT_NOTE`,
    and the staleness of the tables read)."""
    values = [*observed_share_values(run), *model_values(run)]
    stale = fit_staleness(*(p for p in run.paths if p.suffix == ".parquet"))
    return pend(values, DRAFT_NOTE, stale)
