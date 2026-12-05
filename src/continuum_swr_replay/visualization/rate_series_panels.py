"""What Figures 3 and 6 and the supplement S4 draw from the stored summaries
of a rate series run (``docs/rate_series.md``); Figure 4 drew them until the
lead regrouped the figures by subject (2026-12-04; Figure 6 was Figure 5 until
the lead split the content figure in two, the same day). The panels Figure 4 drew
that no main figure draws now (the model's leaving curve, the reward on
earlier visits, the drift over the session, the held-out gains:
:func:`draw_leaving`, :func:`draw_reward_history`, :func:`draw_drift`,
:func:`draw_heldout`) are the supplement's third page, S4m to p.

Nothing is fitted here: every curve, band, value and interval is a row of the
run's ``summaries/`` tables (``read_rate_series.py summarize``), drawn as a
rate ratio, ``exp`` of the stored log rate ratio (:func:`rate_ratio`). The
marks are those of Figures 2 and 3. A curve panel draws, for No SWR then SWR
events, a thin line per animal (the animal fit's row), the curve over the
animals (the summary's estimate) and its simultaneous 95 % band over the
animals (the summary's ``low`` to ``high``, simultaneous over the curve's
points; not its ``pointwise_low`` to ``pointwise_high``) (:func:`draw_curve`).
A coefficient panel draws, for No SWR, SWR and their difference, a dot per
animal and, beside them, the summary over the animals with its interval in
black (``heldout_gain_panels.draw_animal_gain``, Figure 2j's mark)
(:func:`draw_values`). The two kinds are named once, in a strip above the
panels, the same distance above them in every figure, each with its number of
events, which the figure gives from the source its panels read (the event
table, or a run's stored table) (:func:`draw_kind_legend`). Every state a
panel draws has a thin line per animal (the project's standard: the lead,
2026-12-05). The standards Figures 3 to 6 share are kept here
in one place each: the legend (:func:`draw_kind_legend`), the held-out axis,
label and titles (:data:`HELDOUT_AXIS`, :data:`HELDOUT_YLABEL`,
:data:`HELDOUT_TITLES`), the value cell (:func:`draw_value_cell`), the visit
clocks' labels (:data:`CLOCK_LABELS`) and the model curve's band
(:func:`draw_band`).

Only a run read whole is drawn: :func:`read_summaries` refuses a table marked
partial or missing a planned animal (:func:`check_complete`), and a panel
refuses a summary with units without a value, over another number of animals
than it draws beside it, or with a value that is not finite
(:func:`check_drawn_summary`). A mean curve that leaves its axis is marked at
the axis' edge (:func:`mark_off_axis`). Under the reward effect curve, a bar in
each kind's color marks where the curve rests on events of that kind with and
without reward in every animal (:func:`mark_support`, a display of the stored
counts). The well levels are drawn per animal only (:func:`draw_wells`).

The held-out comparison is read from the scores of a run's held-out stage
(:func:`read_heldout_scores`), refused when that run's fits are not those of
the run the other panels read (:func:`check_same_fits`).

The figures share one layout (:func:`grid_figure`): rows of panels, each row's
panels of one width, at one row height, so that a panel added to a figure is a
name added to a row of its layout.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    drop_over_animals,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import ALL_VISITS
from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
    HELDOUT_TERMS,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    WELL_LEVEL_ESTIMANDS,
)
from continuum_swr_replay.analysis.replay_models.series_comparison import (
    FIT_PLAN,
    only_heldout_dir,
)
from continuum_swr_replay.analysis.replay_models.series_form import (
    DRAWN_CLOCK_ENDS_S,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (
    REWARD_AT_EVENT_TIMES,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.provenance import described_commit
from continuum_swr_replay.visualization.heldout_gain_panels import (
    MEAN_OFFSET,
    NEUTRAL_DOTS,
    draw_animal_gain,
    draw_zero_line,
)
from continuum_swr_replay.visualization.palettes import (
    EVENT_KINDS,
    REFERENCE_COLOR,
    readable_text_color,
)
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    SMALL_SIZE,
    check_placement,
)

__all__ = [
    "BY_ANIMAL",
    "HELDOUT_AXIS",
    "HELDOUT_TITLES",
    "HELDOUT_YLABEL",
    "HELDOUT_GAINS",
    "HELDOUT_SUMMARY",
    "JOINT",
    "KIND_MODEL",
    "KINDS",
    "SUMMARIES",
    "animal_fits",
    "animal_values",
    "cell_axes",
    "check_same_fits",
    "draw_both_kinds",
    "draw_curve",
    "draw_difference_curve",
    "has_difference",
    "draw_kind_legend",
    "draw_term_gains",
    "draw_value_cell",
    "draw_values",
    "draw_wells",
    "decade_ratio_axis",
    "events_by_kind",
    "events_in_table",
    "figure_record",
    "fixed_ticks",
    "grid_figure",
    "heldout_tables",
    "letter_panels",
    "linear_axis",
    "rates_record",
    "summaries_record",
    "two_line_groups",
    "visit_time_axis",
    "animal_lines",
    "mark_lines_off_axis",
    "mark_off_axis",
    "observed_axis",
    "observed_means",
    "mark_support",
    "name_kinds",
    "not_in_run",
    "over_animals",
    "planned_animals",
    "rate_ratio",
    "ratio_axis",
    "only_heldout_dir",
    "read_heldout_scores",
    "read_summaries",
    "select",
    "set_title",
    "share_left_y_axis",
    "summary_value",
    "supported_points",
    "value_group_ticks",
    "values_over_animals",
]

SUMMARIES = "summaries"
"""The folder of a run that holds the summary tables."""

JOINT = "joint"
"""The model with every term, whose curves the figures draw."""

KIND_MODEL = "SWR given an event"
"""The kind model's ``kind``: the odds that an event is a SWR event
(``visit_rate.KIND_GIVEN_AN_EVENT``)."""

KINDS = dict(EVENT_KINDS.values())
"""The two kinds of event and their colors, No SWR first (the figures' order,
``palettes.EVENT_KINDS``)."""

BY_ANIMAL = "animal"
"""The unit of the fit the figures draw: one fit per animal."""

COMPLETENESS = ("partial", "animals_planned", "animals_read")
"""The columns every summary table of a run carries that say whether the run
was read whole (``_rate_series_run.completeness``): ``partial`` is True when a
planned piece was not read, and ``animals_read`` lists the animals all of
whose planned pieces were read, beside ``animals_planned``."""

#: The figure's width (in) as it is made: the journal's full page width
#: (``publication_style.FULL_WIDTH_IN``), which each figure then fits its
#: saved width to (``panel_layout.fit_full_width``, before its letters); each
#: row's axes height, the gap between rows (room for two-line labels and
#: titles), the room above the first row (the kinds' strip, titles, letters)
#: and below the last (in); the layout's left and right margins (in; the
#: y labels' room, as at the former 6.5 in width) and edges (figure width),
#: and the gap between a row's panels (a share of a panel's width).
WIDTH = FULL_WIDTH_IN
AXES_HEIGHT = 1.3
ROW_GAP = 0.75
TOP = 0.58
BOTTOM = 0.5
LEFT_IN, RIGHT_IN = 0.6175, 0.065
LEFT, RIGHT, COLUMN_GAP = LEFT_IN / WIDTH, 1 - RIGHT_IN / WIDTH, 0.75
#: A row's width (in), from the layout's left to its right edge: a row whose
#: cells' widths and gaps are given in inches sums to it.
ROW_WIDTH_IN = (RIGHT - LEFT) * WIDTH
#: The gap between the cells of one lettered panel (a share of a cell's
#: width; :func:`grid_figure`'s ``joined``): they sit close, sharing a y
#: axis, so that the gap between panels reads as larger.
JOINED_GAP = 0.12

#: The marks of a curve, as ``heldout_gain_panels.draw_cumulative_by_animal``
#: draws an animal's line and the mean, and the band's fill (:func:`draw_band`).
ANIMAL_LW, ANIMAL_ALPHA, MEAN_LW, BAND_ALPHA = 0.5, 0.5, 1.2, 0.12
#: A band's edges (:func:`draw_band`): dotted, the thinnest line the journal
#: allows, in the band's color, so that two overlaid bands stay apart where
#: their fills overlap (the lead, 2026-12-04: Figure 6a's two bands merged
#: into one area at the fill's former 0.2).
BAND_EDGE_LW, BAND_EDGE_STYLE, BAND_EDGE_ALPHA = 0.5, (0, (1, 1.5)), 0.8


def draw_band(
    ax: Axes,
    x: np.ndarray | pd.Series,
    low: np.ndarray | pd.Series,
    high: np.ndarray | pd.Series,
    color: str,
    gid: str,
    where: np.ndarray | None = None,
) -> None:
    """A model curve's simultaneous band, the one way every band of the
    figures is drawn: a light fill (:data:`BAND_ALPHA`) and dotted edges
    (:data:`BAND_EDGE_LW`, :data:`BAND_EDGE_STYLE`) in ``color``. The fill
    carries ``gid``; the edges ``"<gid> edge"``. ``where`` (as
    ``fill_between``'s) leaves out the points where it is False, the edges
    too."""
    x, low, high = (np.asarray(v, dtype=float) for v in (x, low, high))
    ax.fill_between(
        x, low, high, where=where, color=color, alpha=BAND_ALPHA, lw=0, gid=gid
    )
    keep = np.ones(x.shape, bool) if where is None else np.asarray(where, bool)
    for edge in (low, high):
        ax.plot(
            x, np.where(keep, edge, np.nan), color=color, lw=BAND_EDGE_LW,
            ls=BAND_EDGE_STYLE, alpha=BAND_EDGE_ALPHA, gid=f"{gid} edge",
        )  # fmt: skip


#: The ends of the ``gid`` of a panel's mean curves: the curve over the animals
#: (:func:`draw_curve`, and a coefficient's summary, :func:`draw_values`) and
#: the event rule's drop over the animals (S4m). Their limits set a
#: decade axis (:func:`decade_ratio_axis`), and a part of one outside the axis
#: is marked at its edge (:func:`mark_off_axis`).
MEAN_CURVES = ("|over animals", "|event rule")

#: The size (pt) of the mark at the axis' edge where a mean curve leaves it,
#: and the most labeled decades of a decade axis (beyond it, every other).
OFF_AXIS_MARKER_SIZE, MAX_DECADES = 3.5, 5

#: The groups of a coefficient panel, in the figures' order: the summary's
#: ``tested``, the dots' color and the tick label. The difference is the
#: per-animal difference of the two kinds' values, the quantity the summary of
#: ``DIFFERENCE`` is over.
VALUE_GROUPS = (
    ("No SWR", KINDS["No SWR"], "No SWR"),
    ("SWR", KINDS["SWR"], "SWR"),
    (DIFFERENCE, NEUTRAL_DOTS, "SWR over No SWR"),
)


def over_animals(name: str) -> str:
    """The summary over the animal fits of a curve table ``name``."""
    return f"{name}__over_animals__{BY_ANIMAL}"


def values_over_animals(model: str) -> str:
    """The summary over the animal fits of the values of ``model``."""
    return f"values__over_animals__{BY_ANIMAL}__{model}"


def read_summaries(run_dir: Path, names: Iterable[str]) -> dict[str, pd.DataFrame]:
    """Read the summary tables ``names`` of the run ``run_dir``.

    Parameters
    ----------
    run_dir : Path
        The run's folder (``paths.rate_series_run_dir()``).
    names : iterable of str
        The tables, by the stem of their file in ``summaries/``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Each table by its name.

    Raises
    ------
    FileNotFoundError
        If the run has no summaries folder, or naming every table it lacks.
    ValueError
        If a table was not made from the whole run (:func:`check_complete`).
    """
    folder = Path(run_dir) / SUMMARIES
    if not folder.is_dir():
        raise FileNotFoundError(
            f"The rate series run {Path(run_dir).name!r} has no summaries "
            f"({folder}); paths.RATE_SERIES_RUN names the run the figures read."
        )
    names = list(names)
    missing = [name for name in names if not (folder / f"{name}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(
            f"The rate series run {Path(run_dir).name!r} lacks the summary "
            f"tables {missing} in {folder}."
        )
    tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in names}
    for name, table in tables.items():
        check_complete(table, name)
    return tables


def read_heldout_scores(heldout_dir: Path) -> pd.DataFrame:
    """Read the held-out scores of a run's held-out stage.

    Parameters
    ----------
    heldout_dir : Path
        The stage's settings folder, ``<run>/heldout/<settings>``
        (``paths.RATE_SERIES_HELDOUT``); its scores are
        ``summary/scores.parquet`` (``assess_rate_series.py heldout_summary``).

    Returns
    -------
    pd.DataFrame
        ``series_comparison.heldout_scores``' rows of every piece.

    Raises
    ------
    FileNotFoundError
        If the folder has no scores.
    ValueError
        If the scores were not made from the whole run (:func:`check_complete`).
    """
    path = Path(heldout_dir) / "summary" / "scores.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"The held-out stage {Path(heldout_dir).name!r} has no held-out scores "
            f"({path}); paths.RATE_SERIES_HELDOUT names the stage the figure reads."
        )
    scores = pd.read_parquet(path)
    check_complete(scores, "scores")
    return scores


def _fits(run_dir: Path) -> dict:
    """What defines a run's fits (:data:`FIT_PLAN`), from its ``run.json``."""
    plan = json.loads((Path(run_dir) / "run.json").read_text())
    missing = [key for key in (*FIT_PLAN, "inputs") if key not in plan]
    if missing:
        raise ValueError(
            f"The plan of the run {Path(run_dir).name!r} lacks {missing}: "
            "what defines its fits cannot be compared."
        )
    fits = {key: plan[key] for key in FIT_PLAN}
    fits["inputs"] = {name: entry["sha256"] for name, entry in plan["inputs"].items()}
    return fits


def check_same_fits(run_dir: Path, other_dir: Path) -> None:
    """Refuse two runs whose fits differ: in sessions, kinds, models, fit
    settings, units of the fit, response or input tables (:data:`FIT_PLAN`).

    Parameters
    ----------
    run_dir, other_dir : Path
        The two runs' folders, each with its ``run.json``.

    Raises
    ------
    ValueError
        Naming each key that differs, or a key a plan lacks.
    """
    fits, other = _fits(run_dir), _fits(other_dir)
    differ = [key for key in fits if fits[key] != other[key]]
    if differ:
        raise ValueError(
            f"The runs {Path(run_dir).name!r} and {Path(other_dir).name!r} differ "
            f"in {', '.join(differ)}: they are not the same fits."
        )


def check_complete(table: pd.DataFrame, name: str) -> None:
    """Refuse a summary table that was not made from the whole run.

    Parameters
    ----------
    table : pd.DataFrame
        A summary table, with the columns :data:`COMPLETENESS`.
    name : str
        Its name, for the message.

    Raises
    ------
    ValueError
        If the table lacks a column of :data:`COMPLETENESS`, a row is marked
        ``partial``, or a row's animals read are not its animals planned
        (naming the animals not read).
    """
    require_columns(table, COMPLETENESS, f"The summary table {name!r}")
    if table["partial"].astype(bool).any():
        raise ValueError(
            f"The summary table {name!r} is marked partial: a planned piece of "
            "the run was not read, so its summaries are not over the whole run."
        )
    for planned, read in (
        table[["animals_planned", "animals_read"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        not_read = sorted(set(planned.split(",")) - set(read.split(",")))
        if not_read or planned != read:
            raise ValueError(
                f"The summary table {name!r} did not read every planned animal: "
                f"planned {planned!r}, read {read!r} (not read: {not_read})."
            )


def figure_record(
    run_dir: Path,
    names: Iterable[str],
    produced_by: str,
    run_key: str = "rate_series_run",
) -> dict:
    """What a figure read, to save beside it: the script, the commit it ran
    at, the run and, for each summary table, its sha256 and the commit its
    summary step ran at (:func:`summaries_record`).

    Parameters
    ----------
    run_dir : Path
    names : iterable of str
        The tables :func:`read_summaries` read.
    produced_by : str
        The script (``runs.provenance.produced_by``).
    run_key : str
        The key of the run folder's name (``content_series_run`` for a
        content series run).

    Returns
    -------
    dict
        ``produced_by``, ``git_commit``, ``run_key`` (the run folder's name)
        and ``tables``.
    """
    return {
        "produced_by": produced_by,
        "git_commit": described_commit(),
        run_key: Path(run_dir).name,
        "tables": summaries_record(run_dir, tuple(names), require_provenance=True),
    }


def select(table: pd.DataFrame, kind: str, model: str, **where: object) -> pd.DataFrame:
    """The rows of one kind and model, and of ``where``'s values.

    Raises
    ------
    ValueError
        If no row is selected, or the rows hold the fits of more than one
        setting (``settings``), whose curves are read apart.
    """
    keep = (table["kind"] == kind) & (table["model"] == model)
    for column, value in where.items():
        keep &= table[column] == value
    rows = table[keep]
    if rows.empty:
        raise ValueError(
            f"No summary row of kind {kind!r}, model {model!r} and {where}."
        )
    if rows["settings"].nunique() > 1:
        raise ValueError(
            f"The rows of kind {kind!r}, model {model!r} and {where} hold more "
            f"than one setting: {sorted(rows['settings'].unique())}."
        )
    return rows


def check_finite(rows: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    """Refuse drawn rows whose ``columns`` are not all finite.

    Raises
    ------
    ValueError
        Naming the table ``name``, the columns and the number of such rows.
    """
    bad = ~np.isfinite(rows[list(columns)].to_numpy(dtype=float)).all(axis=1)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} drawn rows of {name!r} have a value of "
            f"{list(columns)} that is not finite."
        )


def check_drawn_summary(
    rows: pd.DataFrame, n_drawn: int, name: str, drawn_from: str
) -> None:
    """Refuse the drawn rows of a summary over the animals that are not over
    every animal drawn beside them, or not finite.

    Parameters
    ----------
    rows : pd.DataFrame
        The summary's drawn rows: ``estimate``, ``low``, ``high``,
        ``n_animals`` and ``n_units_without_value``.
    n_drawn : int
        The number of animals whose fits are drawn beside the summary.
    name, drawn_from : str
        The summary table and the table of the animals' fits, for the message.

    Raises
    ------
    ValueError
        If a row has units without a value, its ``n_animals`` is not
        ``n_drawn``, or its estimate or a bound of its band or interval is not
        finite.
    """
    require_columns(
        rows,
        ["estimate", "low", "high", "n_animals", "n_units_without_value"],
        f"The summary table {name!r}",
    )
    without = int(rows["n_units_without_value"].max())
    if without > 0:
        raise ValueError(
            f"The drawn rows of {name!r} have up to {without} units without a "
            "value: the summary is not over every unit."
        )
    counts = sorted(set(rows["n_animals"].astype(int)))
    if counts != [n_drawn]:
        raise ValueError(
            f"The animals drawn from {drawn_from!r} ({n_drawn} animals) are not "
            f"those the summary {name!r} is over ({counts} animals)."
        )
    check_finite(rows, ["estimate", "low", "high"], name)


def rate_ratio(log_ratio: np.ndarray | pd.Series) -> np.ndarray:
    """A stored log rate ratio (or log odds ratio) as the ratio itself."""
    return np.exp(np.asarray(log_ratio, dtype=float))


def draw_curve(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    name: str,
    point: str,
    kind: str,
    color: str,
    model: str = JOINT,
    ls: str = "-",
    **where: object,
) -> None:
    """One kind's curve as a rate ratio: each animal's fit, the curve over the
    animals and its band (:func:`draw_band`), the lines in the style ``ls``.

    Parameters
    ----------
    ax : Axes
    tables : Mapping[str, pd.DataFrame]
        Holding ``name`` (each unit's curve) and ``over_animals(name)``.
    name : str
        The curve table, such as ``"clock_curves"``.
    point : str
        Its point column, such as ``"point"`` or ``"lag_s"``.
    kind, color : str
    model : str, optional
    **where
        Further columns to select on, such as ``term`` or ``past_kind``.

    Raises
    ------
    ValueError
        If an animal's estimate, or the summary's estimate or band, is not
        finite, a summary row has units without a value, or the number of
        animals drawn is not the summary's ``n_animals``
        (:func:`check_drawn_summary`).

    Notes
    -----
    The artists carry ``gid`` ``"<kind>|<animal>"`` (each animal's line),
    ``"<kind>|band"`` and ``"<kind>|over animals"``.
    """
    units = select(tables[name], kind, model, fit_by=BY_ANIMAL, **where)
    over = select(tables[over_animals(name)], kind, model, **where).sort_values(point)
    _draw_units_and_summary(ax, units, over, name, point, kind, color, ls)


def _draw_units_and_summary(
    ax: Axes,
    units: pd.DataFrame,
    over: pd.DataFrame,
    name: str,
    point: str,
    label: str,
    color: str,
    ls: str = "-",
) -> None:
    """Each animal's curve, the summary over the animals (sorted by
    ``point``) and its band, as rate ratios, after checking them
    (:func:`draw_curve`, :func:`draw_difference_curve`); the artists' ``gid``
    start with ``label``."""
    check_finite(units, ["estimate"], name)
    check_drawn_summary(over, units["animal"].nunique(), over_animals(name), name)
    for animal, rows in units.groupby("animal"):
        rows = rows.sort_values(point)
        ax.plot(
            rows[point],
            rate_ratio(rows["estimate"]),
            color=color,
            lw=ANIMAL_LW,
            alpha=ANIMAL_ALPHA,
            ls=ls,
            gid=f"{label}|{animal}",
        )
    draw_band(
        ax, over[point], rate_ratio(over["low"]), rate_ratio(over["high"]), color,
        f"{label}|band",
    )  # fmt: skip
    ax.plot(
        over[point],
        rate_ratio(over["estimate"]),
        color=color,
        lw=MEAN_LW,
        ls=ls,
        gid=f"{label}|over animals",
    )


def has_difference(tables: Mapping[str, pd.DataFrame], name: str) -> bool:
    """Whether the summary over the animals of the curve table ``name`` holds
    the curve of SWR minus No SWR (``series_readings.curve_over_animals``; a
    run summarized before it existed has none)."""
    return (tables[over_animals(name)]["kind"] == DIFFERENCE).any()


def draw_difference_curve(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    name: str,
    point: str,
    model: str = JOINT,
    **where: object,
) -> None:
    """The curve of SWR over No SWR as a ratio, in the color of the dots'
    SWR-over-No-SWR group (:data:`VALUE_GROUPS`): each animal's SWR curve
    less its No SWR curve (the units' stored curves, ``exp`` of the
    difference), and the stored summary over the animals of that difference
    (``kind`` ``"SWR minus No SWR"``) with its simultaneous band.

    Raises
    ------
    ValueError
        As :func:`draw_curve`: a curve or a summary row is not finite, or the
        animals drawn are not the summary's ``n_animals``.

    Notes
    -----
    The artists carry ``gid`` ``"<difference>|<animal>"``,
    ``"<difference>|band"`` and ``"<difference>|over animals"``.
    """
    color = VALUE_GROUPS[2][1]
    swr, no_swr = (
        select(tables[name], kind, model, fit_by=BY_ANIMAL, **where).set_index(
            ["animal", point]
        )["estimate"]
        for kind in ("SWR", "No SWR")
    )
    units = (swr - no_swr).dropna().rename("estimate").reset_index()
    over = select(tables[over_animals(name)], DIFFERENCE, model, **where)
    over = over.sort_values(point)
    _draw_units_and_summary(ax, units, over, name, point, DIFFERENCE, color)


def draw_both_kinds(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    name: str,
    point: str,
    model: str = JOINT,
    **where: object,
) -> None:
    """:func:`draw_curve` for No SWR, then SWR events, in their colors."""
    for kind, color in KINDS.items():
        draw_curve(ax, tables, name, point, kind, color, model, **where)


def animal_values(
    values: pd.DataFrame, estimand: str, scale: str, model: str, tested: str
) -> pd.Series:
    """Each animal fit's value of one coefficient (log scale), by animal
    (sorted): of a kind, its estimate; of ``DIFFERENCE``, the SWR estimate
    less the No SWR estimate of each animal with both, as
    ``visit_rate_statistics.summarize_estimands`` forms the difference that
    its summary is over.

    Raises
    ------
    ValueError
        If an animal's value is not finite.
    """
    if tested != DIFFERENCE:
        rows = select(
            values, tested, model, fit_by=BY_ANIMAL, estimand_id=estimand, scale=scale
        )
        check_finite(rows, ["estimate"], "values")
        return rows.set_index("animal")["estimate"].sort_index()
    swr, no_swr = (
        animal_values(values, estimand, scale, model, kind)
        for kind in ("SWR", "No SWR")
    )
    return (swr - no_swr).dropna().sort_index()


def summary_value(
    over: pd.DataFrame, estimand: str, scale: str, tested: str
) -> pd.Series:
    """The value over the animals of one coefficient (log scale): the
    summary's row (``estimate``, ``low``, ``high``, ``n_animals`` and
    ``n_units_without_value`` among its columns).

    Raises
    ------
    ValueError
        If the summary has not exactly one row of the coefficient.
    """
    rows = over[
        (over["estimand_id"] == estimand)
        & (over["scale"] == scale)
        & (over["tested"] == tested)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"{len(rows)} summary rows of {estimand!r} ({scale}, {tested!r}); "
            "expected one."
        )
    return rows.iloc[0]


def draw_values(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    estimand: str,
    scale: str,
    model: str,
) -> None:
    """One coefficient as a rate ratio, in three groups (:data:`VALUE_GROUPS`):
    a dot per animal and, beside them, the summary over the animals with its
    interval in black (``heldout_gain_panels.draw_animal_gain``).

    ``tables`` holds ``"values"`` and ``values_over_animals(model)``. The dots
    carry ``gid`` ``"<tested>|animals"`` and the summary's error bar
    ``"<tested>|over animals"``.

    Raises
    ------
    ValueError
        If an animal's value, or the summary's estimate or interval, is not
        finite, the summary row has units without a value, or the number of
        animals drawn is not the summary's ``n_animals``
        (:func:`check_drawn_summary`).
    """
    name = values_over_animals(model)
    over = tables[name]
    for group, (tested, color, _) in enumerate(VALUE_GROUPS):
        animals = animal_values(tables["values"], estimand, scale, model, tested)
        summary = summary_value(over, estimand, scale, tested)
        check_drawn_summary(summary.to_frame().T, len(animals), name, "values")
        _draw_mark(
            ax, group, rate_ratio(animals), list(animals.index),
            *(float(rate_ratio(float(summary[c]))) for c in ("estimate", "low", "high")),
            color, tested,
        )  # fmt: skip
    value_group_ticks(ax)


def value_group_ticks(ax: Axes) -> None:
    """The x axis of a coefficient's three groups (:data:`VALUE_GROUPS`),
    each labeled at its tick, slanted (:func:`draw_values`)."""
    ax.set_xticks(
        range(len(VALUE_GROUPS)),
        [label for *_, label in VALUE_GROUPS],
        rotation=30,
        ha="right",
    )
    ax.set_xlim(-0.5, len(VALUE_GROUPS) - 0.4)


#: Every value cell's axes width (in), so that its three groups (No SWR,
#: SWR and their ratio) are as wide in every figure: Figures 3, 5 and 6 lay
#: their value cells out at this width (their model rows' widths in inches).
VALUE_CELL_WIDTH_IN = 1.1
#: Every value cell's y label, by the family whose model it reads: the
#: quantity, its contrast in the cell's title (the lead, 2026-12-04: one
#: pattern in every figure).
VALUE_YLABELS = {"rate": "Rate ratio\nof events", "content": "Odds ratio\nof content"}


def draw_value_cell(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    estimand: str,
    model: str,
    axis: tuple[float, float, Sequence[float]],
    family: str,
    title: str,
    scale: str = "per_raw_unit",
    ylabel: str | None = None,
) -> None:
    """A value cell, the one way the figures draw one: a coefficient's dots
    per animal and its summary over the animals for No SWR, SWR and their
    ratio (:func:`draw_values`, by default per raw unit; ``scale``), the
    groups unrotated (:func:`two_line_groups`), on the log ratio axis
    ``axis`` (its limits and ticks) with the reference line at 1
    (:func:`ratio_axis`), labeled by the family's quantity
    (:data:`VALUE_YLABELS`) unless ``ylabel`` is given, the contrast in
    ``title``. A figure lays the cell out :data:`VALUE_CELL_WIDTH_IN` wide."""
    draw_values(ax, tables, estimand, scale, model)
    two_line_groups(ax)
    ratio_axis(ax, *axis, ylabel or VALUE_YLABELS[family])
    set_title(ax, title)


def fixed_ticks(axis: Axis, ticks: Sequence[float]) -> None:
    """Major ticks at ``ticks``, labeled ``%g``, and no minor ticks."""
    axis.set_major_locator(mticker.FixedLocator(ticks))
    axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    axis.set_minor_locator(mticker.NullLocator())


def ratio_axis(
    ax: Axes,
    low: float,
    high: float,
    ticks: Sequence[float],
    label: str = "Rate ratio",
) -> None:
    """A log axis of ratios from ``low`` to ``high``, its ticks at ``ticks``
    and no minor ticks (as Figure 3g's log axis), with the reference line at
    1 (dashed, in the reference gray, as ``heldout_gain_panels.draw_zero_line``
    draws zero), and a mark at the axis' edge where a mean curve already drawn
    leaves it (:func:`mark_off_axis`). Call it after the curves are drawn and
    the x axis is set."""
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    fixed_ticks(ax.yaxis, ticks)
    ax.axhline(1, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)
    ax.set_ylabel(label)
    mark_off_axis(ax)


def _mean_lines(ax: Axes) -> list[Line2D]:
    """The mean curves drawn in ``ax`` (:data:`MEAN_CURVES`)."""
    return [line for line in ax.lines if (line.get_gid() or "").endswith(MEAN_CURVES)]


def _in_x_range(ax: Axes, line: Line2D) -> tuple[np.ndarray, np.ndarray]:
    """A line's points within the axes' x limits: ``(x, y)``."""
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    x_low, x_high = sorted(ax.get_xlim())
    keep = (x >= x_low) & (x <= x_high)
    return x[keep], y[keep]


def decade_ratio_axis(
    ax: Axes, floor: float | None = None, label: str = "Rate ratio"
) -> tuple[float, float]:
    """A log axis of ratios (:func:`ratio_axis`) from the decade at or below
    the lowest point of the panel's mean curves (:data:`MEAN_CURVES`, within
    the x limits) to the decade at or above the highest, but not below
    ``floor``; ticks at the decades (every other, keeping 1, beyond
    :data:`MAX_DECADES`). A mean curve below ``floor`` is marked at the axis'
    edge. Call it after the curves are drawn and the x axis is set.

    Returns
    -------
    low, high : float
        The axis' limits.

    Raises
    ------
    ValueError
        If the panel has no mean curve with a positive point.
    """
    y = np.concatenate([_in_x_range(ax, line)[1] for line in _mean_lines(ax)] or [[]])
    y = y[np.isfinite(y) & (y > 0)]
    if y.size == 0:
        raise ValueError("The panel has no mean curve to set a decade axis from.")
    low_exp = int(np.floor(np.log10(y.min())))
    high_exp = max(int(np.ceil(np.log10(y.max()))), low_exp + 1)
    if floor is not None:
        low_exp = max(low_exp, int(np.round(np.log10(floor))))
    exponents = np.arange(low_exp, high_exp + 1)
    if exponents.size > MAX_DECADES:
        exponents = exponents[exponents % 2 == 0]
    low, high = float(10.0**low_exp), float(10.0**high_exp)
    ratio_axis(ax, low, high, [float(10.0**e) for e in exponents], label)
    return low, high


def _mark_excursions(
    ax: Axes,
    lines: Sequence[Line2D],
    size: float,
    alpha: float | None,
    name: Callable[[Line2D], str],
    below: bool = True,
) -> list[Line2D]:
    """For each stretch of each of ``lines`` below (above) the y axis of
    ``ax`` within its x limits, a triangle pointing down (up) on the axis'
    edge at the stretch's lowest (highest) point, in the line's color, of
    marker size ``size`` and opacity ``alpha``, not clipped; ``gid``
    ``"<name(line)>|off axis"``. On a log axis a value of 0 or less is not
    drawn, and not marked. Without ``below``, only the stretches above the
    axis are marked."""
    y_low, y_high = sorted(ax.get_ylim())
    marks = []
    for line in lines:
        x, y = _in_x_range(ax, line)
        if ax.get_yscale() == "log":
            # a value of 0 or less is not drawn on a log axis: not an excursion
            y = np.where(y > 0, y, np.nan)
        sides = [(y_high, y > y_high, "^", np.argmax)]
        if below:
            sides.insert(0, (y_low, y < y_low, "v", np.argmin))
        for edge, outside, marker, extreme in sides:
            starts = np.flatnonzero(np.diff(np.r_[0, outside.astype(int)]) == 1)
            ends = np.flatnonzero(np.diff(np.r_[outside.astype(int), 0]) == -1) + 1
            for start, end in zip(starts, ends, strict=True):
                at = start + int(extreme(y[start:end]))
                (mark,) = ax.plot(
                    [x[at]], [edge], ls="none", marker=marker, ms=size, mew=0,
                    color=line.get_color(), alpha=alpha, clip_on=False, zorder=4,
                    gid=f"{name(line)}|off axis",
                )  # fmt: skip
                marks.append(mark)
    return marks


def mark_off_axis(ax: Axes) -> list[Line2D]:
    """Mark where a mean curve of ``ax`` (:data:`MEAN_CURVES`) leaves its y
    axis within its x limits: for each stretch of the curve below (above) the
    axis, a triangle pointing down (up) on the axis' edge, at the stretch's
    lowest (highest) point, in the curve's color and not clipped. A band or
    an animal's line is not marked (:func:`mark_lines_off_axis` marks an
    observed panel's animals' lines).

    Returns
    -------
    list[Line2D]
        The marks, ``gid`` ``"<kind>|off axis"``.
    """
    return _mark_excursions(
        ax,
        _mean_lines(ax),
        OFF_AXIS_MARKER_SIZE,
        None,
        lambda line: line.get_gid().split("|")[0],
    )


#: The marker size of an animal's line where it leaves an observed panel's
#: axis (:func:`mark_lines_off_axis`): smaller than a mean curve's.
ANIMAL_OFF_AXIS_MARKER_SIZE = 2.2


def observed_means(ax: Axes) -> list[Line2D]:
    """An observed panel's mean lines over the animals (``gid`` ending in
    ``"|mean"``)."""
    return [line for line in ax.lines if (line.get_gid() or "").endswith("|mean")]


def animal_lines(ax: Axes) -> list[Line2D]:
    """An observed panel's thin lines, one per animal (drawn with
    :data:`ANIMAL_LW` and :data:`ANIMAL_ALPHA`)."""
    return [
        line
        for line in ax.lines
        if line.get_linewidth() == ANIMAL_LW and line.get_alpha() == ANIMAL_ALPHA
    ]


def mark_lines_off_axis(ax: Axes) -> list[Line2D]:
    """Mark where an animal's line of an observed panel (:func:`animal_lines`)
    rises above the y axis within its x limits: one small triangle per
    excursion on the axis' top edge, in the line's color and opacity (the
    line itself is clipped by the axis). The axis' lower end is 0, or a log
    axis' fixed floor below which a line was cut before
    (:func:`observed_axis`), and is not marked. Call it after both axes'
    limits are set.

    Returns
    -------
    list[Line2D]
        The marks, ``gid`` ``"<line's gid>|off axis"``.
    """
    return _mark_excursions(
        ax,
        animal_lines(ax),
        ANIMAL_OFF_AXIS_MARKER_SIZE,
        ANIMAL_ALPHA,
        Line2D.get_gid,
        below=False,
    )


def observed_axis(
    cells: Sequence[Axes], headroom: float, low: float = 0.0, at_least: float = 0.0
) -> tuple[float, float]:
    """One y axis for the observed panel's ``cells`` (the lead, 2026-12-03:
    "set the y axis to the range of the mean lines"): from ``low`` (0, or a
    log axis' floor) to ``headroom`` times the largest value of the mean
    lines (:func:`observed_means`) within each cell's x limits, or to
    ``at_least`` when that is higher; an animal's
    line that leaves it is marked where it does (:func:`mark_lines_off_axis`).
    Call it after the lines are drawn and the x limits are set.

    Returns
    -------
    low, high : float
        The axis' limits.

    Raises
    ------
    ValueError
        If no cell has a finite mean value.
    """
    values = [
        y
        for ax in cells
        for line in observed_means(ax)
        for y in _in_x_range(ax, line)[1]
        if np.isfinite(y)
    ]
    if not values:
        raise ValueError("The observed panel has no mean value to set its axis from.")
    high = max(headroom * max(values), at_least)
    for ax in cells:
        ax.set_ylim(low, high)
    for ax in cells:
        mark_lines_off_axis(ax)
    return low, high


#: The two visit clocks' axes: name -> (the axis' end (s), the label, the
#: tick step (s)). Linear, from the arrival, or counting down to the final
#: poke-out (the lead, 2026-12-02: a log time axis is not intuitive for
#: readers), for the observed panels and the model curves alike: 0 to 8 s
#: after arrival (past 8 s an animal has a few SWR events per cell or none;
#: the observed cells, ``series_form.OBSERVED_CELLS``, run to 10 s) and 3 s
#: to 0 before leaving (the model's leaving curve ends near 2.8 s; the
#: observed cells run to 5 s).
#: Every cell drawn on a visit clock is labeled with its clock's words, on
#: two lines (:data:`CLOCK_LABELS`; the lead, 2026-12-04: one wording in
#: every figure).
CLOCK_LABELS = {"arrival": "Since\narrival (s)", "leaving": "Until\nleaving (s)"}
VISIT_AXES: dict[str, tuple[float, str, float]] = {
    "arrival": (DRAWN_CLOCK_ENDS_S["arrival"], CLOCK_LABELS["arrival"], 2.0),
    "leaving": (DRAWN_CLOCK_ENDS_S["leaving"], CLOCK_LABELS["leaving"], 1.0),
}


def summaries_record(
    folder: Path, names: Sequence[str], require_provenance: bool = False
) -> dict:
    """Each summary table's sha256 (``<folder>/summaries/<name>.parquet``),
    and the commit its summary step ran at where it has a provenance sidecar
    (None where it has none: tables made outside a run's stages).

    Raises
    ------
    FileNotFoundError
        If ``require_provenance`` and a table has no sidecar: a run's own
        summary table is written by a stage, with one.
    """
    out = {}
    for name in names:
        path = Path(folder) / "summaries" / f"{name}.parquet"
        sidecar = fit_provenance_path(path)
        out[name] = {
            "sha256": sha256_file(path),
            "git_hash": json.loads(sidecar.read_text())["git_hash"]
            if require_provenance or sidecar.exists()
            else None,
        }
    return out


def rates_record(rates_dir: Path | None, run_dir: Path, names: Sequence[str]) -> dict:
    """What a figure read of a ``rates`` stage: its folder (``rates_dir``
    as given, or the run folder's name where it is None: the run's own
    stage) and its tables (:func:`summaries_record`)."""
    folder = rates_dir or run_dir
    return {
        "folder": str(rates_dir) if rates_dir else Path(run_dir).name,
        "tables": summaries_record(folder, names),
    }


#: The groups of a coefficient panel (``rate_series_panels.VALUE_GROUPS``)
#: unrotated, on two or three lines; the ratio is the kind difference of
#: the model, SWR over No SWR (each animal's SWR value less its No SWR value
#: on the log scale; the lead, 2026-12-04: the division sign was hard to
#: read).
GROUP_LABELS = ("No\nSWR", "SWR", "Ratio,\nSWR to\nNo SWR")


def two_line_groups(ax: Axes) -> None:
    """The group labels of a ``draw_values`` panel unrotated, on two lines
    (:data:`GROUP_LABELS`), so that they cost less height."""
    ax.set_xticks(
        ax.get_xticks(), GROUP_LABELS, rotation=0, ha="center", fontsize=SMALL_SIZE
    )


def visit_time_axis(ax: Axes, axis: str) -> None:
    """A linear visit clock axis (:data:`VISIT_AXES`): the time since
    arrival from 0, or the time until leaving counting down to 0 at the
    right (the poke-out)."""
    end, label, step = VISIT_AXES[axis]
    linear_axis(ax, end, step, label, invert=axis == "leaving")


def linear_axis(
    ax: Axes, end: float, step: float, label: str, invert: bool = False
) -> None:
    """A linear x axis from 0 to ``end``, a tick every ``step``, no minor
    ticks; ``invert`` puts 0 at the right (a clock counting down)."""
    ax.set_xscale("linear")
    ax.set_xlim((end, 0) if invert else (0, end))
    fixed_ticks(ax.xaxis, np.arange(0, end + 1e-9, step))
    ax.set_xlabel(label)


def not_in_run(ax: Axes, what: str | None = None) -> None:
    """The note of a panel or cell whose model or table the run does not
    hold, above its reference line (``gid`` ``"not in this run"``), with
    ``what`` it lacks in parentheses when given."""
    text = "Not in\nthis run" if what is None else f"Not in this run\n({what})"
    ax.text(
        0.5, 0.8, text, transform=ax.transAxes, ha="center", va="center",
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR, gid="not in this run",
    )  # fmt: skip


def share_left_y_axis(ax: Axes, hide_spine: bool = False) -> None:
    """A cell on the y axis of the cell at its left: no tick labels or y
    label of its own; with ``hide_spine``, no left spine or ticks either (a
    cell joined to the one at its left)."""
    if hide_spine:
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False, labelleft=False)
    else:
        ax.tick_params(labelleft=False)
    ax.set_ylabel("")


def set_title(ax: Axes, title: str) -> None:
    """A panel's title, as Figure 2's: the small size, 3 pt above the axes."""
    ax.set_title(title, fontsize=SMALL_SIZE, pad=3)


def name_kinds(ax: Axes, names: Mapping[str, str], x: float, top: float) -> None:
    """Each kind's ``names[kind]`` in its color, in ``names``' order, one
    under the other from ``top`` down, at ``x`` (axes fractions, left aligned), as
    ``heldout_gain_panels.name_groups`` names the groups."""
    for k, (kind, name) in enumerate(names.items()):
        ax.text(
            x,
            top - 0.1 * k,
            name,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=SMALL_SIZE,
            color=readable_text_color(KINDS[kind]),
        )


def events_in_table(events: pd.DataFrame) -> dict[str, int]:
    """Each kind's number of events in an event table (its rows, split by
    ``is_swr``), by the kind's name in :data:`KINDS`."""
    return {
        name: int((events["is_swr"] == is_swr).sum())
        for is_swr, (name, _) in EVENT_KINDS.items()
    }


def events_by_kind(plain_rates: pd.DataFrame) -> dict[str, int]:
    """Each kind's number of events in the series' rows: the events of its
    animal units summed (``plain_rates``, whose rows are the series')."""
    animals = plain_rates[plain_rates["fit_by"] == BY_ANIMAL]
    return {
        kind: int(animals.loc[animals["kind"] == kind, "events"].sum())
        for kind in KINDS
    }


#: The gap (pt) between the top of everything a figure draws under the kinds'
#: legend (its first row's titles and letters) and the legend's bottom: the
#: same in every figure (:func:`draw_kind_legend`).
KIND_LEGEND_GAP_PT = 6.0


def draw_kind_legend(
    fig: Figure, events: Mapping[str, int], colors: Mapping[str, str] | None = None
) -> Legend:
    """The kinds, No SWR then SWR, named once in one strip at the top of the
    figure with each kind's number of events (``"No SWR (n = 37,735
    events)"``), centered, its bottom :data:`KIND_LEGEND_GAP_PT` above the
    highest point the figure draws (its first row's titles and letters, a
    key above them), the same distance in every figure. The numbers are the
    caller's: each figure counts the events of the source its panels read
    (the event table, or a run's stored table). Call it last, after the
    letters are placed. Returns the legend.

    Parameters
    ----------
    fig : Figure
    events : Mapping[str, int]
        Each kind's number of events, by its name in :data:`KINDS`.
    colors : Mapping[str, str], optional
        The entries and their colors, in the order drawn, for a figure with
        other entries than the two kinds (Figure 7's SWRs without a non-local
        event); by default :data:`KINDS`.

    Raises
    ------
    ValueError
        If the figure has no room above its panels for the legend.
    """
    fig.draw_without_rendering()
    to_figure = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    boxes += [t.get_window_extent(renderer) for t in fig.texts if t.get_text()]
    boxes += [legend.get_window_extent(renderer) for legend in fig.legends]
    top = max(box.transformed(to_figure).y1 for box in boxes if box is not None)
    colors = KINDS if colors is None else colors
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors.values()]
    labels = [f"{kind} (n = {events[kind]:,} events)" for kind in colors]
    legend = fig.legend(
        handles, labels, frameon=False, loc="lower center",
        bbox_to_anchor=(0.5, top + KIND_LEGEND_GAP_PT / 72 / fig.get_figheight()),
        ncol=len(colors), handlelength=0.8, columnspacing=1.5, borderpad=0,
        borderaxespad=0,
    )  # fmt: skip
    fig.draw_without_rendering()
    if legend.get_window_extent(renderer).transformed(to_figure).y1 > 1:
        raise ValueError(
            "The figure has no room above its panels for the kinds' legend."
        )
    return legend


def grid_figure(
    layout: Sequence[Sequence[str | None]],
    above: float = 0.0,
    axes_height: float = AXES_HEIGHT,
    row_gap: float = ROW_GAP,
    column_gaps: Mapping[int, float] | None = None,
    joined: Sequence[Sequence[str]] = (),
    cell_widths: Mapping[int, Sequence[float]] | None = None,
    row_gaps: Mapping[int, float] | None = None,
    pair_gaps: Mapping[tuple[str, str], float] | None = None,
    top: float = TOP,
    row_heights: Mapping[int, float] | None = None,
) -> tuple[Figure, dict[str, Axes]]:
    """A figure of ``layout``'s rows, each row's panels side by side at one
    width, one axes per panel.

    Parameters
    ----------
    layout : sequence of sequence of str or None
        Each row's panels left to right, by name; None is an empty cell, so
        that a row of fewer panels keeps the other rows' panel width.
    above : float, optional
        Room (in) added above the rows, for panels a figure places itself.
    axes_height : float, optional
        Each row's axes height (in).
    row_gap : float, optional
        The gap between rows (in).
    column_gaps : mapping of int to float, optional
        A row's gap between its panels (a share of a panel's width), by the
        row's index; :data:`COLUMN_GAP` for the others.
    joined : sequence of sequence of str, optional
        The cells that make one lettered panel (as ``letter_panels``
        takes them): neighbors of one group sit :data:`JOINED_GAP` apart,
        the row's gap separating the panels.
    cell_widths : mapping of int to sequence of float, optional
        A row's cells' relative widths, by the row's index (1 each by
        default); the gaps stay shares of the mean cell width.
    row_gaps : mapping of int to float, optional
        The gap (in) after a row, by the row's index, in place of
        ``row_gap`` (a row whose titles rise above its axes needs more).
    pair_gaps : mapping of (str, str) to float, optional
        The gap between two neighboring cells, by their names (a share of a
        cell's width), in place of the row's or the joined gap.
    top : float, optional
        The room (in) above the rows (and ``above``): the kinds' strip,
        titles and letters; :data:`TOP` by default.
    row_heights : mapping of int to float, optional
        A row's axes height (in), by the row's index, in place of
        ``axes_height``.

    Returns
    -------
    fig : Figure
    axes : dict[str, Axes]
        Each panel's axes, added to the figure in the layout's order.
    """
    n_rows = len(layout)
    gaps = [(row_gaps or {}).get(r, row_gap) for r in range(n_rows - 1)]
    heights = [(row_heights or {}).get(r, axes_height) for r in range(n_rows)]
    height = above + top + sum(heights) + sum(gaps) + BOTTOM
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
    # the rows and, between them, spacer rows of each gap's height
    ratios = [heights[0]]
    for gap, row_height in zip(gaps, heights[1:], strict=True):
        ratios += [gap, row_height]
    grid = fig.add_gridspec(
        len(ratios),
        1,
        left=LEFT,
        right=RIGHT,
        top=1 - (above + top) / height,
        bottom=BOTTOM / height,
        hspace=0,
        height_ratios=ratios,
    )
    group = {name: k for k, names in enumerate(joined) for name in names}
    axes = {}
    for r, row in enumerate(layout):
        gap = (column_gaps or {}).get(r, COLUMN_GAP)
        widths = list((cell_widths or {}).get(r, [1.0] * len(row)))
        named = any(
            (a, b) in (pair_gaps or {}) for a, b in zip(row[:-1], row[1:], strict=True)
        )
        if (
            not any(panel in group for panel in row)
            and r not in (cell_widths or {})
            and not named
        ):
            cells = grid[2 * r].subgridspec(1, len(row), wspace=gap)
            places = list(range(len(row)))
        else:
            # each cell a column, a spacer column between neighbors
            spacers = [
                (pair_gaps or {}).get(
                    (left, right),
                    JOINED_GAP
                    if left in group and group[left] == group.get(right)
                    else gap,
                )
                for left, right in zip(row[:-1], row[1:], strict=True)
            ]
            ratios = [widths[0]]
            for spacer, width in zip(spacers, widths[1:], strict=True):
                ratios += [spacer, width]
            cells = grid[2 * r].subgridspec(
                1, len(ratios), wspace=0, width_ratios=ratios
            )
            places = [2 * c for c in range(len(row))]
        for c, panel in enumerate(row):
            if panel is not None:
                axes[panel] = fig.add_subplot(cells[places[c]])
    return fig, axes


def _panels(layout: Sequence[Sequence[str | None]]) -> list[str]:
    """The panels of ``layout`` in reading order, its empty cells left out."""
    return [panel for row in layout for panel in row if panel is not None]


def letter_panels(
    fig: Figure,
    axes: Mapping[str, Axes],
    layout: Sequence[Sequence[str | None]],
    first: Sequence[Sequence[Axes]] = (),
    joined: Sequence[Sequence[str]] = (),
    start: str = "a",
) -> dict[str, list[Axes]]:
    """Letter the panels of ``layout`` in reading order, the letters of a row
    at one height and of the panels that share a left edge at one left edge
    (``place_letters``), and check that no text or panel runs into another
    (``check_placement``). The panels ``first`` (each its axes), placed by the
    figure above the layout's rows, take the first letters, in one row. Each
    group of ``joined`` (cells of one row, side by side) is one panel: one
    letter, at its first cell's left edge. The letters begin at ``start`` (a
    figure's second page continues the first's).

    Returns
    -------
    dict[str, list[Axes]]
        Each letter's axes.
    """
    lead = {name: group[0] for group in joined for name in group}
    order = [panel for panel in _panels(layout) if lead.get(panel, panel) == panel]
    n_first = len(first)
    letters = {panel: chr(ord(start) + n_first + k) for k, panel in enumerate(order)}
    letters |= {name: letters[first_cell] for name, first_cell in lead.items()}
    rows = [
        "".join(dict.fromkeys(letters[panel] for panel in row if panel))
        for row in layout
    ]
    columns: dict[float, str] = {}
    for panel in order:
        left = round(axes[panel].get_position().x0, 6)
        columns[left] = columns.get(left, "") + letters[panel]
    panels = {chr(ord(start) + k): list(group) for k, group in enumerate(first)}
    if n_first:
        rows.insert(0, "".join(panels))
    for panel in _panels(layout):
        panels.setdefault(letters[panel], []).append(axes[panel])
    fig.draw_without_rendering()
    place_letters(fig, panels, rows, list(columns.values()))
    check_placement(fig, panels)
    return panels


def cell_axes(fig: Figure, layout: Sequence[Sequence[str | None]], panel: str) -> Axes:
    """The axes of a panel of a figure :func:`grid_figure` made of ``layout``."""
    return fig.axes[_panels(layout).index(panel)]


#: The event counts' column prefix of each kind on the kind model's rows of
#: the reward effect curves (``event_kind_model``: a row there is an event).
EVENT_COUNTS = {"No SWR": "no_swr_events", "SWR": "swr_events"}

#: The reward states of the counts on each side of the reward effect: the
#: rows with ``rew`` 1 (a rewarded visit from its pump onset on) and those with
#: ``rew`` 0 (a visit with no reward, and a rewarded visit before its pump
#: onset) (``visit_rate.STATES``).
REWARDED_STATES = ("rewarded_after_pump",)
UNREWARDED_STATES = ("omission", "rewarded_before_pump")

#: Where the support bars sit: each kind's distance below the x axis (pt), No
#: SWR nearer the axis, and their width (pt); the x tick labels' pad (pt) that
#: clears them.
SUPPORT_OFFSET_PT = {"No SWR": 4.0, "SWR": 6.0}
SUPPORT_LW = 1.5
SUPPORT_TICK_PAD = 7.5


def supported_points(
    table: pd.DataFrame,
    point: str,
    kind: str,
    animals: Iterable[str],
    model: str = JOINT,
) -> np.ndarray:
    """The points of a reward effect curve where every animal has at least one
    event of ``kind`` with reward and one without.

    The counts are those of the point's cell in the kind model's animal fits
    (``KIND_MODEL``: only its rows count events), ``<prefix>_<state>`` with
    the prefix of :data:`EVENT_COUNTS`: with reward, the rows of
    :data:`REWARDED_STATES`; without, the sum over :data:`UNREWARDED_STATES`.
    A display of stored counts, not a statistic.

    Parameters
    ----------
    table : pd.DataFrame
        The reward effect curves (``reward_effect_curves``).
    point : str
        Its point column.
    kind : str
        ``"SWR"`` or ``"No SWR"``.
    animals : iterable of str
        The animals whose curves are drawn.
    model : str, optional

    Returns
    -------
    np.ndarray
        The supported points, sorted.

    Raises
    ------
    ValueError
        If the counts are not of exactly the animals drawn, or a count is not
        finite.
    """
    rows = select(table, KIND_MODEL, model, fit_by=BY_ANIMAL)
    drawn, counted = set(animals), set(rows["animal"])
    if drawn != counted:
        raise ValueError(
            f"The event counts of the reward effect are of the animals "
            f"{sorted(counted)}, the curves of {sorted(drawn)}: the counts lack "
            f"{sorted(drawn - counted)}."
        )
    prefix = EVENT_COUNTS[kind]
    columns = [f"{prefix}_{s}" for s in REWARDED_STATES + UNREWARDED_STATES]
    require_columns(rows, columns, "The reward effect curves")
    check_finite(rows, columns, "reward_effect_curves counts")
    with_reward = rows[[f"{prefix}_{s}" for s in REWARDED_STATES]].sum(axis=1)
    without = rows[[f"{prefix}_{s}" for s in UNREWARDED_STATES]].sum(axis=1)
    both = (with_reward > 0) & (without > 0)
    every_animal = both.groupby(rows[point]).all()
    return np.sort(every_animal.index[every_animal.to_numpy()].to_numpy(dtype=float))


def _runs(points: np.ndarray, grid: np.ndarray, ax: Axes) -> list[tuple[float, float]]:
    """The stretches of the x axis that the supported ``points`` of ``grid``
    cover: each point reaches halfway to its neighbors on the axis' scale (the
    grid's ends half a step out), and neighbors that are both supported join."""
    scale = ax.xaxis.get_transform()
    u = scale.transform(grid.reshape(-1, 1)).ravel()
    mid = (u[1:] + u[:-1]) / 2
    edges = np.r_[u[0] - (mid[0] - u[0]), mid, u[-1] + (u[-1] - mid[-1])]
    edges = scale.inverted().transform(edges.reshape(-1, 1)).ravel()
    on = np.isin(grid, points)
    starts = np.flatnonzero(np.diff(np.r_[0, on.astype(int)]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[on.astype(int), 0]) == -1) + 1
    return [(edges[a], edges[b]) for a, b in zip(starts, ends, strict=True)]


def mark_support(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    name: str,
    point: str,
    model: str = JOINT,
) -> list[Line2D]:
    """Mark under the x axis, for each kind, where its reward effect curve
    rests on events of that kind with and without reward in every animal
    (:func:`supported_points`): a thin bar in the kind's color, No SWR nearer
    the axis, along the stretches those points cover (:func:`_runs`). Outside
    the bars the curve is drawn all the same: there it rests on the other
    animals, on the rows' time course and on the penalty. Call it after the
    curves are drawn and the x axis is set.

    Returns
    -------
    list[Line2D]
        The bars, ``gid`` ``"<kind>|support"``, not clipped.
    """
    table = tables[name]
    bars = []
    for kind, color in KINDS.items():
        animals = select(table, kind, model, fit_by=BY_ANIMAL)["animal"].unique()
        grid = np.sort(
            select(table, KIND_MODEL, model, fit_by=BY_ANIMAL)[point].unique()
        )
        points = supported_points(table, point, kind, animals, model)
        below = mtransforms.ScaledTranslation(
            0, -SUPPORT_OFFSET_PT[kind] / 72, ax.figure.dpi_scale_trans
        )
        where = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        left, right = sorted(ax.get_xlim())
        for low, high in _runs(points, grid, ax):
            # the bars are not clipped: cut to the axis' limits by hand
            low, high = max(low, left), min(high, right)
            if low >= high:
                continue
            (bar,) = ax.plot(
                [low, high],
                [0, 0],
                color=color,
                lw=SUPPORT_LW,
                solid_capstyle="butt",
                transform=where + below,
                clip_on=False,
                gid=f"{kind}|support",
            )
            bars.append(bar)
    ax.tick_params(axis="x", pad=SUPPORT_TICK_PAD)
    return bars


#: Where each kind's wells start on the x axis: the kinds side by side, No
#: SWR's wells at 0 to 5 and SWR's at 6.5 to 11.5.
WELL_GROUP_X = {"No SWR": 0.0, "SWR": 6.5}
WELL_MARKER_SIZE = 2.0


def draw_wells(
    ax: Axes, tables: Mapping[str, pd.DataFrame], model: str = JOINT
) -> None:
    """Each animal's well levels as rate ratios against the mean of its wells
    (``exp`` of ``well_level_<well>``, per raw unit, ``WELL_LEVEL_ESTIMANDS``):
    a thin line with a marker per well, for each kind in its color, the kinds
    side by side (:data:`WELL_GROUP_X`) and named above their wells. No
    summary over the animals: the docs do not establish that a well number is
    the same place in every animal's rig (``docs/rate_series.md``, "The
    well").

    ``tables`` holds ``"values"``. The lines carry ``gid`` ``"<kind>|<animal>"``.

    Raises
    ------
    ValueError
        If an animal planned has no level, or a level is missing or not finite.
    """
    values = tables["values"]
    planned = set(",".join(values["animals_planned"].unique()).split(","))
    wells = np.array(sorted(WELL_LEVEL_ESTIMANDS), dtype=float)
    ticks, labels = [], []
    for kind, color in KINDS.items():
        rows = values[
            (values["kind"] == kind)
            & (values["model"] == model)
            & (values["fit_by"] == BY_ANIMAL)
            & (values["scale"] == "per_raw_unit")
            & values["estimand_id"].isin(list(WELL_LEVEL_ESTIMANDS.values()))
        ]
        levels = rows.pivot(index="animal", columns="estimand_id", values="estimate")
        levels = levels.reindex(columns=list(WELL_LEVEL_ESTIMANDS.values()))
        missing = sorted(planned - set(levels.index))
        if missing:
            raise ValueError(
                f"The {kind} well levels of model {model!r} lack the animals {missing}."
            )
        check_finite(levels, list(levels.columns), "values")
        x = wells + WELL_GROUP_X[kind]
        for animal, level in levels.iterrows():
            ax.plot(
                x,
                rate_ratio(level),
                color=color,
                lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA,
                marker="o",
                ms=WELL_MARKER_SIZE,
                mew=0,
                gid=f"{kind}|{animal}",
            )
        ax.text(
            x.mean(),
            0.98,
            kind,
            transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
            ha="center",
            va="top",
            fontsize=SMALL_SIZE,
            color=readable_text_color(color),
        )
        ticks += list(x)
        labels += [f"{w:g}" for w in wells]
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.6, WELL_GROUP_X["SWR"] + wells[-1] + 0.6)
    ax.set_xlabel("Well")


#: The x positions of :func:`draw_term_gains`: a term's first kind at its
#: start, the next kind ``KIND_STEP`` to its right (each kind's mean
#: ``heldout_gain_panels.MEAN_OFFSET`` right of its dots), the next term
#: ``TERM_STEP`` after the start of a term of one reading; a term of two
#: readings takes ``READING_STEP`` more per kind, its second reading that far
#: right of its first.
TERM_STEP, KIND_STEP, READING_STEP = 2.6, 1.0, 0.6
#: The tables of the held-out gains (:func:`heldout_tables`).
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"
#: Every held-out panel's axis (Figures 3h, 5f, 6e, S4i, S4p, S5p; the lead,
#: 2026-12-04: one scale), as ``(linear part, limits, ticks)`` in nats per
#: held-out event: linear within 0.001 of zero (the content gains near zero
#: are not flattened onto the zero line), log beyond; the limits hold every
#: gain and interval of both series (the rate series' lowest is about -0.016,
#: its highest about 0.4); the ticks at the linear range's edges and the
#: decades.
HELDOUT_AXIS = (0.001, (-0.04, 0.5), (-0.01, -0.001, 0, 0.001, 0.01, 0.1))
#: Every held-out panel's y label.
HELDOUT_YLABEL = "Held-out gain\n(nats per event)"
#: Every held-out panel's title, by the family it scores: a rate model
#: predicts the held-out visits' events, a content model the held-out
#: events' content.
HELDOUT_TITLES = {
    "rate": "Prediction of held-out visits",
    "content": "Prediction of held-out events",
}


def heldout_tables(
    scores: pd.DataFrame,
    n_draws: int,
    seed: int,
    terms: Sequence[tuple[str, str]],
) -> dict[str, pd.DataFrame]:
    """The gains of the comparisons of ``terms`` whose two models the scores
    hold, in each animal
    unit (``rate_series_comparison.heldout_gains``) and over the animals
    (``gain_summary``). A comparison of a model the run did not score (a
    variant of the joint model in a run made before 2026-12-03) has no row:
    panel j refuses its term, the supplement's held-out panel draws it
    empty.

    Parameters
    ----------
    scores : pd.DataFrame
        The held-out scores (``rate_series_panels.read_heldout_scores``); the
        day units are left out.
    n_draws, seed : int
        The held-out run's (``run.json``), for ``gain_summary``.
    terms : sequence of (str, str)
        Each term's label and comparison (``rate_series_comparison``'s
        ``HELDOUT_TERMS``, S4p's; ``SUPPLEMENT_HELDOUT_TERMS``, S4i's).

    Returns
    -------
    dict[str, pd.DataFrame]
        :data:`HELDOUT_GAINS` and :data:`HELDOUT_SUMMARY` (with no row when
        no comparison's models are scored).

    Raises
    ------
    ValueError
        If a term's comparison is not one of the series'.
    """
    declared = {c.name: c for c in rsc.COMPARISONS}
    unknown = [name for _, name in terms if name not in declared]
    if unknown:
        raise ValueError(
            f"The figure names comparisons the series does not have: {unknown}"
        )
    animal = scores[scores["fit_by"] == BY_ANIMAL]
    scored = set(animal["model"])
    comparisons = [
        declared[name]
        for _, name in terms
        if {declared[name].model, declared[name].against} <= scored
    ]
    if not comparisons:
        empty = pd.DataFrame(columns=["comparison", "fit_by", "kind"])
        return {HELDOUT_GAINS: empty, HELDOUT_SUMMARY: empty}
    gains = rsc.heldout_gains(animal, comparisons)
    summary = rsc.gain_summary(gains, n_draws=n_draws, seed=seed)
    return {HELDOUT_GAINS: gains, HELDOUT_SUMMARY: summary}


#: The room added after a group of terms (``draw_term_gains``' ``group_ends``).
GROUP_GAP = 1.0


def animal_fits(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of the animal fits (``fit_by`` :data:`BY_ANIMAL`)."""
    return table[table["fit_by"] == BY_ANIMAL]


def planned_animals(table: pd.DataFrame) -> list[str]:
    """The planned animals a table records (its one ``animals_planned``)."""
    (planned,) = table["animals_planned"].unique()
    return sorted(planned.split(","))


def draw_term_gains(
    ax: Axes,
    gains: pd.DataFrame,
    summary: pd.DataFrame,
    terms: Sequence[tuple[str, str | Sequence[tuple[str, bool]]]],
    animals: Sequence[str],
    *,
    group_ends: Sequence[int] = (),
) -> None:
    """The held-out gain of each term, No SWR then SWR: a dot per animal at
    its gain per held-out event in the kind's color and the mean over the
    animals with its interval in black
    (``heldout_gain_panels.draw_animal_gain``), on the held-out axis every
    figure shares (:data:`HELDOUT_AXIS`), labeled :data:`HELDOUT_YLABEL`, the
    terms named under the axis.

    Parameters
    ----------
    ax : Axes
    gains, summary : pd.DataFrame
        The gains (``series_comparison.heldout_gains``) and their summary
        over the animals (``gain_summary``), of either family; only the
        animal fits' rows are drawn (:func:`animal_fits`).
    terms : sequence of (str, str or sequence of (str, bool))
        Each term's label and its comparison, in order; or its comparisons,
        each with whether its dots are open (``hollow``), drawn side by side
        within each kind (at most two); an empty sequence keeps the term's
        place and label with nothing drawn (a reading not stored yet).
    animals : sequence of str
        The run's animals, each of which must have a gain.
    group_ends : sequence of int, optional
        The terms after which a group ends: :data:`GROUP_GAP` more room.

    The dots carry ``gid`` ``"<label>|<kind>|animals"`` and the mean's error
    bar ``"<label>|<kind>|over animals"``; a term of several comparisons puts
    the comparison after the kind (``"<label>|<kind>|<comparison>|animals"``).

    Raises
    ------
    ValueError
        If the gains lack a term's comparison, a kind lacks an animal of the
        run (or has another), a gain is not finite, the summary has not one
        row of a term and kind, it is not over the animals drawn or not
        finite (``check_drawn_summary``), or a value is outside the axis.
    """
    gains, summary = animal_fits(gains), animal_fits(summary)
    animals = sorted(animals)
    linear, limits, ticks = HELDOUT_AXIS
    centers, start, end = [], 0.0, 0.0
    for label, entry in terms:
        readings = [(entry, False)] if isinstance(entry, str) else list(entry)
        if not readings:  # the place and the label of a reading not stored
            end = start + KIND_STEP + MEAN_OFFSET
            centers.append((start + end) / 2)
            start = end + TERM_STEP - KIND_STEP - MEAN_OFFSET
            start += GROUP_GAP * (len(centers) - 1 in group_ends)
            continue
        kind_step = KIND_STEP + READING_STEP * (len(readings) - 1)
        for k, kind in enumerate(KINDS):
            for r, (comparison, hollow) in enumerate(readings):
                tag = kind if isinstance(entry, str) else f"{kind}|{comparison}"
                x = start + k * kind_step + r * READING_STEP
                _draw_term_gain(
                    ax, gains, summary, comparison, kind, animals, x, hollow,
                    f"{label}|{tag}", limits,
                )  # fmt: skip
        end = start + (len(KINDS) - 1) * kind_step
        end += (len(readings) - 1) * READING_STEP + MEAN_OFFSET
        centers.append((start + end) / 2)
        start = end + TERM_STEP - KIND_STEP - MEAN_OFFSET
        start += GROUP_GAP * (len(centers) - 1 in group_ends)
    draw_zero_line(ax)
    ax.set_yscale("symlog", linthresh=linear, linscale=1.0)
    ax.set_ylim(*limits)
    fixed_ticks(ax.yaxis, ticks)
    ax.set_xticks(centers, [_two_lines(label) for label, _ in terms])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, end + 0.6)
    ax.set_ylabel(HELDOUT_YLABEL)


def _draw_term_gain(
    ax: Axes,
    gains: pd.DataFrame,
    summary: pd.DataFrame,
    comparison: str,
    kind: str,
    animals: Sequence[str],
    x: float,
    hollow: bool,
    gid: str,
    limits: tuple[float, float],
) -> None:
    """One comparison's gains of one kind at ``x`` (:func:`draw_term_gains`)."""
    if not (gains["comparison"] == comparison).any():
        raise ValueError(f"The held-out gains have no comparison {comparison!r}.")
    rows = gains[(gains["comparison"] == comparison) & (gains["kind"] == kind)]
    if sorted(rows["animal"]) != list(animals):
        raise ValueError(
            f"The gains of {comparison!r} ({kind}) are of the animals "
            f"{sorted(rows['animal'])}, not the run's {list(animals)}."
        )
    check_finite(rows, ["gain_per_event"], "heldout gains")
    over = summary[(summary["comparison"] == comparison) & (summary["kind"] == kind)]
    if len(over) != 1:
        raise ValueError(
            f"{len(over)} summary rows of {comparison!r} ({kind}); expected one."
        )
    check_drawn_summary(over, len(rows), "heldout gain summary", "gains")
    row = over.iloc[0]
    values = [*rows["gain_per_event"], row["low"], row["high"]]
    if min(values) < limits[0] or max(values) > limits[1]:
        raise ValueError(
            f"A gain of {comparison!r} ({kind}) is outside the axis "
            f"{limits}: {min(values):.3g} to {max(values):.3g}."
        )
    rows = rows.sort_values("animal")
    _draw_mark(
        ax, x, rows["gain_per_event"].to_numpy(dtype=float), list(rows["animal"]),
        float(row["estimate"]), float(row["low"]), float(row["high"]), KINDS[kind],
        gid, hollow,
    )  # fmt: skip


def _draw_mark(
    ax: Axes,
    x: float,
    animals: np.ndarray,
    names: list[str],
    estimate: float,
    low: float,
    high: float,
    color: str,
    gid: str,
    hollow: bool = False,
) -> None:
    """A dot per animal at ``x`` and the summary over the animals with its
    interval beside them (``heldout_gain_panels.draw_animal_gain``), the dots'
    ``gid`` ``"<gid>|animals"`` and the error bar's ``"<gid>|over animals"``
    (:func:`draw_values`, :func:`_draw_term_gain`)."""
    mark = pd.Series(
        {
            "animals": animals,
            "animal_names": names,
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
        }
    )
    n_collections = len(ax.collections)
    draw_animal_gain(ax, x, mark, color, spread=True, hollow=hollow)
    ax.collections[n_collections].set_gid(f"{gid}|animals")
    ax.containers[-1].lines[0].set_gid(f"{gid}|over animals")


def _two_lines(label: str) -> str:
    """A term's label on two lines at its middle space (one word stays on
    one line), so that the labels sit side by side unrotated."""
    words = label.split(" ")
    if len(words) == 1:
        return label
    lengths = [len(" ".join(words[:n])) for n in range(1, len(words))]
    cut = 1 + int(np.argmin([abs(2 * n - len(label)) for n in lengths]))
    return " ".join(words[:cut]) + "\n" + " ".join(words[cut:])


# ---------------------------------------------------------------------------
# The rate series' panels of Figures 3 and 6 and of the supplement S4 (Figure
# 4's until the lead regrouped the figures by subject, 2026-12-04)
# ---------------------------------------------------------------------------

#: The observed rates' tables, of a run's ``rates`` stage (or of the folder a
#: figure's ``--rates-dir`` names).
OBSERVED_TABLES = ("observed_rates", over_animals("observed_rates"))

#: The reward states the observed rate panels draw and their line styles:
#: rewarded solid, unrewarded dashed (``plain_rates.OBSERVED_STATES``).
STATE_STYLES = {"rewarded": "-", "unrewarded": "--"}

#: The room above the highest mean rate drawn, as a share of it.
RATE_HEADROOM = 1.08

#: The dash and width of the drop that the event rule alone gives, as Figure
#: 4b's line of even content.
DROP_DASH, DROP_LW = (0, (4, 2)), 0.6

#: The end (s) of the event history panels' linear time axis: the curves'
#: structure lies within half a second of the past event's end; the stored
#: curves run to 4.5 s, flat past 0.5 s.
HISTORY_END_S = 0.5
#: Their ratio axis and its ticks.
HISTORY_RATIO = (0.3, 9, [0.5, 1, 2, 4, 8])


def state_key_handles() -> list[Line2D]:
    """A key's lines of the reward states (:data:`STATE_STYLES`), in the
    reference gray."""
    return [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in STATE_STYLES.values()
    ]


def draw_observed_rates(
    ax: Axes,
    rates: pd.DataFrame,
    summary: pd.DataFrame,
    kind: str,
    axis: str = "arrival",
    styles: Mapping[str, str] = STATE_STYLES,
) -> None:
    """One kind's observed events per second by a visit clock (the rows of
    ``axis``; each point its cell's middle), each state of ``styles`` in its
    style and the kind's color: each animal's rate thin over its cells with
    a rate and the mean over the animals that have one thick, at every cell where
    one does; the clock's linear axis.

    Parameters
    ----------
    ax : Axes
    rates, summary : pd.DataFrame
        ``plain_rates.observed_rates`` and ``summarize_observed_rates``.
    kind : str
        ``"No SWR"`` or ``"SWR"``.

    Raises
    ------
    ValueError
        If a state has no cell with a mean, or a drawn rate is not finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<state>|<animal>"`` and
    ``"<kind>|<state>|mean"``.
    """
    color = KINDS[kind]
    for state, style in styles.items():
        over = summary[
            (summary["kind"] == kind)
            & (summary["state"] == state)
            & (summary["axis"] == axis)
        ]
        over = over[np.isfinite(over["estimate"].to_numpy(dtype=float))]
        if over.empty:
            raise ValueError(f"No cell has a mean {state} {kind} rate to draw.")
        over = over.sort_values("cell")
        drawn = rates[
            (rates["kind"] == kind)
            & (rates["state"] == state)
            & (rates["axis"] == axis)
            & rates["cell"].isin(over["cell"])
            & np.isfinite(rates["rate"].to_numpy(dtype=float))
        ]
        check_finite(drawn, ["rate"], "observed rates")
        for animal, rows in drawn.groupby("animal"):
            rows = rows.sort_values("cell")
            ax.plot(
                rows["point"],
                rows["rate"],
                ls=style,
                color=color,
                lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA,
                gid=f"{kind}|{state}|{animal}",
            )
        ax.plot(
            over["point"],
            over["estimate"],
            ls=style,
            color=color,
            lw=MEAN_LW,
            gid=f"{kind}|{state}|mean",
        )
    visit_time_axis(ax, axis)
    ax.set_ylabel("Events per second")
    set_title(ax, f"{kind} events")


#: The visit rate panel's state: every visit together
#: (``plain_rates.ALL_VISITS``).
ALL_STYLE = {ALL_VISITS: "-"}

#: The visit rate panel's cells' clocks: no titles, the x labels name the
#: clocks (the lead, 2026-12-04).
VISIT_RATE_CELLS = ("arrival", "leaving")

#: The key of the marks of an animal's line that leaves an observed panel's
#: axis (:func:`mark_lines_off_axis`), written once in a figure
#: (:func:`off_axis_key`).
OFF_AXIS_KEY = "an animal's line above the axis"


def off_axis_key(ax: Axes, above_pt: float) -> None:
    """The one-line key of the marks of an animal's line that leaves an
    observed panel's axis (:data:`OFF_AXIS_KEY`, its triangle in the
    reference gray), left aligned at ``ax``'s left edge, ``above_pt`` points
    above its top."""
    handle = Line2D(
        [], [], ls="none", marker="^", ms=ANIMAL_OFF_AXIS_MARKER_SIZE + 0.8,
        mew=0, color=REFERENCE_COLOR,
    )  # fmt: skip
    fig = ax.figure
    above = mtransforms.ScaledTranslation(0, above_pt / 72, fig.dpi_scale_trans)
    key = ax.legend(
        [handle], [OFF_AXIS_KEY], loc="lower left", bbox_to_anchor=(0, 1),
        bbox_transform=ax.transAxes + above, frameon=False, fontsize=SMALL_SIZE,
        handlelength=0.8, handletextpad=0.4, borderaxespad=0.0, borderpad=0.0,
    )  # fmt: skip
    key.set_gid("off axis key")


def draw_visit_rates(axes: Sequence[Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Figure 3e: each kind's observed events per second over every visit
    together, the two kinds overlaid, a thin line per animal and the mean
    thick, in two joined cells (:data:`VISIT_RATE_CELLS`): by the time since
    arrival, then by the time until leaving, on one linear y axis from 0 to
    just above the means of both (``observed_axis``: an animal's line that
    leaves it marked), labeled once; the leaving cell has no y axis of its
    own, as Figure 5a's pairs of clocks."""
    rates = tables["observed_rates"]
    summary = tables[over_animals("observed_rates")]
    for ax, axis in zip(axes, VISIT_RATE_CELLS, strict=True):
        for kind in KINDS:
            draw_observed_rates(ax, rates, summary, kind, axis, ALL_STYLE)
        ax.set_title("")
    observed_axis(axes, RATE_HEADROOM)
    share_left_y_axis(axes[1], hide_spine=True)


#: The reward panel's cells and the kind each draws.
RATE_PANELS = {"no_swr_rates": "No SWR", "swr_rates": "SWR"}


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """The reward panel's two cells (:data:`RATE_PANELS`) from the stored
    observed rates, close on one y axis from 0 to just above the means
    (``rate_series_panels.observed_axis``) labeled once, the reward states
    named in one row centered above the two cells' titles (the axis is the
    means' range: no corner of the cells is free of lines). Each state has a
    thin line per animal, the unrewarded ones dashed, as every state a panel
    draws (the lead, 2026-12-05: "the standard of the project"), each marked
    where it leaves the axis."""
    rates = tables["observed_rates"]
    summary = tables[over_animals("observed_rates")]
    for panel, kind in RATE_PANELS.items():
        draw_observed_rates(axes[panel], rates, summary, kind)
    observed_axis([axes[panel] for panel in RATE_PANELS], RATE_HEADROOM)
    share_left_y_axis(axes["swr_rates"])
    handles = state_key_handles()
    left, right = (axes[panel].get_position() for panel in RATE_PANELS)
    fig = axes["no_swr_rates"].figure
    above = mtransforms.ScaledTranslation(0, KEY_ABOVE_PT / 72, fig.dpi_scale_trans)
    axes["no_swr_rates"].legend(
        handles,
        [state.capitalize() for state in STATE_STYLES],
        loc="lower center",
        bbox_to_anchor=((left.x0 + right.x1) / 2, left.y1),
        bbox_transform=fig.transFigure + above,
        ncol=len(handles),
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=2.0,
        borderaxespad=0.0,
        columnspacing=1.2,
    )


#: How far (pt) above the reward cells' tops their states' key sits: above
#: the cells' titles.
KEY_ABOVE_PT = 13


#: The reward cell's rate ratio axis: its limits and ticks.
REWARD_RATE_RATIO = (0.5, 4, [0.5, 1, 2, 4])


def draw_reward_events(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The model's reward effect at the events' times
    (``rew_at_event_times``, the model with every term, animal fits; the rows
    the reported ``rate_reward_at_events_joint_animal_*`` values are read
    from): a dot per animal, the mean and its 95 % interval, for No SWR, SWR
    and SWR over No SWR, as a rate ratio on a log axis
    (``rate_series_panels.draw_values``, as Figure 5c's level panels)."""
    draw_value_cell(
        ax, tables, REWARD_AT_EVENT_TIMES, JOINT, REWARD_RATE_RATIO, "rate",
        "Rewarded vs not,\nat the events' times",
    )  # fmt: skip


def draw_leaving(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The leaving curve of each kind and, dashed, the drop that the event
    rule alone gives, named at its end."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=vr.LEAVING_TERM)
    for kind, color in KINDS.items():
        drop = drop_over_animals(tables["event_rule_drop"], kind)
        ax.plot(
            drop.index,
            rate_ratio(drop),
            color=color,
            lw=DROP_LW,
            ls=DROP_DASH,
            gid=f"{kind}|event rule",
        )
    # named in the room above the curves, as Figure 4b names its line of even
    # content in the panel
    ax.text(
        0.98,
        0.98,
        "Dashed: event\nrule alone",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=REFERENCE_COLOR,
        fontsize=SMALL_SIZE,
    )
    visit_time_axis(ax, "leaving")
    decade_ratio_axis(ax)
    set_title(ax, "Model")


def draw_reward_history(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "lag_curves", "lag")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("Visits back")
    ratio_axis(ax, 0.78, 1.12, [0.8, 0.9, 1, 1.1])
    set_title(ax, "Reward on earlier visits\n(rewarded over unrewarded)")


#: The last visit number the drift panel shows. The curves run to visit 300
#: (the drift's range), but beyond 180 they rest on few visits
#: (``drift_curves``' ``visits_<state>`` counts of real-draft3, each point's
#: cell from it to the next point): from visit 190 on, four of the five
#: animals have 10 or fewer visits per point, and from 210 on only one animal
#: has any (20 or fewer).
DRIFT_LAST_VISIT = 180


def draw_drift(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    xlabel: str = "Visit number in the session",
    axis: tuple[float, float, Sequence[float]] = (0.45, 2.2, [0.5, 0.75, 1, 1.5, 2]),
    ylabel: str = "Rate ratio",
    title: str = "Over the session",
) -> None:
    """The drift curve of each kind, to visit :data:`DRIFT_LAST_VISIT`, on
    the ratio axis ``axis`` (its limits and ticks, :func:`ratio_axis`); the
    labels and title by default the rate series' (the content series' S5d
    gives its own)."""
    draw_both_kinds(ax, tables, "drift_curves", "point")
    ax.set_xlim(0, DRIFT_LAST_VISIT)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_xlabel(xlabel)
    ratio_axis(ax, *axis, ylabel)
    set_title(ax, title)


HISTORY_XLABEL = "Time since the past\nevent's end (s)"
"""The x label of the event history panels: the lag runs from a past event's
end to the bin's first at-risk instant (``docs/rate_series.md``, "The event
history")."""

NEXT_KIND_LABEL = "Odds ratio of a SWR event\n(vs no past event)"
"""The next kind panel's y label: the odds against those with no past event
within the history's reach."""

KIND_ORDER = ("SWR", "No SWR")
"""The past kinds in panel order: after a SWR event, after a No SWR event,
and the next kind panel's curves in the same order."""


def history_time_axis(ax: Axes) -> None:
    """The event history panels' linear time axis, from the past event's end
    to :data:`HISTORY_END_S`."""
    ax.set_xlim(0, HISTORY_END_S)
    ax.set_xticks(np.arange(0, HISTORY_END_S + 1e-9, 0.1))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_xlabel(HISTORY_XLABEL)


def draw_after(ax: Axes, tables: Mapping[str, pd.DataFrame], past: str) -> None:
    """After a past event of the kind ``past``: the rate of each kind, its own
    model's history curve of the past kind (the same-kind curve of ``past``'s
    model, the other-kind curve of the other model), No SWR then SWR."""
    for kind, color in KINDS.items():
        draw_curve(
            ax,
            tables,
            "history_curves",
            "lag_s",
            kind,
            color,
            past_kind="same" if kind == past else "other",
        )
    history_time_axis(ax)
    ratio_axis(ax, *HISTORY_RATIO)
    set_title(ax, f"After a {past} event")


def draw_after_pair(axes: Sequence[Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Figure 6a: :func:`draw_after` after a SWR event, then after a No SWR
    event (:data:`KIND_ORDER`), two close cells on the one ratio axis
    (:data:`HISTORY_RATIO`), labeled once, at the first cell."""
    for ax, past in zip(axes, KIND_ORDER, strict=True):
        draw_after(ax, tables, past)
    share_left_y_axis(axes[1])


#: The next kind panel's curves: each past kind's color and line style. The
#: figures' colors name the kind of the event whose rate (or odds) a curve
#: draws (Figure 6a); this panel's two curves are both the odds of a SWR
#: event, after a past event of each kind, so they are drawn in neutral
#: grays, the past kind told by the line style and named at each curve (the
#: lead, 2026-12-04: color must not mean the past event's kind in one panel
#: and the drawn event's kind in the next).
PAST_KIND_STYLES = {"SWR": ("#222222", "-"), "No SWR": ("#7a7a7a", "--")}


def draw_next_kind(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The kind model's odds of a SWR event after a SWR event and after a No
    SWR event, against no past event, in :data:`PAST_KIND_STYLES` (neutral
    grays, two line styles), each curve named at its start ("after a SWR
    event", "after a No SWR event"). The kind model is a separate fit, so
    its curves estimate the ratio of the two curves of each
    :func:`draw_after` cell and agree with it within their bands, not
    exactly."""
    for past in KIND_ORDER:
        color, style = PAST_KIND_STYLES[past]
        draw_curve(
            ax, tables, "history_curves", "lag_s", KIND_MODEL, color, ls=style,
            past_kind=past,
        )  # fmt: skip
    history_time_axis(ax)
    ratio_axis(ax, *HISTORY_RATIO, NEXT_KIND_LABEL)
    set_title(ax, "Kind of the next event")
    handles = [
        Line2D([], [], color=color, ls=style, lw=MEAN_LW)
        for color, style in PAST_KIND_STYLES.values()
    ]
    ax.legend(
        handles, [f"after a {past} event" for past in PAST_KIND_STYLES],
        loc="upper right", frameon=False, fontsize=SMALL_SIZE, handlelength=2.0,
        borderaxespad=0.2,
    )  # fmt: skip


def heldout_animals(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """The run's animals: the planned animals of its summaries."""
    return planned_animals(tables["plain_rates"])


def pinned_heldout_dir() -> Path:
    """The pinned held-out stage's settings folder
    (:data:`paths.RATE_SERIES_HELDOUT`)."""
    run, settings = paths.RATE_SERIES_HELDOUT
    return paths.rate_series_root() / run / "heldout" / settings


def read_rate_heldout(
    run_dir: Path, heldout: Path, terms: Sequence[tuple[str, str]]
) -> dict[str, pd.DataFrame]:
    """The held-out gains of ``terms`` from the held-out stage ``heldout``
    (:func:`heldout_tables`), whose run must have the same fits as
    ``run_dir`` (:func:`check_same_fits`)."""
    heldout_run = Path(heldout).parents[1]
    check_same_fits(run_dir, heldout_run)
    plan = json.loads((heldout_run / "run.json").read_text())
    scores = read_heldout_scores(heldout)
    return heldout_tables(scores, plan["n_draws"], plan["seed"], terms)


def heldout_record(heldout: Path) -> dict:
    """What a figure read of a held-out stage: its run, its settings and its
    scores' sha256 and commit."""
    scores = Path(heldout) / "summary" / "scores.parquet"
    return {
        "run": Path(heldout).parents[1].name,
        "settings": Path(heldout).name,
        "scores": {
            "sha256": sha256_file(scores),
            "git_hash": json.loads(fit_provenance_path(scores).read_text())["git_hash"],
        },
    }


def draw_heldout(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    terms: Sequence[tuple[str, str]] = HELDOUT_TERMS,
) -> None:
    """Each term of ``terms`` (by default :data:`HELDOUT_TERMS`, S4p; a
    figure's subset, ``rate_series_comparison.FIGURE3_HELDOUT_TERMS``,
    ``FIGURE6_HELDOUT_TERMS``), No SWR then SWR, a dot per animal at its
    gain per held-out event in the kind's color and the mean over the
    animals with its interval in black (:func:`draw_term_gains`), on the
    held-out axis every figure shares, under the rate family's title
    (:data:`HELDOUT_TITLES`).

    Raises
    ------
    ValueError
        As ``draw_term_gains``.
    """
    draw_term_gains(
        ax,
        tables[HELDOUT_GAINS],
        tables[HELDOUT_SUMMARY],
        terms,
        heldout_animals(tables),
    )
    set_title(ax, HELDOUT_TITLES["rate"])
