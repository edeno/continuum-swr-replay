"""The standards every figure of the model series shares (Figures 3 to 7 and
the supplements S4 and S5), on top of those of all the paper's figures
(``publication_style``, ``panel_layout``): kept here in one place each, so
that a figure draws a kind, a curve, a value or a held-out gain as the others
do. The rate panels are ``rate_series_panels``, the content panels
``content_series_panels``, the mPFC panels ``mpfc_series_panels``; a run's
tables are read by ``analysis/replay_models/series_run_reader.py``.

The marks are those of Figures 2 and 3, every curve drawn as a rate ratio,
``exp`` of the stored log rate ratio (``series_readings.ratio_from_log``). A curve panel
draws, for No SWR then SWR events, a thin line per animal (the animal fit's
row), the curve over the animals (the summary's estimate) and its
simultaneous 95 % band over the animals (the summary's ``low`` to ``high``,
simultaneous over the curve's points; not its ``pointwise_low`` to
``pointwise_high``) (:func:`draw_curve`). A coefficient panel draws, for No
SWR, SWR and their difference, a dot per animal and, beside them, the summary
over the animals with its interval in black
(``heldout_gain_panels.draw_animal_gain``, Figure 2j's mark)
(:func:`draw_values`). The two kinds are named once, in a strip above the
panels, the same distance above them in every figure, each with its number of
events, which the figure gives from the source its panels read (the event
table, or a run's stored table) (:func:`draw_kind_legend`). Every state a
panel draws has a thin line per animal (the project's standard: the lead,
2026-12-05). The standards: the kinds and their colors (:data:`KINDS`), the
line widths and the band (:data:`ANIMAL_LW`, :data:`ANIMAL_ALPHA`,
:data:`MEAN_LW`, :func:`draw_band`), the legend (:func:`draw_kind_legend`),
the held-out axis, label and titles (:data:`HELDOUT_AXIS`,
:data:`HELDOUT_YLABEL`, :data:`HELDOUT_TITLES`, :func:`draw_term_gains`), the
value cell (:func:`draw_value_cell`, :data:`VALUE_CELL_WIDTH_IN`), the visit
clocks' labels (:data:`CLOCK_LABELS`) and the panel title (:func:`set_title`).

A panel refuses a summary with units without a value, over another number of
animals than it draws beside it, or with a value that is not finite
(:func:`check_drawn_summary`). A mean curve that leaves its axis is marked at
the axis' edge (:func:`mark_off_axis`).

The figures share one layout (:func:`grid_figure`): rows of panels, each row's
panels of one width, at one row height, so that a panel added to a figure is a
name added to a row of its layout; the panels are lettered by
:func:`letter_panels`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.analysis.replay_models.series_comparison import (
    kind_difference_gains,
)
from continuum_swr_replay.analysis.replay_models.series_form import (
    DRAWN_CLOCK_ENDS_S,
)
from continuum_swr_replay.analysis.replay_models.series_readings import ratio_from_log
from continuum_swr_replay.analysis.replay_models.series_run_reader import BY_ANIMAL
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_PATCH_SWITCH,
    UNTIL_PATCH_SWITCH,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.visualization.heldout_gain_panels import (
    MEAN_OFFSET,
    NEUTRAL_DOTS,
    draw_animal_gain,
    draw_zero_line,
)
from continuum_swr_replay.visualization.palettes import (
    EVENT_KINDS,
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    PANEL_LETTER_SIZE,
    SMALL_SIZE,
    check_placement,
)

__all__ = [
    "HELDOUT_AXIS",
    "HELDOUT_LABELED_TICKS",
    "DIFFERENCE_COLOR",
    "DIFFERENCE_KEY",
    "HELDOUT_TITLES",
    "HELDOUT_YLABEL",
    "JOINT",
    "KINDS",
    "animal_fits",
    "animal_values",
    "cell_axes",
    "draw_both_kinds",
    "draw_curve",
    "draw_difference_curve",
    "has_difference",
    "draw_kind_legend",
    "draw_term_gains",
    "draw_value_cell",
    "draw_value_mark",
    "draw_values",
    "decade_ratio_axis",
    "events_by_kind",
    "events_in_table",
    "fixed_ticks",
    "grid_figure",
    "letter_panels",
    "linear_axis",
    "two_line_groups",
    "visit_time_axis",
    "animal_lines",
    "mark_lines_off_axis",
    "mark_off_axis",
    "observed_axis",
    "observed_means",
    "not_in_run",
    "PATCH_COUNT_CELLS",
    "PATCH_COUNT_END",
    "PATCH_COUNT_STEP",
    "patch_count_axis",
    "over_animals",
    "planned_animals",
    "ratio_axis",
    "select",
    "set_title",
    "share_left_y_axis",
    "summary_value",
    "value_group_ticks",
    "values_over_animals",
]


JOINT = "joint"
"""The model with every term, whose curves the figures draw."""


KINDS = dict(EVENT_KINDS.values())
"""The two kinds of event and their colors, No SWR first (the figures' order,
``palettes.EVENT_KINDS``)."""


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


#: The marks of a curve, as ``distribution_panels.draw_cumulative_by_animal``
#: draws an animal's line and the mean, and the band's fill (:func:`draw_band`).
ANIMAL_LW, ANIMAL_ALPHA, MEAN_LW, BAND_ALPHA = 0.5, 0.5, 1.2, 0.12


#: A band's edges (:func:`draw_band`): dotted, the thinnest line the journal
#: allows, in the band's color, so that two overlaid bands stay apart where
#: their fills overlap (the lead, 2026-12-04: Figure 6b's two bands merged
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
            ratio_from_log(rows["estimate"]),
            color=color,
            lw=ANIMAL_LW,
            alpha=ANIMAL_ALPHA,
            ls=ls,
            gid=f"{label}|{animal}",
        )
    draw_band(
        ax, over[point], ratio_from_log(over["low"]), ratio_from_log(over["high"]), color,
        f"{label}|band",
    )  # fmt: skip
    ax.plot(
        over[point],
        ratio_from_log(over["estimate"]),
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
    ``rate.summaries.summarize_estimands`` forms the difference that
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
    interval in black (``heldout_gain_panels.draw_animal_gain``), and the mark
    of a ratio of the two kinds that excludes 1 (:func:`mark_kind_difference`).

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
    for group, (tested, color, _) in enumerate(VALUE_GROUPS):
        draw_value_mark(
            ax, group, tables, estimand, scale, model, tested, color, tested
        )
    mark_kind_difference(ax, len(VALUE_GROUPS) - 1, tables, estimand, scale, model)
    value_group_ticks(ax)


#: The mark over a ratio of the two kinds whose 95 % interval over the animals
#: excludes 1 (the lead, 2026-12-18: the figures highlight where the kinds
#: differ), its size (pt) and its ``gid``. The interval is the one drawn, of
#: one coefficient: it is not adjusted for the number of ratios in a figure.
DIFFERENCE_MARK, DIFFERENCE_MARK_PT = "*", PANEL_LETTER_SIZE
DIFFERENCE_MARK_GID = "kinds differ"


def mark_kind_difference(
    ax: Axes,
    x: float,
    tables: Mapping[str, pd.DataFrame],
    estimand: str,
    scale: str,
    model: str,
) -> bool:
    """Mark the ratio of the two kinds of one coefficient, drawn at ``x``
    (:func:`draw_values`' last group), when the interval of its summary over
    the animals excludes 1: :data:`DIFFERENCE_MARK` above the group's highest
    point (an animal's ratio or the interval's upper end). Returns whether it
    was drawn."""
    summary = summary_value(
        tables[values_over_animals(model)], estimand, scale, DIFFERENCE
    )
    low, high = (float(ratio_from_log(float(summary[c]))) for c in ("low", "high"))
    if low <= 1.0 <= high:
        return False
    animals = ratio_from_log(
        animal_values(tables["values"], estimand, scale, model, DIFFERENCE)
    )
    ax.annotate(
        DIFFERENCE_MARK,
        xy=(x, max(high, float(np.max(animals)))),
        xytext=(0, 0),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=DIFFERENCE_MARK_PT,
        fontweight="bold",
        gid=DIFFERENCE_MARK_GID,
        annotation_clip=False,
    )
    return True


def draw_value_mark(
    ax: Axes,
    x: float,
    tables: Mapping[str, pd.DataFrame],
    estimand: str,
    scale: str,
    model: str,
    tested: str,
    color: str,
    gid: str,
) -> None:
    """One group of a coefficient as a ratio at ``x``: a dot per animal fit
    of ``tested`` (a kind, or ``DIFFERENCE``) and, beside them, the summary
    over the animals with its interval in black, as :func:`draw_values`
    draws each of its groups; the dots carry ``gid`` ``"<gid>|animals"`` and
    the summary's error bar ``"<gid>|over animals"``.

    Raises
    ------
    ValueError
        As :func:`draw_values`.
    """
    name = values_over_animals(model)
    animals = animal_values(tables["values"], estimand, scale, model, tested)
    summary = summary_value(tables[name], estimand, scale, tested)
    check_drawn_summary(summary.to_frame().T, len(animals), name, "values")
    _draw_mark(
        ax, x, ratio_from_log(animals), list(animals.index),
        *(float(ratio_from_log(float(summary[c]))) for c in ("estimate", "low", "high")),
        color, gid,
    )  # fmt: skip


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
#: SWR and their ratio) are as wide in every figure: Figures 4, 5 and 6 lay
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
    and no minor ticks (as Figure 4c's log axis), with the reference line at
    1 (dashed, in the reference gray, as ``heldout_gain_panels.draw_zero_line``
    draws zero), and a mark at the axis' edge where a mean curve already drawn
    leaves it (:func:`mark_off_axis`). The mark of a ratio of the kinds
    (:func:`mark_kind_difference`) whose group ends outside the axis is moved
    to the axis' edge, so that it stays in its cell. Call it after the curves
    are drawn and the x axis is set."""
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    for text in ax.texts:
        if text.get_gid() == DIFFERENCE_MARK_GID:
            x, y = text.xy
            if y > high:
                text.xy = (x, high)
                text.set_va("top")
            elif y < low:
                text.xy = (x, low)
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


#: The cells of an observed panel by the visits around a patch switch
#: (Figures 4c and 5e), in reading order: the visits until the switch out of a
#: patch (counting down to 0, the last visit before it, at the right), then
#: the visits since the switch into the next (0 its first visit); each count
#: -> its axis' label (the lead, 2026-12-13).
PATCH_COUNT_CELLS: dict[str, str] = {
    UNTIL_PATCH_SWITCH: "Visits until\na patch switch",
    SINCE_PATCH_SWITCH: "Visits since\na patch switch",
}

#: The end and the tick step of those cells' linear count axes: every animal
#: has a rate at each count to 20 (the author's choice of how far to draw; the
#: counts run on, thinly, past 100 visits).
PATCH_COUNT_END, PATCH_COUNT_STEP = 20, 5


def patch_count_axis(ax: Axes, count: str) -> None:
    """A cell's linear x axis of the visits around a patch switch
    (:data:`PATCH_COUNT_CELLS`): 0 to :data:`PATCH_COUNT_END` visits, a tick
    every :data:`PATCH_COUNT_STEP`, the visits until a switch counting down
    to 0 at the right, labeled with the count's name."""
    linear_axis(
        ax, PATCH_COUNT_END, PATCH_COUNT_STEP, PATCH_COUNT_CELLS[count],
        invert=count == UNTIL_PATCH_SWITCH,
    )  # fmt: skip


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
    letters are placed, on a figure already drawn (by ``fit_full_width`` or
    ``check_placement``); the figure is left drawn. Returns the legend.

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
    spans: Mapping[str, int] | None = None,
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
    spans : mapping of str to int, optional
        A panel's number of rows, from its own down (its cells in the rows
        under it None): its axes reach down to the bottom of its last row.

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
    for panel, n in (spans or {}).items():
        (r,) = [r for r, row in enumerate(layout) if panel in row]
        box = axes[panel].get_position()
        bottom = grid[2 * (r + n - 1)].get_position(fig).y0
        axes[panel].set_position((box.x0, bottom, box.width, box.y1 - bottom))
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
    heights: Mapping[str, Sequence[Axes]] | None = None,
    beside: Sequence[tuple[str, str, Sequence[Axes]]] = (),
) -> dict[str, list[Axes]]:
    """Letter the panels of ``layout`` in reading order, the letters of a row
    at one height and of the panels that share a left edge at one left edge
    (``place_letters``), and check that no text or panel runs into another
    (``check_placement``). The panels ``first`` (each its axes), placed by the
    figure above the layout's rows, take the first letters, in one row. Each
    group of ``joined`` (cells of one row, side by side) is one panel: one
    letter, at its first cell's left edge; a group may also take cells of
    the rows under its first (a grid of cells), its letter in its first
    cell's row. The letters begin at ``start`` (a figure's second page
    continues the first's). ``heights`` names, by letter, the axes that set
    its row's letter height in place of the panel's whole drawn extent
    (``place_letters``' ``heights``). Each of ``beside``, (a letter, a layout
    cell, the axes of a panel the figure placed itself in that cell's row),
    is lettered so, at that row's height: a panel added to a page takes the
    next free letter of the figure and leaves the others' letters as they
    were.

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
    rows, seen = [], set()
    for row in layout:
        here = [
            letter
            for letter in dict.fromkeys(letters[panel] for panel in row if panel)
            if letter not in seen
        ]
        seen.update(here)
        if here:
            rows.append("".join(here))
    columns: dict[float, str] = {}
    for panel in order:
        left = round(axes[panel].get_position().x0, 6)
        columns[left] = columns.get(left, "") + letters[panel]
    panels = {chr(ord(start) + k): list(group) for k, group in enumerate(first)}
    if n_first:
        rows.insert(0, "".join(panels))
    for panel in _panels(layout):
        panels.setdefault(letters[panel], []).append(axes[panel])
    for letter, cell, group in beside:
        panels[letter] = list(group)
        row = next(r for r in rows if letters[cell] in r)
        rows[rows.index(row)] = row + letter
    place_letters(fig, panels, rows, list(columns.values()), heights=heights)
    check_placement(fig, panels)
    return panels


def cell_axes(fig: Figure, layout: Sequence[Sequence[str | None]], panel: str) -> Axes:
    """The axes of a panel of a figure :func:`grid_figure` made of ``layout``."""
    return fig.axes[_panels(layout).index(panel)]


#: The x positions of :func:`draw_term_gains`: a term's first kind at its
#: start, the next kind ``KIND_STEP`` to its right (each kind's mean
#: ``heldout_gain_panels.MEAN_OFFSET`` right of its dots), the next term
#: ``TERM_STEP`` after the start of a term of one reading; a term of two
#: readings takes ``READING_STEP`` more per kind, its second reading that far
#: right of its first.
TERM_STEP, KIND_STEP, READING_STEP = 2.6, 1.0, 0.6


#: Every held-out panel's axis (Figures 4d, 5h, 6d, 6g, S4i, S4p, S5p; the lead,
#: 2026-12-04: one scale), as ``(linear part, limits, ticks)`` in nats per
#: held-out event: linear within 0.001 of zero (the content gains near zero
#: are not flattened onto the zero line), log beyond; the limits hold every
#: gain and interval of both series (the rate series' lowest is about -0.016,
#: its highest about 0.4) and Figure 5h's differences of SWR less No SWR
#: (the place's interval reaches about -0.04, 2026-12-13: the lower limit
#: -0.1, was -0.04); the ticks at the linear range's edges and the decades.
HELDOUT_AXIS = (0.001, (-0.1, 0.5), (-0.1, -0.01, -0.001, 0, 0.001, 0.01, 0.1))

#: The ticks of :data:`HELDOUT_AXIS` that carry a label: the linear range's
#: edges keep their tick marks without a label, so that the labels do not touch
#: on a short panel (the lead, 2026-12-13, when Figure 5's rows were lowered).
HELDOUT_LABELED_TICKS = (-0.1, -0.01, 0, 0.01, 0.1)


#: The key of the difference column of :func:`draw_term_gains`
#: (``difference``): its dots' color and its label. The gains are in nats, so
#: the column is SWR less No SWR, a difference, not a ratio.
DIFFERENCE_COLOR, DIFFERENCE_KEY = NEUTRAL_DOTS, "SWR minus No SWR"


#: Every held-out panel's y label.
HELDOUT_YLABEL = "Held-out gain\n(nats per event)"


#: Every held-out panel's title, by the family it scores: a rate model
#: predicts the held-out visits' events, a content model the held-out
#: events' content.
HELDOUT_TITLES = {
    "rate": "Prediction of held-out visits",
    "content": "Prediction of held-out events",
}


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
    difference: bool = False,
) -> None:
    """The held-out gain of each term, No SWR then SWR: a dot per animal at
    its gain per held-out event in the kind's color and the mean over the
    animals with its interval in black
    (``heldout_gain_panels.draw_animal_gain``), on the held-out axis every
    figure shares (:data:`HELDOUT_AXIS`), labeled :data:`HELDOUT_YLABEL`, the
    terms named under the axis; with ``difference``, a third column after
    SWR, SWR minus No SWR.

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
    difference : bool, optional
        Add, after SWR, each term's SWR gain less its No SWR gain: a dark
        gray dot per animal (:data:`DIFFERENCE_COLOR`; each animal's
        difference, ``series_comparison.kind_difference_gains``) and the
        summary's row of ``kind`` ``declared_tests.DIFFERENCE`` with its
        interval in black, as a value cell draws its ratio column; named in a
        key at the panel's upper right (:data:`DIFFERENCE_KEY`).

    The dots carry ``gid`` ``"<label>|<kind>|animals"`` and the mean's error
    bar ``"<label>|<kind>|over animals"`` (the difference's kind
    ``"SWR minus No SWR"``); a term of several comparisons puts the
    comparison after the kind (``"<label>|<kind>|<comparison>|animals"``).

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
    colors = {**KINDS, DIFFERENCE: DIFFERENCE_COLOR} if difference else KINDS
    if difference:
        gains = pd.concat([gains, animal_fits(kind_difference_gains(gains))])
    centers, start, end = [], 0.0, 0.0
    for label, entry in terms:
        readings = [(entry, False)] if isinstance(entry, str) else list(entry)
        if not readings:  # the place and the label of a reading not stored
            end = start + (len(colors) - 1) * KIND_STEP + MEAN_OFFSET
            centers.append((start + end) / 2)
            start = end + TERM_STEP - KIND_STEP - MEAN_OFFSET
            start += GROUP_GAP * (len(centers) - 1 in group_ends)
            continue
        kind_step = KIND_STEP + READING_STEP * (len(readings) - 1)
        for k, kind in enumerate(colors):
            for r, (comparison, hollow) in enumerate(readings):
                tag = kind if isinstance(entry, str) else f"{kind}|{comparison}"
                x = start + k * kind_step + r * READING_STEP
                _draw_term_gain(
                    ax, gains, summary, comparison, kind, animals, x, hollow,
                    f"{label}|{tag}", limits, colors[kind],
                )  # fmt: skip
        end = start + (len(colors) - 1) * kind_step
        end += (len(readings) - 1) * READING_STEP + MEAN_OFFSET
        centers.append((start + end) / 2)
        start = end + TERM_STEP - KIND_STEP - MEAN_OFFSET
        start += GROUP_GAP * (len(centers) - 1 in group_ends)
    draw_zero_line(ax)
    ax.set_yscale("symlog", linthresh=linear, linscale=1.0)
    ax.set_ylim(*limits)
    fixed_ticks(ax.yaxis, ticks)
    ax.yaxis.set_major_formatter(
        mticker.FixedFormatter(
            [f"{t:g}" if t in HELDOUT_LABELED_TICKS else "" for t in ticks]
        )
    )
    ax.set_xticks(centers, [_two_lines(label) for label, _ in terms])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, end + 0.6)
    ax.set_ylabel(HELDOUT_YLABEL)
    if difference:
        ax.legend(
            [Line2D([], [], ls="", marker="o", ms=2.5, mew=0, color=DIFFERENCE_COLOR)],
            [DIFFERENCE_KEY], loc="upper right", frameon=False, fontsize=SMALL_SIZE,
            handletextpad=0.1, borderaxespad=0.2, borderpad=0.1,
        )  # fmt: skip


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
    color: str,
) -> None:
    """One comparison's gains of one kind at ``x``, its dots in ``color``
    (:func:`draw_term_gains`)."""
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
        float(row["estimate"]), float(row["low"]), float(row["high"]), color,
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


#: The reward states the observed rate panels draw and their line styles:
#: rewarded solid, unrewarded dashed (``observed_cells.OBSERVED_STATES``).
STATE_STYLES = {"rewarded": "-", "unrewarded": "--"}


def state_key_handles() -> list[Line2D]:
    """A key's lines of the reward states (:data:`STATE_STYLES`), in the
    reference gray."""
    return [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in STATE_STYLES.values()
    ]
