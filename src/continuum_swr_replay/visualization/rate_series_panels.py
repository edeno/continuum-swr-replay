"""What Figure 4 and its supplement draw from the stored summaries of a rate
series run (``docs/rate_series.md``).

Nothing is fitted here: every curve, band, value and interval is a row of the
run's ``summaries/`` tables (``read_rate_series.py summarize``), drawn as a
rate ratio, ``exp`` of the stored log rate ratio (:func:`rate_ratio`). The
marks are those of Figures 2 and 3. A curve panel draws, for No SWR then SWR
events, a thin line per animal (the animal fit's row), the curve over the
animals (the summary's estimate) and its band (the summary's ``low`` to
``high``) (:func:`draw_curve`). A coefficient panel draws, for No SWR, SWR and
their difference, a dot per animal and, beside them, the summary over the
animals with its interval in black (``heldout_gain_panels.draw_animal_gain``,
Figure 2j's mark) (:func:`draw_values`). The two kinds are named once, in a
strip above the panels with each kind's number of events
(:func:`draw_kind_legend`), as in Figures 2, 3 and 5.

The figures share one layout (:func:`grid_figure`): rows of panels, each row's
panels of one width, at one row height, so that a panel added to a figure is a
name added to a row of its layout.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.provenance import described_commit
from continuum_swr_replay.visualization.heldout_gain_panels import (
    NEUTRAL_DOTS,
    draw_animal_gain,
)
from continuum_swr_replay.visualization.palettes import (
    EVENT_KINDS,
    REFERENCE_COLOR,
    readable_text_color,
)
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_placement,
)

__all__ = [
    "BY_ANIMAL",
    "JOINT",
    "KIND_MODEL",
    "KINDS",
    "SUMMARIES",
    "animal_values",
    "cell_axes",
    "draw_both_kinds",
    "draw_curve",
    "draw_kind_legend",
    "draw_values",
    "events_by_kind",
    "figure_record",
    "grid_figure",
    "letter_panels",
    "log_time_axis",
    "name_kinds",
    "over_animals",
    "rate_ratio",
    "ratio_axis",
    "read_summaries",
    "select",
    "set_title",
    "summary_value",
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

#: The figure's width (in), as Figures 2, 3 and 5; each row's axes height, the
#: gap between rows (room for two-line labels and titles), the room above the
#: first row (the kinds' strip, titles, letters) and below the last (in); the
#: layout's left and right edges (figure width) and the gap between a row's
#: panels (a share of a panel's width).
WIDTH = 6.5
AXES_HEIGHT = 1.3
ROW_GAP = 0.75
TOP = 0.58
BOTTOM = 0.5
LEFT, RIGHT, COLUMN_GAP = 0.095, 0.99, 0.75

#: The marks of a curve, as ``heldout_gain_panels.draw_cumulative_by_animal``
#: draws an animal's line and the mean (Figure 3g), and the band's alpha, as
#: Figure 5c's.
ANIMAL_LW, ANIMAL_ALPHA, MEAN_LW, BAND_ALPHA = 0.5, 0.5, 1.2, 0.2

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
        The run's folder (``paths.rate_series_root() / paths.RATE_SERIES_RUN``).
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
    return {name: pd.read_parquet(folder / f"{name}.parquet") for name in names}


def figure_record(run_dir: Path, names: Iterable[str], produced_by: str) -> dict:
    """What a figure read, to save beside it: the script, the commit it ran
    at, the run and, for each summary table, its sha256 and the commit its
    summary step ran at (its provenance sidecar's ``git_hash``).

    Parameters
    ----------
    run_dir : Path
    names : iterable of str
        The tables :func:`read_summaries` read.
    produced_by : str
        The script (``runs.provenance.produced_by``).

    Returns
    -------
    dict
        ``produced_by``, ``git_commit``, ``rate_series_run`` (the run
        folder's name) and ``tables``.
    """
    folder = Path(run_dir) / SUMMARIES
    tables = {}
    for name in names:
        path = folder / f"{name}.parquet"
        sidecar = json.loads(fit_provenance_path(path).read_text())
        tables[name] = {"sha256": sha256_file(path), "git_hash": sidecar["git_hash"]}
    return {
        "produced_by": produced_by,
        "git_commit": described_commit(),
        "rate_series_run": Path(run_dir).name,
        "tables": tables,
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
    **where: object,
) -> None:
    """One kind's curve as a rate ratio: each animal's fit, the curve over the
    animals and its band.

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

    Notes
    -----
    The artists carry ``gid`` ``"<kind>|<animal>"`` (each animal's line),
    ``"<kind>|band"`` and ``"<kind>|over animals"``.
    """
    units = select(tables[name], kind, model, fit_by=BY_ANIMAL, **where)
    for animal, rows in units.groupby("animal"):
        rows = rows.sort_values(point)
        ax.plot(
            rows[point],
            rate_ratio(rows["estimate"]),
            color=color,
            lw=ANIMAL_LW,
            alpha=ANIMAL_ALPHA,
            gid=f"{kind}|{animal}",
        )
    over = select(tables[over_animals(name)], kind, model, **where).sort_values(point)
    ax.fill_between(
        over[point],
        rate_ratio(over["low"]),
        rate_ratio(over["high"]),
        color=color,
        alpha=BAND_ALPHA,
        lw=0,
        gid=f"{kind}|band",
    )
    ax.plot(
        over[point],
        rate_ratio(over["estimate"]),
        color=color,
        lw=MEAN_LW,
        gid=f"{kind}|over animals",
    )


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
    less the No SWR estimate, over the animals where both are finite, as
    ``visit_rate_statistics.summarize_estimands`` forms the difference that
    its summary is over."""
    if tested != DIFFERENCE:
        rows = select(
            values, tested, model, fit_by=BY_ANIMAL, estimand_id=estimand, scale=scale
        )
        return rows.set_index("animal")["estimate"].sort_index()
    swr, no_swr = (
        animal_values(values, estimand, scale, model, kind)
        for kind in ("SWR", "No SWR")
    )
    difference = (swr - no_swr).sort_index()
    return difference[np.isfinite(difference)]


def summary_value(
    over: pd.DataFrame, estimand: str, scale: str, tested: str
) -> pd.Series:
    """The value over the animals of one coefficient (log scale): the
    summary's ``estimate``, ``low`` and ``high``.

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
    return rows.iloc[0][["estimate", "low", "high"]].astype(float)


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
    """
    over = tables[values_over_animals(model)]
    for group, (tested, color, _) in enumerate(VALUE_GROUPS):
        animals = animal_values(tables["values"], estimand, scale, model, tested)
        summary = summary_value(over, estimand, scale, tested)
        row = pd.Series(
            {
                "animals": rate_ratio(animals),
                "animal_names": list(animals.index),
                "estimate": float(rate_ratio(summary["estimate"])),
                "ci_low": float(rate_ratio(summary["low"])),
                "ci_high": float(rate_ratio(summary["high"])),
            }
        )
        n_collections = len(ax.collections)
        draw_animal_gain(ax, group, row, color, spread=True)
        ax.collections[n_collections].set_gid(f"{tested}|animals")
        ax.containers[-1].lines[0].set_gid(f"{tested}|over animals")
    ax.set_xticks(
        range(len(VALUE_GROUPS)),
        [label for *_, label in VALUE_GROUPS],
        rotation=30,
        ha="right",
    )
    ax.set_xlim(-0.5, len(VALUE_GROUPS) - 0.4)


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
    draws zero)."""
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.axhline(1, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)
    ax.set_ylabel(label)


def log_time_axis(
    ax: Axes, low: float, high: float, ticks: Sequence[float], label: str
) -> None:
    """A log time axis from ``low`` to ``high`` (s), its ticks at ``ticks``,
    no minor ticks."""
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(label)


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


def events_by_kind(plain_rates: pd.DataFrame) -> dict[str, int]:
    """Each kind's number of events in the series' rows: the events of its
    animal units summed (``plain_rates``, whose rows are the series')."""
    animals = plain_rates[plain_rates["fit_by"] == BY_ANIMAL]
    return {
        kind: int(animals.loc[animals["kind"] == kind, "events"].sum())
        for kind in KINDS
    }


def draw_kind_legend(fig: Figure, events: Mapping[str, int]) -> None:
    """The kinds, No SWR then SWR, in one strip above the panels with each
    kind's number of events, as Figure 3's legend."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in KINDS.values()]
    labels = [f"{kind} (n = {events[kind]:,} events)" for kind in KINDS]
    fig.legend(
        handles, labels, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=0.8, columnspacing=1.5,
    )  # fmt: skip


def grid_figure(layout: Sequence[Sequence[str]]) -> tuple[Figure, dict[str, Axes]]:
    """A figure of ``layout``'s rows, each row's panels side by side at one
    width, one axes per panel.

    Parameters
    ----------
    layout : sequence of sequence of str
        Each row's panels left to right, by name.

    Returns
    -------
    fig : Figure
    axes : dict[str, Axes]
        Each panel's axes, added to the figure in the layout's order.
    """
    n_rows = len(layout)
    height = TOP + n_rows * AXES_HEIGHT + (n_rows - 1) * ROW_GAP + BOTTOM
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
    grid = fig.add_gridspec(
        n_rows,
        1,
        left=LEFT,
        right=RIGHT,
        top=1 - TOP / height,
        bottom=BOTTOM / height,
        hspace=ROW_GAP / AXES_HEIGHT,
    )
    axes = {}
    for r, row in enumerate(layout):
        cells = grid[r].subgridspec(1, len(row), wspace=COLUMN_GAP)
        for c, panel in enumerate(row):
            axes[panel] = fig.add_subplot(cells[c])
    return fig, axes


def letter_panels(
    fig: Figure, axes: Mapping[str, Axes], layout: Sequence[Sequence[str]]
) -> dict[str, list[Axes]]:
    """Letter the panels of ``layout`` in reading order, the letters of a row
    at one height and of the panels that share a left edge at one left edge
    (``place_letters``), and check that no text or panel runs into another
    (``check_placement``).

    Returns
    -------
    dict[str, list[Axes]]
        Each letter's axes.
    """
    order = [panel for row in layout for panel in row]
    letters = {panel: chr(ord("a") + k) for k, panel in enumerate(order)}
    rows = ["".join(letters[panel] for panel in row) for row in layout]
    columns: dict[float, str] = {}
    for panel in order:
        left = round(axes[panel].get_position().x0, 6)
        columns[left] = columns.get(left, "") + letters[panel]
    panels = {letters[panel]: [axes[panel]] for panel in order}
    fig.draw_without_rendering()
    place_letters(fig, panels, rows, list(columns.values()))
    check_placement(fig, panels)
    return panels


def cell_axes(fig: Figure, layout: Sequence[Sequence[str]], panel: str) -> Axes:
    """The axes of a panel of a figure :func:`grid_figure` made of ``layout``."""
    return fig.axes[[p for row in layout for p in row].index(panel)]
