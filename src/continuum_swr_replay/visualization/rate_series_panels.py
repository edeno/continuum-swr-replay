"""What Figure 4 and its supplement draw from the stored summaries of a rate
series run (``docs/rate_series.md``).

Nothing is fitted or summarized here: every curve, band, value and interval is
a row of the run's ``summaries/`` tables (``read_rate_series.py summarize``),
drawn as a rate ratio, ``exp`` of the stored log rate ratio
(:func:`rate_ratio`). A curve panel draws, for each kind of event, each
animal's curve (a thin line, the animal fit's row), the curve over the animals
(the summary's estimate) and its band (the summary's ``low`` to ``high``)
(:func:`draw_curve`). A coefficient panel draws each animal's value with its
95 % interval and the value over the animals with its interval
(:func:`draw_values`).

The figures share one grid (:func:`grid_figure`): rows of three cells, each
cell a panel or the key, at one width and one row height, so that a panel
added to a figure is a cell added to its layout.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm

from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.provenance import described_commit
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_placement,
)

__all__ = [
    "BY_ANIMAL",
    "JOINT",
    "KEY",
    "KIND_MODEL",
    "KINDS",
    "SUMMARIES",
    "Z_95",
    "animal_values",
    "cell_axes",
    "draw_both_kinds",
    "draw_curve",
    "draw_key",
    "draw_values",
    "figure_record",
    "grid_figure",
    "letter_panels",
    "log_time_axis",
    "over_animals",
    "rate_ratio",
    "ratio_axis",
    "read_summaries",
    "select",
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

KINDS = ("No SWR", "SWR")
"""The two kinds of event, in drawing order (SWR on top)."""

BY_ANIMAL = "animal"
"""The unit of the fit the figures draw: one fit per animal."""

Z_95 = float(norm.ppf(0.975))
"""The normal quantile of a 95 % interval around an animal's value."""

KEY = "key"
"""The name of the grid cell that holds a figure's key."""

#: The figure's width and its rows, in cm: a full page width; each row's axes
#: height and the gap between rows (room for two-line labels and titles); the
#: room above the first row's axes and below the last row's.
WIDTH_CM = 16.9
AXES_HEIGHT_CM = 2.6
ROW_GAP_CM = 2.1
TOP_CM = 0.85
BOTTOM_CM = 1.2
#: The grid's left and right edges (figure width) and the gap between columns
#: (a share of a cell's width).
LEFT, RIGHT, COLUMN_GAP = 0.07, 0.985, 0.40

#: The groups of a coefficient panel: the kind of the animals' values, the
#: summary's ``tested`` and the tick label. The kind model's values stand
#: beside the difference of the two kinds over the animals.
VALUE_GROUPS = (
    ("SWR", "SWR", "SWR"),
    ("No SWR", "No SWR", "No SWR"),
    (KIND_MODEL, DIFFERENCE, "SWR over\nNo SWR"),
)
_DIFFERENCE_COLOR = "0.3"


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
            lw=0.5,
            alpha=0.4,
            gid=f"{kind}|{animal}",
        )
    over = select(tables[over_animals(name)], kind, model, **where).sort_values(point)
    ax.fill_between(
        over[point],
        rate_ratio(over["low"]),
        rate_ratio(over["high"]),
        color=color,
        alpha=0.2,
        lw=0,
        gid=f"{kind}|band",
    )
    ax.plot(
        over[point],
        rate_ratio(over["estimate"]),
        color=color,
        lw=1.3,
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
    for kind in KINDS:
        draw_curve(ax, tables, name, point, kind, COLORS[kind], model, **where)


def animal_values(
    values: pd.DataFrame, estimand: str, scale: str, model: str, kind: str
) -> pd.DataFrame:
    """Each animal's value of one coefficient as a rate ratio, with its 95 %
    interval (the estimate plus or minus :data:`Z_95` standard errors).

    Returns
    -------
    pd.DataFrame
        By animal (sorted): ``ratio``, ``low``, ``high``.
    """
    rows = select(
        values,
        kind,
        model,
        fit_by=BY_ANIMAL,
        estimand_id=estimand,
        scale=scale,
    ).set_index("animal")
    rows = rows.sort_index()
    return pd.DataFrame(
        {
            "ratio": rate_ratio(rows["estimate"]),
            "low": rate_ratio(rows["estimate"] - Z_95 * rows["se"]),
            "high": rate_ratio(rows["estimate"] + Z_95 * rows["se"]),
        },
        index=rows.index,
    )


def summary_value(
    over: pd.DataFrame, estimand: str, scale: str, tested: str
) -> pd.Series:
    """The value over the animals of one coefficient as a rate ratio, with its
    interval (the summary's ``low`` and ``high``).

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
    row = rows.iloc[0]
    return pd.Series(
        {name: float(rate_ratio(row[name])) for name in ("estimate", "low", "high")}
    )


def draw_values(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    estimand: str,
    scale: str,
    model: str,
) -> None:
    """One coefficient as a rate ratio, in three groups (:data:`VALUE_GROUPS`):
    each animal's value with its 95 % interval, and beside them the value over
    the animals with its interval.

    ``tables`` holds ``"values"`` and ``values_over_animals(model)``. The
    artists carry ``gid`` ``"<kind>|animals"`` and ``"<tested>|over animals"``.
    """
    over = tables[values_over_animals(model)]
    for group, (kind, tested, _) in enumerate(VALUE_GROUPS):
        color = COLORS.get(kind, _DIFFERENCE_COLOR)
        animals = animal_values(tables["values"], estimand, scale, model, kind)
        x = group + np.linspace(-0.22, 0.1, len(animals))
        ax.errorbar(
            x,
            animals["ratio"],
            yerr=[
                animals["ratio"] - animals["low"],
                animals["high"] - animals["ratio"],
            ],
            fmt="o",
            ms=2,
            color=color,
            alpha=0.55,
            lw=0.6,
            gid=f"{kind}|animals",
        )
        summary = summary_value(over, estimand, scale, tested)
        ax.errorbar(
            [group + 0.3],
            [summary["estimate"]],
            yerr=[
                [summary["estimate"] - summary["low"]],
                [summary["high"] - summary["estimate"]],
            ],
            fmt="D",
            ms=3.5,
            color=color,
            lw=1.2,
            capsize=2,
            gid=f"{tested}|over animals",
        )
    ax.set_xticks(range(len(VALUE_GROUPS)), [label for *_, label in VALUE_GROUPS])
    ax.set_xlim(-0.5, len(VALUE_GROUPS) - 0.4)


def ratio_axis(
    ax: Axes,
    low: float,
    high: float,
    ticks: Sequence[float],
    label: str = "rate ratio",
) -> None:
    """A log axis of ratios from ``low`` to ``high``, its ticks at ``ticks``,
    with a line at 1."""
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.axhline(1, color="0.3", lw=0.5, zorder=0)
    ax.set_ylabel(label)


def log_time_axis(
    ax: Axes, low: float, high: float, ticks: Sequence[float], label: str
) -> None:
    """A log time axis from ``low`` to ``high`` (s), its ticks at ``ticks``."""
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(label)


def draw_key(ax: Axes, n_animals: int, extra: Sequence[Line2D] = ()) -> None:
    """The key of a figure in a cell of its own: the two kinds, an animal's
    line, the band over the ``n_animals`` animals, the value over the animals,
    then ``extra``."""
    ax.axis("off")
    handles = [
        Line2D([], [], color=COLORS["SWR"], lw=1.3, label="SWR events"),
        Line2D([], [], color=COLORS["No SWR"], lw=1.3, label="No SWR events"),
        Line2D([], [], color="0.5", lw=0.5, label="each animal"),
        Patch(
            color="0.5",
            alpha=0.25,
            lw=0,
            label=f"95 % band over\nthe {n_animals} animals",
        ),
        Line2D(
            [],
            [],
            color="0.3",
            marker="D",
            ms=3.5,
            lw=1.2,
            label="summary over animals\n(95 % interval)",
        ),  # fmt: skip
        *extra,
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.8,
        labelspacing=0.9,
        borderaxespad=0,
    )


def grid_figure(layout: Sequence[Sequence[str]]) -> tuple[Figure, dict[str, Axes]]:
    """A figure of ``layout``'s rows, each of three cells, one axes per cell.

    Parameters
    ----------
    layout : sequence of sequence of str
        Each row's cells left to right, by name; :data:`KEY` is the key's cell.

    Returns
    -------
    fig : Figure
    axes : dict[str, Axes]
        Each cell's axes, added to the figure in the layout's order.
    """
    n_rows = len(layout)
    height = TOP_CM + n_rows * AXES_HEIGHT_CM + (n_rows - 1) * ROW_GAP_CM + BOTTOM_CM
    fig = plt.figure(figsize=(WIDTH_CM / 2.54, height / 2.54), layout="none")
    grid = fig.add_gridspec(
        n_rows,
        3,
        left=LEFT,
        right=RIGHT,
        top=1 - TOP_CM / height,
        bottom=BOTTOM_CM / height,
        wspace=COLUMN_GAP,
        hspace=ROW_GAP_CM / AXES_HEIGHT_CM,
    )
    axes = {
        cell: fig.add_subplot(grid[r, c])
        for r, row in enumerate(layout)
        for c, cell in enumerate(row)
    }
    return fig, axes


def letter_panels(
    fig: Figure, axes: Mapping[str, Axes], layout: Sequence[Sequence[str]]
) -> dict[str, list[Axes]]:
    """Letter the panels of ``layout`` (every cell but the key) in reading
    order, aligned by row and column (``place_letters``), and check that no
    text or panel runs into another (``check_placement``).

    Returns
    -------
    dict[str, list[Axes]]
        Each letter's axes.
    """
    order = [cell for row in layout for cell in row if cell != KEY]
    letters = {cell: chr(ord("a") + k) for k, cell in enumerate(order)}
    rows = ["".join(letters[c] for c in row if c != KEY) for row in layout]
    columns = [
        "".join(letters[row[c]] for row in layout if c < len(row) and row[c] != KEY)
        for c in range(3)
    ]
    panels = {letters[cell]: [axes[cell]] for cell in order}
    fig.draw_without_rendering()
    place_letters(fig, panels, rows, columns)
    check_placement(fig, panels)
    return panels


def cell_axes(fig: Figure, layout: Sequence[Sequence[str]], cell: str) -> Axes:
    """The axes of a cell of a figure :func:`grid_figure` made of ``layout``."""
    return fig.axes[[c for row in layout for c in row].index(cell)]
