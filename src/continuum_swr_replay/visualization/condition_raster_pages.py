"""The pages of event rasters by condition of a rate series run
(``analysis/replay_models/rate/condition_rasters.py``): working views for the
lab, full-page PNG and PDF, not paper figures.

Two forms of page:

- the kinds in rows (:func:`draw_columns_page`, the rate over the visit, and
  :func:`draw_after_event_page`): a column per condition and clock, a raster
  of each kind, and under them the observed rate of both kinds, a thin line
  per animal and the mean of the animals;
- the conditions in rows (:func:`draw_condition_page`): the kinds (on each
  clock of the page) in columns, a raster row per condition, and in the last
  row the conditions' mean of the animals on one axis, each in the color of
  the bar beside its row: one color scale for steps in an order, distinct
  colors for categories, and shades of each kind's color, darkest at the
  move, for a progression toward or from a move between patches
  (:func:`shades`).

A raster's rows are a sample of visits (or past events), sorted by length (or
by the time left in the visit), a mark at each event start; gray where the
animal is not at the well: on the time since arrival (and since a past
event) after it has left, on the time until leaving before it arrived. White
is not all time at risk: the animal must be still and no event in progress.
With thousands of rows the marks overdraw each other. The mean of the animals is drawn only where every animal
has time at risk. Draw inside :func:`page_style`, and save inside it too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.replay_models.rate import condition_rasters as cr
from continuum_swr_replay.visualization.figure_utilities import WONG
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.publication_style import FULL_WIDTH_CM

__all__ = [
    "CATEGORICAL",
    "LIGHTNESS",
    "PAGE_STYLE",
    "draw_after_event_page",
    "draw_columns_page",
    "draw_condition_page",
    "draw_page",
    "lightness",
    "page_style",
    "shades",
]

#: The pages' matplotlib style (Arial, small text, thin axes).
PAGE_STYLE: dict[str, object] = {
    "font.family": "Arial",
    "font.size": 6,
    "axes.titlesize": 6.5,
    "axes.labelsize": 6.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
}
#: The colors of conditions with no order: Wong's blue, green, purple, black
#: and sky blue, and Tol's olive.
CATEGORICAL = (WONG[5], WONG[3], WONG[7], WONG[0], WONG[2], "#999933")
#: The CIE L* of the darkest and the palest shade of a progression.
LIGHTNESS = (12.0, 78.0)
#: The color behind a raster where the animal is no longer at the well.
_GONE = "0.9"

_CLOCK_LABEL = {
    "arrival": "time since arrival (s)",
    "leaving": "time until leaving (s)",
}
_CLOCK_TITLE = {"arrival": "from arrival", "leaving": "to leaving"}
_NOTE = (
    "Rows: a sample of visits ({n} per animal, or all it has), sorted by length; a mark at each event start; gray: the animal is not at the well\n"
    "(white is not all time at risk: the animal must be still and no event in progress). Bottom: every visit of the column, a line per animal and the mean of animals"
)
_CONDITION_NOTE = (
    "Rows: a sample of each condition's visits ({n} per animal, or all it has), sorted by length; a mark at each event start; gray: the animal is not at the well\n"
    "(white is not all time at risk: the animal must be still and no event in progress). Last row: the conditions on one axis, from every visit of each: the mean of\n"
    "animals where every animal has time at risk, colored as the bar beside its row"
)
_AFTER_EVENT_TITLE = "Rate after an event: do events come in clusters, and does one kind follow the other? (B5, B6)"
_AFTER_EVENT_NOTE = (
    "Rows: a sample of past events ({n} per animal), sorted by the time left in the visit after their end; marks: later starts in the same visit (a start is on the row of\n"
    "each past event within {lag_end:g} s before it); gray: the animal has left. Bottom: every past event, a line per animal and the mean of animals; dashed: the mean of animals of the rate\n"
    "expected from the time since arrival and the visit's reward alone"
)  # fmt: skip


def page_style() -> AbstractContextManager:
    """The pages' style (:data:`PAGE_STYLE`), for drawing and saving."""
    return plt.rc_context(PAGE_STYLE)


def lightness(rgb: np.ndarray) -> np.ndarray:
    """CIE L* (0 black, 100 white) of sRGB colors, shape ``(n, 3)`` to ``(n,)``."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array([0.2126, 0.7152, 0.0722])
    return 116 * np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16 / 116) - 16


def shades(kind: str, n: int, dark_first: bool) -> np.ndarray:
    """``n`` shades of the kind's color for a progression of conditions, in
    equal steps of lightness over :data:`LIGHTNESS`, from dark to pale (or
    pale to dark), shape ``(n, 3)``."""
    fine = LinearSegmentedColormap.from_list(
        "shades", ["black", to_rgb(COLORS[kind]), "white"]
    )(np.linspace(0, 1, 1024))[:, :3]
    colors = fine[np.searchsorted(lightness(fine), np.linspace(*LIGHTNESS, n))]
    return colors if dark_first else colors[::-1]


def _mark(n_rows: int) -> dict:
    """The mark of an event start: shorter with more rows, never under 0.9 pt
    (a raster of no row has no mark)."""
    return {
        "marker": "|",
        "s": max(0.9, 2.2 * (200 / max(n_rows, 1)) ** 0.5) ** 2,
        "linewidths": 0.6 if n_rows <= 300 else 0.4,
    }


def _draw_raster(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    shown: np.ndarray,
    kind: str,
    clock: str,
    end: float,
) -> None:
    """The starts of ``kind`` in the visits ``shown`` (bottom to top) on ``clock``."""
    events = tables["events"]
    length = tables["visits"]["length_s"].to_numpy()
    sign = 1 if clock == "arrival" else -1
    row = pd.Series(np.arange(len(shown)), index=shown)
    of = events[events["v"].isin(shown) & (events["kind"] == kind)]
    t = of[cr.CLOCK_COLUMNS[clock]].to_numpy()
    ax.scatter(
        (sign * t)[t < end],
        row[of["v"]].to_numpy()[t < end],
        color=COLORS[kind],
        zorder=3,
        **_mark(len(shown)),
    )
    edge = np.minimum(length[shown], end) * sign  # the visit's end, or its start
    ax.fill_betweenx(
        np.arange(len(shown)), edge, sign * end, step="mid", color=_GONE, linewidth=0,
        zorder=1,
    )  # fmt: skip
    ax.set_xlim((0, end) if clock == "arrival" else (-end, 0))
    ticks = np.arange(0, end, 2)
    ax.set_xticks(ticks if clock == "arrival" else -ticks[::-1])
    ax.set_ylim(-0.5, max(len(shown), 1) - 0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelbottom=False, length=2)


def _count_starts(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    mask: np.ndarray,
    kind: str,
    clock: str,
    end: float,
) -> None:
    """The number of starts of ``kind`` in the window in every visit of
    ``mask``, written in the gray."""
    n = cr.count_starts(tables["events"], mask, kind, clock, end)
    side = (
        {"x": 0.98, "ha": "right"} if clock == "arrival" else {"x": 0.02, "ha": "left"}
    )
    ax.text(
        y=0.03, s=f"{n:,} starts in all visits", transform=ax.transAxes, va="bottom",
        fontsize=4.5, color=COLORS[kind], zorder=5, **side,
    )  # fmt: skip


def _draw_rate(ax: Axes, x: np.ndarray, rates: Mapping[str, np.ndarray]) -> None:
    for kind in cr.KINDS:
        ax.plot(x, rates[kind].T, color=COLORS[kind], lw=0.4, alpha=0.45)
        ax.plot(x, cr.mean_of_animals(rates[kind]), color=COLORS[kind], lw=1.3)
    ax.tick_params(length=2)


def _add_heading(fig: Figure, title: str, note: str) -> None:
    """The page's heading: a title line, then the note under it, each at a
    fixed distance (cm) from the top."""
    height = fig.get_figheight() * 2.54
    fig.text(0.005, 1 - 0.05 / height, title, ha="left", va="top", fontsize=7.5,
             fontweight="bold")  # fmt: skip
    fig.text(0.005, 1 - 0.43 / height, note, ha="left", va="top", fontsize=6,
             color="0.25", linespacing=1.15)  # fmt: skip


def _layout(n_columns: int) -> tuple[Figure, np.ndarray]:
    fig, axes = plt.subplots(
        3, n_columns, figsize=(FULL_WIDTH_CM / 2.54, 9.5 / 2.54), squeeze=False,
        gridspec_kw={"height_ratios": [1, 1, 0.8]},
    )  # fmt: skip
    fig.subplots_adjust(
        left=0.105, right=0.99, top=0.80, bottom=0.11, wspace=0.12, hspace=0.12
    )
    return fig, axes


def _finish(
    axes: np.ndarray, x_labels: Sequence[str], row_label: str, rate_label: str
) -> None:
    top = max(ax.get_ylim()[1] for ax in axes[2])
    for ax, label in zip(axes[2], x_labels, strict=True):
        ax.set_ylim(0, top)
        ax.set_xlabel(label)
    for ax in axes[2, 1:]:
        ax.tick_params(labelleft=False)
    axes[2, 0].set_ylabel(rate_label)
    for ax, kind in zip(axes[:2, 0], cr.KINDS, strict=True):
        ax.set_ylabel(row_label.format(kind=kind), color=COLORS[kind])


def draw_columns_page(
    tables: Mapping[str, pd.DataFrame],
    page: cr.RasterPage,
    *,
    per_animal: int = cr.PER_ANIMAL,
    seed: int = cr.SEED,
) -> Figure:
    """A page with the kinds in rows: a column per condition and clock of
    ``page``, its visits sampled from one generator seeded with ``seed``, in
    the columns' order (``condition_rasters.sample_visits``).

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
        ``condition_rasters.join_animals``' tables.
    page : condition_rasters.RasterPage
    per_animal, seed : int
    """
    rng = np.random.default_rng(seed)
    ends = page.ends_s()
    columns = [
        (f"{title}, {_CLOCK_TITLE[clock]}", mask, clock)
        for title, mask in page.conditions
        for clock in page.clocks
    ]
    fig, axes = _layout(len(columns))
    for c, (title, mask, clock) in enumerate(columns):
        mask = np.asarray(mask, bool)
        shown = cr.sample_visits(tables["visits"], mask, rng, per_animal)
        for ax, kind in zip(axes[:2, c], cr.KINDS, strict=True):
            _draw_raster(ax, tables, shown, kind, clock, ends[clock])
            _count_starts(ax, tables, mask, kind, clock, ends[clock])
        axes[0, c].set_title(
            f"{title}\n{len(shown):,} of {int(mask.sum()):,} visits", pad=3
        )
        _draw_rate(axes[2, c], *cr.condition_rates(tables, mask, clock, ends[clock]))
        axes[2, c].set_xlim(axes[0, c].get_xlim())
        axes[2, c].set_xticks(axes[0, c].get_xticks())
    _finish(
        axes,
        [_CLOCK_LABEL[clock] for _, _, clock in columns],
        "{kind}\nsample of visits,\nby length",
        "starts per s at risk\n(every visit)",
    )
    _add_heading(fig, page.title, _NOTE.format(n=per_animal))
    return fig


def draw_condition_page(
    tables: Mapping[str, pd.DataFrame],
    page: cr.RasterPage,
    *,
    per_animal: int = cr.PER_ANIMAL,
    seed: int = cr.SEED,
) -> Figure:
    """A page with the conditions in rows: the kinds (on each clock of
    ``page``) in columns, a raster row per condition (its visits sampled from
    one generator seeded with ``seed``, in the conditions' order), and under
    each column the conditions' mean of the animals on one axis.

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
        ``condition_rasters.join_animals``' tables.
    page : condition_rasters.RasterPage
    per_animal, seed : int
    """
    rng = np.random.default_rng(seed)
    ends = page.ends_s()
    titles = [title for title, _ in page.conditions]
    n = len(titles)
    if page.darkest not in (None, *cr.DARKEST):
        raise ValueError(
            f"page {page.name!r}: darkest is one of {cr.DARKEST} or None, not "
            f"{page.darkest!r}"
        )
    if page.darkest is None:  # one color per condition, the same for both kinds
        one = (
            list(colormaps["viridis"](np.linspace(0, 0.9, n)))
            if page.ordered
            else list(CATEGORICAL[:n])
        )
        colors = {kind: dict(zip(titles, one, strict=True)) for kind in cr.KINDS}
    else:  # a progression: shades of each kind's color
        colors = {
            kind: dict(
                zip(titles, shades(kind, n, page.darkest == "first"), strict=True)
            )
            for kind in cr.KINDS
        }
    on_top = {
        title: (n - i if page.darkest == "first" else i)
        for i, title in enumerate(titles)
    }
    panels = [(clock, kind) for clock in page.clocks for kind in cr.KINDS]
    raster_cm, rate_cm, head_cm, foot_cm = (2.6 if n <= 3 else 2.0), 3.0, 1.75, 1.0
    height = head_cm + n * raster_cm * 1.08 + rate_cm + foot_cm
    fig, axes = plt.subplots(
        n + 1, len(panels), figsize=(FULL_WIDTH_CM / 2.54, height / 2.54), squeeze=False,
        gridspec_kw={"height_ratios": [raster_cm] * n + [rate_cm]},
    )  # fmt: skip
    fig.subplots_adjust(left=0.19, right=0.99, top=1 - head_cm / height,
                        bottom=foot_cm / height, wspace=0.08, hspace=0.1)  # fmt: skip
    for r, (title, mask) in enumerate(page.conditions):
        mask = np.asarray(mask, bool)
        shown = cr.sample_visits(tables["visits"], mask, rng, per_animal)
        for c, (clock, kind) in enumerate(panels):
            _draw_raster(axes[r, c], tables, shown, kind, clock, ends[clock])
            _count_starts(axes[r, c], tables, mask, kind, clock, ends[clock])
            x, rates = cr.condition_rates(tables, mask, clock, ends[clock])
            axes[n, c].plot(
                x, cr.mean_of_animals(rates[kind]), color=colors[kind][title],
                lw=1.2 if page.darkest is None else 1.5, zorder=2 + 0.1 * on_top[title],
            )  # fmt: skip
            if c == 0 or page.darkest is not None:  # with shades, each kind's own
                axes[r, c].plot(
                    [-0.02, -0.02], [0, 1], transform=axes[r, c].transAxes,
                    color=colors[kind][title], lw=2.5, solid_capstyle="butt",
                    clip_on=False,
                )  # fmt: skip
        axes[r, 0].text(
            -0.045, 0.5, f"{title}\n{len(shown):,} of {int(mask.sum()):,} visits",
            transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=6.5,
            linespacing=1.1,
        )  # fmt: skip
    top = max(ax.get_ylim()[1] for ax in axes[n])
    for c, (clock, kind) in enumerate(panels):
        title = kind if len(page.clocks) == 1 else f"{kind}, {_CLOCK_TITLE[clock]}"
        axes[0, c].set_title(title, color=COLORS[kind], fontsize=7.5, pad=3)
        axes[n, c].set(
            xlim=axes[0, c].get_xlim(), xticks=axes[0, c].get_xticks(), ylim=(0, top),
            xlabel=_CLOCK_LABEL[clock],
        )  # fmt: skip
        axes[n, c].tick_params(length=2, labelleft=c == 0)
    axes[n, 0].set_ylabel("starts per s at risk\n(every visit,\nmean of animals)")
    _add_heading(fig, page.title, _CONDITION_NOTE.format(n=per_animal))
    return fig


def draw_page(
    tables: Mapping[str, pd.DataFrame],
    page: cr.RasterPage,
    *,
    per_animal: int = cr.PER_ANIMAL,
    seed: int = cr.SEED,
) -> Figure:
    """``page`` in its form (:attr:`RasterPage.kinds_in_rows`)."""
    draw = draw_columns_page if page.kinds_in_rows else draw_condition_page
    return draw(tables, page, per_animal=per_animal, seed=seed)


def draw_after_event_page(
    tables: Mapping[str, pd.DataFrame],
    *,
    per_animal: int = cr.PER_ANIMAL,
    seed: int = cr.SEED,
) -> Figure:
    """The starts of each kind by the time since the end of a past event of
    each kind (a column per kind of the past event), on the rate models'
    clock, with the rate expected from the time since arrival and the visit's
    reward alone (dashed). The past events are sampled from one generator
    seeded with ``seed``, the kinds' columns in order; a kind with no past
    event has empty panels."""
    references = tables["after_event_references"]
    left = references["left_s"].to_numpy()
    rng = np.random.default_rng(seed)
    fig, axes = _layout(2)
    end = cr.LAG_END_S
    for c, reference in enumerate(cr.KINDS):
        shown = cr.sample_past_events(references, reference, rng, per_animal)
        row = pd.Series(np.arange(len(shown)), index=shown)
        after = cr.after_event_rates(tables, reference)
        for ax, kind in zip(axes[:2, c], cr.KINDS, strict=True):
            these = cr.after_event_pairs_of(tables, reference, kind)
            drawn = these[these["reference"].isin(shown)]
            ax.scatter(drawn["lag_s"], row[drawn["reference"]].to_numpy(),
                       color=COLORS[kind], zorder=3, **_mark(len(shown)))  # fmt: skip
            ax.fill_betweenx(np.arange(len(shown)), np.minimum(left[shown], end), end,
                             step="mid", color=_GONE, linewidth=0, zorder=1)  # fmt: skip
            ax.set(xlim=(0, end), ylim=(-0.5, max(len(shown), 1) - 0.5), yticks=[])
            ax.spines["left"].set_visible(False)
            ax.tick_params(labelbottom=False, length=2)
            ax.text(0.98, 0.03, f"{these['start'].nunique():,} starts in all",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=4.5,
                    color=COLORS[kind], zorder=5)  # fmt: skip
            axes[2, c].plot(after.x, cr.mean_of_animals(after.expected[kind]),
                            color=COLORS[kind], lw=0.7, ls=(0, (3, 2)))  # fmt: skip
        n_events = int((references["kind"] == reference).sum())
        axes[0, c].set_title(
            f"after a past {reference} event\n{len(shown):,} of {n_events:,} events",
            pad=3,
        )
        _draw_rate(axes[2, c], after.x, after.rates)
        axes[2, c].set_xlim(0, end)
    _finish(
        axes,
        ["time since the past event's end (s)"] * 2,
        "{kind} starts\nafter a sample\nof past events",
        "starts per s at risk\n(every event)",
    )
    _add_heading(
        fig,
        _AFTER_EVENT_TITLE,
        _AFTER_EVENT_NOTE.format(n=per_animal, lag_end=cr.LAG_END_S),
    )
    return fig
