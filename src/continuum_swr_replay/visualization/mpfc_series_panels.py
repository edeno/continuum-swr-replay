"""Drawing of the mPFC series' Figure 7 draft
(``scripts/figures/generate_figure07.py``). Pure drawing: the rasters,
the rates and the choice of cells are ``analysis.replay_models.mpfc``'s
(``event_rasters``, ``example_cells``), the curves and shares are the run's
stored readings.

The two kinds in their colors (``series_figure_standards.KINDS``, No SWR first),
a thin line or a dot per animal and the mean over the animals, rate changes
drawn as ``exp`` of the stored log rate change.

The figure's panels are drawn here (an example column of panel a,
:func:`draw_example`, with the axes of its columns, :func:`example_axes`;
panels b to h, :func:`draw_images` to :func:`draw_heldout`; the kinds'
legend, :func:`draw_legend`), each into the axes it is given, from what the
script read; the script reads the run, lays the figure out (its grid, sizes
and letters) and checks it. The gallery of candidate example units
(``mpfc_example_gallery``) draws its pages from the same example columns.
Nothing here reads a run or a file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.replay_models.mpfc import (
    example_cells as ex,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    io as msio,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.analysis.replay_models.mpfc.event_rasters import (
    DIFFERENCE,
    KERNELS,
    RIPPLE_ONLY,
    EventRaster,
    Example,
)
from continuum_swr_replay.visualization.heldout_gain_panels import (
    MEAN_OFFSET,
    NEUTRAL_DOTS,
    draw_animal_gain,
    draw_zero_line,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.presentation_style import presentation_scale
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.raster_panels import OUTSIDE_COLOR
from continuum_swr_replay.visualization.series_figure_standards import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    KINDS,
    MEAN_LW,
    check_drawn_summary,
    draw_band,
    draw_kind_legend,
    set_title,
)

__all__ = [
    "BAR_LABEL",
    "DEPENDENCE_PAIRS",
    "DIFFERENCE",
    "EXAMPLE_ROWS",
    "EXAMPLE_GAP",
    "BOTTOM_IN",
    "LEFT",
    "RIGHT",
    "ROW_HEIGHTS",
    "STACK_GAP",
    "TOP_IN",
    "example_axes",
    "stack_height",
    "Example",
    "HELDOUT_GROUP_GAP",
    "HeldoutAxis",
    "IMAGE_CMAP",
    "JOINT",
    "KERNELS",
    "KINDS_MODEL",
    "KIND_COLORS",
    "LFP_ONLY_MODEL",
    "PEAK_EDGES",
    "PanelInputs",
    "RELATIVE_LABEL",
    "RIPPLE_ONLY",
    "LAG_TICKS_MS",
    "SHARE_GROUPS",
    "SPREAD_KINDS",
    "animal_mark",
    "draw_animal_shares",
    "draw_dependence",
    "draw_example",
    "draw_legend",
    "draw_heldout",
    "draw_images",
    "draw_kernel_image",
    "draw_kernels",
    "draw_lag_rates",
    "draw_peak_scatter",
    "draw_peak_times",
    "draw_population",
    "draw_population_panel",
    "draw_shares",
    "draw_similarity",
    "times_formatter",
    "draw_raster",
    "image_norm",
    "lag_axis",
    "label_below",
]

#: The SWRs without a non-local event (``E_lfp_only``): their color (their
#: name, ``RIPPLE_ONLY``, is ``event_rasters``'). ``palettes.COLORS`` has no
#: entry for them, so a neutral dark gray
#: (``heldout_gain_panels.NEUTRAL_DOTS``).
RIPPLE_ONLY_COLOR = NEUTRAL_DOTS
#: Every kind a panel may draw, by name: its color.
KIND_COLORS = {**KINDS, RIPPLE_ONLY: RIPPLE_ONLY_COLOR}

#: The lag axis' ticks (ms) and limits: the kernel's window.
LAG_TICKS_MS = (-250, 0, 250)
LAG_LIMITS_MS = (-250, 250)
#: The most a kernel's axis reaches each way from 1x (a rate change).
KERNEL_REACH = 8.0
#: The gap between a raster's two blocks, as a share of its rows.
BLOCK_GAP = 0.04
#: The diverging color map of the kernel images, centered at a rate change of 1.
IMAGE_CMAP = "RdBu_r"


def lag_axis(ax: Axes, label: bool = True) -> None:
    """The kernel window's linear lag axis in ms, its ticks, its label."""
    ax.set_xlim(*LAG_LIMITS_MS)
    ax.xaxis.set_major_locator(mticker.FixedLocator(LAG_TICKS_MS))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Time from event start (ms)" if label else "")


def draw_raster(ax: Axes, rasters: Mapping[str, EventRaster]) -> None:
    """A cell's raster: one row per event, each kind's events a block in time
    order from the top (No SWR above SWR), each spike a short tick in the
    kind's color; a lag with no row of the cell's fit gray
    (``raster_panels.OUTSIDE_COLOR``: no data, not "no spike"); a bar of the
    kind's color left of each block names it, its number of events beside it.

    Parameters
    ----------
    ax : Axes
    rasters : Mapping[str, EventRaster]
        By kind (``"No SWR"``, ``"SWR"``).

    Notes
    -----
    The spikes and the no-data image are rasterized. Artists carry ``gid``
    ``"<kind>|spikes"``, ``"<kind>|no data"`` and ``"<kind>|block"``.
    """
    n_total = sum(len(r.events) for r in rasters.values())
    gap = max(1.0, BLOCK_GAP * n_total)
    top = 0.0
    no_data = ListedColormap([OUTSIDE_COLOR])
    for kind, raster in rasters.items():
        n = len(raster.events)
        edges_ms = 1e3 * raster.lag_edges
        if n:
            missing = np.ma.masked_where(raster.has_row, np.ones(raster.has_row.shape))
            image = ax.imshow(
                missing, cmap=no_data, aspect="auto", interpolation="nearest",
                extent=(edges_ms[0], edges_ms[-1], top + n, top), zorder=1,
            )  # fmt: skip
            image.set_rasterized(True)
            image.set_gid(f"{kind}|no data")
            row, lag = np.nonzero(raster.spikes > 0)
            centers = 0.5 * (edges_ms[:-1] + edges_ms[1:])
            ax.scatter(
                centers[lag], top + row + 0.5, marker="|", s=1.2, linewidths=0.35,
                color=KIND_COLORS[kind], rasterized=True, zorder=2, gid=f"{kind}|spikes",
            )  # fmt: skip
        ax.plot(
            [-0.04, -0.04], [top, top + n], transform=ax.get_yaxis_transform(),
            color=KIND_COLORS[kind], lw=1.5, clip_on=False, solid_capstyle="butt",
            gid=f"{kind}|block",
        )  # fmt: skip
        ax.text(
            -0.07, top + n / 2, f"{n}", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=SMALL_SIZE,
            color=KIND_COLORS[kind], gid=f"{kind}|events",
        )  # fmt: skip
        top += n + gap
    ax.set_ylim(top - gap, 0)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    lag_axis(ax, label=False)
    ax.tick_params(labelbottom=False)


def draw_lag_rates(
    ax: Axes,
    observed: Mapping[str, pd.DataFrame],
    fitted: Mapping[str, pd.DataFrame],
) -> None:
    """The cell's observed firing rate around each kind's events as a
    histogram (translucent filled steps, both kinds on the same axes, so
    that each reads through the other) and the model's smooth rate on top (a
    line per kind, the kernel's band carried onto it, light); the y axis
    from 0. A bin without data (a NaN rate) is left out, a gap.

    Parameters
    ----------
    ax : Axes
    observed : Mapping[str, pd.DataFrame]
        By kind: ``event_rasters.joined_lag_rates`` (``lo``, ``hi`` in s,
        ``observed_hz``), contiguous bins.
    fitted : Mapping[str, pd.DataFrame]
        By kind: ``event_rasters.fitted_lag_rate`` (``point`` in s,
        ``fitted_hz``, ``low_hz``, ``high_hz``).
    """
    for kind, color in ((k, KIND_COLORS[k]) for k in observed):
        bins = observed[kind]
        edges = 1e3 * np.append(bins["lo"].to_numpy(float), bins["hi"].iloc[-1])
        # a bin with no data (NaN) is a gap, not a bar at 0 Hz
        values = bins["observed_hz"].to_numpy(float)
        ax.stairs(
            values, edges, fill=True, color=color, alpha=0.25, lw=0,
            gid=f"{kind}|observed",
        )  # fmt: skip
        ax.stairs(values, edges, color=color, lw=0.5, alpha=0.7, gid=f"{kind}|bins")
    for kind, color in ((k, KIND_COLORS[k]) for k in fitted):
        table = fitted[kind]
        x = 1e3 * table["point"].to_numpy(dtype=float)
        ax.fill_between(
            x, table["low_hz"], table["high_hz"], color=color, alpha=0.12, lw=0,
            gid=f"{kind}|band",
        )  # fmt: skip
        ax.plot(x, table["fitted_hz"], color=color, lw=1.0, gid=f"{kind}|fitted")
    lag_axis(ax, label=False)
    ax.tick_params(labelbottom=False)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(2, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))


def times_formatter() -> mticker.FuncFormatter:
    """Tick labels of a rate change that carry their unit: ``0.5×``, ``1×``,
    ``2×`` (2× is twice the baseline)."""
    return mticker.FuncFormatter(lambda v, _: f"{v:g}×")


def draw_kernels(ax: Axes, curves: Mapping[str, pd.DataFrame]) -> None:
    """Each kind's fitted kernel as a rate change (``exp`` of the stored log
    rate change) with its simultaneous band, on a log axis with a dashed
    line at 1.

    Parameters
    ----------
    ax : Axes
    curves : Mapping[str, pd.DataFrame]
        By kind: the cell's rows of ``kernel_curves`` (``lag_s``,
        ``estimate``, ``low``, ``high``).
    """
    for kind, color in ((k, KIND_COLORS[k]) for k in curves):
        table = curves[kind].sort_values("lag_s")
        x = 1e3 * table["lag_s"].to_numpy(dtype=float)
        draw_band(
            ax, x, np.exp(table["low"]), np.exp(table["high"]), color, f"{kind}|band"
        )
        ax.plot(x, np.exp(table["estimate"]), color=color, lw=0.9, gid=f"{kind}|kernel")
    ax.set_yscale("log")
    ax.axhline(1, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)
    low, high = ax.get_ylim()
    # symmetric about 1x; a band is cut at KERNEL_REACH each way, a kernel
    # never: the axis always holds every kernel drawn, with a margin
    curve = max(
        float(np.nanmax(np.abs(np.asarray(table["estimate"], dtype=float))))
        for table in curves.values()
    )
    band = min(max(np.log(high), -np.log(low)), np.log(KERNEL_REACH))
    reach = max(band, 1.1 * curve, np.log(1.5))
    ax.set_ylim(np.exp(-reach), np.exp(reach))
    # at most three ticks: 1x and a power of 2 each way, clear of the ends
    k = min(3, int(np.floor(0.8 * reach / np.log(2))))
    ticks = [2.0**-k, 1.0, 2.0**k] if k >= 1 else [1.0]
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(times_formatter())
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    lag_axis(ax, label=False)


def image_norm(limit: float) -> TwoSlopeNorm:
    """The kernel images' color scale on the log rate change: centered at 0
    (a rate change of 1), from ``-limit`` to ``limit``."""
    return TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)


def draw_kernel_image(
    ax: Axes, lags_s: np.ndarray, matrix: np.ndarray, norm: TwoSlopeNorm
):
    """One kind's kernels of every cell as an image: a row per cell (in the
    given order, the first at the top), a column per lag, the log rate
    change on the diverging scale ``norm`` (values beyond its ends take the
    end colors).

    Returns
    -------
    AxesImage
    """
    step = 1e3 * float(np.median(np.diff(lags_s)))
    left, right = 1e3 * lags_s[0] - step / 2, 1e3 * lags_s[-1] + step / 2
    image = ax.imshow(
        matrix, cmap=IMAGE_CMAP, norm=norm, aspect="auto", interpolation="nearest",
        extent=(left, right, matrix.shape[0], 0),
    )  # fmt: skip
    image.set_rasterized(True)
    lag_axis(ax)
    return image


def draw_peak_scatter(ax: Axes, swr: np.ndarray, no_swr: np.ndarray) -> None:
    """Each cell's peak log rate change for SWR events against No SWR
    events, as rate changes on log axes (a point per cell, small and
    translucent), with the identity line and the lines at 1."""
    x, y = np.exp(no_swr), np.exp(swr)
    ax.scatter(x, y, s=1.5, lw=0, color="0.2", alpha=0.35, rasterized=True, gid="units")
    ax.set_xscale("log")
    ax.set_yscale("log")
    finite = np.concatenate([x[np.isfinite(x)], y[np.isfinite(y)]])
    reach = float(np.max(np.abs(np.log(finite)))) * 1.05
    ax.set_xlim(np.exp(-reach), np.exp(reach))
    ax.set_ylim(np.exp(-reach), np.exp(reach))
    ax.plot(
        [np.exp(-reach), np.exp(reach)], [np.exp(-reach), np.exp(reach)],
        color=REFERENCE_COLOR, lw=0.6, ls="--", gid="identity",
    )  # fmt: skip
    ax.axhline(1, color=REFERENCE_COLOR, lw=0.5, zorder=0)
    ax.axvline(1, color=REFERENCE_COLOR, lw=0.5, zorder=0)
    for axis in (ax.xaxis, ax.yaxis):
        # 0.2 and 5, not 0.3 and 3: on this small square the labels of 0.3
        # and 1 touch
        axis.set_major_locator(mticker.FixedLocator([0.2, 1, 5]))
        axis.set_major_formatter(times_formatter())
        axis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Largest change in firing rate\naround No SWR events")
    ax.set_ylabel("Largest change in firing\nrate around SWR events")
    ax.set_aspect("equal", adjustable="box", anchor="E")


def animal_mark(animals: pd.Series, summary: pd.Series) -> pd.Series:
    """The animal mark ``heldout_gain_panels.draw_animal_gain`` draws: a dot
    per animal (``animals``, each animal's value by animal) and the summary
    over the animals (``summary``' ``estimate``, ``low``, ``high``)."""
    return pd.Series(
        {
            "animals": animals.to_numpy(dtype=float),
            "animal_names": list(animals.index),
            "estimate": float(summary["estimate"]),
            "ci_low": float(summary["low"]),
            "ci_high": float(summary["high"]),
        }
    )


def draw_animal_shares(
    ax: Axes,
    groups: Sequence[tuple[str, pd.Series, pd.Series, str]],
) -> None:
    """Values in groups: a dot per animal and, beside them, the mean over the
    animals with its interval in black (``heldout_gain_panels.draw_animal_gain``).

    Parameters
    ----------
    ax : Axes
    groups : sequence of (label, per animal, summary, color)
        ``per animal``: each animal's value by animal; ``summary``: the
        summary over the animals' ``estimate``, ``low``, ``high``.
    """
    for x, (_, animals, summary, color) in enumerate(groups):
        draw_animal_gain(ax, x, animal_mark(animals, summary), color, spread=True)
    ax.set_xticks(range(len(groups)), [label for label, *_ in groups])
    ax.set_xlim(-0.5, len(groups) - 0.4)


def draw_population(
    ax: Axes,
    over: pd.DataFrame,
    animals: pd.DataFrame,
    reading: str,
    floor: str | None = None,
    ratio: bool = False,
) -> None:
    """One reading of the kernels over the cells by lag, both kinds: a thin
    line per animal (the mean of its days), the mean over the animals thick
    with its simultaneous band, and, with ``floor``, that reading's mean over
    the animals dashed in the kind's color (the noise floor of an SD).

    Parameters
    ----------
    ax : Axes
    over : pd.DataFrame
        ``kernel_curves__over_animals`` of one model, its rows by kind:
        ``kind_label`` (``"No SWR"``, ``"SWR"``), ``reading``, ``lag_s``,
        ``estimate``, ``low``, ``high``.
    animals : pd.DataFrame
        ``kernel_curves__spread_over_days`` of the same model, with
        ``kind_label``: ``animal``, ``reading``, ``lag_s``, ``day_mean``.
    reading, floor : str
    ratio : bool, optional
        Draw ``exp`` of the values (a log rate change as the rate relative to
        baseline) on a log axis with ``×`` ticks and the dashed line at 1.
    """
    f = np.exp if ratio else np.asarray
    for kind, color in KINDS.items():
        mine = animals[
            (animals["kind_label"] == kind) & (animals["reading"] == reading)
        ]
        for animal, rows in mine.groupby("animal"):
            rows = rows.sort_values("lag_s")
            ax.plot(
                1e3 * rows["lag_s"], f(rows["day_mean"]), color=color, lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA, gid=f"{kind}|{animal}",
            )  # fmt: skip
        mean = over[(over["kind_label"] == kind) & (over["reading"] == reading)]
        mean = mean.sort_values("lag_s")
        x = 1e3 * mean["lag_s"]
        draw_band(ax, x, f(mean["low"]), f(mean["high"]), color, f"{kind}|band")
        ax.plot(
            x, f(mean["estimate"]), color=color, lw=MEAN_LW, gid=f"{kind}|over animals"
        )
        if floor is not None:
            noise = over[(over["kind_label"] == kind) & (over["reading"] == floor)]
            noise = noise.sort_values("lag_s")
            ax.plot(
                1e3 * noise["lag_s"], f(noise["estimate"]), color=color, lw=0.7,
                ls="--", alpha=0.8, gid=f"{kind}|noise floor",
            )  # fmt: skip
    if ratio:
        ax.set_yscale("log")
        ax.axhline(1, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)
        ax.yaxis.set_major_locator(mticker.FixedLocator([0.8, 0.9, 1, 1.1, 1.25]))
        ax.yaxis.set_major_formatter(times_formatter())
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    lag_axis(ax)


def draw_peak_times(
    ax: Axes, hist: pd.DataFrame, medians: pd.DataFrame, terms: Mapping[str, str]
) -> None:
    """The responding cells' peak times: each kind's histogram (the mean of
    the animals' shares, ``summaries.peak_time_histogram``) as
    translucent filled steps on the same axes, and above it a strip with a
    dot per animal at its median peak time (the mean of its days' medians)
    and a bar at the mean of the animals' medians, one line per kind.

    Parameters
    ----------
    ax : Axes
    hist, medians : pd.DataFrame
        ``peak_time_histogram``'s two tables.
    terms : Mapping[str, str]
        Kind -> term.
    """
    top = 0.0
    for kind, term in terms.items():
        rows = hist[hist["term"] == term].sort_values("lo")
        edges = 1e3 * np.append(rows["lo"].to_numpy(float), rows["hi"].iloc[-1])
        values = rows["share"].to_numpy(float)
        top = max(top, float(np.nanmax(values)))
        ax.stairs(
            values, edges, fill=True, color=KIND_COLORS[kind], alpha=0.3, lw=0,
            gid=f"{kind}|peak times",
        )  # fmt: skip
        ax.stairs(values, edges, color=KIND_COLORS[kind], lw=0.6, gid=f"{kind}|outline")
    strip = {kind: top * (1.12 + 0.1 * k) for k, kind in enumerate(terms)}
    for kind, term in terms.items():
        mine = medians[medians["term"] == term]
        y = strip[kind]
        ax.scatter(
            1e3 * mine["median_peak_lag_s"], np.full(len(mine), y), s=5, lw=0,
            color=KIND_COLORS[kind], zorder=3, gid=f"{kind}|animal medians",
        )  # fmt: skip
        if len(mine):
            ax.plot(
                [1e3 * mine["mean_over_animals"].iloc[0]] * 2,
                [y - 0.035 * top, y + 0.035 * top], color="black", lw=1.0,
                gid=f"{kind}|mean of medians",
            )  # fmt: skip
    ax.set_ylim(0, top * 1.4)
    lag_axis(ax)
    ax.set_xlabel("Time of the largest change\nfrom event start (ms)")


# --- Figure 7's panels -----------------------------------------------------------------
#
# The panel functions of ``scripts/figures/generate_figure07.py``: each draws
# into the axes it is given, from what the script read (its ``Inputs``,
# :class:`PanelInputs` here) or one example unit (:class:`Example`).

#: The model of the kinds (panels a to e), of the weighted terms (g) and of
#: the SWRs without a non-local event (e), declared in
#: ``summaries`` with the terms (the mpfc summary reads them too).
KINDS_MODEL, JOINT, LFP_ONLY_MODEL = mss.KINDS_MODEL, mss.JOINT, mss.LFP_ONLY_MODEL
#: Each kind's kernel term (``KERNELS``) and the kinds' difference
#: (``DIFFERENCE``) are ``event_rasters``', with the one cell
#: (:class:`Example`) panel a draws.
#: The curves of panel d's spread: (model, term) -> kind.
SPREAD_KINDS = {
    (KINDS_MODEL, KERNELS["No SWR"]): "No SWR",
    (KINDS_MODEL, KERNELS["SWR"]): "SWR",
}
#: The bootstrap of the similarity summary over the animals (the mpfc
#: summary's too).
N_DRAWS, SEED = mss.SIMILARITY_DRAWS, mss.SIMILARITY_SEED

#: Panel e's groups: label, model, term, color.
SHARE_GROUPS = (
    ("No\nSWR", KINDS_MODEL, KERNELS["No SWR"], KINDS["No SWR"]),
    ("SWR", KINDS_MODEL, KERNELS["SWR"], KINDS["SWR"]),
    ("SWR ≠\nNo SWR", KINDS_MODEL, DIFFERENCE, NEUTRAL_DOTS),
    (
        "SWR without\na non-local\nevent",
        LFP_ONLY_MODEL,
        mss.LFP_ONLY_KERNEL,
        REFERENCE_COLOR,
    ),
)
#: Panel g's pairs: label and the weight of the weighted kernels
#: (``summaries.weighted_term``: ``k(E_swr:<weight>)`` and
#: ``k(E_noswr:<weight>)`` of ``joint``). A weight the model gains (the arm of
#: the previous well, the arms of the other patches) is one more line.
DEPENDENCE_PAIRS = (
    ("Content on the\ncurrent arm", mss.CONTENT_WEIGHT),
    ("Reward on\nthis visit", mss.REWARD_WEIGHT),
)


@dataclass(frozen=True)
class HeldoutAxis:
    """A held-out panel's symmetric log x axis (nats per held-out spike):
    linear within ``linear`` of zero, its limits, labeled ticks and unlabeled
    ``minor`` ticks (labels there would run into their neighbors on a narrow
    axis); its rows at 0, 1, ... down the y axis, with
    :data:`HELDOUT_GROUP_GAP` more room after row ``group_end`` (none when
    ``None``)."""

    limits: tuple[float, float]
    ticks: tuple[float, ...]
    minor: tuple[float, ...]
    linear: float = 0.001
    group_end: int | None = None


HELDOUT_GROUP_GAP = 0.5

#: Panel a's rows, top to bottom (:data:`ROW_HEIGHTS` gives each its height):
#: any one can be left out and the column is laid out without it.
EXAMPLE_ROWS = ("raster", "rate", "kernel")
#: The figure's and the gallery's page margins: the left and right edges
#: (shares of the width) and the room above and below the columns (in).
LEFT, RIGHT = 0.075, 0.975
TOP_IN, BOTTOM_IN = 0.36, 0.42
#: The height (in) of each of panel a's rows (:data:`EXAMPLE_ROWS`, top to
#: bottom: any one can be left out there and the column is laid out without
#: it) and the gap between them.
ROW_HEIGHTS = {"raster": 0.76, "rate": 0.39, "kernel": 0.39}
STACK_GAP = 0.05
#: The gap between example columns (a share of a column's width).
EXAMPLE_GAP = 0.5
#: Panel d's peak-time bins (s): two points of the 10 ms reading grid a bin
#: (20 ms), the last bin holding the grid's last point alone.
PEAK_EDGES = np.round(np.arange(-0.245, 0.2551, 0.02), 3)
#: The y label of every rate change, and its ticks' unit (``times_formatter``).
RELATIVE_LABEL = "Firing rate\nrelative to\nbaseline"
#: The same words along panel b's color bar, in two lines.
BAR_LABEL = "Firing rate relative\nto baseline"


class PanelInputs(Protocol):
    """What panels b to h read of the figure's inputs (the script's
    ``Inputs``): the run's summary tables, the response calls, the per-day
    similarity, the held-out summary (``None`` without one) and the
    provenance record, which panel d adds its units counted to."""

    summaries: dict[str, pd.DataFrame]
    calls: pd.DataFrame
    similarity_days: pd.DataFrame
    heldout: dict[str, pd.DataFrame] | None
    record: dict


def stack_height() -> float:
    """Panel a's column height (in): its rows and the gaps between them."""
    return sum(ROW_HEIGHTS[r] for r in EXAMPLE_ROWS) + STACK_GAP * (
        len(EXAMPLE_ROWS) - 1
    )


def example_axes(fig: Figure, spec, n: int) -> list[dict[str, Axes]]:
    """``n`` example columns, each an axes per row of :data:`EXAMPLE_ROWS`."""
    # a talk's larger text: the gap (neighbors' tick labels) grows with it
    columns = spec.subgridspec(1, n, wspace=EXAMPLE_GAP * (presentation_scale() or 1.0))
    ratios = []
    for k, row in enumerate(EXAMPLE_ROWS):
        ratios += [ROW_HEIGHTS[row]] + (
            [STACK_GAP] if k < len(EXAMPLE_ROWS) - 1 else []
        )
    out = []
    for k in range(n):
        stack = columns[k].subgridspec(len(ratios), 1, hspace=0, height_ratios=ratios)
        axes: dict[str, Axes] = {}
        for j, row in enumerate(EXAMPLE_ROWS):
            first = next(iter(axes.values()), None)
            axes[row] = fig.add_subplot(stack[2 * j], sharex=first)
        out.append(axes)
    return out


def draw_legend(fig: Figure, events: Mapping[str, int]) -> None:
    """The kinds in one strip above the panels with each kind's number of
    events (``events``: over the days, the events reaching a kept row), the
    kinds present, by the figures' one legend
    (``series_figure_standards.draw_kind_legend``). Call it last, after the
    letters."""
    draw_kind_legend(fig, events, {k: c for k, c in KIND_COLORS.items() if k in events})


def draw_example(
    axes: Mapping[str, Axes], example: Example, title: str | None, first: bool
) -> None:
    """One example column (panel a's): its rows of :data:`EXAMPLE_ROWS`; a
    title only when ``title`` is given (the gallery); y labels on the first
    column only; time tick labels on the last row only."""
    draw = {
        "raster": lambda ax: draw_raster(ax, example.rasters),
        "rate": lambda ax: draw_lag_rates(ax, example.observed, example.rates),
        "kernel": lambda ax: draw_kernels(ax, example.curves),
    }
    labels = {
        "raster": "Events",
        "rate": "Firing\nrate\n(Hz)",
        "kernel": RELATIVE_LABEL,
    }
    for row, ax in axes.items():
        draw[row](ax)
        if first:
            ax.set_ylabel(labels[row], labelpad=18 if row == "raster" else None)
    top, last = axes[EXAMPLE_ROWS[0]], axes[EXAMPLE_ROWS[-1]]
    if title is not None:
        set_title(top, f"{title}\n{example.n_spikes:,} spikes")
    lag_axis(last, label=False)
    last.tick_params(labelbottom=True)


def _with_kind(table: pd.DataFrame) -> pd.DataFrame:
    """Panel d's rows of :data:`SPREAD_KINDS`, each with its ``kind_label``."""
    labels = [
        SPREAD_KINDS.get(k) for k in zip(table["model"], table["term"], strict=True)
    ]
    return table.assign(kind_label=labels).dropna(subset=["kind_label"])


def draw_images(axes: Sequence[Axes], inputs: PanelInputs) -> None:
    """Panel b: each kind's kernels of every cell in one order (the SWR
    peak's sign, then lag), a shared diverging scale and its color bar."""
    curves = inputs.summaries["kernel_curves"]
    peaks = inputs.summaries["peak_times"]
    order = ex.image_order(peaks[peaks["term"] == KERNELS["SWR"]])
    key = ["animal", "session_date", "cell_id"]
    lags = np.sort(curves["lag_s"].unique())
    limit = np.log(2.0)
    norm = image_norm(limit)
    image = None
    for ax, kind in zip(axes[:2], ("No SWR", "SWR"), strict=True):
        wide = curves[curves["term"] == KERNELS[kind]].pivot_table(
            index=key, columns="lag_s", values="estimate", dropna=False
        )
        matrix = wide.reindex(pd.MultiIndex.from_frame(order[key]))[lags].to_numpy()
        image = draw_kernel_image(ax, lags, matrix, norm)
        set_title(ax, f"{kind} events")
        ax.set_yticks([])
        ax.title.set_color(KINDS[kind])
    axes[0].set_ylabel(f"Units ({len(order):,}), by SWR peak", labelpad=10)
    axes[1].set_xlabel("")
    bar = axes[0].figure.colorbar(image, cax=axes[2])
    ticks = np.log([0.5, 0.71, 1, 1.41, 2])
    bar.set_ticks(ticks, labels=["≤0.5×", "0.7×", "1×", "1.4×", "≥2×"])
    bar.set_label(BAR_LABEL, fontsize=SMALL_SIZE)
    bar.ax.tick_params(labelsize=SMALL_SIZE)
    label_below(axes[0], 1.14)


def label_below(ax: Axes, x: float) -> None:
    """Place an x label shared by neighboring axes at ``x`` (axes fraction),
    as far below the axis as an x label's own place: the tick length, the
    tick pad, the tick label's size and the label pad (``rcParams``)."""
    rc = plt.rcParams
    size = rc["xtick.labelsize"]
    size = size if isinstance(size, int | float) else SMALL_SIZE
    drop_pt = (
        rc["xtick.major.size"] + rc["xtick.major.pad"] + size + rc["axes.labelpad"]
    )
    height_in = ax.get_position().height * ax.figure.get_figheight()
    ax.xaxis.set_label_coords(x, -drop_pt / 72 / height_in)


def _per_animal(spread: pd.DataFrame) -> pd.Series:
    return spread.set_index("animal")["day_mean"].sort_index()


def draw_similarity(axes: Sequence[Axes], inputs: PanelInputs) -> None:
    """Panel c: the peaks' scatter and, per animal, the share of cells
    responding to both with peaks of one sign and the peaks' rank correlation."""
    peaks = inputs.summaries["peak_times"]
    wide = peaks.pivot_table(
        index=["animal", "session_date", "cell_id"], columns="term", values="peak_value"
    ).dropna()
    over = mss.values_over_animals(inputs.similarity_days, n_draws=N_DRAWS, seed=SEED)
    spread = mss.spread_of_days(inputs.similarity_days)
    draw_peak_scatter(
        axes[0], wide[KERNELS["SWR"]].to_numpy(), wide[KERNELS["No SWR"]].to_numpy()
    )
    set_title(axes[0], f"Each unit ({len(wide):,})")
    for ax, estimand, label, title in (
        (axes[1], "same_sign_share", "Share, same sign", "Units responding\nto both"),
        (axes[2], "peak_rank_correlation", "Rank correlation", "All units"),
    ):
        summary = over[over["estimand_id"] == estimand].iloc[0]
        animals = _per_animal(spread[spread["estimand_id"] == estimand])
        draw_animal_shares(ax, [("", animals, summary, NEUTRAL_DOTS)])
        ax.set_xticks([])
        ax.set_ylabel(label)
        set_title(ax, title)
    axes[1].set_ylim(0, 1)
    axes[1].axhline(0.5, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=0)
    axes[2].set_ylim(-1, 1)
    axes[2].axhline(0, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=0)


def draw_population_panel(axes: Sequence[Axes], inputs: PanelInputs) -> None:
    """Panel d: the SD over cells with its noise floor, and the mean over
    cells, by lag, both kinds."""
    over = _with_kind(inputs.summaries["kernel_curves__over_animals"])
    spread = _with_kind(inputs.summaries["kernel_curves__spread_over_days"])
    draw_population(
        axes[0], over, spread, "cell_sd", floor="cell_sd_noise_floor",
    )  # fmt: skip
    axes[0].set_ylabel("Spread over units\n(SD of log firing-\nrate change)")
    set_title(axes[0], "Spread over units\n(dashed: noise floor)")
    axes[0].set_ylim(bottom=0)
    draw_population(axes[1], over, spread, "cell_mean", ratio=True)
    axes[1].set_ylabel(RELATIVE_LABEL)
    set_title(axes[1], "Mean over units\n(of the log change)")
    # one time label under the two curve cells
    axes[1].set_xlabel("")
    gap = axes[1].get_position().x0 - axes[0].get_position().x1
    label_below(axes[0], 1 + gap / 2 / axes[0].get_position().width)
    hist, medians = mss.peak_time_histogram(
        inputs.summaries["peak_times"], inputs.calls, PEAK_EDGES,
        terms=tuple(KERNELS.values()),
    )  # fmt: skip
    draw_peak_times(axes[2], hist, medians, KERNELS)
    axes[2].set_ylabel("Share of units\n(mean over animals)")
    counts = hist.groupby("term")["n_cells"].first()
    set_title(
        axes[2],
        "When: units with a response\n"
        + ", ".join(f"{counts[KERNELS[k]]:,} {k}" for k in KINDS),
    )
    inputs.record["peak_time_cells"] = {k: int(counts[t]) for k, t in KERNELS.items()}


def _share(inputs: PanelInputs, model: str, term: str) -> tuple[pd.Series, pd.Series]:
    """A share of responding cells: per animal and over the animals."""
    over = inputs.summaries["responding_share__over_animals"]
    spread = inputs.summaries["responding_share__spread_over_days"]
    pick = {"model": model, "term": term, "estimand_id": "share_responding"}
    rows = over.loc[(over[list(pick)] == pd.Series(pick)).all(axis=1)]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} summary rows of {pick}")
    animals = spread.loc[(spread[list(pick)] == pd.Series(pick)).all(axis=1)]
    return _per_animal(animals), rows.iloc[0]


def draw_shares(ax: Axes, inputs: PanelInputs) -> None:
    """Panel e: the share of cells with a response."""
    groups = [
        (label, *_share(inputs, model, term), color)
        for label, model, term, color in SHARE_GROUPS
    ]
    draw_animal_shares(ax, groups)
    ax.tick_params(axis="x", labelsize=SMALL_SIZE)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of units\nwith a response")
    set_title(ax, "Units with a response")


def draw_dependence(ax: Axes, inputs: PanelInputs) -> None:
    """Panel g: the share of cells whose response depends on each weight,
    per kind (``joint``)."""
    groups = []
    for _, weight in DEPENDENCE_PAIRS:
        for kind, color in KINDS.items():
            term = mss.weighted_term(KERNELS[kind], weight)
            groups.append(("", *_share(inputs, JOINT, term), color))
    draw_animal_shares(ax, groups)
    ax.set_xticks(
        [2 * k + 0.5 for k in range(len(DEPENDENCE_PAIRS))],
        [label for label, _ in DEPENDENCE_PAIRS],
        fontsize=SMALL_SIZE,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of units")
    set_title(ax, "Response depends on")


def draw_heldout(
    ax: Axes,
    inputs: PanelInputs,
    entries: Sequence[tuple[str, str, str]],
    axis: HeldoutAxis,
) -> None:
    """A held-out panel (f or h), a horizontal dot plot: a row per comparison
    of ``entries``, top to bottom, named at the axis' left, with a dot per
    animal (its gain per held-out spike, ``io.heldout_comparison``)
    and the mean over the animals with its
    interval in black (``heldout_gain_panels.draw_animal_gain`` on its side),
    the gain on the symmetric log x axis ``axis`` with a dashed line at zero;
    or a labeled placeholder without a summary.
    The dots carry ``gid`` ``"<label>|animals"``.

    Raises
    ------
    ValueError
        If the summary has not one row of an entry, it is not over the
        animals drawn (``check_drawn_summary``), or a dot or a bound of an
        interval is outside the axis.
    """
    set_title(ax, "Prediction of held-out spikes")
    # right-aligned to the axis, under its rows' labels
    ax.set_xlabel("Held-out gain (nats per spike)", loc="right")
    if inputs.heldout is None:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, 0.5, "cross-validation\nstill running", transform=ax.transAxes,
            ha="center", va="center", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        )  # fmt: skip
        return
    low, high = axis.limits
    ys = [
        k + HELDOUT_GROUP_GAP * (axis.group_end is not None and k > axis.group_end)
        for k in range(len(entries))
    ]
    for y, (label, model, against) in zip(ys, entries, strict=True):
        rows, animals = msio.heldout_comparison(inputs.heldout, model, against)
        check_drawn_summary(rows, len(animals), "gain_summary", "animal_gains")
        row = rows.iloc[0]
        values = [*animals, row["low"], row["high"]]
        if min(values) < low or max(values) > high:
            raise ValueError(
                f"A held-out gain of {model} against {against} is outside the "
                f"axis {axis.limits}: {min(values):.3g} to {max(values):.3g}."
            )
        n_collections = len(ax.collections)
        draw_animal_gain(
            ax, y, animal_mark(animals, row), NEUTRAL_DOTS, spread=True,
            horizontal=True,
        )  # fmt: skip
        ax.collections[n_collections].set_gid(f"{label}|animals")
    draw_zero_line(ax, vertical=True)
    ax.set_xscale("symlog", linthresh=axis.linear, linscale=1.0)
    ax.set_xlim(*axis.limits)
    ax.xaxis.set_major_locator(mticker.FixedLocator(axis.ticks))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(mticker.FixedLocator(axis.minor))
    ax.set_ylim(ys[-1] + MEAN_OFFSET + 0.6, -0.6)
    ax.set_yticks(
        [y + MEAN_OFFSET / 2 for y in ys],
        [label for label, *_ in entries],
        fontsize=SMALL_SIZE,
    )
    ax.tick_params(axis="y", length=0)
