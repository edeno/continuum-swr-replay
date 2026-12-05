"""Drawing of the mPFC series' Figure 7 draft
(``scripts/figures/generate_figure07.py``). Pure drawing: the rasters,
the rates and the choice of cells are ``analysis.replay_models.mpfc``'s
(``event_rasters``, ``example_cells``), the curves and shares are the run's
stored readings.

The two kinds in their colors (``rate_series_panels.KINDS``, No SWR first),
a thin line or a dot per animal and the mean over the animals, rate changes
drawn as ``exp`` of the stored log rate change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, TwoSlopeNorm

from continuum_swr_replay.analysis.replay_models.mpfc.event_rasters import EventRaster
from continuum_swr_replay.visualization.heldout_gain_panels import (
    NEUTRAL_DOTS,
    draw_animal_gain,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.raster_panels import OUTSIDE_COLOR
from continuum_swr_replay.visualization.rate_series_panels import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    BAND_ALPHA,
    KINDS,
    MEAN_LW,
)

__all__ = [
    "IMAGE_CMAP",
    "KIND_COLORS",
    "RIPPLE_ONLY",
    "LAG_TICKS_MS",
    "animal_mark",
    "draw_animal_shares",
    "draw_kernel_image",
    "draw_kernels",
    "draw_lag_rates",
    "draw_peak_scatter",
    "draw_peak_times",
    "draw_population",
    "times_formatter",
    "draw_raster",
    "image_norm",
    "lag_axis",
]

#: The SWRs without a non-local event (``E_lfp_only``): their name and color.
#: ``palettes.COLORS`` has no entry for them, so a neutral dark gray
#: (``heldout_gain_panels.NEUTRAL_DOTS``).
RIPPLE_ONLY = "SWR without a non-local event"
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
        ax.fill_between(
            x, np.exp(table["low"]), np.exp(table["high"]), color=color,
            alpha=BAND_ALPHA, lw=0, gid=f"{kind}|band",
        )  # fmt: skip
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


def draw_peak_scatter(
    ax: Axes, swr: np.ndarray, no_swr: np.ndarray, note: str = ""
) -> None:
    """Each cell's peak log rate change for SWR events against No SWR
    events, as rate changes on log axes (a point per cell, small and
    translucent), with the identity line and the lines at 1; ``note``
    written inside the axes at the top left."""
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
        axis.set_major_locator(mticker.FixedLocator([0.3, 1, 3]))
        axis.set_major_formatter(times_formatter())
        axis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Largest change in firing rate\naround No SWR events")
    ax.set_ylabel("Largest change in firing rate\naround SWR events")
    ax.set_aspect("equal", adjustable="box", anchor="E")
    if note:
        ax.text(
            0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=SMALL_SIZE, gid="note",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1},
        )  # fmt: skip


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
        ax.fill_between(
            x, f(mean["low"]), f(mean["high"]), color=color, alpha=BAND_ALPHA, lw=0,
            gid=f"{kind}|band",
        )  # fmt: skip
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
    the animals' shares, ``mpfc_series_statistics.peak_time_histogram``) as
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
