"""Drawing of the rate series' event rasters (``rate.event_rasters``): the
density images of every visit and one session's raster. Pure drawing: the
pooling, the cells and the choice of the session are the analysis
module's, and the rates under the rasters are the stored observed rates.
The supplement S4's second page (``generate_supp_figure04.py``) lays out
its axes and calls the cell drawings here (:func:`draw_density_cell`,
:func:`draw_rate_cell`, :func:`label_density_column`,
:func:`draw_session_cell`, :func:`label_session`).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.replay_models.rate.event_rasters import (
    CLOCKS,
    choose_example_session,
)
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.series_figure_standards import (
    KINDS,
    MEAN_LW,
    STATE_STYLES,
    visit_time_axis,
)

__all__ = [
    "OUTSIDE_COLOR",
    "draw_density",
    "draw_density_cell",
    "draw_observed_rate",
    "draw_rate_cell",
    "draw_session_cell",
    "draw_session_raster",
    "example_session_rows",
    "kind_cmap",
    "label_density_column",
    "label_session",
]

#: The color of the time outside the visits (no visit at risk).
OUTSIDE_COLOR = "0.88"
#: The color of the leaving edge's line and of the pump marks.
EDGE_COLOR, PUMP_COLOR = "0.3", "0.6"


def kind_cmap(color: str) -> LinearSegmentedColormap:
    """White to the kind's color; a masked pixel (no visit at risk) in
    :data:`OUTSIDE_COLOR`."""
    cmap = LinearSegmentedColormap.from_list("kind", ["white", color])
    cmap.set_bad(OUTSIDE_COLOR)
    return cmap


def draw_density(
    ax: Axes, density: pd.DataFrame, kind: str, vmax: float, label_blocks: bool
):
    """One kind's density image (``event_rasters.pool_density``'s stored
    table, one clock): the rewarded block above the unrewarded one (a gap
    between), each row a row-bin of visits sorted by length, each pixel its
    stored rate (events per second per visit at risk), gray where no visit
    is at risk; the row-bins' mean visit length (the leaving edge, or on the
    leaving clock the arrival edge) a thin line; the blocks named in the
    gray at each block's top right, with their numbers of visits (three
    lines), when ``label_blocks``.

    Returns
    -------
    AxesImage
        The image, for a color bar.
    """
    mine = density[density["kind"] == kind]
    (clock,) = mine["clock"].unique()
    end = CLOCKS[clock][1]
    images, edge_x, edge_y, names, gaps, y = [], [], [], [], [], 0
    for rewarded, name in ((True, "Rewarded"), (False, "Unrewarded")):
        block = mine[mine["rewarded"] == rewarded]
        image = block.pivot(index="row_bin", columns="cell", values="rate")
        lengths = block.groupby("row_bin")["mean_length_s"].first()
        n_visits = int(block.groupby("row_bin")["n_visits"].first().sum())
        images.append(image.to_numpy())
        # the edge only where it lies inside the window
        inside = lengths.to_numpy() < end
        edge_x += list(np.where(inside, lengths.to_numpy(), np.nan)) + [np.nan]
        edge_y += list(y + np.arange(len(lengths)) + 0.5) + [np.nan]
        names.append((y, y + len(lengths), f"{name}\n({n_visits:,}\nvisits)"))
        y += len(lengths)
        gap = max(2, len(lengths) // 30)
        images.append(np.full((gap, image.shape[1]), np.nan))
        gaps.append((y, y + gap))
        y += gap
    stacked = np.vstack(images[:-1])
    n = stacked.shape[0]
    shown = ax.imshow(
        np.ma.masked_invalid(stacked), aspect="auto", cmap=kind_cmap(KINDS[kind]),
        vmin=0, vmax=vmax, extent=(0, end, n, 0), interpolation="nearest",
        rasterized=True,
    )  # fmt: skip
    for a, b in gaps[:-1]:  # the gap between the blocks white, not gray
        ax.axhspan(a, b, color="white", lw=0, zorder=2)
    ax.plot(edge_x, edge_y, color=EDGE_COLOR, lw=0.5, gid=f"{kind}|edge")
    visit_time_axis(ax, clock)
    ax.set_ylim(n, 0)
    ax.set_yticks([])
    if label_blocks:
        # inside the gray (the time after the visits), at each block's top
        for a, _, name in names:
            ax.text(
                0.97, 1 - (a + 4) / n, name, transform=ax.transAxes,
                va="top", ha="right", fontsize=SMALL_SIZE, zorder=4,
            )  # fmt: skip
    return shown


def draw_observed_rate(ax: Axes, summary: pd.DataFrame, kind: str, clock: str) -> None:
    """The stored observed rate over the animals of ``kind`` on ``clock``
    (``plain_rates.summarize_observed_rates``), rewarded solid and
    unrewarded dashed, from 0."""
    for state, style in STATE_STYLES.items():
        rows = summary[
            (summary["kind"] == kind)
            & (summary["state"] == state)
            & (summary["axis"] == clock)
            & np.isfinite(summary["estimate"].to_numpy(dtype=float))
        ].sort_values("cell")
        ax.plot(
            rows["point"], rows["estimate"], color=KINDS[kind], ls=style,
            lw=MEAN_LW, gid=f"{kind}|{state}|mean",
        )  # fmt: skip
    visit_time_axis(ax, clock)
    ax.set_ylim(bottom=0)


def draw_session_raster(
    ax: Axes,
    visits: pd.DataFrame,
    events: pd.DataFrame,
    kind: str,
    label_blocks: bool,
) -> None:
    """One session's raster of ``kind`` by the time since arrival: one row
    per visit, the rewarded visits above the unrewarded ones, each block
    sorted by length; a short vertical line at each start; the time after a
    visit's end shaded; a light mark at each pump onset.

    Parameters
    ----------
    visits, events : pd.DataFrame
        ``event_rasters.visit_events``' tables of the session.
    """
    end = CLOCKS["arrival"][1]
    y_of, names, y = {}, [], 0
    for rewarded, name in ((True, "Rewarded"), (False, "Unrewarded")):
        block = visits[visits["rewarded"] == rewarded].sort_values("length_s")
        start = y
        for visit in block["visit"]:
            y_of[visit] = y
            y += 1
        names.append((start, y, name))
        y += 2
    n = y - 2
    shade = [
        [(v["length_s"], y_of[v["visit"]]), (end, y_of[v["visit"]])]
        for _, v in visits.iterrows()
        if v["length_s"] < end
    ]
    ax.add_collection(
        LineCollection(shade, colors=OUTSIDE_COLOR, linewidths=1.5, zorder=0)
    )
    mine = events[events["kind"] == kind]
    ys = mine["visit"].map(y_of).to_numpy()
    starts = mine["since_s"].to_numpy()
    ax.add_collection(
        LineCollection(
            [[(x, r - 0.5), (x, r + 0.5)] for x, r in zip(starts, ys, strict=True)],
            colors=KINDS[kind], linewidths=0.8, rasterized=True,
            gid=f"{kind}|starts",
        )
    )  # fmt: skip
    pumps = visits[visits["rewarded"] & visits["pump_s"].notna()]
    ax.scatter(
        pumps["pump_s"], pumps["visit"].map(y_of), marker="|", s=4,
        color=PUMP_COLOR, lw=0.5, alpha=0.6, zorder=3, rasterized=True,
    )  # fmt: skip
    visit_time_axis(ax, "arrival")
    ax.set_ylim(n, -1)
    ax.set_yticks([])
    if label_blocks:
        for a, b, name in names:
            ax.text(
                1.03, 1 - (a + b) / 2 / n, name, transform=ax.transAxes,
                va="center", ha="left", fontsize=SMALL_SIZE,
            )  # fmt: skip


def density_vmax(densities: Mapping[str, pd.DataFrame], kind: str) -> float:
    """The color scale's top of a kind: the 99th percentile of its stored
    rates over the clocks drawn (so one bright pixel does not wash out the
    image)."""
    values = np.concatenate(
        [
            d.loc[d["kind"] == kind, "rate"].to_numpy(dtype=float)
            for d in densities.values()
        ]
    )
    return float(np.nanpercentile(values, 99))


def draw_density_cell(
    fig: Figure,
    ax: Axes,
    densities: Mapping[str, pd.DataFrame],
    clock: str,
    kind: str,
    k: int,
    page_height_in: float,
    bar_height_in: float,
) -> Axes:
    """One kind's density image on ``ax`` (the ``k``-th column of the clock
    ``clock``'s pair; the blocks are named on the first column of the arrival
    clock), its x label and ticks hidden, and the kind's color bar directly
    above it, its unit the label (``bar_height_in`` high on a page
    ``page_height_in`` high). Returns the color bar's axes."""
    image = draw_density(
        ax, densities[clock], kind, density_vmax(densities, kind),
        label_blocks=(k == 0 and clock == "arrival"),
    )  # fmt: skip
    ax.set_xlabel("")
    ax.tick_params(labelbottom=False)
    # the kind's color bar directly above its image, its unit the label
    height = bar_height_in / ax.get_position().height / page_height_in
    cax = ax.inset_axes([0.0, 1.06, 1.0, height])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    bar.set_label(f"{kind}: events per s\nper visit at risk", fontsize=SMALL_SIZE)
    bar.ax.tick_params(labelsize=SMALL_SIZE, pad=1)
    return cax


def draw_rate_cell(
    under: Axes, summary: pd.DataFrame, kind: str, clock: str, k: int
) -> None:
    """The observed rate of ``kind`` under its density image; the ``k``-th
    column (not the first) has no y labels or x label."""
    draw_observed_rate(under, summary, kind, clock)
    if k:
        under.tick_params(labelleft=False)
        under.set_xlabel("")


def label_density_column(axes: list[Axes]) -> None:
    """The y labels of a clock's column and one top for the two rates under
    its images. ``axes`` holds, for each kind, the image, the rate and the
    color bar, in that order."""
    axes[0].set_ylabel("Visits, by length")
    axes[1].set_ylabel("Events\nper second")
    lows = axes[1::3]
    top_rate = max(max(line.get_ydata()) for a in lows for line in a.lines)
    for a in lows:
        a.set_ylim(0, 1.05 * top_rate)


def example_session_rows(
    visits: pd.DataFrame, events: pd.DataFrame
) -> tuple[tuple, pd.DataFrame, pd.DataFrame]:
    """The example session of the stored rasters, by the analysis module's
    rule (``choose_example_session``): its key (animal, session date, epoch),
    its visits (one row for each) and its events."""
    visits = visits.drop_duplicates(["animal", "session_date", "epoch", "visit"])
    key = choose_example_session(visits, events)
    keys = ["animal", "session_date", "epoch"]
    one = visits[(visits[keys] == pd.Series(key, index=keys)).all(axis=1)]
    one_events = events[(events[keys] == pd.Series(key, index=keys)).all(axis=1)]
    return key, one, one_events


def draw_session_cell(
    ax: Axes, one: pd.DataFrame, one_events: pd.DataFrame, kind: str, k: int
) -> None:
    """One kind's raster of the example session on ``ax``, titled by the kind
    (the blocks are named on the second column)."""
    draw_session_raster(ax, one, one_events, kind, label_blocks=k == 1)
    ax.set_title(kind, fontsize=SMALL_SIZE)


def label_session(ax: Axes, key: tuple) -> None:
    """The y label of the session raster: the session's animal, date and
    epoch."""
    ax.set_ylabel(f"Visits of one session\n({key[0]} {key[1]} {key[2]})")
