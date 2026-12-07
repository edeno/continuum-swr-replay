"""The held-out gain panels: a held-out gain per animal and its mean.

Figure 2 (j, the left-out tetrode's better fit to the decoded place than to
the animal's place and to another event's place; k, the full decoder's gain
over the SWR-only decoder) and Figure 2's supplement
(``scripts/figures/generate_supp_figure02.py``: the fit over the animal's
place split by bins with and without a spike; the full decoder's
gain outside SWRs by distance from the SWRs; the four restriction decoders,
with the SWR-allowed one) draw each value the
same way: a dot per animal and, beside them, the animals' mean with its 95 %
interval in black, with a dashed line at zero, where neither side predicts the
spikes better. The panels' functions: :func:`draw_left_out_fit` (Figure 2j),
:func:`draw_decoder_need` (2k), :func:`draw_left_out_split`,
:func:`draw_outside_swr_series` and :func:`draw_four_decoders` (S2i, j and m).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.transforms import blended_transform_factory

from continuum_swr_replay.analysis.event_evidence.restriction_totals import (
    OUTSIDE_SWR_MARGINS_S,
    RESTRICTION_FIGURE_EVENT_GROUP,
    RESTRICTION_FIGURE_FAMILY,
    RESTRICTION_FIGURE_INSIDE_SWR,
    RESTRICTION_FIGURE_OUTSIDE_EVENTS,
    RESTRICTION_FIGURE_OUTSIDE_SWR,
    SWR_ALLOWED_FIGURE_DECODERS,
    SWR_ALLOWED_FIGURE_DIFFERENCES,
    RestrictionFigureStatistics,
    SwrAllowedStatistics,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.windows import (
    SWR_LABELS,
)
from continuum_swr_replay.visualization.evidence_drawings import (
    draw_left_out_test,
    draw_restriction_test,
)
from continuum_swr_replay.visualization.palettes import (
    COLORS,
    EVENT_KINDS,
    REFERENCE_COLOR,
    readable_text_color,
)
from continuum_swr_replay.visualization.panel_layout import (
    TICK_LABEL_SHIFT_PT,
    draw_heading,
    shift_text,
)
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

GROUP_COLORS = {SWR_LABELS[is_swr]: color for is_swr, (_, color) in EVENT_KINDS.items()}
"""Each group's color (``palettes.EVENT_KINDS``) by its label in the held-out
runs, in the figures' order: no-SWR events, then SWR events."""
GROUP_NAMES = {SWR_LABELS[is_swr]: name for is_swr, (name, _) in EVENT_KINDS.items()}
"""The name of each group of :data:`GROUP_COLORS` in a panel's text."""


def name_groups(ax: Axes, x: float, top: float, step: float, ha: str) -> None:
    """The groups' names (:data:`GROUP_NAMES`) in their colors, one under the
    other from ``top`` down by ``step``, at ``x`` aligned by ``ha`` (axes
    fractions)."""
    for k, (group, color) in enumerate(GROUP_COLORS.items()):
        ax.text(
            x, top - step * k, GROUP_NAMES[group], transform=ax.transAxes, ha=ha,
            va="top", fontsize=SMALL_SIZE, color=readable_text_color(color),
        )  # fmt: skip


def animal_values(row: pd.Series, column: str, scale: float = 1.0) -> pd.Series:
    """A statistics row's per-animal values, indexed by animal."""
    return scale * pd.Series(row[column], index=row["animal_names"])


MEAN_OFFSET = 0.25
"""How far right of a group's dots its mean is drawn, in x units."""

DOT_SPREAD = 0.05
"""The sideways step between an animal's dot and the next (x units), when a
group's dots are spread so that each shows (:func:`spread_offsets`)."""

NEUTRAL_DOTS = "#444444"
"""A dark gray for dots that need no class's color (Figure 2k's differences,
the SWR-only decoder)."""


def spread_offsets(values: np.ndarray, step: float = DOT_SPREAD) -> np.ndarray:
    """Sideways offsets that spread a group's dots symmetrically about its
    position: in order of value, the dots alternate right and left of it (the
    middle one, of an odd number, on it), so that close values part and the
    dots do not read as a slope."""
    n = len(values)
    rank = np.argsort(np.argsort(values))
    offsets = np.where(rank % 2 == 0, step, -step).astype(float)
    if n % 2:
        offsets[rank == n // 2] = 0.0
    return offsets


def draw_animal_gain(
    ax: Axes,
    x: float,
    row: pd.Series,
    color: str,
    *,
    spread: bool = False,
    hollow: bool = False,
    horizontal: bool = False,
) -> None:
    """One group's gain at ``x``: a dot per animal in ``color`` and, at
    ``x + MEAN_OFFSET``, the animals' mean with its 95 % interval in black.

    Parameters
    ----------
    ax : Axes
    x : float
    row : pd.Series
        ``animals``, ``animal_names``, ``estimate``, ``ci_low`` and ``ci_high``
        (``likelihood_advantage_statistics``' columns).
    color : str
    spread : bool, optional
        Spread the dots sideways about ``x`` (:func:`spread_offsets`), so that
        animals with close values each show.
    hollow : bool, optional
        Open dots (an outline in ``color``): a variant of the group drawn
        filled beside it.
    horizontal : bool, optional
        The same mark on its side: ``x`` is a position on the y axis and the
        gains are on the x axis (a row of a horizontal dot plot).
    """
    animals = animal_values(row, "animals")
    offsets = spread_offsets(animals.to_numpy()) if spread else np.zeros(animals.size)

    def place(at, gains):
        return (gains, at) if horizontal else (at, gains)

    if hollow:
        ax.scatter(
            *place(x + offsets, animals), s=7, facecolors="none", edgecolors=color,
            lw=0.5, zorder=2,
        )  # fmt: skip
    else:
        ax.scatter(*place(x + offsets, animals), s=6, color=color, lw=0, zorder=2)
    error = [[row["estimate"] - row["ci_low"]], [row["ci_high"] - row["estimate"]]]
    ax.errorbar(
        *place(x + MEAN_OFFSET, row["estimate"]),
        **{"xerr" if horizontal else "yerr": error},
        fmt="|" if horizontal else "_", color="black", ms=5, lw=0.8, capsize=0,
    )  # fmt: skip


SPLIT_LABELS = {
    "gain_per_spike": "All bins",
    "spiking_gain_per_spike": "Spiking",
    "silent_gain_per_spike": "Silent",
}
"""The held-out tetrode gain and its two parts, by ``tetrode_holdout.window_scores``
column: over every bin, over the bins where the scored tetrode spiked, and over
those where it was silent."""

SPLIT_GROUP_GAP = 0.8
"""The extra x space between the no-SWR and the SWR positions."""


def split_x(group: int, part: int) -> float:
    """The x position of a part (0, 1, 2 in :data:`SPLIT_LABELS`' order) of a
    group's gain (0 no SWR, 1 SWR)."""
    return group * (len(SPLIT_LABELS) + SPLIT_GROUP_GAP) + part


def draw_split_gain(ax: Axes, statistics: dict, title: str) -> None:
    """A gain per spike by group and by part: for no-SWR then SWR events, the
    gain over all bins, over the bins with a spike and over the silent bins
    (:data:`SPLIT_LABELS`), each a dot per animal in the group's color and the
    animals' mean with its 95 % interval in black, the groups named over their
    positions, a dashed line at zero and the axis' title.

    Parameters
    ----------
    ax : Axes
    statistics : dict
        By column of :data:`SPLIT_LABELS`: statistics indexed by group
        (``"no SWR"``, ``"SWR"``) with ``animals``, ``animal_names``,
        ``estimate``, ``ci_low`` and ``ci_high``
        (``likelihood_advantage_statistics``' columns).
    title : str
    """
    ticks, labels = [], []
    for k, (group, color) in enumerate(GROUP_COLORS.items()):
        for j, (column, label) in enumerate(SPLIT_LABELS.items()):
            draw_animal_gain(ax, split_x(k, j), statistics[column].loc[group], color)
            ticks.append(split_x(k, j))
            labels.append(label)
        ax.text(
            split_x(k, 1) + MEAN_OFFSET / 2, 1.0, GROUP_NAMES[group],
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=SMALL_SIZE, color=readable_text_color(color),
        )  # fmt: skip
    draw_zero_line(ax)
    ax.set_xlim(-0.5, split_x(1, len(SPLIT_LABELS) - 1) + 0.6)
    ax.set_xticks(ticks, labels, rotation=90)
    ax.set_title(title, fontsize=SMALL_SIZE, pad=3)


def gain_range(rows: Iterable[pd.Series]) -> tuple[float, float]:
    """The lowest and highest of statistics rows' animals and interval bounds
    (``animals``, ``ci_low``, ``ci_high``): what a gain axis must show."""
    rows = list(rows)
    low = min(min(float(np.min(r["animals"])), r["ci_low"]) for r in rows)
    high = max(max(float(np.max(r["animals"])), r["ci_high"]) for r in rows)
    return low, high


def draw_zero_line(ax: Axes, *, vertical: bool = False) -> None:
    """The dashed line at zero, in the reference gray, under the data; across
    the axis, or up it when ``vertical`` (gains on the x axis)."""
    line = ax.axvline if vertical else ax.axhline
    line(0, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)


EQUAL_FIT = "equal fit"
"""The name of a zero line where both sides fit the spikes equally well."""


def name_zero_line(
    ax: Axes, text: str, x: float, *, y: float = 0.0, offset_pt: float = 0.0,
    va: str = "bottom",
) -> None:  # fmt: skip
    """``text`` beside the zero line in the reference gray, its left edge at
    ``x`` (axes fraction) and its anchor at ``y`` (data units) moved
    ``offset_pt`` points up, aligned by ``va``: a zero line's name or a cue
    to which side is which."""
    ax.annotate(
        text, (x, y), xycoords=blended_transform_factory(ax.transAxes, ax.transData),
        xytext=(0, offset_pt), textcoords="offset points", ha="left", va=va,
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip


def label_gain_axis(ax: Axes, ylabel: str, floor: float) -> None:
    """The y axis of a gain axis (or of axes sharing it): ``ylabel`` and a
    floor below zero (``floor``, in the axis' units)."""
    ax.set_ylim(floor, None)
    ax.set_ylabel(ylabel)


def reference_y(floor: float) -> float:
    """Where a zero line's name hangs under the line on a gain axis with
    ``floor`` (data units): clear of the groups' dots and intervals."""
    return -0.02 * abs(floor) / 0.12


GAIN_FLOOR = 0.13
"""A gain axis' floor below zero, as a share of its top (Figure 2k, Figure 2's
supplement, panels j and m)."""

DIFFERENCE_YLABEL = "Held-out log score,\nfull \u2212 SWR-only\n(nats/spike)"
"""The y label of an axis of the full decoder minus the SWR-only decoder."""

DIFFERENCE_LABELS = {
    "all": "All\nimmobility",
    "inside_swr": "Inside\nSWRs",
    "outside_swr": "Outside\nSWRs",
}
"""An axis of differences between decoders (Figure 2k's first axis, Figure 2's
supplement, panels j and m): over all the immobile time, over its bins inside
SWRs and over its bins outside SWRs, left to right; horizontal, on two lines."""
EVENTS_LABELS = {
    "in_events": "No-SWR\nevents",
    "outside_events": "Other\ntime",
}
"""The axis of a difference outside SWRs in and outside the held-out events
(Figure 2k's second axis, Figure 2's supplement, panel m, third axis): inside
the no-SWR events detected from the held-out decode and the other time outside
SWRs, left to right."""
EVENTS_TITLE = "Outside SWRs,\nheld-out events"

DECODER_STYLES = {
    "swr_minus_none_per_spike": ("SWR-\nonly", NEUTRAL_DOTS, False),
    "swr_allowed_minus_none_per_spike": ("SWR-\nallowed", NEUTRAL_DOTS, True),
    "full_minus_none_per_spike": ("Full", COLORS["Non-Local"], False),
}
"""Each decoder's gain over the local-only decoder (Figure 2's supplement,
panel m, first axis), by its measure: its label, its dots' color and
whether they are open. The SWR-only decoder in a neutral dark gray, the
SWR-allowed decoder, a variant of it, in open dots of the same gray, the full
decoder in the Non-Local state's green."""
DECODERS_YLABEL = "Held-out log score\nover local-only\n(nats/spike)"
DECODERS_REFERENCE = "local-only"


def draw_decoder_gain_axis(ax: Axes, rows: Mapping[str, pd.Series]) -> None:
    """Each decoder's gain over the local-only decoder, at 0, 1, ... in the
    order of ``rows`` (statistics rows by measure of :data:`DECODER_STYLES`): a
    dot per animal in the decoder's style (spread sideways) and the animals'
    mean with its 95 % interval, the decoders named under the axis, a dashed
    line at zero labeled as the local-only decoder."""
    for x, (measure, row) in enumerate(rows.items()):
        _, color, hollow = DECODER_STYLES[measure]
        draw_animal_gain(ax, float(x), row, color, spread=True, hollow=hollow)
    draw_zero_line(ax)
    ax.set_xlim(-0.45, len(rows) - 0.5)
    ax.set_xticks(
        [float(x) for x in range(len(rows))], [DECODER_STYLES[m][0] for m in rows]
    )
    top = gain_range(rows.values())[1] * 1.08
    # twice the usual floor, so that the reference's name clears the frame of
    # this short axis
    floor = -2 * GAIN_FLOOR * top
    name_zero_line(ax, DECODERS_REFERENCE, 0.04, y=reference_y(floor), va="top")
    label_gain_axis(ax, DECODERS_YLABEL, floor)
    ax.set_ylim(top=top)


def full_better_cue(ax: Axes) -> None:
    """ "\u2191 full better" just above the zero line at the axis' left, in the
    reference gray: which way the full decoder predicts the spikes better."""
    name_zero_line(ax, "\u2191 full better", 0.03)


def draw_full_minus_swr_axis(
    ax: Axes,
    xs: Sequence[float],
    rows: Sequence[pd.Series],
    top_scale: float,
    *,
    through_means: bool = False,
    hollow: Sequence[bool] | None = None,
    ylabel: str = DIFFERENCE_YLABEL,
    cue: bool = True,
) -> None:
    """An axis of the full decoder minus the SWR-only decoder: at each of ``xs``
    a dot per animal (spread sideways, :data:`NEUTRAL_DOTS`) and the animals'
    mean with its interval (``rows``, statistics rows), a thin line through the
    means when ``through_means``, a dashed line at zero, the y axis from
    :data:`GAIN_FLOOR` below zero (or ``top_scale`` times the lowest dot or
    bound, when lower) to ``top_scale`` times the highest dot or bound, ``ylabel`` (by default :data:`DIFFERENCE_YLABEL`) and, when ``cue``, :func:`full_better_cue`. ``hollow`` marks the columns drawn in open dots (none by default). The x axis is
    the caller's (Figure 2k, Figure 2's supplement, panels j and m)."""
    if hollow is None:
        hollow = [False] * len(xs)
    for x, row, open_dots in zip(xs, rows, hollow, strict=True):
        draw_animal_gain(ax, x, row, NEUTRAL_DOTS, spread=True, hollow=open_dots)
    if through_means:
        ax.plot(
            [x + MEAN_OFFSET for x in xs], [row["estimate"] for row in rows],
            color=REFERENCE_COLOR, lw=0.5, zorder=1,
        )  # fmt: skip
    draw_zero_line(ax)
    low, high = gain_range(rows)
    top = top_scale * high
    # a value below zero sets the floor, with the same margin as the top
    ax.set_ylim(min(-GAIN_FLOOR * top, top_scale * low), top)
    ax.set_ylabel(ylabel)
    if cue:
        full_better_cue(ax)


LEFT_OUT_HEADING = "Do the spikes of a left-out tetrode point to the decoded place?"


DECODER_HEADING = "Does the decoder need non-local states outside SWRs?"
"""Panels j and k's headings, centered over each panel."""


FIT_YLABEL = "Better fit to the\ndecoded place\n(nats/spike)"


FIT_GROUPS = {
    "animal": "1  animal's\nplace",
    "other": "2  another\nevent's place",
}
"""Panel j's x groups: what the decoded place's fit is compared with."""


FIT_X = {
    ("animal", "no SWR"): 0.0,
    ("animal", "SWR"): 0.7,
    ("other", "no SWR"): 2.2,
    ("other", "SWR"): 2.9,
}
"""Panel j: each comparison and group's x position."""


DECODER_YLABEL = "Better fit with\nnon-local at any time\n(nats/spike)"
"""Panel k's y label, on three lines to stay under the panel's heading."""


DECODER_YLABEL_Y = 0.46
"""Where panel k's y label is centered on its axis (axes fraction): low enough
to clear the heading, high enough to stay above the figure's lowest text."""


def draw_left_out_fit(
    ax_drawing: Axes, ax: Axes, statistics: dict[str, pd.DataFrame]
) -> Annotation:
    """Panel j: do the spikes of a left-out tetrode point to the decoded place?

    Left, the test as a drawing (``evidence_drawings.draw_left_out_test``).
    Right, one axis: how much better the left-out tetrode's spikes fit the
    place decoded from the other tetrodes than (1) the animal's place (the
    gain over local coding over all bins, ``statistics["animal"]``) and (2) the
    place decoded in another event of the same group and fold (the agreement
    minus the shuffled-event reference, all widths, ``statistics["other"]``),
    each ``tetrode_holdout.holdout_statistics`` indexed by group: for no-SWR
    and SWR events a dot per animal and the animals' mean with its 95 %
    interval in the group's color (named above the figure), a dashed zero line named
    :data:`EQUAL_FIT`. The heading (:data:`LEFT_OUT_HEADING`) sits over the
    drawing."""
    draw_left_out_test(ax_drawing)
    heading = draw_heading(ax_drawing, LEFT_OUT_HEADING)
    for (comparison, group), x in FIT_X.items():
        draw_animal_gain(
            ax, x, statistics[comparison].loc[group], GROUP_COLORS[group], spread=True
        )
    draw_zero_line(ax)
    name_zero_line(ax, EQUAL_FIT, 0.02, offset_pt=1)
    centers = [
        np.mean([x for (c, _), x in FIT_X.items() if c == comparison]) + 0.12
        for comparison in FIT_GROUPS
    ]
    ax.set_xticks(centers, list(FIT_GROUPS.values()))
    ax.set_xlim(-0.4, max(FIT_X.values()) + 0.6)
    low, high = ax.get_ylim()
    ax.set_ylim(min(low, -0.12 * high), high * 1.15)
    ax.set_ylabel(FIT_YLABEL)
    return heading


def draw_decoder_need(
    ax_drawing: Axes,
    ax_time: Axes,
    ax_outside: Axes,
    statistics: RestrictionFigureStatistics,
) -> Annotation:
    """Panel k: does the decoder need non-local states outside SWRs?

    Left, the two decoders as a drawing
    (``evidence_drawings.draw_restriction_test``). Then two axes of how much
    better the decoder with the non-local states at any time predicts the
    spikes than the one with them only in SWRs (the full minus the SWR-only
    decoder per spike, held-out score): "All immobility time", over the immobile bins
    inside SWRs and outside SWRs inside a well visit
    (``restriction_totals.inside_swr_gain_statistics``,
    ``outside_swr_gain_statistics``); "Outside SWRs", over the bins outside
    SWRs of the no-SWR events detected from the held-out decode and over the
    rest of that time (``RestrictionFigureStatistics.events``,
    :data:`~continuum_swr_replay.analysis.event_evidence.restriction_totals.RESTRICTION_FIGURE_OUTSIDE_EVENTS`).
    Each a dot per animal (the median over its epochs) and the animals' mean
    with its 95 % interval, a dashed zero line named :data:`EQUAL_FIT`; the
    second axis on its own scale (about ten times the first's). The heading
    (:data:`DECODER_HEADING`) sits over the drawing."""
    draw_restriction_test(ax_drawing)
    heading = draw_heading(ax_drawing, DECODER_HEADING)
    family = RESTRICTION_FIGURE_FAMILY
    for ax, rows, title in (
        (
            ax_time,
            {
                "inside_swr": statistics.inside.loc[
                    (family, RESTRICTION_FIGURE_INSIDE_SWR)
                ],
                "outside_swr": statistics.outside.loc[
                    (family, RESTRICTION_FIGURE_OUTSIDE_SWR)
                ],
            },
            "All immobility time",
        ),
        (
            ax_outside,
            {
                "in_events": statistics.events.loc[RESTRICTION_FIGURE_EVENT_GROUP],
                "outside_events": statistics.outside.loc[
                    (family, RESTRICTION_FIGURE_OUTSIDE_EVENTS)
                ],
            },
            "Outside SWRs",
        ),
    ):
        labels = DIFFERENCE_LABELS if ax is ax_time else EVENTS_LABELS
        xs = [float(k) for k in range(len(rows))]
        draw_full_minus_swr_axis(
            ax, xs, list(rows.values()), 1.08, ylabel="", cue=False
        )
        name_zero_line(ax, EQUAL_FIT, 0.02, offset_pt=1)
        ax.set_xlim(-0.45, xs[-1] + 0.6)
        ax.set_xticks(xs, [labels[name] for name in rows])
        ax.set_title(title, fontsize=SMALL_SIZE, pad=3)
    # off the top tick label of its axis, which the title overhangs
    shift_text(ax_time.title, 2.5)
    ax_time.set_ylabel(DECODER_YLABEL, y=DECODER_YLABEL_Y)
    for ax in (ax_time, ax_outside):
        first, second = ax.get_xticklabels()
        shift_text(first, -TICK_LABEL_SHIFT_PT)
        shift_text(second, TICK_LABEL_SHIFT_PT)
    return heading


LEFT_OUT_YLABEL = "Left-out tetrode:\nbetter fit (nats/spike)"
"""The y label of the left-out tetrode's split."""


SPLIT_TITLE = "Decoded place over\nanimal's place"


DISTANCE_LABEL = "at least this far from\nany SWR (ms)"


SERIES_START = 1.3
"""The x position of a series' first part, after the "Outside SWRs" column at 0;
the parts are 1 apart."""


PARTS_LABEL_DROP = 13
"""How far below the axis a series' parts label starts (points): just under
the parts' one-line tick labels, beside the two lines of "Outside SWRs" (it
is centered under the parts, clear of that column), so that it sits well above
the next row's letters."""


FOUR_DECODER_STEP = 0.75
"""Panel m, second axis: the x distance between the two differences at one time."""


FOUR_DECODER_GROUP = 2.0
"""Panel m, second axis: the x distance between one time and the next."""


FOUR_DECODER_TIMES = {
    "immobile": "all",
    "inside_swr": "inside_swr",
    "outside_swr": "outside_swr",
}
"""Panel m, second axis: each time of ``restriction_totals.CONTRAST_TIMES``, in
drawing order, by its label's key in ``DIFFERENCE_LABELS``."""


FOUR_DECODER_DIFFERENCES = {
    "full_minus_swr_allowed_per_spike": ("Full \u2212 SWR-allowed", False),
    "swr_allowed_minus_swr_per_spike": ("SWR-allowed \u2212 SWR-only", True),
}
"""Panel m, second axis: each difference of
``restriction_totals.SWR_ALLOWED_FIGURE_DIFFERENCES``, its name in the legend
and whether its dots are open (the one against the SWR-only decoder, of which
the SWR-allowed decoder is a variant)."""


FOUR_DECODER_YLABEL = "Held-out log score\ndifference\n(nats/spike)"


FOUR_DECODER_EVENTS_YLABEL = (
    "Held-out log score,\nfull \u2212 SWR-allowed\n(nats/spike)"
)


def draw_left_out_split(ax: Axes, statistics: dict) -> None:
    """The left-out split: Figure 2j's first comparison, the left-out tetrode's better
    fit to the decoded place than to the animal's place (the gain over local
    coding per spike), for no-SWR and SWR events, over all bins, the bins with
    a spike and the silent bins (``statistics``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``left_out_split``), drawn by ``heldout_gain_panels.draw_split_gain``; the dashed
    zero line named :data:`EQUAL_FIT`."""
    draw_split_gain(ax, statistics, SPLIT_TITLE)
    low, high = gain_range(
        table.loc[group] for table in statistics.values() for group in table.index
    )
    label_gain_axis(ax, LEFT_OUT_YLABEL, min(-0.12, low - 0.08 * (high - low)))
    name_zero_line(ax, EQUAL_FIT, 0.02, offset_pt=-2, va="top")
    ax.set_ylim(None, high + 0.15 * (high - low))  # room for the groups' names


def draw_outside_swr_series(
    ax: Axes, outside: pd.DataFrame, parts: pd.DataFrame
) -> None:
    """The gain outside SWRs: the full decoder minus the SWR-only decoder per spike
    over every immobile bin outside SWRs, then over the bins farther than each
    of :data:`OUTSIDE_SWR_MARGINS_S` from every SWR (``parts``' ``beyond_swr_margin``
    rows), a dot per animal and the mean with its interval, a thin line through
    the means, the margins' label under their tick labels
    (:data:`DISTANCE_LABEL`), a dashed zero line and which way the full decoder
    is better."""
    rows = [outside.loc[(RESTRICTION_FIGURE_FAMILY, RESTRICTION_FIGURE_OUTSIDE_SWR)]]
    rows += [
        parts.loc[
            ("beyond_swr_margin", margin, RESTRICTION_FIGURE_FAMILY, "gain_per_spike")
        ]
        for margin in OUTSIDE_SWR_MARGINS_S
    ]
    names = [f"{margin * 1000:g}" for margin in OUTSIDE_SWR_MARGINS_S]
    xs = [0.0, *(SERIES_START + k for k in range(len(OUTSIDE_SWR_MARGINS_S)))]
    draw_full_minus_swr_axis(ax, xs, rows, 1.05, through_means=True)
    ax.set_xlim(-0.45, xs[-1] + 0.6)
    ax.set_xticks(xs, [DIFFERENCE_LABELS["outside_swr"], *names])
    # the parts' label, centered under their tick labels
    ax.annotate(
        DISTANCE_LABEL, (float(np.mean(xs[1:])), 0), xycoords=("data", "axes fraction"),
        xytext=(0, -PARTS_LABEL_DROP), textcoords="offset points", ha="center",
        va="top",
        fontsize=SMALL_SIZE, annotation_clip=False,
    )  # fmt: skip


def draw_four_decoders(axes: Sequence[Axes], statistics: SwrAllowedStatistics) -> None:
    """The fourth-decoder panel: three axes with the fourth decoder (``statistics``:
    ``events_figure_inputs.read_supp_figure02_inputs``' ``four_decoders``), in
    ``restriction_totals.RESTRICTION_FIGURE_FAMILY`` per spike. First axis: the
    SWR-only, SWR-allowed and full decoders over the local-only decoder over
    all the immobile time (``SWR_ALLOWED_FIGURE_DECODERS``). Second axis: at
    each time (:data:`FOUR_DECODER_TIMES`) the two differences of
    :data:`FOUR_DECODER_DIFFERENCES`, named in a legend above the axis. Third
    axis: the full minus the SWR-allowed decoder outside SWRs in the no-SWR
    held-out events."""
    ax_decoders, ax_difference, ax_events = axes
    family = RESTRICTION_FIGURE_FAMILY
    times = statistics.times
    draw_decoder_gain_axis(
        ax_decoders,
        {m: times.loc[("immobile", family, m)] for m in SWR_ALLOWED_FIGURE_DECODERS},
    )
    xs, rows, hollow = [], [], []
    for k, time in enumerate(FOUR_DECODER_TIMES):
        for j, measure in enumerate(SWR_ALLOWED_FIGURE_DIFFERENCES):
            xs.append(k * FOUR_DECODER_GROUP + j * FOUR_DECODER_STEP)
            rows.append(times.loc[(time, family, measure)])
            hollow.append(FOUR_DECODER_DIFFERENCES[measure][1])
    draw_full_minus_swr_axis(
        ax_difference, xs, rows, 1.08, hollow=hollow, ylabel=FOUR_DECODER_YLABEL,
        cue=False,
    )  # fmt: skip
    centers = [
        k * FOUR_DECODER_GROUP + (FOUR_DECODER_STEP + MEAN_OFFSET) / 2
        for k in range(len(FOUR_DECODER_TIMES))
    ]
    ax_difference.set_xlim(-0.45, xs[-1] + MEAN_OFFSET + 0.45)
    ax_difference.set_xticks(
        centers, [DIFFERENCE_LABELS[name] for name in FOUR_DECODER_TIMES.values()]
    )
    handles = [
        Line2D(
            [], [], ls="", marker="o", ms=2.5, color=NEUTRAL_DOTS, mew=0.5,
            mfc="none" if open_dots else NEUTRAL_DOTS,
        )
        for _, open_dots in FOUR_DECODER_DIFFERENCES.values()
    ]  # fmt: skip
    ax_difference.legend(
        handles, [name for name, _ in FOUR_DECODER_DIFFERENCES.values()],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
        fontsize=SMALL_SIZE, handletextpad=0.1, columnspacing=1.0,
        borderaxespad=0.2,
    )  # fmt: skip
    draw_full_minus_swr_axis(
        ax_events, [0.0], [statistics.events.loc[RESTRICTION_FIGURE_EVENT_GROUP]],
        1.08, ylabel=FOUR_DECODER_EVENTS_YLABEL,
    )  # fmt: skip
    ax_events.set_xlim(-0.45, MEAN_OFFSET + 0.45)
    ax_events.set_xticks([0.0], [EVENTS_LABELS["in_events"]])
    ax_events.set_title(EVENTS_TITLE, fontsize=SMALL_SIZE, pad=3)
