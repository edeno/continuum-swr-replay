"""The panels of how the non-local events overlap SWRs and the other detectors'
events: Figure 2c to f and Supplementary Figure S2g and n.

Figure 2c, the SWRs by content (:func:`draw_swr_bars`), and 2d, the non-local
events by SWR overlap (:func:`draw_events_bars`), as horizontal bars of the
mean over animals with each animal's dot and the percent written
(:func:`draw_class_bars`); 2e, each detector's events with non-local activity
and the non-local events each finds (:func:`draw_detector_overlap`); 2f, event
minus SWR start and end (:func:`draw_offsets`). S2g, each event against its
SWR by timing case (:func:`draw_boundary_timing`); S2n, the share of each
detector's events that each other detector's events overlap
(:func:`draw_detector_agreement`, of ``agreement_matrix.agreement_matrix``).
A percent is written by the caller's ``percent_text`` (the summary's
rounding: ``visualization/`` does not import ``reported/``). Nothing is
computed here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator

from continuum_swr_replay.analysis.detector_comparison import nonlocal_comparison
from continuum_swr_replay.analysis.detector_comparison.agreement_matrix import (
    MATRIX_DETECTORS,
)
from continuum_swr_replay.analysis.detector_comparison.inventory_run import (
    SWR_DEFINITIONS,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    OFFSET_TAILS_S,
    TIMING_TOLERANCE,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.visualization.evidence_drawings import draw_boundary_cases
from continuum_swr_replay.visualization.heldout_gain_panels import REFERENCE_COLOR
from continuum_swr_replay.visualization.palettes import (
    COLORS,
    OVERLAP_CLASSES,
    detector_color,
)
from continuum_swr_replay.visualization.panel_layout import shift_text
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

C_OTHER = "white"
"""Panel c's 'Other' SWRs: an outlined bar, no state's color (they are mostly
mixed-state, not No-Spike)."""


CONTENT_CLASS_STYLES = {
    "with_nonlocal": ("With non-local", COLORS["Non-Local"]),
    "mostly_local": ("Mostly Local", COLORS["Local"]),
    "other": ("Other", C_OTHER),
}
"""Panel c's content classes (``nonlocal_comparison.CONTENT_CLASSES``), top to
bottom: each one's name and color."""


DETECTOR_LABELS = dict(
    zip(
        nonlocal_comparison.FIGURE_DETECTORS,
        ("Kay (SWR)", "Karlsson", "Yu", "Zugaro", "Carey", "MUA", "Widloski"),
        strict=True,
    )
)
"""Panel e's name of each detector it draws
(``nonlocal_comparison.FIGURE_DETECTORS``, in its order)."""


def draw_class_bars(
    ax: Axes,
    rows: Sequence[tuple[str, float, pd.Series, str, bool]],
    title: str,
    xlabel: str,
    percent_text: Callable[[float], str],
) -> None:
    """Classes as horizontal bars, top to bottom: the mean over animals as a bar
    with its percent (written by ``percent_text``) in a column past the axis's
    100, each animal's share as a dot.

    ``rows`` are (label, the mean over animals, the animals' shares, color,
    bold label).
    """
    n_rows = len(rows)
    for i, (_, share, animals, color, _) in enumerate(rows):
        y = n_rows - 1 - i
        ax.barh(
            y, 100 * share, color=color, height=0.65, linewidth=0.5,
            edgecolor="#777777" if color == C_OTHER else "none",
        )  # fmt: skip
        ax.scatter(
            100 * animals.to_numpy(), y + np.linspace(-0.18, 0.18, len(animals)),
            s=3, color="k", lw=0, zorder=3,
        )  # fmt: skip
        ax.text(
            1.0, y, f"{percent_text(share)}%",
            transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=SMALL_SIZE, fontweight="bold" if rows[i][4] else "normal",
        )  # fmt: skip
    ax.set_yticks(range(n_rows), [label for label, *_ in rows][::-1])
    for tick, (*_, bold) in zip(ax.get_yticklabels()[::-1], rows, strict=True):
        tick.set_fontweight("bold" if bold else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.set_xlim(0, 125)  # 100 to 125 holds the percents
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(xlabel)
    # right-aligned, so a title wider than the bars runs over the class labels
    # rather than under the next panel's letter
    ax.set_title(title, fontsize=SMALL_SIZE, pad=3, loc="right")


def draw_swr_bars(
    ax: Axes,
    kay: pd.Series,
    animals: pd.DataFrame,
    percent_text: Callable[[float], str],
) -> None:
    """Panel c: the SWRs by content.

    Dots are the animals (``content_class_animal_shares``), bars their mean
    (``nonlocal_comparison.content_class_means`` of
    ``other_detector_statistics``' row, the events summary's ``kay_*`` values);
    the count is every SWR.
    """
    means = nonlocal_comparison.content_class_means(kay)
    rows = [
        (name, means[c], animals[c], color, c == "with_nonlocal")
        for c, (name, color) in CONTENT_CLASS_STYLES.items()
    ]
    draw_class_bars(
        ax, rows, f"SWRs (n = {int(kay['n_events']):,})", "% SWRs", percent_text
    )


def draw_events_bars(
    ax: Axes, classes: dict, animals: pd.DataFrame, percent_text: Callable[[float], str]
) -> None:
    """Panel d: the non-local events by SWR overlap.

    Dots are the animals (``overlap_class_animal_shares``), bars their mean
    (``overlap_class_statistics``' ``*_fraction_animal_mean``); the count is
    every event.
    """
    rows = [
        (name, classes[f"{c}_fraction_animal_mean"], animals[c], color, c == "non_swr")
        for c, (name, color) in OVERLAP_CLASSES.items()
    ]
    draw_class_bars(
        ax,
        rows,
        f"Non-local events (n = {classes['n_events']:,})",
        "% events",
        percent_text,
    )


def draw_detector_bars(
    ax: Axes, shares: pd.DataFrame, n_rows: int, xlabel: str, show_labels: bool
) -> None:
    """One bar per detector (the mean over animals) with a dot per animal, top
    to bottom.

    The SWR definitions other than Kay's are drawn faded.
    """
    for i, (detector, row) in enumerate(shares.iterrows()):
        y = n_rows - 1 - i
        faded = detector in SWR_DEFINITIONS and detector != "kay"
        ax.barh(
            y, 100 * row["animal_mean"], color=detector_color(detector), height=0.65,
            alpha=0.55 if faded else 1.0,
        )  # fmt: skip
        animals = 100 * row["animals"]
        ax.scatter(
            animals, y + np.linspace(-0.18, 0.18, len(animals)), s=3, color="k", lw=0,
            zorder=3,
        )  # fmt: skip
    ax.set_yticks(range(n_rows), [DETECTOR_LABELS[d] for d in shares.index][::-1])
    ax.tick_params(axis="y", labelleft=show_labels)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 104)  # a dot at 100 % is drawn whole
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(xlabel)


def draw_detector_overlap(
    ax_content: Axes,
    ax_caught: Axes,
    overlap: pd.DataFrame,
    with_nonlocal: pd.DataFrame,
) -> None:
    """Panel e: what each detector's events contain, and what it catches.

    Dots are animals; bars are their mean.

    Left, panel c's question for every detector: the share of its own events
    that overlap a non-local event; right, panel d's: the share of non-local
    events its events overlap. Both tables list the detectors in one order.
    """
    n_rows = len(overlap)
    draw_detector_bars(ax_content, with_nonlocal, n_rows, "% of\ndetections", True)
    ax_content.set_title(
        "Detections with\nnon-local activity", fontsize=SMALL_SIZE, pad=3
    )
    draw_detector_bars(ax_caught, overlap, n_rows, "% of non-local\nevents", False)
    ax_caught.set_title("Non-local\nevents found", fontsize=SMALL_SIZE, pad=3)
    # the two headings, wider than their axes, apart
    shift_text(ax_content.title, -2.5)
    shift_text(ax_caught.title, 2.5)
    ax_caught.spines["left"].set_visible(False)


def draw_offsets(ax_start: Axes, ax_end: Axes, distribution: pd.DataFrame) -> None:
    """Panel f: event minus SWR start (top) and end (bottom), as the percent of
    event-SWR pairs in each 5 ms bin on a log axis.

    Bars are the mean over animals (``shared_statistics.animal_mean``), outlines
    the animals (``distribution``: ``event_statistics.boundary_offset_distribution``,
    each animal's mean over its epochs of each epoch's percent).
    """
    for ax, bound, label in ((ax_start, "start", "Start"), (ax_end, "end", "End")):
        mine = distribution[distribution["bound"] == bound]
        by_animal = mine.pivot(index="bin_low", columns="animal", values="percent")
        high = mine.groupby("bin_low")["bin_high"].first()
        low_ms, high_ms = 1000 * by_animal.index.to_numpy(), 1000 * high.to_numpy()
        centers = (low_ms + high_ms) / 2
        ax.bar(
            centers, animal_mean(mine, "bin_low", "percent").to_numpy(),
            width=high_ms - low_ms, color="#bbbbbb", lw=0,
        )  # fmt: skip
        ax.step(centers, by_animal.to_numpy(), where="mid", color="k", lw=0.5,
                alpha=0.35)  # fmt: skip
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(low_ms[0], high_ms[-1])
        ax.set_yscale("log")
        ax.set_ylim(0.03, 60)
        ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.text(
            0.03, 0.95, label, transform=ax.transAxes, va="top", fontsize=SMALL_SIZE
        )  # fmt: skip
    ax_start.tick_params(labelbottom=False)
    ax_end.set_xlabel("Event − SWR bound (ms)")
    ax_start.set_ylabel("% of pairs per 5 ms")
    ax_start.yaxis.set_label_coords(-0.3, 0.0)


TIMING_CASES = (
    ("Same start and end", "together", "together"),
    ("Starts later", "later", "together"),
    ("Starts earlier", "earlier", "together"),
    ("Ends earlier", "together", "earlier"),
    ("Ends later", "together", "later"),
    ("Shorter at both ends", "later", "earlier"),
    ("Longer at both ends", "earlier", "later"),
    ("Starts and ends later", "later", "later"),
    ("Starts and ends earlier", "earlier", "earlier"),
)
"""Panel g's rows, top to bottom: each case's name and the start and end class
its drawing shows (``event_statistics.TIMING_CLASSES``): the same start and
end, the four cases with one bound apart, then the four with both apart; each
case beside its opposite (a fixed order, not sorted by share)."""


TIMING_NOTE = f"same: within {1000 * OFFSET_TAILS_S[TIMING_TOLERANCE]:g} ms"
"""Panel g's note of what "same" means (the tolerance of
``event_statistics.TIMING_TOLERANCE``)."""


TIMING_BAR_COLOR = "#bbbbbb"
"""Panel g's bars of the mean over animals: a neutral gray, under the animals'
dots."""


def draw_boundary_timing(
    ax_cases: Axes, ax: Axes, timing: pd.DataFrame, percent_text: Callable[[float], str]
) -> None:
    """The timing panel: each SWR-overlapping event against its matched SWR, one row per
    case of :data:`TIMING_CASES`, in its fixed order. At the left the
    case's name and a small drawing of it
    (``evidence_drawings.draw_boundary_cases``); at the right a bar of the mean
    over animals of each animal's share with a dot per animal, and the percent
    at the bar's end (``timing``: ``boundary_timing_statistics``, a row per
    start and end class). A note in gray says what "same" means."""
    draw_boundary_cases(ax_cases, list(TIMING_CASES))
    rows = [timing.loc[(start, end)] for _, start, end in TIMING_CASES]
    for k, row in enumerate(rows):
        mean = 100 * row["share_animal_mean"]
        ax.barh(k, mean, height=0.55, color=TIMING_BAR_COLOR, lw=0, zorder=1)
        animals = 100 * np.asarray(row["animals"], dtype=float)
        ax.scatter(
            animals, np.full(animals.size, k), s=5, color="black", lw=0, zorder=2
        )
        ax.text(
            max(mean, animals.max()) + 1.5, k,
            f"{percent_text(mean / 100)}%", ha="left",
            va="center", fontsize=SMALL_SIZE,
        )  # fmt: skip
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    # room for the largest animal's dot and the percent written after it
    largest = max(100 * float(np.max(row["animals"])) for row in rows)
    upper = 10 * np.ceil((largest + 8) / 10)
    ax.set_xlim(0, upper)
    ax.set_xticks(np.arange(0, upper + 1, 10 if upper <= 50 else 25))
    ax.set_xlabel("% of overlapping pairs")
    ax.text(
        1.0, 1.0, TIMING_NOTE, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    ax_cases.set_title("Event against its SWR", fontsize=SMALL_SIZE, pad=3, loc="left")


AGREEMENT_LABELS = dict(
    zip(
        MATRIX_DETECTORS,
        ("Non-local", "Kay (SWR)", "Karlsson", "Yu", "Zugaro", "Carey", "MUA", "Widloski"),
        strict=True,
    )
)  # fmt: skip
"""Panel n's name of each detector (``agreement_matrix.MATRIX_DETECTORS``, in
its order): the non-local detector, then Figure 2e's detectors by its names."""


AGREEMENT_ROWS_LABEL = "Events of"


AGREEMENT_COLUMNS_LABEL = "% overlapped by an event of"


AGREEMENT_COLORS = LinearSegmentedColormap.from_list(
    "agreement", ("#ffffff", "#3b3b3b")
)
"""Panel n's shades, from no event overlapped (white) to every event."""


AGREEMENT_SAME = "\u2013"
"""Panel n: what a detector's cell against itself holds (an en dash)."""


AGREEMENT_LIGHT_TEXT_FROM = 55.0
"""Panel n: a cell at or above this percent is written in white."""


def draw_detector_agreement(ax: Axes, matrix: pd.DataFrame) -> None:
    """Panel n: for each detector (a row), the percent of its events that an
    event of each other detector (a column) overlaps, the mean over animals
    written in the cell and shaded by it (a dash for a detector against
    itself); the detectors in
    ``agreement_matrix.MATRIX_DETECTORS``' order on both axes, the columns
    named above (``matrix``: ``agreement_matrix.agreement_matrix``)."""
    detectors = list(MATRIX_DETECTORS)
    percent = 100 * (
        matrix["animal_mean"]
        .unstack("target")
        .reindex(index=detectors, columns=detectors)
        .to_numpy(dtype=float)
    )
    ax.imshow(percent, cmap=AGREEMENT_COLORS, vmin=0, vmax=100, aspect="auto")
    for (row, column), value in np.ndenumerate(percent):
        light = np.isfinite(value) and value >= AGREEMENT_LIGHT_TEXT_FROM
        ax.text(
            column, row, f"{value:.0f}" if np.isfinite(value) else AGREEMENT_SAME,
            ha="center", va="center", fontsize=SMALL_SIZE,
            color="white" if light else "black" if np.isfinite(value) else REFERENCE_COLOR,
        )  # fmt: skip
    labels = [AGREEMENT_LABELS[detector] for detector in detectors]
    ax.set_xticks(range(len(detectors)), labels)
    ax.set_yticks(range(len(detectors)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylabel(AGREEMENT_ROWS_LABEL)
    ax.set_title(AGREEMENT_COLUMNS_LABEL, fontsize=SMALL_SIZE, pad=4)
