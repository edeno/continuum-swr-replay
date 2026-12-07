#!/usr/bin/env python
"""Generate Supplementary Figure S2, the supplement to Figure 2, its panels in
the order the text cites them, in six rows: the decoder on these recordings
(a to e), the count is robust (f, g), the held-out tests (h to j), the animals
agree and the posterior's spread (k, l), a fourth decoder (m), and how the
detectors agree (n). Each panel's
question, and the analysis function it draws:

    a — do the decoder's states mean what they claim, by held-out spikes?
        (``state_evidence.calibration_statistics``)
    b — MUA around the start of No-Spike periods
        (``triggered_analysis.stored_no_spike_trace``).
    c — how the immobile time is spread over non-local probability
        (``nonlocal_probability.animal_probability_distribution``).
    d — how far the decoded place is from the animal by Local probability
        (``quality_metrics.animal_distance_by_local_probability``).
    e — the share of time in each decoder state while the animal moves and
        while it is still at a well (``quality_metrics.animal_state_fractions``).
    f — the share of events with no SWR at other settings of the event rule and
        the SWR detector (``rule_sweep.sweep_statistics``).
    g — each event's start and end against its SWR's
        (``event_statistics.boundary_timing_statistics``).
    h — where non-local time sits in MUA (``nonlocal_by_signal.animal_nonlocal_shares``).
    i — Figure 2j's first comparison by bins with and without a spike
        (``tetrode_holdout.holdout_statistics``).
    j — Figure 2k's gain outside SWRs, away from the SWRs
        (``restriction_totals.outside_swr_subset_statistics``).
    k — Figure 2g's traces, animal by animal
        (``triggered_analysis.stored_animal_window_medians``).
    l — how concentrated the decoded position is, no-SWR against SWR events
        (``event_statistics.hpd_distribution``).
    m — Figure 2k against a fourth decoder, SWR-allowed
        (``restriction_totals.swr_allowed_statistics``).
    n — Figure 2e for every pair of detectors: the share of each detector's
        events that each other detector's events overlap
        (``agreement_matrix.agreement_matrix``).

Every event panel is over the events that start inside a well visit. What the
figure reads, and its tests, are in ``docs/figure-pipeline.md``; each panel's
values and questions in ``reported/questions.py``.

Usage
-----
    python scripts/figures/generate_supp_figure02.py
    python scripts/figures/generate_supp_figure02.py --draft

``--draft`` renders a marked draft, as Figure 2's (``generate_figure02.py``):
the stored inputs were made before the canonical tables' rebuild and hold
epochs outside the cohort, which the script refuses without it. A draft reads
the events of the analyzed epochs and those epochs' part of each input
(``visualization/draft_inputs.py``), carries the draft's mark, and records the
mark's sentence, the epochs read and why a stored input is stale in its
provenance file. One input is a summary over its epochs and cannot be read in
part (panel a's calibration bins): a draft draws it as stored and records the
epochs it holds as a reason.
"""

import argparse
import logging
import string
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.decode_quality.nonlocal_probability import (
    HIGH_CUT,
)
from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    MOVEMENT_STATES,
    STATE_PROBABILITY_COLUMNS,
)
from continuum_swr_replay.analysis.detector_comparison.agreement_matrix import (
    MATRIX_DETECTORS,
)
from continuum_swr_replay.analysis.event_evidence.restriction_totals import (
    OUTSIDE_SWR_MARGINS_S,
    RESTRICTION_FIGURE_EVENT_GROUP,
    RESTRICTION_FIGURE_FAMILY,
    RESTRICTION_FIGURE_OUTSIDE_SWR,
    SWR_ALLOWED_FIGURE_DECODERS,
    SWR_ALLOWED_FIGURE_DIFFERENCES,
    SwrAllowedStatistics,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.summary import (
    probability_bin_center,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    HPD_BIN_EDGES_CM,
    HPD_TIGHT_CM,
    OFFSET_TAILS_S,
    TIMING_TOLERANCE,
    nonlocal_below_threshold_statistics,
)
from continuum_swr_replay.analysis.event_properties.nonlocal_by_signal import (
    DETECTION_LEVELS,
    MUA_LEVEL_Z,
)
from continuum_swr_replay.analysis.event_properties.rule_sweep import (
    RULE,
)
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    TRIGGERED_SIGNALS,
    WINDOW_KINDS,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.visualization.draft_inputs import (
    DRAFT_HELP,
    DraftReading,
)
from continuum_swr_replay.visualization.events_figure_inputs import (
    read_supp_figure02_inputs,
)
from continuum_swr_replay.visualization.evidence_drawings import draw_boundary_cases
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.heldout_gain_panels import (
    DIFFERENCE_LABELS,
    EQUAL_FIT,
    EVENTS_LABELS,
    EVENTS_TITLE,
    GROUP_COLORS,
    MEAN_OFFSET,
    NEUTRAL_DOTS,
    REFERENCE_COLOR,
    animal_values,
    draw_decoder_gain_axis,
    draw_full_minus_swr_axis,
    draw_split_gain,
    gain_range,
    label_gain_axis,
    name_zero_line,
)
from continuum_swr_replay.visualization.palettes import (
    ANIMAL_LINE_COLOR,
    COLORS,
    EVENT_KINDS,
    SIGNAL_LABELS,
    readable_text_color,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    fit_panel,
    letter_layout,
    panel_spans,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    SMALL_SIZE,
    check_full_width,
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
)
from continuum_swr_replay.visualization.signal_share_panels import draw_share_by_signal
from continuum_swr_replay.visualization.simulated_run_panels import STATE_COLORS

# ---------------------------------------------------------------------------
# Data choices
# ---------------------------------------------------------------------------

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
SWEEP_SCALES = {
    "probability_threshold": 1.0,
    "minimum_samples": 1000 * DECODE_SAMPLE_S,
    "swr_threshold_z": 1.0,
}
"""What each setting's value is multiplied by on the sweep panel's x axis: the
minimum run length in samples is drawn as the shortest event it keeps, in ms
(n samples of 2 ms; the rule's 7 samples, its 15 ms, is a shortest event of
14 ms)."""

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

# Inches: the full page width, six rows (the module's docstring).
HEIGHT = 7.7

#: Where the y label of the top axis of two stacked axes is centered, as a
#: share of that axis' height: above the middle, clear of the end of the
#: bottom axis' label (panels f and h).
STACKED_YLABEL_Y = 0.62

COLUMNS = {
    "a": -0.0036, "b": 0.322, "c": 0.570, "d": 0.774,
    "a2": 0.252, "a3": 0.446, "a4": 0.622, "a5": 0.828,
}  # fmt: skip
"""Where the drawings of the panels of each letter column start (figure width;
convention 10): the rows' first panels (``a``, at the figure's edge: it is
saved cropped to its ink), three columns the later rows' panels share (``b``,
``c``, ``d``), and the first row's second to fifth panels (``a2`` to ``a5``),
five panels that share no column with the rows below."""
LAYOUT = (
    (
        (0.8525, 0.925),
        (
            ("state_calibration", "a", 0.232),
            ("no_spike_mua", "a2", 0.430),
            ("nonlocal_probability", "a3", 0.606),
            ("decoded_distance", "a4", 0.808),
            ("state_fractions", "a5", 0.9935),
        ),
    ),
    (
        (0.6673, 0.7693),
        (
            ("rule_sweep", "a", 0.53),
            ("boundary_timing", "c", 0.9871),
        ),
    ),
    (
        (0.4758, 0.5654),
        (
            ("nonlocal_mua", "a", 0.2971),
            ("left_out_split", "b", 0.545),
            ("outside_distance", "c", 0.98),
        ),
    ),
    (
        (0.338, 0.3927),
        (
            ("event_traces", "a", 0.7226),
            ("hpd", "d", 0.9878),
        ),
    ),
    (
        (0.1945, 0.2541),
        (("four_decoders", "a", 0.98),),
    ),
    (
        (0.0116, 0.113),
        (("detector_agreement", "a", 0.98),),
    ),
)
"""The figure's rows, top to bottom: each row's frames' bottom and top (figure
height), then its panels left to right, each with the column where its drawing
starts (:data:`COLUMNS`) and where it ends (figure width), as
``panel_layout.panel_spans`` reads them. Read in this order the panels are in
the order the text cites them, so their letters follow from it."""
PANELS = tuple(panel for _, row in LAYOUT for panel, _, _ in row)
"""The panels in the order the text cites them."""
LETTERS = dict(zip(PANELS, string.ascii_lowercase, strict=False))
PANEL_GRIDS = {
    "boundary_timing": (1, 2),
    "nonlocal_mua": (2, 1),
    "rule_sweep": (2, 3),
    "event_traces": (1, len(TRIGGERED_SIGNALS)),
    "four_decoders": (1, 3),
}
"""The panels drawn on several axes in their frame: rows and columns."""
PANEL_ROW_SHARES = {"rule_sweep": (2.2, 1), "nonlocal_mua": (1.2, 1)}
"""The heights of a stacked panel's rows, as shares (equal when not named)."""
ROW_GAP = 0.1
"""The gap between a stacked panel's rows, as a share of its frame's height."""
PANEL_COLUMN_SHARES = {
    "boundary_timing": (1.15, 1.0),
    "four_decoders": (0.7, 1.6, 0.35),
}
"""The widths of a panel's columns, as shares (equal when not named): the
timing panel's drawing and bars, and the fourth-decoder panel's three axes."""
PANEL_COLUMN_GAPS = {
    "rule_sweep": 0.375,
    "boundary_timing": 0.0619,
    "event_traces": 0.75,
    "four_decoders": 0.7059,
}
"""The gap between a panel's columns of axes, as a share of their mean width
(``panel_layout.fit_panel``)."""
CALIBRATION_DODGE = 0.025
"""How far apart the states' points sit at each probability bin (x units)."""
SWEEP_TICKS = {
    "probability_threshold": (0.5, 0.8, 0.95),
    "minimum_samples": (14, 50, 100),
    "swr_threshold_z": (0, 2, 4, 6),
}
"""The sweep panel's x ticks, in its drawn units: the value used and the ends."""
SERIES_START = 1.3
"""The x position of a series' first part, after the "Outside SWRs" column at 0;
the parts are 1 apart."""
PARTS_LABEL_DROP = 13
"""How far below the axis a series' parts label starts (points): just under
the parts' one-line tick labels, beside the two lines of "Outside SWRs" (it
is centered under the parts, clear of that column), so that it sits well above
the next row's letters."""
HPD_TICKS_CM = (10, 25, 50, 100, 400)
FOUR_DECODER_STEP = 0.75
"""Panel m, second axis: the x distance between the two differences at one time."""
FOUR_DECODER_GROUP = 2.0
"""Panel m, second axis: the x distance between one time and the next."""

# ---------------------------------------------------------------------------
# Labels and colors
# ---------------------------------------------------------------------------

CALIBRATION_COLORS = {
    "Local": STATE_COLORS["Local"],
    "Non-Local Continuous": STATE_COLORS["Continuous"],
    "Non-Local Fragmented": STATE_COLORS["Fragmented"],
}
"""The calibration panel's states (``state_evidence.IN_VISIT_CALIBRATION_METRICS``),
in the decoder figures' state colors."""
STATE_FRACTION_STATES = {
    "Local": STATE_COLORS["Local"],
    "No-Spike": STATE_COLORS["No-Spike"],
    "Cont.": STATE_COLORS["Continuous"],
    "Frag.": STATE_COLORS["Fragmented"],
}
"""The state-fractions panel's states, in ``quality_metrics.STATE_PROBABILITY_COLUMNS``'
order, each with its name under the axis (Continuous and Fragmented shortened;
panel a names them in full in the same colors) and the decoder figures' color."""
STATE_FRACTION_LABELS = {"moving": "moving", "immobile": "still, at a well"}
"""The state-fractions panel's name of each of ``quality_metrics.MOVEMENT_STATES``."""
STATE_FRACTION_OFFSETS = (-0.2, 0.2)
"""Where each movement state's dots sit about a state's place on the x axis."""
CALIBRATION_YLABEL = "State's place over a\nmismatched place\n(nats/spike)"
"""The calibration panel's y label."""
NO_SPIKE_COLOR = COLORS["No-Spike"]
SWEEP_XLABELS = {
    "probability_threshold": "Non-local\nprobability",
    "minimum_samples": "Minimum\nduration (ms)",
    "swr_threshold_z": "SWR\nthreshold (z)",
}
"""The sweep panel's x label of each swept setting."""
TIMING_NOTE = f"same: within {1000 * OFFSET_TAILS_S[TIMING_TOLERANCE]:g} ms"
"""Panel g's note of what "same" means (the tolerance of
``event_statistics.TIMING_TOLERANCE``)."""
TIMING_BAR_COLOR = "#bbbbbb"
"""Panel g's bars of the mean over animals: a neutral gray, under the animals'
dots."""
LEFT_OUT_YLABEL = "Left-out tetrode:\nbetter fit (nats/spike)"
"""The y label of the left-out tetrode's split."""
SPLIT_TITLE = "Decoded place over\nanimal's place"
DISTANCE_LABEL = "at least this far from\nany SWR (ms)"
HPD_XLABEL = "95 % HPD length (cm)"
"""The posterior-spread panel's x label: each event's mean over its bins of the
length of track that holds 95 % of the decoded probability (on one line, clear
of the next row's titles; the mean over the bins is in the caption)."""
HPD_YLABEL = "% of events"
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


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Drawing, in panel order
# ---------------------------------------------------------------------------


def draw_state_calibration(ax: Axes, bins: pd.DataFrame) -> None:
    """The calibration panel: for Local, Continuous and Fragmented, on one
    axis, the held-out evidence per spike for the state's place over a
    mismatched place against the state's probability, the animals' mean with
    its 95 % interval at each probability bin's center (the states a little
    apart so that the intervals show), each state named at its line's end in
    its color, and a dashed line at zero (``bins``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``state_calibration``). Random 10-bin immobile windows that start inside a
    well visit, grouped by the state's probability: for Local, the held-out
    tetrodes' spikes at the animal's place over mismatched places; for
    Continuous and Fragmented, the place decoded from one half of the tetrodes
    scored on the other half over mismatched places (a window in which the
    scored half never spiked has no value). No-Spike is not drawn: a confident
    No-Spike label forces both halves silent, so it is no test. The probability
    bins come from the decode with every tetrode, only the remote place is held
    out by the tetrode split, and the encodings are fit on running time in other
    time blocks."""
    ends = []
    for k, (state, color) in enumerate(CALIBRATION_COLORS.items()):
        mine = bins[bins["state"] == state]
        estimate = mine["animal_estimate"].to_numpy()
        centers = mine["pbin"].map(probability_bin_center).to_numpy()
        x = centers + (k - 1) * CALIBRATION_DODGE
        ax.errorbar(
            x, estimate,
            yerr=[estimate - mine["animal_ci_lo"], mine["animal_ci_hi"] - estimate],
            color=color, marker="o", ms=2.5, lw=1.0, capsize=0,
        )  # fmt: skip
        ends.append((estimate[-1], state, color))
    # each state named at its line's end, the names at least a line apart
    # (points), from the highest down
    ax.autoscale_view()
    to_points = 72 / ax.figure.dpi
    offsets, previous = {}, None
    for y, state, _ in sorted(ends, reverse=True):
        y_pt = ax.transData.transform((0, y))[1] * to_points
        placed = y_pt if previous is None else min(y_pt, previous - SMALL_SIZE * 1.15)
        offsets[state], previous = placed - y_pt, placed
    for y, state, color in ends:
        ax.annotate(
            state.removeprefix("Non-Local "), (1.0, y),
            xytext=(2, offsets[state]), textcoords="offset points", ha="left",
            va="center", fontsize=SMALL_SIZE, color=readable_text_color(color),
            annotation_clip=False,
        )  # fmt: skip
    ax.plot([0, 1], [0, 0], color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)
    ax.set_xlim(0, 1.3)  # room for the states' names inside the axis
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("State probability")
    ax.set_ylabel(CALIBRATION_YLABEL)
    ax.set_title("Decoder states, held out", fontsize=SMALL_SIZE, pad=3)


def draw_no_spike_mua(ax: Axes, trace: dict) -> None:
    """The No-Spike panel: MUA around No-Spike starts (``trace``:
    ``events_figure_inputs.read_traces``' ``no_spike_mua``), the animal-balanced median
    with its band as Figure 2g draws its rows, a dotted line at the start and a
    dashed line at the MUA level of immobile time outside the periods. A period
    is the non-local events' rule applied to the No-Spike state
    (``no_spike_periods.no_spike_periods``). The decoder enters the No-Spike
    state when the decoded tetrodes fall silent, so the fall in their MUA
    describes the state and is not a test of it."""
    t_ms = 1000 * np.asarray(trace["time"])
    ax.fill_between(
        t_ms, trace["q25"], trace["q75"], color=NO_SPIKE_COLOR, alpha=0.4, lw=0
    )
    ax.plot(t_ms, trace["median"], color=readable_text_color(NO_SPIKE_COLOR), lw=1.0)
    ax.axhline(trace["level"], color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=3)
    # the level's name stands 2 pt above its line, not on it
    ax.annotate(
        "other times", (t_ms[-1], trace["level"]), xytext=(0, 2),
        textcoords="offset points", ha="right", va="bottom",
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.set_xlim(t_ms[0], t_ms[-1])
    ax.set_xlabel("Time from No-Spike\nstart (ms)")
    ax.set_ylabel("MUA (z)")
    ax.set_title("No-Spike state", fontsize=SMALL_SIZE, pad=3)


def draw_nonlocal_probability(ax: Axes, distribution: pd.DataFrame) -> None:
    """The non-local probability panel: how the immobile time inside the well
    visits is spread over the decoder's non-local probability, the percent of
    the time per bin of 0.02 on a log axis, a thin line per animal and their
    mean in bold (``shared_statistics.animal_mean``), with the event rule's cut (0.8) dotted and named "used"
    (``distribution``: ``events_figure_inputs.read_supp_figure02_inputs``' ``nonlocal_probability``,
    ``nonlocal_probability.animal_probability_distribution``)."""
    by_animal = distribution.pivot(index="bin_low", columns="animal", values="percent")
    high = distribution.groupby("bin_low")["bin_high"].first()
    center = (by_animal.index.to_numpy() + high.to_numpy()) / 2
    ax.plot(center, by_animal.to_numpy(), color=ANIMAL_LINE_COLOR, lw=0.5)
    ax.plot(
        center, animal_mean(distribution, "bin_low", "percent").to_numpy(),
        color="black", lw=1.2,
    )  # fmt: skip
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvline(HIGH_CUT, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
    ax.text(
        HIGH_CUT, 0.98, "used ", transform=ax.get_xaxis_transform(), ha="right",
        va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Non-local probability")
    ax.set_ylabel("% of time")
    ax.set_title("Non-local probability,\nimmobile time", fontsize=SMALL_SIZE, pad=3)


def draw_decoded_distance(
    ax: Axes, by_animal: pd.DataFrame, statistics: pd.DataFrame
) -> None:
    """The decoded-place panel: how far the decoded place (the maximum of the
    position estimate conditional on the non-local states) is from the animal
    against the Local probability, over all analyzed time, a thin line per
    animal (the median over its sessions of each session's median) and the mean
    over animals in bold (``by_animal``, ``statistics``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``decoded_distance``, ``quality_metrics.animal_distance_by_local_probability``)."""
    centers = by_animal.index.to_numpy()
    ax.plot(centers, by_animal.to_numpy(), color=ANIMAL_LINE_COLOR, lw=0.5)
    ax.plot(centers, statistics["animal_mean"].to_numpy(), color="black", lw=1.2)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    # a log axis: the lowest bin of one animal is far above every other value
    ax.set_yscale("log")
    ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Local probability")
    ax.set_ylabel("Distance from\nthe animal (cm)")
    ax.set_title(
        "Decoded place against\nthe animal's place", fontsize=SMALL_SIZE, pad=3
    )


def draw_state_fractions(ax: Axes, animals: pd.DataFrame) -> None:
    """The state-fractions panel: for each decoder state, the percent of time
    in it while the animal moves (faster than 4 cm/s, all analyzed time; filled
    dots) and while it is still inside a well visit (open dots), a dot per
    animal and the mean over animals as a bar, each state named under the axis
    in its color and the two kinds of dot named above it, where a title would be (``animals``: ``events_figure_inputs.read_supp_figure02_inputs``' ``state_fractions``,
    ``quality_metrics.animal_state_fractions``)."""
    for k, (column, color) in enumerate(
        zip(STATE_PROBABILITY_COLUMNS, STATE_FRACTION_STATES.values(), strict=True)
    ):
        for movement, offset in zip(
            MOVEMENT_STATES, STATE_FRACTION_OFFSETS, strict=True
        ):
            values = 100.0 * animals[(movement, column)].to_numpy()
            x = np.full(len(values), k + offset)
            ax.plot(
                x, values, "o", ms=2.5, mew=0.6, color=color,
                mfc=color if movement == "moving" else "white", clip_on=False,
            )  # fmt: skip
            ax.plot(
                [k + offset - 0.14, k + offset + 0.14], [values.mean()] * 2,
                color="black", lw=1.2, solid_capstyle="butt",
            )  # fmt: skip
    ax.set_xlim(-0.5, len(STATE_FRACTION_STATES) - 0.5)
    ax.set_xticks(
        range(len(STATE_FRACTION_STATES)), list(STATE_FRACTION_STATES), rotation=90
    )
    for label, color in zip(
        ax.get_xticklabels(), STATE_FRACTION_STATES.values(), strict=True
    ):
        label.set_color(readable_text_color(color))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("% of time")
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=2.5, mew=0.6, color=NEUTRAL_DOTS,
                   mfc=NEUTRAL_DOTS if movement == "moving" else "white", label=label)
            for movement, label in STATE_FRACTION_LABELS.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=SMALL_SIZE, handletextpad=0.1,
        borderaxespad=0.0, borderpad=0.0, labelspacing=0.2,
    )  # fmt: skip


def draw_rule_sweep(axes: Sequence[Axes], sweep: pd.DataFrame) -> None:
    """The sweep panel: on the top row, the share of events with no SWR at each
    value of each swept setting (one axis each, sharing the y axis), a thin
    line per animal and their mean over animals in bold with its dots, and on every
    axis the value the paper uses dotted and marked "used"; on the bottom row,
    under each, the events detected at each value (thousands, summed over the
    epochs; flat on the SWR threshold's axis, which relabels the rule's
    events). The first two columns are settings of the event rule, under one
    heading; the third is the SWR detector's threshold (``sweep``:
    ``events_figure_inputs.read_supp_figure02_inputs``' ``rule_sweep``)."""
    n = len(SWEEP_XLABELS)
    shares, counts = axes[:n], axes[n:]
    for ax, ax_count, (setting, xlabel) in zip(
        shares, counts, SWEEP_XLABELS.items(), strict=True
    ):
        mine = sweep[sweep["setting"] == setting]
        x = SWEEP_SCALES[setting] * mine["value"].to_numpy()
        used = SWEEP_SCALES[setting] * RULE[setting]
        animals = pd.DataFrame(
            [animal_values(row, "animals") for _, row in mine.iterrows()]
        )
        ax.plot(x, 100 * animals.to_numpy(), color="k", lw=0.5, alpha=0.5)
        ax.plot(x, 100 * mine["no_swr_fraction_animal_mean"].to_numpy(), color="k", lw=1.0,
                marker="o", ms=2)  # fmt: skip
        ax_count.plot(x, mine["n_events"].to_numpy() / 1000, color="k", lw=1.0,
                      marker="o", ms=2)  # fmt: skip
        for a in (ax, ax_count):
            a.axvline(used, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
        ax_count.sharex(ax)
        ax.tick_params(labelbottom=False)
        ax_count.set_xticks(SWEEP_TICKS[setting])
        ax_count.set_xlabel(xlabel)
        if ax is not shares[0]:
            ax.sharey(shares[0])
            ax.tick_params(labelleft=False)
            ax_count.sharey(counts[0])
            ax_count.tick_params(labelleft=False)
    shares[0].set_ylim(0, 100)
    shares[0].set_yticks([0, 50, 100])
    shares[0].set_ylabel("No SWR (%)")
    counts[0].set_ylim(0, 1.15 * sweep["n_events"].max() / 1000)
    counts[0].yaxis.set_major_locator(MaxNLocator(2))
    counts[0].set_ylabel("Events\n(1000s)")
    # one left edge for the two rows' labels, left of the wider row's tick
    # labels; the top row's label sits above the end of the bottom row's
    fig = shares[0].figure
    fig.align_ylabels([shares[0], counts[0]])
    shares[0].yaxis.label.set_y(STACKED_YLABEL_Y)
    counts[0].yaxis.label.set_y(0.3)
    for ax, setting in zip(shares, SWEEP_XLABELS, strict=True):
        ax.text(
            SWEEP_SCALES[setting] * RULE[setting], 3, " used", fontsize=SMALL_SIZE,
            color=REFERENCE_COLOR, ha="left", va="bottom",
        )  # fmt: skip
    # one heading over the event rule's two axes, another over the detector's
    first, second = shares[0].get_position(), shares[1].get_position()
    for ax, heading, x in (
        (
            shares[0],
            "Event rule",
            ((first.x0 + second.x1) / 2 - first.x0) / first.width,
        ),
        (shares[2], "SWR detector", 0.5),
    ):
        ax.annotate(
            heading, (x, 1.0), xycoords="axes fraction", xytext=(0, 3),
            textcoords="offset points", ha="center", va="bottom", fontsize=SMALL_SIZE,
        )  # fmt: skip


def draw_boundary_timing(ax_cases: Axes, ax: Axes, timing: pd.DataFrame) -> None:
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
            f"{format_number(mean / 100, 'pctnum')}%", ha="left",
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


def draw_nonlocal_mua(
    ax_spread: Axes, ax_share: Axes, shares: pd.DataFrame, states: pd.DataFrame
) -> None:
    """The MUA panel, drawn as Figure 2i draws ripple power
    (``signal_share_panels.draw_share_by_signal``): where confident Local and
    confident non-local time sit in MUA (top; ``states``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``nonlocal_mua``) and the share of immobile bins decoded non-local at each
    MUA level (bottom), with the MUA level of the reported values and the
    share of non-local time below it (``nonlocal_below_threshold_statistics``,
    the events summary's value; ``shares``: ``events_figure_inputs.read_supp_figure02_inputs``' ``nonlocal_mua``)."""
    level = DETECTION_LEVELS["mua"]
    below = nonlocal_below_threshold_statistics(shares, level)
    draw_share_by_signal(
        ax_spread, ax_share, shares, threshold=level,
        threshold_label=f"{MUA_LEVEL_Z:g} z", threshold_color=REFERENCE_COLOR,
        xlabel="MUA (z)",
        below_note=f"{format_number(below['fraction_animal_mean'], 'pctnum')}% "
        f"below\n{MUA_LEVEL_Z:g} z", states=states,
    )  # fmt: skip
    # the top axis' label above the end of the bottom axis' label
    ax_spread.yaxis.label.set_y(STACKED_YLABEL_Y)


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


def draw_event_traces(axes: Sequence[Axes], traces: dict) -> None:
    """The traces panel: Figure 2g's signals around event starts, one axis per
    signal, a thin line per animal and class (each animal's median over its
    epochs of each epoch's median over its events, ``traces``:
    ``events_figure_inputs.read_traces``' ``event_traces``), the
    classes in Figure 2g's colors and named past the last axis, a dotted line
    at the start."""
    t_ms = 1000 * np.asarray(traces["time"])
    for ax, signal in zip(axes, TRIGGERED_SIGNALS, strict=True):
        for kind, is_swr in WINDOW_KINDS.items():
            color = EVENT_KINDS[is_swr][1]
            ax.plot(t_ms, traces[kind][signal].to_numpy(), color=color, lw=0.5)
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_xticks([-100, 0, 100])
        ax.set_title(SIGNAL_LABELS[signal], fontsize=SMALL_SIZE, pad=3)
        # at least three ticks inside the lines' range, so that the highest
        # line can be read
        ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=3))
    # the classes named past the last axis, clear of the lines
    for k, is_swr in enumerate(WINDOW_KINDS.values()):
        name, color = EVENT_KINDS[is_swr]
        axes[-1].text(
            1.08, 0.75 - 0.2 * k, name, transform=axes[-1].transAxes, ha="left",
            va="top", fontsize=SMALL_SIZE, color=readable_text_color(color),
        )  # fmt: skip
    axes[0].set_ylabel("Animals'\nmedians")
    for ax in axes:
        ax.set_xlabel("")
    axes[len(axes) // 2].set_xlabel("Time from event start (ms)", loc="left")


def draw_hpd(ax: Axes, distribution: pd.DataFrame) -> None:
    """The posterior-spread panel: for no-SWR and SWR events, the percent of
    the class's events in each HPD coverage bin on a log axis, a thin line per
    animal and their mean in bold (``shared_statistics.animal_mean``) in the class's color, the classes named in
    their colors, and a dotted line at the tight cut
    (``distribution``: ``events_figure_inputs.read_supp_figure02_inputs``' ``hpd``)."""
    for group, color in GROUP_COLORS.items():
        mine = distribution[distribution["group"] == group]
        by_animal = mine.pivot(index="bin_low", columns="animal", values="percent")
        high = mine.groupby("bin_low")["bin_high"].first()
        center = np.sqrt(by_animal.index.to_numpy() * high.to_numpy())
        ax.plot(center, by_animal.to_numpy(), color=color, lw=0.5, alpha=0.5)
        ax.plot(
            center, animal_mean(mine, "bin_low", "percent").to_numpy(), color=color,
            lw=1.2,
        )  # fmt: skip
    ax.axvline(HPD_TIGHT_CM, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
    ax.text(
        HPD_TIGHT_CM / 1.08, 0.98, f"{HPD_TIGHT_CM:g} cm",
        transform=ax.get_xaxis_transform(), ha="right", va="top",
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    # the kinds are named once, in the legend at the top of the figure
    low, high = HPD_BIN_EDGES_CM[0], HPD_BIN_EDGES_CM[-1]
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.set_xticks(HPD_TICKS_CM, [f"{t:g}" for t in HPD_TICKS_CM])
    ax.xaxis.set_minor_locator(NullLocator())
    top = distribution.groupby(["group", "bin_low"])["percent"].max().max()
    ax.set_ylim(0, 1.35 * top)  # room for the names above the lines
    ax.set_xlabel(HPD_XLABEL)
    ax.set_ylabel(HPD_YLABEL)
    ax.set_title("Posterior spread", fontsize=SMALL_SIZE, pad=3)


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


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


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


def _n_axes(panel: str) -> int:
    rows, columns = PANEL_GRIDS.get(panel, (1, 1))
    return rows * columns


def panel_axes(fig: Figure, panel: str) -> list[Axes]:
    """A panel's axes of a figure :func:`generate_figure` made, row by row
    (several for a panel of :data:`PANEL_GRIDS`)."""
    start = sum(_n_axes(p) for p in PANELS[: PANELS.index(panel)])
    return fig.axes[start : start + _n_axes(panel)]


def generate_figure(inputs: dict) -> Figure:
    """Build the figure from ``events_figure_inputs.read_supp_figure02_inputs``, the panels in :data:`PANELS`'
    order and laid out by :data:`LAYOUT`."""
    heights = {panel: span for span, row in LAYOUT for panel, _, _ in row}
    spans = panel_spans([row for _, row in LAYOUT], COLUMNS)
    fig = plt.figure(figsize=(FULL_WIDTH_IN, HEIGHT))
    axes = {}
    columns = {}
    for panel in PANELS:  # the axes in the panels' order (panel_axes)
        (bottom, top), (left, right) = heights[panel], spans[panel]
        rows, n_columns = PANEL_GRIDS.get(panel, (1, 1))
        shares = np.asarray(PANEL_ROW_SHARES.get(panel, (1,) * rows), dtype=float)
        frame_heights = (
            (top - bottom) * (1 - ROW_GAP * (rows - 1)) * shares / shares.sum()
        )
        tops = (
            top
            - np.concatenate([[0.0], np.cumsum(frame_heights[:-1])])
            - np.arange(rows) * ROW_GAP * (top - bottom)
        )
        axes[panel] = [
            fig.add_axes(
                (left, tops[r] - frame_heights[r], right - left, frame_heights[r])
            )
            for r in range(rows)
            for _ in range(n_columns)
        ]
        columns[panel] = [axes[panel][c::n_columns] for c in range(n_columns)]

    def fit(panel: str) -> None:
        fit_panel(
            fig,
            columns[panel],
            *spans[panel],
            weights=PANEL_COLUMN_SHARES.get(panel),
            gap=PANEL_COLUMN_GAPS.get(panel, 0.0),
        )

    # placed once before they are drawn, so that a panel that places a text
    # by its axes' positions sees their proportions, then again on what they
    # draw. An empty frame's default tick labels need not settle (a label at
    # the frame's edge comes and goes with its width); the second fit must.
    for panel in PANELS:
        try:
            fit(panel)
        except ValueError:
            pass
    draw_state_calibration(axes["state_calibration"][0], inputs["state_calibration"])
    draw_no_spike_mua(axes["no_spike_mua"][0], inputs["no_spike_mua"])
    draw_nonlocal_probability(
        axes["nonlocal_probability"][0], inputs["nonlocal_probability"]
    )
    draw_decoded_distance(axes["decoded_distance"][0], *inputs["decoded_distance"])
    draw_state_fractions(axes["state_fractions"][0], inputs["state_fractions"])
    draw_rule_sweep(axes["rule_sweep"], inputs["rule_sweep"])
    draw_boundary_timing(*axes["boundary_timing"], inputs["boundary_timing"])
    draw_nonlocal_mua(*axes["nonlocal_mua"], *inputs["nonlocal_mua"])
    draw_left_out_split(axes["left_out_split"][0], inputs["left_out_split"])
    draw_outside_swr_series(axes["outside_distance"][0], *inputs["outside_distance"])
    draw_event_traces(axes["event_traces"], inputs["event_traces"])
    draw_hpd(axes["hpd"][0], inputs["hpd"])
    draw_four_decoders(axes["four_decoders"], inputs["four_decoders"])
    draw_detector_agreement(axes["detector_agreement"][0], inputs["detector_agreement"])

    def fit_panels() -> None:
        for panel in PANELS:
            fit(panel)

    fit_panels()
    # the saved width is the journal's full width: the panels are fitted
    # again at each width, before the letters are placed
    fit_full_width(fig, relayout=fit_panels)
    fig.draw_without_rendering()
    panels = {LETTERS[panel]: panel_list for panel, panel_list in axes.items()}
    letter_rows, letter_columns = letter_layout([row for _, row in LAYOUT], LETTERS)
    place_letters(
        fig,
        panels,
        rows=letter_rows,
        columns=list(letter_columns.values()),
    )
    check_placement(fig, panels)
    draw_kind_legend(fig, inputs["events_by_kind"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure02")
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%d-%b-%y %H:%M:%S",
    )
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    reading = DraftReading(args.draft)
    inputs = read_supp_figure02_inputs(LETTERS, reading)
    # the commit is read before the figure's own files are overwritten
    record = figure_utilities.figure_record(
        "supp_figure02", __file__, inputs["record"], reading=reading
    )
    fig = generate_figure(inputs)
    reading.finish(fig)
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure02", base_dir=args.output_dir)
    figure_utilities.write_figure_record(record, args.output_dir)
    plt.close("all")


if __name__ == "__main__":
    main()
