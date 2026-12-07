#!/usr/bin/env python
"""Generate Figure 2: non-local events and SWRs are partly overlapping inventories.

The decoder of Figure 1 on the recordings: how its non-local events relate to
sharp-wave ripples (SWRs, Kay's detector, the SWR source), and whether the
events outside SWRs are events of the population whose spikes point to the
decoded place. Each panel's question, and the analysis function it draws:

    a — the decode over a run and the rest after it, with the 2D track
        (the example session's decode).
    b — six examples: an event inside, starting before and ending after its
        SWR, two with no SWR, and an SWR with Local content (:func:`example_windows`).
    c — what the SWRs contain (``nonlocal_comparison.other_detector_statistics``).
    d — how the non-local events overlap SWRs
        (``event_statistics.overlap_class_statistics``).
    e — for every SWR definition, MUA and the Widloski detector, c's and d's
        questions (``nonlocal_comparison.nonlocal_events_overlapped``).
    f — event bounds against their SWR's
        (``event_statistics.boundary_offset_distribution``).
    g — ripple power, MUA, theta power and speed around event starts
        (``triggered_analysis.stored_triggered_curves``,
        ``event_statistics.reference_medians``).
    h — are the events population events? (``participation.participation_statistics``)
    i — where non-local time sits in ripple power
        (``nonlocal_by_signal.animal_nonlocal_shares``,
        ``state_by_signal.state_distribution``).
    j — do the spikes of a left-out tetrode point to the decoded place?
        (``tetrode_holdout.holdout_statistics``)
    k — does the decoder need non-local states outside SWRs?
        (``restriction_totals.restriction_figure_statistics``)

Every event panel is over the events that start inside a well visit. What the
figure reads, and its tests, are in ``docs/figure-pipeline.md``; each panel's
values and questions in ``reported/questions.py``.

The figure follows the standards of the paper's figures
(``docs/figure-pipeline.md``): it is saved at the journal's full width
(``panel_layout.fit_full_width``, the panels placed by what they draw placed
again at each width; ``publication_style.check_full_width``); the two kinds
are named once, above the panels, with their numbers of selected events
(``series_figure_standards.draw_kind_legend``, ``events_in_table``), and no
panel names them again; ``figure02.provenance.json``
(``figure_utilities.figure_record``) records the commit, each input read with
the sha256 of its file or of its folder's manifest and, in its details, the
example session (:func:`figure_inputs`).

Usage
-----
    python scripts/figures/generate_figure02.py
    python scripts/figures/generate_figure02.py --draft

``--draft`` renders a marked draft, as Figure 3's: the stored
per-epoch inputs (the trigger windows, the counts by signal, the held-out
tetrode and event runs, the participation run, the event features run) hold
242 epochs while the epoch register analyzes 238, which the script refuses
without it. A draft reads the events of the analyzed epochs and those epochs'
part of each input only, reads a stale run instead of refusing it, carries
the draft's mark, and records the mark's sentence, the epochs read and why a
run is stale.
"""

from __future__ import annotations

import argparse
import logging
import string
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.text import Annotation, Text
from matplotlib.ticker import NullLocator
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.detector_comparison import (
    nonlocal_comparison,
)
from continuum_swr_replay.analysis.detector_comparison.example_session import (
    EXAMPLE_SESSION_RERUN,
    ExampleSessionNotCurrent,
    read_example_decode,
)
from continuum_swr_replay.analysis.detector_comparison.inventory_run import (
    SWR_DEFINITIONS,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    check_visit_context_starts,
    select_events_in,
    select_visit_context,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
    event_table_epochs,
)
from continuum_swr_replay.analysis.event_evidence.heldout_runs import (
    read_figure_restriction,
    read_tetrode_holdout,
)
from continuum_swr_replay.analysis.event_evidence.participation import (
    participation_staleness,
    participation_statistics,
)
from continuum_swr_replay.analysis.event_evidence.restriction_totals import (
    RESTRICTION_FIGURE_EVENT_GROUP,
    RESTRICTION_FIGURE_FAMILY,
    RESTRICTION_FIGURE_INSIDE_SWR,
    RESTRICTION_FIGURE_OUTSIDE_EVENTS,
    RESTRICTION_FIGURE_OUTSIDE_SWR,
    RestrictionFigureStatistics,
    restriction_figure_statistics,
)
from continuum_swr_replay.analysis.event_evidence.tetrode_holdout import (
    holdout_statistics,
    window_scores,
)
from continuum_swr_replay.analysis.event_properties.class_or_continuum import (
    KAY_ZSCORE_THRESHOLD,
)
from continuum_swr_replay.analysis.event_properties.epoch_measurements import (
    read_checked,
    read_trigger_windows,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    boundary_offset_distribution,
    boundary_offsets,
    nonlocal_below_threshold_statistics,
    overlap_class_animal_shares,
    overlap_class_statistics,
    reference_medians,
)
from continuum_swr_replay.analysis.event_properties.nonlocal_by_signal import (
    DETECTION_LEVELS,
    animal_nonlocal_shares,
)
from continuum_swr_replay.analysis.event_properties.state_by_signal import (
    state_distribution,
)
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    TRIGGERED_SIGNALS,
    WINDOW_KINDS,
    stored_triggered_curves,
    stored_windows_of,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.decoding.identifiers import (
    parse_nwb_filename,
)
from continuum_swr_replay.intervals import contiguous_true_runs, strict_overlap_matrix
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
    EXAMPLE_EPOCH,
    EXAMPLE_NWB_FILE,
)
from continuum_swr_replay.paths import (
    PARTICIPATION_NAME,
    EventsInputs,
    default_inputs,
    event_features_root,
)
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.runs.io import (
    ok_epochs,
    read_complete_run,
    read_manifest,
    rel,
    sha256_file,
)
from continuum_swr_replay.runs.staleness import (
    event_table_staleness,
    read_output_manifest,
)
from continuum_swr_replay.visualization.draft_inputs import (
    DRAFT_HELP,
    DraftReading,
    panel_refusal,
)
from continuum_swr_replay.visualization.evidence_drawings import (
    draw_left_out_test,
    draw_restriction_test,
)
from continuum_swr_replay.visualization.example_event_panels import (
    add_track_strip,
    draw_examples,
    draw_posterior,
    draw_state_stack,
)
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_checked,
)
from continuum_swr_replay.visualization.heldout_gain_panels import (
    DIFFERENCE_LABELS,
    EQUAL_FIT,
    EVENTS_LABELS,
    GROUP_COLORS,
    REFERENCE_COLOR,
    animal_values,
    draw_animal_gain,
    draw_full_minus_swr_axis,
    draw_zero_line,
    name_zero_line,
)
from continuum_swr_replay.visualization.palettes import (
    ANIMAL_LINE_COLOR,
    COLORS,
    EVENT_KINDS,
    OVERLAP_CLASSES,
    SIGNAL_LABELS,
    detector_color,
    readable_text_color,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    fit_panel,
    letter_layout,
    panel_spans,
    place_letters,
)
from continuum_swr_replay.visualization.plots import (
    plot_track_graph_2d,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    LINE_WIDTH_LIMITS_PT,
    SMALL_SIZE,
    check_placement,
    drawn_extent,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
    events_in_table,
)
from continuum_swr_replay.visualization.signal_share_panels import (
    draw_share_by_signal,
)
from continuum_swr_replay.visualization.simulated_run_panels import ANIMAL_POS_COLOR

FIGURE = "Figure 2"
"""The figure's name in its refusals (``draft_inputs.panel_refusal``)."""

# ---------------------------------------------------------------------------
# Data choices
# ---------------------------------------------------------------------------

OVERVIEW_START_S = 1617036555.9
OVERVIEW_DURATION_S = 12.6
"""Panel a: a run and the rest after it in the example session (start and
duration, s)."""
EXAMPLES = {
    "Inside SWR": (2185516843327500879, "swr_contains_event"),
    "Starts before SWR": (63427667006281341, "single_swr_partial"),
    "Ends after SWR": (3628740333881355820, "single_swr_partial"),
    "No SWR, trajectory": (5216998177801911428, "no_overlap"),
    "No SWR, stationary": (8826983562067101773, "no_overlap"),
}
"""Panel b's examples, chosen by eye from contact sheets of the example
session's events with peak non-local probability >= 0.95, no other event and no
other SWR within the window, and a sharp posterior (small HPD coverage): each
title's event_id and the overlap subclass it is drawn as, which
:func:`example_windows` checks."""
PARTIAL_SIDE = {"Starts before SWR": "start", "Ends after SWR": "end"}
"""Panel b's partial examples: the one side on which the event runs past its
SWR."""
LOCAL_SWR_START_S = 1617036373.982971
"""Panel b's SWR with Local content: its start in the SWR source (s). No
non-local event overlaps it and the decode is Local through it."""
EXAMPLE_TITLE_SHIFT_PT = {"No SWR, trajectory": -3.0, "No SWR, stationary": -1.0}
"""Panel b's titles wider than their columns, moved sideways (pt) so that no
two touch."""
EXAMPLE_LABEL_PLACES = (
    (0.0, "left"),
    (0.41, "center"),
    (0.31, "center"),
    (0.44, "right"),
)
"""Panel b's row labels, ripple to states, longer than their short rows: each
at a height of its row (axes fraction), the label's start there (``"left"``,
the label rising from it), its middle or its end (``"right"``, the label
hanging from it), so that the four stack down the column apart."""

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

# Inches. The figure is made ``publication_style.FULL_WIDTH_IN`` wide and its
# saved width fitted to the journal's full width (``panel_layout.fit_full_width``);
# its panels take HEIGHT, and the kinds' legend the room above them.
HEIGHT = 7.76
KIND_LEGEND_ROOM_IN = 0.2
BOTTOM_RIGHT = 0.995
"""Where the last panel of each bottom row ends (figure width): the figure is
saved cropped to its ink, so the edge is the page's."""
TOP_LAYOUT = (
    (("overview", "left", None),),
    (("examples", "left", None),),
    (
        ("swr_content", "left", None),
        ("event_overlap", "event_overlap", None),
        ("detector_overlap", "detector_overlap", None),
        ("boundary_offsets", "boundary_offsets", None),
    ),
)
"""The first three rows, top to bottom, their panels left to right, each with
the column its drawing starts at (``left`` is the figure's left column); their
widths are set by their grids (:func:`generate_figure`), not by edges."""
BOTTOM_LAYOUT = (
    (
        ("event_traces", "left", "detector_overlap"),
        ("participation", "detector_overlap", "boundary_offsets"),
        ("nonlocal_ripple_power", "boundary_offsets", BOTTOM_RIGHT),
    ),
    (
        ("left_out", "left", "detector_overlap"),
        ("decoder_comparison", "detector_overlap", BOTTOM_RIGHT),
    ),
)
"""The bottom rows, left to right, each panel with the left and right edges it
spans (``panel_layout.panel_spans``): a panel starts at a column (the left
edge of the third row's panel of that name, or the figure's left column) and
ends :data:`COLUMN_GAP` before the next panel's column, the last of a row at
:data:`BOTTOM_RIGHT`."""
LAYOUT = (*TOP_LAYOUT, *BOTTOM_LAYOUT)
"""The figure's rows, top to bottom. Read in this order the panels are in the
order the text cites them, so their letters follow from it: the one place the
panels' order is set."""
PANELS = tuple(panel for row in LAYOUT for panel, _, _ in row)
"""The panels in the order the text cites them."""
LETTERS = dict(zip(PANELS, string.ascii_lowercase, strict=False))
"""Each panel's letter, by its position."""
_letter_rows, _letter_columns = letter_layout(LAYOUT, LETTERS)
LETTER_ROWS = tuple(_letter_rows)
"""The letters that share a height (convention 10): each row's."""
LETTER_COLUMNS = tuple(_letter_columns.values())
"""The letters that share a left edge (convention 10): the panels that start
at one column."""
OUTER_HEIGHTS = (1.85, 1.88, 1.02, 1.12, 1.23)
"""The rows' heights, in proportion."""
OUTER_HSPACE = 0.72
OVERVIEW_GAP = 0.02
"""Panel a: the space between the track drawing and the labels of the example
beside it (figure width)."""
COLUMN_GAP = 0.03
"""The bottom rows: the space between a panel's drawing and the column where
the next panel of its row starts (figure width)."""
TRACES_WSPACE = 0.32
"""Panel g: the gap between its two columns of strips, as a share of a strip's
width."""
TRACES_CENTER = 1 + TRACES_WSPACE / 2
"""The middle of panel g, in the left column's axes coordinates: where the
legend and the x label are centered."""
REST_EVENT_X = {"no SWR": (0.0, 1.0), "SWR": (2.4, 3.4)}
"""Panel h: each group's Local-rest and event positions on the x axis."""
LEFT_OUT_WIDTHS = (1.25, 1.0)
"""Panel j's drawing and axis frames' widths, in proportion (``fit_panel``)."""
FIT_X = {
    ("animal", "no SWR"): 0.0,
    ("animal", "SWR"): 0.7,
    ("other", "no SWR"): 2.2,
    ("other", "SWR"): 2.9,
}
"""Panel j: each comparison and group's x position."""
DECODER_AXES_WIDTHS = (1.1, 0.8, 0.85)
"""Panel k's frame widths, in proportion: its drawing, the full minus the
SWR-only decoder by time (inside and outside SWRs), and that difference outside
SWRs in and outside the held-out events (``fit_panel``)."""
DECODER_AXES_GAP = 0.012
"""Panels j and k: the space between one axes' drawing and the next (figure
width)."""
HEADING_OFFSET_PT = 10
"""How far above its axes' top a panel's heading sits (points), clear of the
axes' titles."""
TRACK_LINEWIDTH = LINE_WIDTH_LIMITS_PT[0]
"""The track plotters' line widths, inside the journal's limits."""

# ---------------------------------------------------------------------------
# Labels and colors
# ---------------------------------------------------------------------------

C_LOCAL = COLORS["Local"]
C_NOSPIKE = COLORS["No-Spike"]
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
C_REFERENCE = REFERENCE_COLOR
"""A reference level (panels j and k's zeros, panel g's between-events level): a neutral
gray, not the No-Spike state's."""
C_NL = COLORS["Non-Local"]
C_SWR = COLORS["SWR"]
C_QUIET = COLORS["All Events"]
DETECTOR_LABELS = dict(
    zip(
        nonlocal_comparison.FIGURE_DETECTORS,
        ("Kay (SWR)", "Karlsson", "Yu", "Zugaro", "Carey", "MUA", "Widloski"),
        strict=True,
    )
)
"""Panel e's name of each detector it draws
(``nonlocal_comparison.FIGURE_DETECTORS``, in its order)."""
LEFT_OUT_HEADING = "Do the spikes of a left-out tetrode point to the decoded place?"
DECODER_HEADING = "Does the decoder need non-local states outside SWRs?"
"""Panels j and k's headings, centered over each panel."""
FIT_YLABEL = "Better fit to the\ndecoded place\n(nats/spike)"
FIT_GROUPS = {
    "animal": "1  animal's\nplace",
    "other": "2  another\nevent's place",
}
"""Panel j's x groups: what the decoded place's fit is compared with."""
DECODER_YLABEL = "Better fit with\nnon-local at any time\n(nats/spike)"
"""Panel k's y label, on three lines to stay under the panel's heading."""
DECODER_YLABEL_Y = 0.46
"""Where panel k's y label is centered on its axis (axes fraction): low enough
to clear the heading, high enough to stay above the figure's lowest text."""
BELOW_NOTE_GAP_PT = 2.0
"""Panel i: the gap (pt) between the threshold's line and the note of the
non-local time below it."""
TICK_LABEL_SHIFT_PT = 1.5
"""How far apart (pt, each) panels h and k move the tick labels of a pair
whose labels would nearly touch."""
STRIP_LABEL_SHIFT_PT = 2.5
"""Panel a: how far left (pt) the ripple, state and speed strips' labels move
from their place, to clear the speed axis's tick label "50"."""
THRESHOLD_LABEL_SHIFT_PT = 1.5
"""Panel a: how far right (pt) the "SWR threshold" label moves, off the
ripple trace's peak under its first letter."""
SPREAD_YLABEL_Y = 0.56
"""Panel i: where the top axis' y label is centered on its axis (axes
fraction), apart from the end of the bottom axis' label."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def read_inputs(
    nwb_file_name: str = EXAMPLE_NWB_FILE,
    epoch_name: str = EXAMPLE_EPOCH,
    reading: DraftReading | None = None,
) -> dict:
    """The figure's inputs: the example session and each panel's statistics,
    read and checked as the events summary reads them.

    Parameters
    ----------
    nwb_file_name, epoch_name : str
        The example session (panels a and b).
    reading : DraftReading, optional
        How the inputs are read (``draft_inputs.DraftReading``; in full by
        default). A draft (``--draft``) reads the event table's events of the
        epoch register's analyzed epochs and those epochs' part of each
        per-epoch input (the ``draft`` readers of ``epoch_measurements``, of
        ``heldout_runs`` and ``runs.io.read_complete_run``), an epoch outside the cohort left out
        instead of refused, and a stale run read with its reason kept for the
        draft's record. In full, an input that does not hold the analyzed
        epochs, or is stale, is refused.

    Returns
    -------
    dict
        ``session``: the example session's ``data``, ``results``, ``detector``
        and ``env`` (a, b); then by panel (:data:`PANELS`): ``overview``, the
        session's selected events; ``examples``, :func:`example_windows`;
        ``swr_content``, Kay's row of ``other_detector_statistics`` and each
        animal's shares (:func:`detector_comparison`); ``event_overlap``,
        ``overlap_class_statistics`` and ``overlap_class_animal_shares`` of the
        selected events; ``detector_overlap``, the share of non-local events each
        detector overlaps and the share of its events that overlap one;
        ``boundary_offsets``, ``boundary_offset_distribution``;
        ``event_traces``, ``triggered_analysis.stored_triggered_curves`` of the
        stored windows of the selected events and ``reference_medians``;
        ``participation``, :func:`read_participation`;
        ``nonlocal_ripple_power``, the shares by ripple power and the states by
        ripple power; ``left_out``, ``holdout_statistics`` of the two
        comparisons; ``decoder_comparison``, ``restriction_figure_statistics``;
        and ``events_by_kind``, each kind's number of selected events (the
        kinds' legend, ``series_figure_standards.events_in_table``), and
        ``record``, what was read (:func:`figure_inputs`).

    Raises
    ------
    ValueError
        If the canonical event table's event counts are not the decode frames'
        (the stored windows' records) or a stored output is not current (each
        refusal names its panel and what to rerun).
    """
    reading = reading or DraftReading()
    draft = reading.draft
    inputs = default_inputs()
    # a draft reads the analyzed epochs' events; in full the table must hold
    # those epochs (``event_table_epochs`` below)
    table = reading.rows(read_swr_table(inputs.event_table))
    # the one selection: the events that start inside a well visit
    events = select_visit_context(table)
    windows, frames = read_windows(inputs.trigger_windows, draft)
    # the frames hold every event: the whole table is checked against them
    check_table_against_frames(
        overlap_class_statistics(table),
        {
            "swr": int(frames["n_swr"].sum()),
            "non_swr": int(frames["n_non_swr"].sum()),
            "total": int(frames["n_events"].sum()),
        },
    )
    session = read_session(nwb_file_name, epoch_name)
    comparison = detector_comparison(events, draft)
    animal, day = parse_nwb_filename(nwb_file_name)
    session_events = events[
        (events["animal"] == animal)
        & (events["session_date"] == day)
        & (events["epoch"] == epoch_name)
    ]
    # the event table's epochs, the analyzed ones: every per-event run holds them
    epochs = event_table_epochs(table, rel(inputs.event_table))
    # the time masks read the visits themselves: they and the labels must agree
    check_visit_context_starts(
        table, {identifier: well_visit_times(identifier) for identifier in epochs}
    )
    # the held-out tetrode run, as the events summary reads it: held out in
    # folds of whole trials, over the selected events
    holdout = window_scores(
        read_tetrode_holdout(
            inputs.tetrode_holdout,
            epochs,
            events["event_id"],
            rel(inputs.tetrode_holdout),
            draft=draft,
        )
    )
    # the held-out event run as the events summary reads it, refused when it or
    # what it was made from is not current (a draft records why)
    heldout, refusal = read_figure_restriction(inputs, epochs, draft=draft)
    if refusal is not None and not draft:
        raise ValueError(panel_refusal(FIGURE, LETTERS["decoder_comparison"], *refusal))
    if refusal is not None:
        reading.stale(refusal[0])
    participation, participation_stale = read_participation(
        inputs, epochs, events["event_id"], draft
    )
    reading.stale(*participation_stale)
    return {
        "record": figure_inputs(nwb_file_name, epoch_name),
        "events_by_kind": events_in_table(events),
        "session": session,
        "overview": session_events,
        "examples": example_windows(
            session_events, session["data"]["ripple_times"], session["results"]
        ),
        "swr_content": (comparison["kay"], comparison["kay_content_animals"]),
        "event_overlap": (
            overlap_class_statistics(events),
            overlap_class_animal_shares(events),
        ),
        "detector_overlap": (comparison["overlap"], comparison["with_nonlocal"]),
        "boundary_offsets": boundary_offset_distribution(
            boundary_offsets(events), events
        ),
        "event_traces": (
            stored_triggered_curves(stored_windows_of(windows, events)),
            reference_medians(
                read_checked(
                    inputs.brain_state_reference.parent,
                    "brain-state reference",
                    inputs.brain_state_reference.name,
                    one_each=True,
                    draft=draft,
                ),
                ["ripple", "mua", "theta"],
            ),
        ),
        "participation": participation,
        "nonlocal_ripple_power": (
            animal_nonlocal_shares(
                read_checked(
                    inputs.nonlocal_by_signal, "counts by signal", draft=draft
                ),
                "ripple_power",
            ),
            # the Local and non-local time by ripple power, for the top strip
            state_distribution(
                read_checked(
                    inputs.state_by_signal, "counts by signal and state", draft=draft
                ),
                "ripple_power",
            ),
        ),
        "left_out": {
            "animal": holdout_statistics(holdout, "event", "gain_per_spike"),
            "other": holdout_statistics(
                holdout, "event", "agreement_minus_null_per_spike"
            ),
        },
        "decoder_comparison": restriction_figure_statistics(
            heldout.events, heldout.time_sums, heldout.bin_s
        ),
    }


FIGURE_INPUTS = (
    "event_table",
    "trigger_windows",
    "event_features_run",
    "brain_state_reference",
    "event_participation",
    "nonlocal_by_signal",
    "state_by_signal",
    "tetrode_holdout",
    "nonlocal_restriction_heldout_events",
    "nonlocal_restriction",
    "bin_facts",
)
"""The inputs of ``paths.EventsInputs`` the figure reads, beside
the example session."""


def figure_inputs(nwb_file_name: str, epoch_name: str) -> dict:
    """What the figure read, for its record (``figure02.provenance.json``,
    ``figure_utilities.figure_record``): each of :data:`FIGURE_INPUTS`
    (``"inputs"``, recorded with the sha256 of its file or of its folder's
    manifest) and the example session (``"details"``)."""
    inputs = default_inputs()
    return {
        "inputs": [getattr(inputs, name) for name in FIGURE_INPUTS],
        "details": {
            "example_session": {
                "nwb_file_name": nwb_file_name,
                "epoch_name": epoch_name,
            }
        },
    }


def read_participation(
    inputs: EventsInputs,
    epochs: Sequence[str],
    event_ids: pd.Series,
    draft: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """The participation panel's statistics: ``participation_statistics`` of the
    participation run over ``epochs``, read over the selected events
    (``event_ids``), as the events summary reads it; and why the run is stale,
    with ``draft`` (its other epochs left out; empty when it is current).

    Raises
    ------
    ValueError
        If, unless ``draft``, the run was not made from the current event
        table, its settings do not record the analyses' subset, or it did not
        read the current session cache
        (``participation.participation_staleness``): the events summary
        marks its values pending then.
    """
    folder = inputs.event_participation
    manifest = read_output_manifest(folder)
    reason = event_table_staleness(
        manifest, sha256_file(inputs.event_table), rel(folder)
    ) or participation_staleness(manifest, epochs, rel(folder))
    if reason is not None and not draft:
        raise ValueError(
            panel_refusal(
                FIGURE,
                LETTERS["participation"],
                reason,
                "scripts/event_evidence/measure_event_participation.py",
            )
        )
    statistics = participation_statistics(
        select_events_in(
            read_complete_run(folder, PARTICIPATION_NAME, epochs, draft=draft),
            event_ids,
        )
    )
    return statistics, [] if reason is None else [reason]


def check_table_against_frames(classes: dict, frame_counts: dict[str, int]) -> None:
    """Refuse a canonical event table whose counts by SWR overlap are not the frames'.

    Equal counts do not prove the two hold the same events.
    """
    table_counts = {
        "swr": classes["n_events"] - classes["n_non_swr"],
        "non_swr": classes["n_non_swr"],
        "total": classes["n_events"],
    }
    if table_counts != frame_counts:
        raise ValueError(
            "the canonical event table's event counts by SWR overlap are not "
            f"the decode frames' (table {table_counts}, frames {frame_counts}); "
            "rebuild the canonical tables from these decode frames"
        )


def example_windows(
    events: pd.DataFrame, ripple_times: pd.DataFrame, results: xr.Dataset
) -> dict[str, tuple[float, float]]:
    """Panel b's examples as (start, end) seconds, each checked.

    Raises
    ------
    AssertionError
        If an example's ``event_id`` is not one row of the table, its overlap
        subclass is not the one it is drawn as, or a partial example does not
        run past its SWR on its title's side alone; or if the Local SWR is not
        one of the source's SWRs, a non-local event overlaps it, or the decode is
        not mostly Local through it.
    """
    windows = {}
    for title, (event_id, subclass) in EXAMPLES.items():
        rows = events[events["event_id"] == event_id]
        if len(rows) != 1:
            raise AssertionError(f"event_id {event_id} matches {len(rows)} rows")
        row = rows.iloc[0]
        if row["overlap_subclass"] != subclass:
            raise AssertionError(
                f"{title}: event {event_id} is {row['overlap_subclass']}"
            )
        side = PARTIAL_SIDE.get(title)
        sides = (
            row["event_start_s"] < row["matched_swr_start"],
            row["event_end_s"] > row["matched_swr_end"],
        )
        if side is not None and sides != (side == "start", side == "end"):
            raise AssertionError(
                f"{title}: event {event_id} does not run past its SWR at the "
                f"{side} alone"
            )
        windows[title] = (float(row["event_start_s"]), float(row["event_end_s"]))
    starts = ripple_times["start_time"].to_numpy()
    k = int(np.argmin(np.abs(starts - LOCAL_SWR_START_S)))
    if abs(starts[k] - LOCAL_SWR_START_S) > 1e-3:
        raise AssertionError("the Local SWR is not one of the source's SWRs")
    start, end = float(starts[k]), float(ripple_times["end_time"].iloc[k])
    if strict_overlap_matrix(
        events["event_start_s"].to_numpy(),
        events["event_end_s"].to_numpy(),
        np.array([start]),
        np.array([end]),
    ).any():
        raise AssertionError("a non-local event overlaps the Local SWR")
    local = float(
        results.acausal_state_probabilities.sel(
            time=slice(start, end), states="Local"
        ).mean()
    )
    if (
        not local > DEFAULT_NON_LOCAL_THRESHOLD
    ):  # NaN (no decode bin in the SWR) fails too
        raise AssertionError(
            f"the decode is not mostly Local in the Local SWR ({local})"
        )
    windows["SWR, mostly Local"] = (start, end)
    return windows


def read_windows(
    folder: Path, draft: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stored windows around event starts and the frames' event counts
    (``epoch_measurements.read_trigger_windows``; with ``draft``, the analyzed
    epochs' only), refused as the events summary refuses a per-epoch
    measurement that is not current."""
    try:
        return read_trigger_windows(folder, draft=draft)
    except ValueError as error:
        raise ValueError(
            panel_refusal(
                FIGURE,
                LETTERS["event_traces"],
                str(error),
                "scripts/event_properties/measure_trigger_windows.py",
            )
        ) from error


def read_session(nwb_file_name: str, epoch_name: str) -> dict:
    """The example session of panels a and b, from stored outputs alone
    (``example_session.read_example_decode``): its ``ripple_times`` are the SWR
    source's SWRs, the ones the event table's classes are computed against.

    Raises
    ------
    ValueError
        If the stored session is not current: refused as panel a.
    """
    try:
        return read_example_decode(nwb_file_name, epoch_name)
    except ExampleSessionNotCurrent as error:
        raise ValueError(
            panel_refusal(
                FIGURE, LETTERS["overview"], str(error), EXAMPLE_SESSION_RERUN
            )
        ) from error


def detector_comparison(events: pd.DataFrame, draft: bool = False) -> dict:
    """Panels c and e: the event features run's comparison, as the summary reads it.

    Over the other detectors' events whose first sample is inside a well visit
    (each ok epoch's visits from the session cache; with ``draft``, those of
    the analyzed epochs only) and the non-local events of ``events``, the
    selected events.

    Returns
    -------
    dict
        ``kay``: :func:`nonlocal_comparison.other_detector_statistics`'s row of
        Kay's SWRs (c); ``overlap``: the share of non-local events each of
        ``nonlocal_comparison.FIGURE_DETECTORS`` overlaps (the events
        summary's ``nonlocal_events_found_by_*`` values) and ``with_nonlocal``, the share of
        each one's events that overlap a non-local event (e); and
        ``kay_content_animals``, each animal's share of Kay's SWRs in each
        content class (c).
    """
    run = event_features_root() / pinned_runs.EVENT_FEATURES_RUN
    visits = {i: well_visit_times(i) for i in ok_epochs(read_manifest(run))}
    comparison = nonlocal_comparison.read_comparison(run, visits)
    others, directional = comparison.others, comparison.directional
    if draft:
        in_cohort = event_epoch_ids(others.rename(columns={"day": "session_date"}))
        others = others[in_cohort.isin(analyzed_epoch_ids()).to_numpy()]
    return {
        "kay": nonlocal_comparison.other_detector_statistics(others).loc["kay"],
        "kay_content_animals": nonlocal_comparison.content_class_animal_shares(
            others, "kay"
        ),
        "overlap": nonlocal_comparison.nonlocal_events_overlapped(
            nonlocal_comparison.nonlocal_event_memberships(
                run, directional, events["event_id"]
            ),
            nonlocal_comparison.FIGURE_DETECTORS,
        ),
        "with_nonlocal": nonlocal_comparison.events_overlapping_nonlocal(
            others, nonlocal_comparison.FIGURE_DETECTORS
        ),
    }


# ---------------------------------------------------------------------------
# Drawing, in panel order
# ---------------------------------------------------------------------------


def spans(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """(first, last) time of each run of True in ``mask``."""
    return [(t[a], t[b - 1]) for a, b in contiguous_true_runs(mask)]


def label_reward_well(ax: Axes, track_graph) -> None:
    """Name the wells once: label the top-left well (a degree-1 node) as a
    reward well; the other well dots, here and on the decode's axis, match it."""
    wells = [
        track_graph.nodes[n]["pos"]
        for n in track_graph.nodes
        if track_graph.degree(n) == 1
    ]
    x, y = min(wells, key=lambda pos: (-round(pos[1]), pos[0]))
    ax.annotate(
        "Reward well", (x, y), xytext=(-5, 0), textcoords="offset points",
        ha="right", va="center", fontsize=SMALL_SIZE,
    )  # fmt: skip


def fit_track_to_height(fig: Figure, ax_track: Axes, left: float) -> None:
    """Size the track's equal-aspect axes to fill its row's height, at ``left``."""
    box = ax_track.get_position(original=True)
    x0, x1 = ax_track.get_xlim()
    y0, y1 = ax_track.get_ylim()
    fig_w, fig_h = fig.get_size_inches()
    width = box.height * fig_h / fig_w * abs(x1 - x0) / abs(y1 - y0)
    ax_track.set_position([left, box.y0, width, box.height])


def draw_overview(
    fig: Figure,
    spec: SubplotSpec,
    session: dict,
    session_events: pd.DataFrame,
    max_pos: float,
) -> tuple[Axes, list[Axes]]:
    """Panel a: the 2D track, then the decode over a run and the rest after it:
    the decoded position with the animal's, lanes of the immobile (analyzed)
    time, the Local, non-local and No-Spike stretches and the SWRs (the counted
    non-local events shaded), the ripple trace with the SWR threshold, the
    state probabilities and the speed (returned: the track's axes and the
    example's five axes, top to bottom)."""
    data, results, env = session["data"], session["results"], session["env"]
    start, dur = OVERVIEW_START_S, OVERVIEW_DURATION_S
    sl = slice(start, start + dur)
    gs = spec.subgridspec(1, 2, width_ratios=[1.6, 5.0], wspace=0.3)
    ax_track = fig.add_subplot(gs[0])
    plot_track_graph_2d(
        data["track_graph"],
        data["position_info"],
        ax=ax_track,
        edge_order=data["linear_edge_order"],
        occupancy_linewidth=TRACK_LINEWIDTH,
    )
    label_reward_well(ax_track, data["track_graph"])
    rows = gs[1].subgridspec(
        5, 1, height_ratios=[1.2, 1.45, 0.42, 0.42, 0.42], hspace=0.14
    )
    ax_pos, ax_lane, ax_rip, ax_st, ax_sp = (fig.add_subplot(rows[i]) for i in range(5))
    draw_posterior(ax_pos, data, results, env, sl, start, max_pos)
    strip = add_track_strip(ax_pos, data, max_pos)
    # the range's ends anchored inward, so neither reaches past the axis onto
    # the lanes' first name below or the panel above
    bottom, top = strip.get_yticklabels()
    bottom.set_va("bottom")
    top.set_va("top")
    ax_pos.text(
        0.48, 0.45, "animal's position", transform=ax_pos.transAxes,
        color=ANIMAL_POS_COLOR, fontsize=SMALL_SIZE, ha="left", va="top",
    )  # fmt: skip

    position = data["position_info"].loc[sl]
    t_pos = position.index.to_numpy() - start
    probabilities = results.acausal_state_probabilities.sel(time=sl)
    t_dec = probabilities.time.values - start
    lanes = {"Immobile": 4, "Local": 3, "Non-local": 2, "No-Spike": 1, "SWR": 0}
    fills = {
        "Immobile": C_QUIET,
        "Local": C_LOCAL,
        "Non-local": C_NL,
        "No-Spike": C_NOSPIKE,
        "SWR": C_SWR,
    }

    def lane(name: str, s0: float, e0: float) -> None:
        ax_lane.barh(
            lanes[name],
            max(e0 - s0, 0.03),
            left=s0,
            height=0.72,
            color=fills[name],
            lw=0,
        )

    speed = position["head_speed"].to_numpy()
    for s0, e0 in spans(speed < DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC, t_pos):
        lane("Immobile", s0, e0)
    for state in ("Local", "No-Spike"):
        state_probability = probabilities.sel(states=state).to_numpy()
        for s0, e0 in spans(state_probability > DEFAULT_NON_LOCAL_THRESHOLD, t_dec):
            lane(state, s0, e0)
    in_window = session_events[
        (session_events["event_end_s"] > start)
        & (session_events["event_start_s"] < start + dur)
    ]
    for row in in_window.itertuples():
        s0, e0 = row.event_start_s - start, row.event_end_s - start
        lane("Non-local", s0, e0)
        ax_pos.axvspan(s0, e0, color=C_NL, alpha=0.25, lw=0)
    ripples = data["ripple_times"]
    for s0, e0 in zip(ripples["start_time"], ripples["end_time"], strict=True):
        if e0 > start and s0 < start + dur:
            lane("SWR", s0 - start, e0 - start)
    ax_lane.set_ylim(-0.5, 4.5)
    ax_lane.set_yticks(list(lanes.values()), list(lanes))
    for label, name in zip(ax_lane.get_yticklabels(), lanes, strict=True):
        label.set_color("k" if name == "Immobile" else readable_text_color(fills[name]))
    ax_lane.tick_params(axis="both", length=0)
    ax_lane.spines[["left", "bottom"]].set_visible(False)

    ripple = data["zscored_ripple_consensus_trace"].loc[sl]
    ripple = ripple.iloc[:, 0] if ripple.ndim > 1 else ripple
    ax_rip.plot(ripple.index - start, ripple.to_numpy(), color="k", lw=0.5)
    ax_rip.axhline(KAY_ZSCORE_THRESHOLD, color=C_SWR, lw=0.5, ls="--")
    threshold = ax_rip.text(
        1.0, KAY_ZSCORE_THRESHOLD, "SWR threshold", transform=ax_rip.get_yaxis_transform(),
        ha="right", va="bottom", fontsize=SMALL_SIZE, color=C_SWR,
    )  # fmt: skip
    # off the trace's peak at the left of its first letter
    shift_text(threshold, THRESHOLD_LABEL_SHIFT_PT)
    ax_rip.set_ylim(-2, 8)
    draw_state_stack(ax_st, results, sl, start)
    # the thin strips name one tick each: two labels on a strip touch the
    # neighboring strips' labels
    ax_rip.set_yticks([0, 5], ["", "5"])
    ax_st.set_yticks([0, 1], ["", "1"])
    ax_sp.fill_between(t_pos, speed, color=C_QUIET, lw=0)
    ax_sp.axhline(DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC, color="k", ls=":", lw=0.5)
    ax_sp.text(
        dur, DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC + 2,
        f"{DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC:g} cm/s",
        ha="right", va="bottom", fontsize=SMALL_SIZE,
    )  # fmt: skip
    ax_sp.set_xlabel("Time (s)")
    for ax, label, x in (
        (ax_pos, "Decoded\nposition (cm)", -0.15),
        (ax_rip, "Ripple (z)", -0.05),
        (ax_st, "State prob.", -0.05),
        (ax_sp, "Speed (cm/s)", -0.05),
    ):
        ax.set_ylabel(label, rotation=0, ha="right", va="center")
        ax.yaxis.set_label_coords(x, 0.5)
    # the strips' labels, right-aligned, clear the speed axis's widest tick label
    for ax in (ax_rip, ax_st, ax_sp):
        shift_text(ax.yaxis.label, -STRIP_LABEL_SHIFT_PT)
    for ax in (ax_pos, ax_lane, ax_rip, ax_st, ax_sp):
        ax.set_xlim(0, dur)
    for ax in (ax_pos, ax_lane, ax_rip, ax_st):
        ax.tick_params(labelbottom=False)
    return ax_track, [ax_pos, ax_lane, ax_rip, ax_st, ax_sp]


def draw_class_bars(
    ax: Axes,
    rows: Sequence[tuple[str, float, pd.Series, str, bool]],
    title: str,
    xlabel: str,
) -> None:
    """Classes as horizontal bars, top to bottom: the mean over animals as a bar
    with its percent in a column past the axis's 100, each animal's share as a
    dot.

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
            1.0, y, f"{format_number(share, 'pctnum')}%",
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


def draw_swr_bars(ax: Axes, kay: pd.Series, animals: pd.DataFrame) -> None:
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
    draw_class_bars(ax, rows, f"SWRs (n = {int(kay['n_events']):,})", "% SWRs")


def draw_events_bars(ax: Axes, classes: dict, animals: pd.DataFrame) -> None:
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
        ax, rows, f"Non-local events (n = {classes['n_events']:,})", "% events"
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


def draw_triggered(axes: Sequence[Axes], curves: dict, rest: pd.DataFrame) -> None:
    """Panel g: ripple power, MUA, theta and head speed around event starts, in
    two rows of two strips (ripple and MUA above theta and speed).

    Every row is animal-balanced: the line is the mean over animals of each
    animal's median (the median over its epochs of each epoch's median over its
    events), the band the same of the quartiles
    (``triggered_analysis.animal_balanced_quartiles``), so
    the spread over events is seen, not only the center: ripple and MUA rise
    at the start, theta stays at
    its level between events, far below running, and the animal is still. The
    dashed "between events" line is each epoch's median in immobile bins
    outside every non-local, SWR and MUA event, each animal's median over its
    epochs, then the mean over animals (``reference_medians``).
    """
    ax_rip, ax_mua, ax_theta, ax_speed = axes
    groups = [(key, *EVENT_KINDS[is_swr][::-1]) for key, is_swr in WINDOW_KINDS.items()]
    for ax, signal in (
        (ax_rip, "SWR_zscore"),
        (ax_mua, "MUA_zscore"),
        (ax_theta, "theta_power_zscore"),
        (ax_speed, "head_speed"),
    ):
        curve = curves[signal]
        t_ms = 1000 * np.asarray(curve["time"])
        for key, color, name in groups:
            ax.fill_between(
                t_ms, curve[f"{key}_q25"], curve[f"{key}_q75"], color=color,
                alpha=0.25, lw=0,
            )  # fmt: skip
            ax.plot(t_ms, curve[f"{key}_median"], color=color, lw=1.0, label=name)
    for ax, signal, word in (
        (ax_rip, "SWR_zscore", "ripple"),
        (ax_mua, "MUA_zscore", "mua"),
    ):
        curve = curves[signal]
        ax.axhline(rest.loc[word, "rest"], color=C_REFERENCE, lw=0.6, ls="--", zorder=3)
        low = min(np.nanmin(curve[f"{key}_q25"]) for key, _, _ in groups)
        top = max(np.nanmax(curve[f"{key}_q75"]) for key, _, _ in groups)
        ax.set_ylim(min(low, rest.loc[word, "rest"]) - 0.3, top + 1.2)
    ax_theta.axhline(
        rest.loc["theta", "rest"], color=C_REFERENCE, lw=0.6, ls="--", zorder=3
    )
    ax_theta.axhline(rest.loc["theta", "running"], color="k", lw=0.6, ls="--")
    ax_theta.text(
        t_ms[-1] - 5, rest.loc["theta", "running"], "running", ha="right",
        va="bottom", fontsize=SMALL_SIZE,
    )  # fmt: skip
    ax_theta.set_ylim(None, rest.loc["theta", "running"] + 1.3)
    ax_speed.axhline(DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC, color="k", lw=0.6, ls=":")
    ax_speed.set_ylim(0, 1.6 * DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC)
    ax_speed.set_yticks([0, DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC])
    for ax, label in zip(
        axes, (SIGNAL_LABELS[signal] for signal in TRIGGERED_SIGNALS), strict=True
    ):
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(t_ms[0], t_ms[-1])
        # on white, so that the event-start line does not run through the name
        ax.text(
            0.03, 1.0, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=SMALL_SIZE, zorder=5,
            bbox={"fc": "white", "ec": "none", "pad": 0.4},
        )  # fmt: skip
    for ax in (ax_rip, ax_mua):
        ax.tick_params(labelbottom=False)
    ax_speed.set_xticks([-100, 0, 100])
    # the dashed line named just above the axes, centered and narrower than
    # them, so that it stays clear of the row's panel letters; the two event
    # classes are named once, above the figure (``draw_kind_legend``)
    ax_rip.legend(
        [plt.Line2D([], [], color=C_REFERENCE, ls="--", lw=0.6)],
        ["between events"], frameon=False, loc="lower center", handlelength=0.8,
        handletextpad=0.4, borderaxespad=0.5, borderpad=0.0,
        bbox_to_anchor=(TRACES_CENTER, 1.0),
    )  # fmt: skip
    # one label under the two columns, centered between them
    ax_theta.set_xlabel("Time from event start (ms)", x=TRACES_CENTER)


def draw_participation(ax: Axes, statistics: pd.DataFrame) -> None:
    """Panel h, the participation panel: tetrode participation, Local rest against
    events, one line per animal from its length-matched Local-rest controls to
    its events, for no-SWR and SWR events (``statistics``:
    :func:`read_participation`)."""
    for group, color in GROUP_COLORS.items():
        x = REST_EVENT_X[group]
        rest, event = (
            animal_values(statistics.loc[(group, kind)], "participation_animals", 100)
            for kind in ("control", "event")
        )
        for animal in event.index.intersection(rest.index):  # paired by animal
            ax.plot(x, (rest[animal], event[animal]), color=ANIMAL_LINE_COLOR, lw=0.5,
                    zorder=1)  # fmt: skip
        ax.scatter(np.full(rest.size, x[0]), rest, s=6, color=COLORS["Local"], lw=0,
                   zorder=2)  # fmt: skip
        ax.scatter(np.full(event.size, x[1]), event, s=6, color=color, lw=0,
                   zorder=2)  # fmt: skip
    ax.set_ylabel("Tetrodes active (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(-0.5, 3.9)
    ticks = [x for pair in REST_EVENT_X.values() for x in pair]
    # horizontal, on short lines, so that they do not hang into the next row;
    # "matched": each rest window has its event's duration, so the two rest
    # columns differ as the two kinds of event differ in duration
    rest = "Matched\nlocal\nrest"
    ax.set_xticks(ticks, [rest, "No\nSWR", rest, "SWR"])
    for k, label in enumerate(ax.get_xticklabels()):
        shift_text(label, TICK_LABEL_SHIFT_PT * (1 if k % 2 else -1))
    ax.set_title("Participation", fontsize=SMALL_SIZE, pad=3)


def draw_share_by_power(
    ax_spread: Axes, ax_share: Axes, shares: pd.DataFrame, states: pd.DataFrame
) -> None:
    """Panel i: where confident Local and confident non-local time sit in
    ripple power (top) and the share of immobile bins decoded non-local at each
    power (bottom), drawn by ``signal_share_panels.draw_share_by_signal`` with
    the share of non-local time below the SWR threshold written
    (``nonlocal_below_threshold_statistics``, the events summary's value).

    Parameters
    ----------
    ax_spread, ax_share : Axes
    shares : pd.DataFrame
        ``animal_signal_shares`` of the stored counts' ripple power.
    states : pd.DataFrame
        ``state_by_signal.state_distribution`` of ripple power.
    """
    level = DETECTION_LEVELS["ripple_power"]
    below = nonlocal_below_threshold_statistics(shares, level)
    note = draw_share_by_signal(
        ax_spread, ax_share, shares, threshold=level,
        threshold_label="SWR threshold", threshold_color=C_SWR,
        xlabel="Ripple power (z)",
        below_note=f"{format_number(below['fraction_animal_mean'], 'pctnum')}% "
        "below\nthreshold", states=states,
    )  # fmt: skip
    # the note starts just right of the threshold's line, where the curves are
    # low, not over them
    note.set(
        x=level, ha="left",
        transform=blended_transform_factory(ax_spread.transData, ax_spread.transAxes),
    )  # fmt: skip
    shift_text(note, BELOW_NOTE_GAP_PT)
    # the top axis' label above the end of the bottom axis' label
    ax_spread.yaxis.label.set_y(SPREAD_YLABEL_Y)


def shift_text(text: Text, dx_pt: float) -> None:
    """Move ``text`` ``dx_pt`` points sideways (negative: left), at any width
    of its axes."""
    offset = ScaledTranslation(dx_pt / 72, 0, text.figure.dpi_scale_trans)
    text.set_transform(text.get_transform() + offset)


def space_examples(columns: Sequence[Sequence[Axes]]) -> None:
    """Panel b's titles and row labels apart (:data:`EXAMPLE_TITLE_SHIFT_PT`,
    :data:`EXAMPLE_LABEL_PLACES`); ``columns``:
    ``example_event_panels.draw_examples``'s."""
    for column in columns:
        title = column[0].title
        shift_text(title, EXAMPLE_TITLE_SHIFT_PT.get(title.get_text(), 0.0))
    for ax, (y, end) in zip(columns[0], EXAMPLE_LABEL_PLACES, strict=True):
        ax.yaxis.label.set(y=y, ha=end, multialignment="center")


def draw_heading(ax: Axes, text: str) -> Annotation:
    """A panel's heading, :data:`HEADING_OFFSET_PT` above ``ax``'s top; it is
    centered over the panel once the panel's axes are placed
    (:func:`center_heading`)."""
    return ax.annotate(
        text, (0.0, 1.0), xycoords="axes fraction",
        xytext=(0, HEADING_OFFSET_PT), textcoords="offset points",
        ha="left", va="bottom", fontsize=SMALL_SIZE + 1,
    )  # fmt: skip


def center_heading(heading: Annotation, left: float, right: float) -> None:
    """Center a panel's heading (:func:`draw_heading`) between ``left`` and
    ``right`` (figure coordinates). The heading stays in its axes' coordinates:
    a text in figure coordinates moves when the figure is saved cropped to its
    ink."""
    box = heading.axes.get_position()
    heading.xy = (((left + right) / 2 - box.x0) / box.width, 1.0)
    heading.set_ha("center")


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


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def generate_figure(inputs: dict) -> Figure:
    """Build the figure from :func:`read_inputs`: the panels drawn in their
    grids, the bottom rows placed by :data:`LAYOUT`, the saved width fitted to
    the journal's full width (``panel_layout.fit_full_width``, the panels
    placed again at each width), the letters placed by its rows and columns,
    the kinds named above the panels with their numbers of events
    (``series_figure_standards.draw_kind_legend``)."""
    session = inputs["session"]
    # the panels as tall as without the legend, the legend's room above them
    height = HEIGHT + KIND_LEGEND_ROOM_IN
    fig = plt.figure(figsize=(FULL_WIDTH_IN, height))
    outer = GridSpec(
        len(LAYOUT),
        1,
        figure=fig,
        height_ratios=OUTER_HEIGHTS,
        hspace=OUTER_HSPACE,
        left=0.1,
        right=0.99,
        top=1 - (KIND_LEGEND_ROOM_IN + 0.015 * HEIGHT) / height,
        bottom=0.085 * HEIGHT / height,
    )
    max_pos = float(np.ceil(session["data"]["position_info"].linear_position.max()))
    ax_a, decode_axes = draw_overview(
        fig, outer[0], session, inputs["overview"], max_pos
    )
    examples = draw_examples(fig, outer[1], session, inputs["examples"], max_pos)
    space_examples(examples)
    ax_b = examples[0][0]
    row3 = outer[2].subgridspec(1, 4, width_ratios=[1.1, 1.1, 1.4, 1.15], wspace=0.7)
    ax_c = fig.add_subplot(row3[0])
    draw_swr_bars(ax_c, *inputs["swr_content"])
    ax_d = fig.add_subplot(row3[1])
    draw_events_bars(ax_d, *inputs["event_overlap"])
    detectors = row3[2].subgridspec(1, 2, wspace=0.3)
    ax_e = fig.add_subplot(detectors[0])
    ax_e2 = fig.add_subplot(detectors[1])
    draw_detector_overlap(ax_e, ax_e2, *inputs["detector_overlap"])
    offsets_grid = row3[3].subgridspec(2, 1, hspace=0.35)
    ax_f1 = fig.add_subplot(offsets_grid[0])
    ax_f2 = fig.add_subplot(offsets_grid[1], sharex=ax_f1)
    draw_offsets(ax_f1, ax_f2, inputs["boundary_offsets"])
    cells = {}
    # the grids set the bottom panels' heights; fit_panel then places them across
    for k, row in enumerate(BOTTOM_LAYOUT, start=len(TOP_LAYOUT)):
        grid = outer[k].subgridspec(1, len(row))
        cells.update(zip((panel for panel, _, _ in row), grid, strict=True))
    triggered = cells["event_traces"].subgridspec(2, 2, hspace=0.3)
    ax_ripple = fig.add_subplot(triggered[0, 0])
    triggered_axes = [
        ax_ripple,
        *(
            fig.add_subplot(triggered[r, c], sharex=ax_ripple)
            for r, c in ((0, 1), (1, 0), (1, 1))
        ),
    ]
    draw_triggered(triggered_axes, *inputs["event_traces"])
    left_out_grid = cells["left_out"].subgridspec(1, 2)
    ax_left_out_drawing = fig.add_subplot(left_out_grid[0])
    ax_left_out = fig.add_subplot(left_out_grid[1])
    headings = {
        "left_out": draw_left_out_fit(
            ax_left_out_drawing, ax_left_out, inputs["left_out"]
        )
    }
    ax_participation = fig.add_subplot(cells["participation"])
    draw_participation(ax_participation, inputs["participation"])
    power_grid = cells["nonlocal_ripple_power"].subgridspec(
        2, 1, height_ratios=[1.5, 1.6], hspace=0.3
    )
    ax_spread = fig.add_subplot(power_grid[0])
    ax_share = fig.add_subplot(power_grid[1], sharex=ax_spread)
    draw_share_by_power(ax_spread, ax_share, *inputs["nonlocal_ripple_power"])
    decoder_grid = cells["decoder_comparison"].subgridspec(1, 3)
    ax_decoder_drawing, ax_time, ax_outside = (
        fig.add_subplot(decoder_grid[k]) for k in range(3)
    )
    headings["decoder_comparison"] = draw_decoder_need(
        ax_decoder_drawing, ax_time, ax_outside, inputs["decoder_comparison"]
    )
    panels = {
        "overview": [ax_a],
        "examples": [ax_b],
        "swr_content": [ax_c],
        "event_overlap": [ax_d],
        "detector_overlap": [ax_e, ax_e2],
        "boundary_offsets": [ax_f1, ax_f2],
        "event_traces": triggered_axes,
        "participation": [ax_participation],
        "nonlocal_ripple_power": [ax_spread, ax_share],
        "left_out": [ax_left_out_drawing, ax_left_out],
        "decoder_comparison": [ax_decoder_drawing, ax_time, ax_outside],
    }

    def place_panels() -> None:
        """Panel a's track and decode, and the bottom rows, placed by what the
        figure's grid draws at its width."""
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        # panel a's track starts where the drawing of the figure's left column
        # (panels b and c) does
        x_left = (
            min(
                ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0
                for ax in (ax_b, ax_c)
            )
            - 0.004
        )
        # the columns of the bottom rows (BOTTOM_LAYOUT): where the drawings of the
        # third row's panels start
        starts = {
            "left": x_left + 0.004,
            "detector_overlap": drawn_extent(fig, panels["detector_overlap"]).x0,
            "boundary_offsets": drawn_extent(fig, panels["boundary_offsets"]).x0,
        }
        columns = {
            "event_traces": [triggered_axes[::2], triggered_axes[1::2]],
            "participation": [[ax_participation]],
            "nonlocal_ripple_power": [[ax_spread, ax_share]],
            "left_out": [[ax] for ax in panels["left_out"]],
            "decoder_comparison": [[ax] for ax in panels["decoder_comparison"]],
        }
        fits = {
            "event_traces": {"gap": TRACES_WSPACE},
            "left_out": {
                "weights": LEFT_OUT_WIDTHS, "gap": DECODER_AXES_GAP, "between": "drawings",
            },
            "decoder_comparison": {
                "weights": DECODER_AXES_WIDTHS, "gap": DECODER_AXES_GAP,
                "between": "drawings",
            },
        }  # fmt: skip
        for panel, (left, right) in panel_spans(
            BOTTOM_LAYOUT, starts, COLUMN_GAP
        ).items():
            fit_panel(fig, columns[panel], left, right, **fits.get(panel, {}))
            if panel in headings:
                center_heading(headings[panel], left, right)
        fit_track_to_height(fig, ax_a, x_left)
        # panel a's example fills the space the track drawing leaves: its labels
        # start a gap after the drawing, and its right edge stays
        fig.draw_without_rendering()
        to_figure = fig.transFigure.inverted()
        labels = max(
            ax.get_position().x0 - ax.get_tightbbox(renderer).transformed(to_figure).x0
            for ax in decode_axes
        )
        decode_left = drawn_extent(fig, [ax_a]).x1 + OVERVIEW_GAP + labels
        for ax in decode_axes:
            box = ax.get_position()
            ax.set_position((decode_left, box.y0, box.x1 - decode_left, box.height))

    # the saved width is the journal's full width: the panels take the room,
    # placed again at each width
    fit_full_width(fig, relayout=place_panels)
    lettered = {LETTERS[panel]: panels[panel] for panel in PANELS}
    place_letters(
        fig,
        lettered,
        rows=LETTER_ROWS,
        columns=LETTER_COLUMNS,
        heights={
            # panel a's letter stands above its decode, not above the track
            # drawing
            LETTERS["overview"]: decode_axes[:1],
            # the legend drawn above the traces' axes would lift the row's
            # letters away from the row's other panels
            LETTERS["event_traces"]: [],
        },
    )
    check_placement(fig, lettered)
    draw_kind_legend(fig, inputs["events_by_kind"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%d-%b-%y %H:%M:%S",
    )
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure02")
    )
    parser.add_argument("--nwb-file-name", type=str, default=EXAMPLE_NWB_FILE)
    parser.add_argument("--epoch-name", type=str, default=EXAMPLE_EPOCH)
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reading = DraftReading(args.draft)
    inputs = read_inputs(args.nwb_file_name, args.epoch_name, reading)
    # the commit is read before the figure's own files are overwritten
    record = figure_record(
        "figure02",
        __file__,
        inputs["record"]["inputs"],
        reading=reading,
        details=inputs["record"]["details"],
    )
    fig = generate_figure(inputs)
    reading.finish(fig)
    save_checked(fig, "figure02", args.output_dir, record)
    if args.show:
        plt.show()
    else:
        plt.close("all")
    logging.info("Done.")


if __name__ == "__main__":
    main()
