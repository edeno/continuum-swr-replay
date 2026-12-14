"""The inputs of the event figures (Figures 2 and 3 and their supplements,
Supplementary Figures S2 and S3): each figure's reading of its stored inputs,
checked as the events summary checks them, and the readers of its panels.

Each figure's ``read_*_inputs`` takes the figure's draft reading
(``draft_inputs.DraftReading``, its script's ``--draft``): in full, an input
that does not hold the epoch register's analyzed epochs, or is stale, is
refused; a draft reads the analyzed epochs' part of each and keeps why an
input is stale for its record. A refusal names the figure and the panel's
letter (``draft_inputs.panel_refusal``); the letters are the figure script's
(its layout), passed in. Nothing is written.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.decode_quality.nonlocal_probability import (
    animal_probability_distribution,
)
from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    animal_distance_by_local_probability,
    animal_state_fractions,
)
from continuum_swr_replay.analysis.detector_comparison import (
    nonlocal_comparison,
)
from continuum_swr_replay.analysis.detector_comparison.agreement_matrix import (
    agreement_matrix,
    read_directional,
    read_memberships,
)
from continuum_swr_replay.analysis.detector_comparison.example_session import (
    EXAMPLE_SESSION_RERUN,
    ExampleSessionNotCurrent,
    read_example_decode,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    check_visit_context_starts,
    output_staleness,
    select_analyzed_events,
    select_events_in,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
    event_table_epochs,
)
from continuum_swr_replay.analysis.event_evidence.heldout_runs import (
    HeldoutRestriction,
    read_figure_restriction,
    read_tetrode_holdout,
)
from continuum_swr_replay.analysis.event_evidence.participation import (
    participation_staleness,
    participation_statistics,
)
from continuum_swr_replay.analysis.event_evidence.restriction_totals import (
    outside_swr_statistics,
    outside_swr_subset_statistics,
    restriction_figure_statistics,
    swr_allowed_statistics,
)
from continuum_swr_replay.analysis.event_evidence.tetrode_holdout import (
    holdout_statistics,
    window_scores,
)
from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    content_density_along_arms,
    content_place_shares,
    even_content,
    leaf_and_trunk_profiles,
    log2_density_against_even,
    patch_content_shares,
    patch_count_shares,
    place_share_intervals,
    place_share_statistics,
    remote_well_share_by_extent,
    start_end_shares,
    well_count_shares,
)
from continuum_swr_replay.analysis.event_properties.content_runs import (
    content_mass_along_arms,
    content_mass_tables,
    with_event_start_end,
)
from continuum_swr_replay.analysis.event_properties.epoch_measurements import (
    read_checked,
    read_gamma_trigger_windows,
    read_trigger_windows,
)
from continuum_swr_replay.analysis.event_properties.event_speed import (
    with_event_speed,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    AT_WELL_CM,
    TRANSPORT_SPEED_BIN_EDGES_CM_S,
    TRANSPORT_SPEED_COLUMN,
    boundary_offset_distribution,
    boundary_offsets,
    boundary_timing_statistics,
    content_distance_distribution,
    hpd_distribution,
    overlap_class_animal_shares,
    overlap_class_statistics,
    property_distribution,
    reference_medians,
)
from continuum_swr_replay.analysis.event_properties.gamma_power import GAMMA_BANDS
from continuum_swr_replay.analysis.event_properties.nonlocal_by_signal import (
    animal_nonlocal_shares,
)
from continuum_swr_replay.analysis.event_properties.rule_sweep import (
    sweep_statistics,
)
from continuum_swr_replay.analysis.event_properties.state_by_signal import (
    state_distribution,
)
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    stored_animal_window_medians,
    stored_no_spike_trace,
    stored_triggered_curves,
    stored_windows_of,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
    coverage_refusal,
    require_analyzed_epochs,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.identifiers import (
    parse_nwb_filename,
)
from continuum_swr_replay.intervals import strict_overlap_matrix
from continuum_swr_replay.parameters import (
    DEFAULT_NON_LOCAL_THRESHOLD,
    EXAMPLE_EPOCH,
    EXAMPLE_NWB_FILE,
)
from continuum_swr_replay.paths import (
    PARTICIPATION_NAME,
    EventsInputs,
    default_inputs,
    event_features_root,
    processed_data_dir,
)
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
from continuum_swr_replay.visualization.content_along_arms_panels import (
    N_SEGMENTS,
)
from continuum_swr_replay.visualization.draft_inputs import (
    DraftReading,
    analyzed_rows,
    events_in_epochs,
    panel_refusal,
    refuse_stale_panel,
)
from continuum_swr_replay.visualization.heldout_gain_panels import (
    SPLIT_LABELS,
)
from continuum_swr_replay.visualization.palettes import (
    EVENT_KINDS,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    events_in_table,
)

# ---------------------------------------------------------------------------
# Shared by Figure 2 and its supplement
# ---------------------------------------------------------------------------


def read_heldout_runs(
    inputs: EventsInputs,
    epochs: Sequence[str],
    events: pd.DataFrame,
    reading: DraftReading,
    figure: str,
    letter: str,
) -> tuple[pd.DataFrame, HeldoutRestriction]:
    """The held-out tetrode run's window scores over the selected events
    ``events`` (``tetrode_holdout.window_scores``; the run refused when it is
    not held out in folds of whole trials, ``heldout_runs.read_tetrode_holdout``)
    and the held-out event run (``heldout_runs.read_figure_restriction``), as
    the events summary reads them, over ``epochs``.

    The held-out event run is refused as the panel ``letter`` of ``figure``
    when it, or what it was made from, is not current; a draft keeps the
    reason for its record instead (``DraftReading.stale``).
    """
    draft = reading.draft
    holdout = window_scores(
        read_tetrode_holdout(
            inputs.tetrode_holdout,
            epochs,
            events["event_id"],
            rel(inputs.tetrode_holdout),
            draft=draft,
        )
    )
    heldout, refusal = read_figure_restriction(inputs, epochs, draft=draft)
    if refusal is not None and not draft:
        raise ValueError(panel_refusal(figure, letter, *refusal))
    if refusal is not None:
        reading.stale(refusal[0])
    return holdout, heldout


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------


FIGURE02 = "Figure 2"
"""The figure's name in its refusals (``draft_inputs.panel_refusal``)."""


FIGURE02_EXAMPLES = {
    "Inside SWR": (6165307251177644229, "swr_contains_event"),
    "Starts before SWR": (6955333008186329161, "single_swr_partial"),
    "Ends after SWR": (8140139604537749574, "single_swr_partial"),
    "No SWR, trajectory": (8817321840996946025, "no_overlap"),
    "No SWR, stationary": (4252324773844474643, "no_overlap"),
}
"""Panel b's examples, chosen by eye from contact sheets of the example
session's events with peak non-local probability >= 0.95, no other event and no
other SWR within the window, and a sharp posterior (small HPD coverage): each
title's event_id and the overlap subclass it is drawn as, which
:func:`overlap_example_windows` checks. The ids are those of the tables of the
rebuild (2026-12-12), whose ids hash an event's first sample; the same events,
with the same start, end and subclass, had label-hash ids before."""


PARTIAL_SIDE = {"Starts before SWR": "start", "Ends after SWR": "end"}
"""Panel b's partial examples: the one side on which the event runs past its
SWR."""


LOCAL_SWR_START_S = 1617036373.982971
"""Panel b's SWR with Local content: its start in the SWR source (s). No
non-local event overlaps it and the decode is Local through it."""


def read_figure02_inputs(
    letters: Mapping[str, str],
    nwb_file_name: str = EXAMPLE_NWB_FILE,
    epoch_name: str = EXAMPLE_EPOCH,
    reading: DraftReading | None = None,
) -> dict:
    """The figure's inputs: the example session and each panel's statistics,
    read and checked as the events summary reads them.

    Parameters
    ----------
    letters : Mapping[str, str]
        Each panel's letter (the script's ``LETTERS``): the refusals name them.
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
        and ``env`` (a, b); then by panel: ``overview``, the
        session's selected events; ``examples``, :func:`overlap_example_windows`;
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
        ``record``, what was read (:func:`figure02_inputs`).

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
    events = select_analyzed_events(table)
    windows, frames = read_windows(
        inputs.trigger_windows, letters["event_traces"], draft
    )
    # the frames hold every event: the whole table is checked against them
    check_table_against_frames(
        overlap_class_statistics(table),
        {
            "swr": int(frames["n_swr"].sum()),
            "non_swr": int(frames["n_non_swr"].sum()),
            "total": int(frames["n_events"].sum()),
        },
    )
    session = read_session(nwb_file_name, epoch_name, letters["overview"])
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
        table,
        {
            identifier: well_visit_times(identifier, visit_end=session_cache.VISIT_END)
            for identifier in epochs
        },
    )
    holdout, heldout = read_heldout_runs(
        inputs, epochs, events, reading, FIGURE02, letters["decoder_comparison"]
    )
    participation, participation_stale = read_participation(
        inputs, epochs, events["event_id"], letters["participation"], draft
    )
    reading.stale(*participation_stale)
    return {
        "record": figure02_inputs(nwb_file_name, epoch_name),
        "events_by_kind": events_in_table(events),
        "session": session,
        "overview": session_events,
        "examples": overlap_example_windows(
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


FIGURE02_INPUTS = (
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


def figure02_inputs(nwb_file_name: str, epoch_name: str) -> dict:
    """What the figure read, for its record (``figure02.provenance.json``,
    ``figure_utilities.figure_record``): each of :data:`FIGURE02_INPUTS`
    (``"inputs"``, recorded with the sha256 of its file or of its folder's
    manifest) and the example session (``"details"``)."""
    inputs = default_inputs()
    return {
        "inputs": [getattr(inputs, name) for name in FIGURE02_INPUTS],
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
    letter: str,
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
                FIGURE02,
                letter,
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


def overlap_example_windows(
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
    for title, (event_id, subclass) in FIGURE02_EXAMPLES.items():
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
    folder: Path, letter: str, draft: bool = False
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
                FIGURE02,
                letter,
                str(error),
                "scripts/event_properties/measure_trigger_windows.py",
            )
        ) from error


def read_session(nwb_file_name: str, epoch_name: str, letter: str) -> dict:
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
            panel_refusal(FIGURE02, letter, str(error), EXAMPLE_SESSION_RERUN)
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
    visits = {
        i: well_visit_times(i, visit_end=session_cache.VISIT_END)
        for i in ok_epochs(read_manifest(run))
    }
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
# Supplementary Figure S2
# ---------------------------------------------------------------------------

SUPP_FIGURE02 = "Figure 2's supplement"
"""The figure's name in its refusals (``draft_inputs.panel_refusal``)."""


#: The input folders and runs named in the figure's provenance file, beside the
#: event table, by their field of ``paths.EventsInputs``
#: (``figure_utilities.figure_record`` records each with its manifest's sha256).
SUPP_FIGURE02_INPUTS = (
    "state_calibration_in_visits",
    "nonlocal_probability",
    "decoder_quality",
    "event_rule_sweep",
    "nonlocal_by_signal",
    "state_by_signal",
    "tetrode_holdout",
    "nonlocal_restriction",
    "nonlocal_restriction_heldout_events",
    "trigger_windows",
    "event_features_run",
)


def read_supp_figure02_inputs(
    letters: Mapping[str, str], reading: DraftReading | None = None
) -> dict:
    """The figure's statistics, as the events summary reads them.

    Parameters
    ----------
    letters : Mapping[str, str]
        Each panel's letter, in the figure's panel order (the script's
        ``LETTERS``): the refusals name them and the panels are returned in
        their order.
    reading : DraftReading, optional
        How the inputs are read (``draft_inputs.DraftReading``; in full by
        default). A draft (``--draft``) reads the event table's events of the
        analyzed epochs and those epochs' part of each per-epoch input, and
        keeps why a stored input is stale for the draft's record instead of
        refusing it.

    Returns
    -------
    dict
        By panel, in ``letters``' order: ``state_calibration``,
        :func:`read_state_calibration`; ``no_spike_mua`` and ``event_traces``,
        :func:`read_traces`; ``nonlocal_probability``,
        ``nonlocal_probability.animal_probability_distribution`` of the stored
        counts; ``decoded_distance``,
        ``quality_metrics.animal_distance_by_local_probability`` of the
        decoder-quality run's table (each animal's values and the statistics);
        ``state_fractions``, :func:`read_state_fractions`;
        ``rule_sweep``, :func:`read_rule_sweep`; ``boundary_timing``, the
        selected events' ``boundary_timing_statistics``; ``nonlocal_mua``,
        :func:`read_mua_shares` and :func:`read_mua_states`; ``left_out_split``,
        by column of ``heldout_gain_panels.SPLIT_LABELS``, ``holdout_statistics``
        of the events of the held-out tetrode run that start inside a well
        visit, indexed by group (a run not held out in folds of whole trials is
        refused, ``heldout_runs.read_tetrode_holdout``); ``outside_distance``,
        ``outside_swr_statistics`` over the held-out event run, indexed by
        family and measure, and ``outside_swr_subset_statistics`` of the
        margins over its time sums, indexed by subset, threshold, family and
        measure; ``hpd``, the selected events' ``hpd_distribution``;
        ``four_decoders``, ``swr_allowed_statistics`` over the same held-out
        event run; ``detector_agreement``, :func:`read_detector_agreement`.

    Raises
    ------
    ValueError
        If, unless a draft, a held-out event run, or what it was made from, is
        not current (``heldout_runs.HELDOUT_RESTRICTION_RERUN`` names what to
        make again).
    """
    reading = reading or DraftReading()
    draft = reading.draft
    inputs = default_inputs()
    table = reading.rows(read_swr_table(inputs.event_table))
    epochs = event_table_epochs(table, rel(inputs.event_table))
    events = select_analyzed_events(table)
    # the left-out split: the held-out tetrode run over the selected events, as
    # the events summary reads it (refused when not held out in folds of whole trials)
    holdout, heldout = read_heldout_runs(
        inputs, epochs, events, reading, SUPP_FIGURE02, letters["outside_distance"]
    )
    read = {
        "state_calibration": read_state_calibration(
            inputs.state_calibration_in_visits, reading, letters["state_calibration"]
        ),
        "nonlocal_probability": read_nonlocal_probability(
            inputs.nonlocal_probability, reading, letters["nonlocal_probability"]
        ),
        "decoded_distance": read_decoded_distance(inputs.decoder_quality, reading),
        "state_fractions": read_state_fractions(
            inputs.decoder_quality, reading, letters["state_fractions"]
        ),
        "rule_sweep": read_rule_sweep(
            inputs.event_rule_sweep,
            inputs.event_table,
            reading,
            letters["rule_sweep"],
        ),
        "boundary_timing": boundary_timing_statistics(boundary_offsets(events), events),
        "nonlocal_mua": (
            read_mua_shares(inputs.nonlocal_by_signal, letters["nonlocal_mua"], draft),
            read_mua_states(inputs.state_by_signal, letters["nonlocal_mua"], draft),
        ),
        "left_out_split": {
            column: holdout_statistics(holdout, "event", column)
            for column in SPLIT_LABELS
        },
        "outside_distance": (
            outside_swr_statistics(heldout.time_sums, heldout.bin_s, heldout.events),
            outside_swr_subset_statistics(
                heldout.time_sums, heldout.bin_s, subsets=("beyond_swr_margin",)
            ).set_index(["subset", "threshold_s", "family", "measure"]),
        ),
        "hpd": hpd_distribution(events),
        "four_decoders": swr_allowed_statistics(
            heldout.events, heldout.time_sums, heldout.bin_s
        ),
    }
    read.update(
        read_traces(inputs.trigger_windows, events, letters["no_spike_mua"], draft)
    )
    read["detector_agreement"] = read_detector_agreement(
        inputs.event_features_run, events, draft
    )
    # the kinds' legend counts the events the panels read; the record is
    # saved beside the figure
    record = [
        inputs.event_table,
        *(getattr(inputs, name) for name in SUPP_FIGURE02_INPUTS),
    ]
    return {panel: read[panel] for panel in letters} | {
        "events_by_kind": events_in_table(events),
        "record": record,
    }


def read_state_calibration(
    folder: Path, reading: DraftReading, letter: str
) -> pd.DataFrame:
    """The calibration panel's bins: the held-out state calibration over the
    immobile windows inside the well visits, as the events summary reads it
    (``state_evidence.calibration_statistics``' bins, written by
    ``scripts/event_evidence/summarize_state_calibration_in_visits.py``).

    The bins are a summary over the epochs the folder's manifest lists, so a
    draft cannot read the analyzed epochs' part: it reads the bins as stored
    and keeps the epochs outside the cohort as a reason for its record.

    Raises
    ------
    ValueError
        If the summary lacks an analyzed epoch, or, unless a draft, was not
        made over the analyses' subset from the current well visits or holds
        an epoch outside the cohort.
    """
    epochs = list(read_output_manifest(folder)["epochs"])
    refuse_stale_panel(
        reading, folder, SUPP_FIGURE02, letter,
        "scripts/event_evidence/summarize_state_calibration_in_visits.py",
        epoch_ids=epochs,
    )  # fmt: skip
    source = f"Figure 2's supplement: {rel(folder)}"
    if reading.draft:
        missing = coverage_refusal(epochs, source, ignore_outside=True)
        if missing is not None:
            raise ValueError(missing)
        reading.stale(coverage_refusal(epochs, source))
    else:
        require_analyzed_epochs(epochs, source)
    return pd.read_csv(folder / "calibration_bins.csv")


def read_traces(
    folder: Path, events: pd.DataFrame, letter: str, draft: bool = False
) -> dict:
    """The No-Spike panel's trace and the traces panel's, from the stored
    windows around event starts and No-Spike starts
    (``epoch_measurements.read_trigger_windows``; with ``draft``, the analyzed
    epochs' windows only).

    Returns
    -------
    dict
        ``no_spike_mua``: ``triggered_analysis.stored_no_spike_trace``,
        ``time`` (s from the start), ``q25``, ``median`` and ``q75``
        animal-balanced over the periods, and ``level``, the mean over animals
        of each animal's median over its epochs of each epoch's MUA level
        outside its periods; ``event_traces``:
        ``triggered_analysis.stored_animal_window_medians`` of the selected
        events' windows, by SWR class, each signal's per-animal median windows,
        with ``time``.

    Raises
    ------
    ValueError
        If the stored windows are not current, as the events summary refuses a
        per-epoch measurement.
    """
    try:
        windows, epochs = read_trigger_windows(folder, draft=draft)
    except ValueError as error:
        raise ValueError(
            panel_refusal(
                SUPP_FIGURE02,
                letter,
                str(error),
                "scripts/event_properties/measure_trigger_windows.py",
            )
        ) from error
    return {
        "no_spike_mua": stored_no_spike_trace(windows, epochs),
        "event_traces": stored_animal_window_medians(
            stored_windows_of(windows, events)
        ),
    }


def read_nonlocal_probability(
    folder: Path, reading: DraftReading, letter: str
) -> pd.DataFrame:
    """The non-local probability panel's distribution: ``nonlocal_probability.animal_probability_distribution``
    of the stored counts (``scripts/decoding/measure_nonlocal_probability.py``),
    refused when they were not made over the analyses' subset from the current
    well visits, as the events summary marks their values pending (a draft
    reads the analyzed epochs' counts and keeps the reason)."""
    counts = analyzed_rows(pd.read_parquet(folder / "counts.parquet"), reading)
    refuse_stale_panel(
        reading,
        folder,
        SUPP_FIGURE02,
        letter,
        "scripts/decoding/measure_nonlocal_probability.py",
        epoch_ids=counts["epoch_id"].unique(),
    )
    return animal_probability_distribution(counts)


def read_decoded_distance(
    folder: Path, reading: DraftReading
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The decoded-place panel's lines: ``quality_metrics.animal_distance_by_local_probability``
    of the decoder-quality run's table (``calibration.parquet``), as the events
    summary reads it (a draft reads the analyzed epochs' rows)."""
    return animal_distance_by_local_probability(
        analyzed_rows(pd.read_parquet(folder / "calibration.parquet"), reading)
    )


def read_state_fractions(
    folder: Path, reading: DraftReading, letter: str
) -> pd.DataFrame:
    """The state-fractions panel's values:
    ``quality_metrics.animal_state_fractions`` of the decoder-quality run's
    sessions (``sessions.parquet``), as the events summary reads them: the
    moving fractions over all analyzed time, the immobile ones inside the well
    visits.

    Raises
    ------
    ValueError
        If the sessions do not hold the analyzed epochs, or, unless a draft
        (which reads the analyzed epochs' sessions and keeps the reason), the
        run was not made over the analyses' subset from the current well
        visits (the events summary marks the immobile fractions pending then).
    """
    sessions = analyzed_rows(pd.read_parquet(folder / "sessions.parquet"), reading)
    refuse_stale_panel(
        reading,
        folder,
        SUPP_FIGURE02,
        letter,
        "scripts/decoding/measure_decoder_quality.py",
        epoch_ids=sessions["epoch_id"].unique(),
    )
    require_analyzed_epochs(
        sessions["epoch_id"], f"Figure 2's supplement: {rel(folder)}/sessions.parquet"
    )
    return animal_state_fractions(sessions)


def read_rule_sweep(
    folder: Path, event_table: Path, reading: DraftReading, letter: str
) -> pd.DataFrame:
    """The sweep panel's statistics (``rule_sweep.sweep_statistics`` of the
    stored per-epoch counts), as the events summary reads them.

    Raises
    ------
    ValueError
        If the counts do not hold the analyzed epochs, or, unless a draft
        (which reads the analyzed epochs' counts and keeps the reason), were
        not made from the current event table over the analyses' subset and
        the current well visits.
    """
    counts = analyzed_rows(pd.read_parquet(folder / "counts.parquet"), reading)
    refuse_stale_panel(
        reading, folder, SUPP_FIGURE02, letter,
        "scripts/event_properties/sweep_event_rule.py",
        event_table=event_table, epoch_ids=counts["epoch_id"].unique(),
    )  # fmt: skip
    require_analyzed_epochs(
        counts["epoch_id"], f"Figure 2's supplement: {rel(folder)}/counts.parquet"
    )
    return sweep_statistics(counts)


def read_mua_shares(folder: Path, letter: str, draft: bool = False) -> pd.DataFrame:
    """The MUA panel's shares: each animal's non-local share of its immobile
    time bins inside the well visits, by MUA
    (``nonlocal_by_signal.animal_nonlocal_shares`` of the stored counts), as the
    events summary reads them.

    Raises
    ------
    ValueError
        If the counts were not made over the analyses' subset from the current
        well visits and the decodes the event features run records, for the
        analyzed epochs (``epoch_measurements.checked_reference``, as Figure 2i).
    """
    try:
        counts = read_checked(folder, "counts by signal", draft=draft)
    except ValueError as error:
        raise ValueError(
            panel_refusal(
                SUPP_FIGURE02,
                letter,
                str(error),
                "scripts/event_properties/measure_nonlocal_by_signal.py",
            )
        ) from error
    return animal_nonlocal_shares(counts, "mua")


def read_detector_agreement(
    run: Path, events: pd.DataFrame, draft: bool = False
) -> pd.DataFrame:
    """Panel n: ``agreement_matrix.agreement_matrix`` of the event features run
    ``run``, over the non-local events of ``events`` (the selected events) and
    the other detectors' events whose first sample is inside a well visit
    (each ok epoch's visits from the session cache), as Figure 2e reads them;
    with ``draft``, the events of the analyzed epochs only."""
    visits = {
        i: well_visit_times(i, visit_end=session_cache.VISIT_END)
        for i in ok_epochs(read_manifest(run))
    }
    memberships = read_memberships(
        run, read_directional(run), visits, events["event_id"]
    )
    if draft:
        memberships = events_in_epochs(
            memberships.rename(columns={"day": "session_date"}), analyzed_epoch_ids()
        ).rename(columns={"session_date": "day"})
    return agreement_matrix(memberships)


def read_mua_states(folder: Path, letter: str, draft: bool = False) -> pd.DataFrame:
    """The MUA panel's top strip: ``state_by_signal.state_distribution`` of the
    stored counts by MUA and decoder state, refused as :func:`read_mua_shares`
    refuses its counts."""
    try:
        counts = read_checked(folder, "counts by signal and state", draft=draft)
    except ValueError as error:
        raise ValueError(
            panel_refusal(
                SUPP_FIGURE02,
                letter,
                str(error),
                "scripts/event_properties/measure_state_by_signal.py",
            )
        ) from error
    return state_distribution(counts, "mua")


# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------


def read_figure03_inputs(reading: DraftReading | None = None) -> dict:
    """The events that start inside a well visit and their speeds (panels a
    to d), read by ``reading`` (``draft_inputs.DraftReading``; in full by
    default).

    In full, the event table and the speed folder must hold the epoch
    register's analyzed epochs and the speed run must be current
    (``cohort_selection.output_staleness``, as the events summary checks it);
    a draft reads the events of those epochs and their speed files only, and
    keeps why the run is stale, if it is.
    """
    reading = reading or DraftReading()
    inputs = default_inputs()
    events = select_analyzed_events(
        reading.events(read_swr_table(inputs.event_table), str(inputs.event_table))
    )
    speed_paths = reading.files(inputs.event_speed)
    # the speed run's manifest, as the events summary checks it
    reading.stale(
        output_staleness(
            inputs.event_speed,
            event_table_sha256=sha256_file(inputs.event_table),
            event_table=inputs.event_table,
        )
    )
    return {"events": with_event_speed(events, speed_paths)}


# The track drawn in panel e: one epoch's track graph (every epoch's arms run
# the same way, ``content_along_arms.check_arm_orientation``).
TRACK_EPOCH = "wilbur20210329_02_r1_HPC"


def read_figure03_content_inputs(reading: DraftReading | None = None) -> dict:
    """Panels e to g's inputs, over the events that start inside a well visit:
    the events' content time at each place, their content's distance from the
    animal and the track drawn in e, each kind's number of events in the event
    table (the legend's), and what was read (``"record"``); read by
    ``reading`` (``draft_inputs.DraftReading``; in full by default).

    In full, the event table and the content-mass folder must hold the epoch
    register's analyzed epochs and the content-mass run must be made from the
    current event table (``cohort_selection.output_staleness``, as the events
    summary checks it); a draft reads the events of those epochs and their
    content-mass files only, and keeps why the run is stale, if it is.
    """
    reading = reading or DraftReading()
    inputs = default_inputs()
    events = select_analyzed_events(
        reading.events(read_swr_table(inputs.event_table), str(inputs.event_table))
    )
    folder = inputs.content_mass_along_arms
    mass_paths = reading.files(folder)
    event_table_sha256 = sha256_file(inputs.event_table)
    # the content-mass run's manifest, as the events summary checks it
    reading.stale(
        output_staleness(
            folder,
            event_table_sha256=event_table_sha256,
            event_table=inputs.event_table,
            subset=False,
        )
    )
    along = content_mass_along_arms(events, mass_paths)
    # panel g: the selected events, as the events summary reads them
    distance = content_distance_distribution(events)
    density = content_density_along_arms(along, N_SEGMENTS)
    even = even_content(along, AT_WELL_CM)
    track = decode_paths(TRACK_EPOCH, processed_data_dir()).environment
    env = pd.read_pickle(track)
    record = {
        "inputs": [inputs.event_table, folder, track],
        "details": {"track_epoch": TRACK_EPOCH},
    }
    return {
        "record": record,
        "events_by_kind": events_in_table(events),
        "distance": distance,
        "place_shares": place_share_statistics(content_place_shares(along))["means"],
        "profiles": leaf_and_trunk_profiles(density),
        "animal_profiles": leaf_and_trunk_profiles(
            content_density_along_arms(along, N_SEGMENTS, by_animal=True)
        ),
        "even": even,
        "against_even": log2_density_against_even(density, even["density_per_cm"]),
        "track_graph": env.track_graph,
        "edge_order": [tuple(edge) for edge in env.edge_order],
    }


# ---------------------------------------------------------------------------
# Supplementary Figure S3
# ---------------------------------------------------------------------------


SUPP_FIGURE03_INPUTS = (
    "event_table",
    "event_speed",
    "content_mass_along_arms",
    "content_along_arms",
    "event_gamma",
    "gamma_trigger_windows",
)
"""The inputs of ``paths.EventsInputs`` the figure reads, beside
the example session (``parameters.EXAMPLE_NWB_FILE``, ``EXAMPLE_EPOCH``)."""


def read_gamma_levels(
    inputs: EventsInputs, reading: DraftReading | None = None
) -> pd.DataFrame:
    """Each gamma band's quiet-rest and running level
    (``event_statistics.reference_medians`` of the gamma run's reference),
    over the analyzed epochs, read by ``reading`` (in full by default; a
    draft keeps why the reference is stale, ``DraftReading.stale``).

    Raises
    ------
    ValueError
        If, unless a draft, the gamma reference was not made over the
        analyses' subset or from the current session cache's well visits
        (``cohort_selection.output_staleness`` over the epochs it holds); or it
        does not hold one row of each analyzed epoch, or, unless a draft,
        holds another epoch (``epoch_register.require_analyzed_epochs``).
    """
    reading = reading or DraftReading()
    path = inputs.event_gamma / "reference.parquet"
    reference = pd.read_parquet(path)
    reading.stale(output_staleness(inputs.event_gamma, epoch_ids=reference["epoch_id"]))
    reference = analyzed_rows(reference, reading)
    require_analyzed_epochs(reference["epoch_id"], str(path), one_each=True)
    return reference_medians(reference, list(GAMMA_BANDS))


def read_supp_figure03_inputs(reading: DraftReading | None = None) -> dict:
    """What each panel draws, over the events that start inside a well visit:
    the example session and events (a), the transport-speed distribution (b),
    the shares of content time by place with their intervals (c), the shares
    of events by wells, patches and where content starts and ends and of
    content time by patch (d to g), the remote-well share by extent (h), and
    gamma around event starts with each band's levels (i, j).

    Read by ``reading`` (``draft_inputs.DraftReading``; in full by
    default): in full, every per-epoch input must hold the epoch register's
    analyzed epochs; a draft reads the analyzed epochs' part of each and
    keeps why an input is stale."""
    reading = reading or DraftReading()
    inputs = default_inputs()
    events = select_analyzed_events(
        reading.events(read_swr_table(inputs.event_table), str(inputs.event_table))
    )
    event_table_sha256 = sha256_file(inputs.event_table)
    # the per-epoch runs' manifests, as the events summary checks them (the
    # content-along-arms run, which it does not read, as its content-mass twin)
    reading.stale(
        output_staleness(
            inputs.event_speed,
            event_table_sha256=event_table_sha256,
            event_table=inputs.event_table,
        ),
        *(
            output_staleness(
                folder,
                event_table_sha256=event_table_sha256,
                event_table=inputs.event_table,
                subset=False,
            )
            for folder in (inputs.content_mass_along_arms, inputs.content_along_arms)
        ),
    )
    with_speed = with_event_speed(events, reading.files(inputs.event_speed))
    # c to f and h: the content-mass run, read once
    mass = content_mass_tables(events, reading.files(inputs.content_mass_along_arms))
    along, with_places = mass["along"], mass["events"]
    # g: the decode's most probable place at each event's first and last bin
    with_ends = with_event_start_end(
        with_places, reading.files(inputs.content_along_arms)
    )
    gamma_levels = read_gamma_levels(inputs, reading)
    return {
        "record": {
            "inputs": [getattr(inputs, name) for name in SUPP_FIGURE03_INPUTS],
            "details": {
                "example_session": {
                    "nwb_file_name": EXAMPLE_NWB_FILE,
                    "epoch_name": EXAMPLE_EPOCH,
                },
            },
        },
        "events_by_kind": events_in_table(events),
        "gamma": stored_triggered_curves(
            stored_windows_of(
                read_gamma_trigger_windows(
                    inputs.gamma_trigger_windows, draft=reading.draft
                ),
                events,
            ),
            [f"{band}_z" for band in GAMMA_BANDS],
        ),
        "gamma_levels": gamma_levels,
        "speed": property_distribution(
            with_speed, TRANSPORT_SPEED_COLUMN, TRANSPORT_SPEED_BIN_EDGES_CM_S
        ),
        "places": content_place_shares(along),
        "place_intervals": place_share_intervals(along),
        "well_counts": well_count_shares(with_places, column="content_n_wells"),
        "patch_counts": patch_count_shares(with_places, column="content_n_patches"),
        "patch_content": patch_content_shares(mass["by_patch"]),
        "start_end": start_end_shares(with_ends),
        "session": read_example_decode(EXAMPLE_NWB_FILE, EXAMPLE_EPOCH),
        "examples": kind_example_windows(events),
        "by_extent": remote_well_share_by_extent(
            with_places, column="content_remote_well"
        ),
    }


SUPP_FIGURE03_EXAMPLES = {
    False: (5505924868136282946, 8395151624251542076, 1359022473222136676),
    True: (8418087408656942001, 5417663741649412252, 5122101057597097673),
}
"""Panel a's example events of the example session (``parameters.EXAMPLE_EPOCH``)
by kind, chosen by eye from a sheet of its candidates: events with no SWR whose
content stays at one remote place (extent at most 10 cm, at least nine tenths
of the content time at a remote well, HPD coverage under 30 cm, 40 ms or
longer), and events with an SWR whose content extends (extent at least 60 cm,
Fragmented under a tenth, 80 ms or longer). :func:`kind_example_windows` checks each
one's kind. The ids are those of the tables of the rebuild (2026-12-12), as
:data:`FIGURE02_EXAMPLES`' are: the same events as before."""


def kind_example_windows(events: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Panel a's examples as (start, end) seconds by title, no-SWR ones first;
    a title is the kind's name and the event's duration.

    Raises
    ------
    AssertionError
        If an example is not one row of ``events``, or is not of its kind.
    """
    windows = {}
    for is_swr, event_ids in SUPP_FIGURE03_EXAMPLES.items():
        for event_id in event_ids:
            rows = events[events["event_id"] == event_id]
            if len(rows) != 1:
                raise AssertionError(f"event_id {event_id} matches {len(rows)} rows")
            row = rows.iloc[0]
            if bool(row["is_swr"]) != is_swr:
                raise AssertionError(f"event {event_id} is not of its kind")
            title = f"{EVENT_KINDS[is_swr][0]}, {1e3 * row['event_duration_s']:.0f} ms"
            if title in windows:
                raise AssertionError(f"two examples are titled {title!r}")
            windows[title] = (float(row["event_start_s"]), float(row["event_end_s"]))
    return windows
