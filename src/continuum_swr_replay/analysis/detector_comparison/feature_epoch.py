"""One epoch's event-feature tables: every compared event, read by one rule.

:func:`epoch_tables` composes the functions of ``features``, ``evidence``,
``populations`` and ``selection`` for one epoch: it reads the decode through
the SWR source, rebuilds the pairwise memberships from the comparison run's
stored tables and checks them, reads the decode's marks, checks them against
the memoryless run's record (:func:`memoryless_input_mismatch`), computes the
spike evidence on the rows of the compared events, and returns the
``features``, ``pair_membership`` and ``rejection`` tables with the epoch's
record. An input that is not the comparison's or the memoryless run's raises
:class:`_EpochRefused`.

Run by ``scripts/detector_comparison/run_event_features.py``, which writes the
tables (``feature_run.output_paths``) and the run's manifest.
"""

import time as clock
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.constants import REMOTE_CM
from continuum_swr_replay.analysis.detection.detection_inputs import (
    decode_marks,
    marks_sha256,
)
from continuum_swr_replay.analysis.detection.detection_inputs import (
    memoryless_output_paths as memoryless_outputs,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.detect import (
    CandidateSequences,
    load_candidates,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.likelihood import (
    decoded_windows,
)
from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.analysis.detector_comparison.availability import (
    still_intervals,
)
from continuum_swr_replay.analysis.detector_comparison.evidence import (
    BLOCK_ROWS,
    animal_bins,
    epoch_row_evidence,
    interval_evidence,
)
from continuum_swr_replay.analysis.detector_comparison.feature_run import (
    FEATURE_DTYPES,
    MS_DTYPES,
)
from continuum_swr_replay.analysis.detector_comparison.features import (
    PosteriorTraces,
    RowTraces,
    duration_stratum,
    evidence_rows,
    grid_row_mask,
    interval_features,
    ms_features,
    neighbor_gaps,
    ss_features,
    stop_context,
)
from continuum_swr_replay.analysis.detector_comparison.overlap import MATCH_DTYPES
from continuum_swr_replay.analysis.detector_comparison.populations import (
    compared_events,
    population_rows,
    rebuild_matches,
)
from continuum_swr_replay.analysis.detector_comparison.schema import (
    INVENTORY_DTYPES,
    STATE_SPACE,
    typed_table,
)
from continuum_swr_replay.analysis.detector_comparison.selection import (
    REJECTION_COHORTS,
    REJECTION_DTYPES,
    rejection_stages,
)
from continuum_swr_replay.analysis.event_definition import analyzed_time, swr_source
from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
    encoding_inputs,
)
from continuum_swr_replay.decoding.encoding_model import (
    check_marks_match_encoding,
    interior_bin_distances_cm,
)
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.parameters import (
    DECODE_SAMPLE_S,
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
)
from continuum_swr_replay.runs.io import output_path, read_manifest
from continuum_swr_replay.tables.io import read_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS_DAY

INVENTORY_TABLES = (
    "observations",
    "set_aside",
    "inventory",
    "pairs",
    "directional",
    "cells",
)
"""The comparison's stored tables an epoch reads."""


class _EpochRefused(Exception):
    """The epoch's inputs are not the comparison's; the message says why."""


def _require_requested(rows: NDArray[np.bool_], intervals: pd.DataFrame) -> None:
    """Raise unless every row of every interval had its evidence computed.

    A row not computed reads NaN as an invalid row does, so an interval left
    out would read ``no_valid_row`` rather than fail.
    """
    starts = intervals["first_row"].to_numpy(dtype=np.int64)
    counts = intervals["n_rows"].to_numpy(dtype=np.int64)
    scored = grid_row_mask(rows.size, starts, counts)
    if (scored & ~rows).any():
        raise RuntimeError(
            f"{int((scored & ~rows).sum())} rows of scored intervals were not among "
            "the rows the evidence was computed on."
        )


def _memoryless_run(
    identifier: str,
    observations: pd.DataFrame,
    memoryless_dir: Path,
    time: NDArray,
) -> tuple[CandidateSequences, pd.DataFrame, NDArray[np.bool_]] | None:
    """The epoch's memoryless candidates, events table and undecoded windows;
    None when the comparison found no memoryless run for it.

    Raises
    ------
    ValueError
        The two memoryless inventories disagree on whether the run is there,
        or the stored windows are not the decode grid's.
    """
    observed = observations.groupby("detector").available.any()
    available = {bool(observed[name]) for name in REJECTION_COHORTS}
    if len(available) != 1:
        raise ValueError(
            "The memoryless inventories disagree on whether the run observed the epoch."
        )
    if not available.pop():
        return None
    paths = memoryless_outputs(identifier, memoryless_dir)
    candidates = load_candidates(paths["candidates"])
    config = candidates.config
    # the run's is_missing: a bin inside a closed interval of the mask
    is_missing = interval_mask(time, swr_source.artifact_intervals(identifier))
    midpoint_s, undecoded = decoded_windows(time, is_missing, config)
    if not np.array_equal(candidates.midpoint_s, midpoint_s):
        raise ValueError(
            f"The stored memoryless windows of {identifier} are not the decode grid's."
        )
    return candidates, read_table(paths["events"]), undecoded


def memoryless_input_mismatch(
    record: Mapping[str, Any], read: Mapping[str, str]
) -> str | None:
    """Why the inputs read here are not the ones the memoryless run read, or
    None.

    Parameters
    ----------
    record : mapping
        The memoryless run's manifest record of the epoch, with its
        ``inputs`` (the decode's ``detector`` and ``data_over_time``) and
        ``marks``, each with a ``sha256``.
    read : mapping
        The sha256 of what this run read, by the same names: ``detector``,
        ``data_over_time`` and ``marks``.
    """
    recorded = {
        "detector": record["inputs"]["detector"]["sha256"],
        "data_over_time": record["inputs"]["data_over_time"]["sha256"],
        "marks": record["marks"]["sha256"],
    }
    differ = [name for name in recorded if recorded[name] != read[name]]
    if not differ:
        return None
    return (
        f"The {', '.join(differ)} sha256 differ from the memoryless run's record: "
        "its windows and candidates are not of these inputs."
    )


def _missing_ms(index: pd.Index) -> pd.DataFrame:
    """Every ``ms_*`` feature missing, for an epoch with no memoryless run."""
    return pd.DataFrame(
        {name: pd.Series(index=index, dtype=dtype) for name, dtype in MS_DTYPES.items()}
    )


def _counts(features: pd.DataFrame, rejection: pd.DataFrame) -> dict[str, Any]:
    """What the console and the manifest report of an epoch's tables: per
    detector the events and those with or without an evidence score; per
    cohort the rejection stages."""
    unscorable = features[features.evidence_unscorable != ""]
    return {
        "events": features.detector.value_counts().to_dict(),
        "scorable": features[features.evidence_unscorable == ""]
        .detector.value_counts()
        .to_dict(),
        "unscorable": {
            detector: group.evidence_unscorable.value_counts().to_dict()
            for detector, group in unscorable.groupby("detector")
        },
        "rejection_stages": {
            cohort: group.stage.value_counts().to_dict()
            for cohort, group in rejection.groupby("cohort")
        },
    }


def epoch_tables(
    identifier: str,
    *,
    inventory_dir: Path,
    memoryless_dir: Path,
    stop_table: Path,
    decode_sha256: str,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """One epoch's tables by name, with :data:`TABLE_DTYPES`, and its record.

    ``decode_sha256`` is the decode's, checked against the comparison's record
    by the caller and here against the memoryless run's.

    Raises
    ------
    _EpochRefused
        The decode's detector, the decode or the marks are not the ones the
        memoryless run read (its manifest record of the epoch).
    ValueError
        The grid does not step by the comparison's ``DECODE_SAMPLE_S``; the
        rebuilt memberships do not reproduce the stored ``directional`` or
        ``cells``; the marks are not the encoding model's; or the memoryless
        run is not the comparison's.
    """
    saved = pd.read_pickle(inventory_run.decode_path(identifier))
    dot = analyzed_time.with_swr_source(saved)
    del saved
    # raises unless the grid's median step is DECODE_SAMPLE_S, the step
    # interval_features is given
    time, speed = inventory_run.speed_trace(dot)
    animal, day, epoch = (dot[column].iloc[0] for column in SESSION_COLUMNS_DAY)
    session = (str(animal), int(day), str(epoch))
    still = {
        session: still_intervals(
            time,
            speed,
            DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
            inventory_run.MAX_GAP_S,
        )
    }

    stored = {
        name: read_table(output_path(identifier, inventory_dir, name))
        for name in INVENTORY_TABLES
    }
    _, matches = rebuild_matches(
        stored, still, detectors=inventory_run.DETECTORS, cells=inventory_run.CELLS
    )
    inventory = stored["inventory"]
    compared = compared_events(inventory)
    populations = population_rows(
        compared, matches, stored["cells"], stored["directional"]
    )

    # the canonical decode, and the memoryless runner's marks cache, keyed by
    # the decode's detector file
    marks = decode_marks(identifier)
    spike_times = marks["spike_times"]
    spike_waveform_features = marks["spike_waveform_features"]
    check_marks_match_encoding(
        marks["encoding_model"], spike_times, spike_waveform_features
    )
    marks_hash = marks_sha256(spike_times, spike_waveform_features)
    run = _memoryless_run(identifier, stored["observations"], memoryless_dir, time)
    if run is not None:
        memoryless = read_manifest(memoryless_dir)
        reason = memoryless_input_mismatch(
            memoryless["epochs"][identifier],
            {
                "detector": marks["record"]["detector_sha256"],
                "data_over_time": decode_sha256,
                "marks": marks_hash,
            },
        )
        if reason is not None:
            raise _EpochRefused(reason)
    encoding = encoding_inputs(marks["encoding_model"])
    environment = encoding["env"]
    traces = RowTraces.from_frame(dot, spike_times)
    posterior = PosteriorTraces.from_frame(dot)
    bin_distance_cm = interior_bin_distances_cm(environment)
    animal_bin = animal_bins(environment, traces.linear_position)
    map_bin = animal_bins(environment, dot["map_estimate"].to_numpy(dtype=np.float64))

    rows = evidence_rows(time, compared)
    started = clock.perf_counter()
    evidence = epoch_row_evidence(
        traces.time,
        rows,
        traces.linear_position,
        spike_times,
        spike_waveform_features,
        encoding["encargs"],
        remote_cm=REMOTE_CM,
        block_rows=BLOCK_ROWS,
    )
    likelihood_s = clock.perf_counter() - started
    if evidence.shape != traces.time.shape:
        raise RuntimeError("The evidence is not on the traces' grid.")

    intervals = compared[list(INVENTORY_DTYPES)]
    engagement = interval_features(traces, intervals, sample_interval_s=DECODE_SAMPLE_S)
    _require_requested(rows, engagement)

    stops = analyzed_time.read_swr_table(
        stop_table,
        filters=[
            ("animal", "==", session[0]),
            ("session_date", "==", session[1]),
            ("epoch", "==", session[2]),
        ],
    )
    if run is None:
        ms = _missing_ms(intervals.index)
    else:
        candidates = run[0]
        at_window = animal_bin[np.searchsorted(time, candidates.midpoint_s)]
        ms = ms_features(candidates, intervals, run[2], bin_distance_cm, at_window)
    features = pd.concat(
        [
            intervals,
            engagement,
            interval_evidence(traces, evidence, intervals),
            neighbor_gaps(compared).reindex(intervals.index),
            stop_context(intervals, stops),
            ss_features(
                traces,
                posterior,
                intervals,
                bin_distance_cm,
                map_bin,
                animal_bin,
                state_space_events=compared[compared.detector == STATE_SPACE],
            ),
            ms,
        ],
        axis=1,
    )
    # stored as its label: parquet keeps no categories for an empty column
    features["duration_stratum"] = duration_stratum(features["interval_span_s"]).astype(
        object
    )

    ours = compared[compared.detector == STATE_SPACE]
    rejection = [
        rejection_stages(
            ours,
            populations,
            *((None, None, None) if run is None else run),
            cohort=cohort,
        )
        for cohort in REJECTION_COHORTS
    ]
    tables = {
        "features": typed_table([features], FEATURE_DTYPES),
        "pair_membership": typed_table([matches], MATCH_DTYPES),
        "rejection": typed_table(rejection, REJECTION_DTYPES),
    }
    record = {
        "memoryless_available": run is not None,
        "marks": marks["record"] | {"sha256": marks_hash},
        "n_grid_rows": int(time.size),
        "n_evidence_rows": int(rows.sum()),
        "likelihood_s": likelihood_s,
        "counts": _counts(tables["features"], tables["rejection"]),
    }
    return record, tables
