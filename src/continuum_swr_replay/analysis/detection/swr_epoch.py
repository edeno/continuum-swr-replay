"""One epoch's SWR detection: the four detectors on shared inputs.

``detect_swr_epoch`` is the detection half of the SWR runner's epoch
(``scripts/detection/run_swr_detection.py``, whose docstring lists the steps):
the artifact mask, the band check, the position span and speed, rule R-T
(``detection_channels``), Zugaro's channel (``choose_zugaro_channel``), the four
detectors (``run_swr_detectors``), the post-detection filter
(``filter_detected_events``) and Yu's diagnostics, with the epoch's record. The
Kay version check that follows is ``detector_comparison.kay_version.epoch_kay_check``;
the runner writes the outputs, among them ``observation_table``'s stretches.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from numpy.typing import NDArray

from continuum_swr_replay.analysis.detection.detection_inputs import (
    position_span_samples,
)
from continuum_swr_replay.analysis.detection.observed_stretches import stretch_table
from continuum_swr_replay.analysis.detection.ripple_tetrodes import (
    TetrodeSelection,
    TetrodeSelectionError,
    check_one_channel_per_tetrode,
    select_ripple_tetrodes,
)
from continuum_swr_replay.analysis.detection.swr_detectors import (
    ZUGARO_BAND_HZ,
    ZUGARO_FILTER_ORDER,
    NoUsableChannelError,
    band_reproduction_error,
    best_ripple_channel,
    drop_overlapping_events,
    gap_free_stretches,
    run_swr_detectors,
    yu_diagnostics,
    zero_phase_bandpass,
)
from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_definition.artifact_intervals import (
    epoch_artifact_intervals,
)
from continuum_swr_replay.intervals import (
    interval_mask,
    masked_seconds,
)
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.io import array_sha256
from continuum_swr_replay.runs.provenance import provenance_record

__all__ = [
    "choose_zugaro_channel",
    "detect_swr_epoch",
    "detection_channels",
    "filter_detected_events",
    "measured_rate",
    "observation_table",
]


def observation_table(
    time: NDArray,
    ripple_band: NDArray,
    zugaro_lfp: NDArray,
    unobserved: NDArray[np.bool_],
) -> pd.DataFrame:
    """Where each input was observed: one row per gap-free stretch.

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        Timestamps in seconds.
    ripple_band : NDArray, shape (n_time, n_channels)
        The stored band, scope ``"stored_band"``.
    zugaro_lfp : NDArray, shape (n_time, 1)
        Zugaro's filtered channel, NaN where unobserved, scope ``"zugaro"``.
    unobserved : NDArray of bool, shape (n_time,)
        Rows neither scope observed, such as the artifact mask: they
        end a stretch as a non-finite row does.

    Returns
    -------
    pd.DataFrame
        ``scope``, and ``start_s`` and ``end_s``, the times of a stretch's first
        and last sample.
    """
    return stretch_table(
        time,
        {
            scope: gap_free_stretches(
                time,
                # one value per row, NaN where the row is unobserved, so the
                # input is not copied
                np.where(np.isfinite(values).all(axis=1) & ~unobserved, 0.0, np.nan),
            )
            for scope, values in (("stored_band", ripple_band), ("zugaro", zugaro_lfp))
        },
    )


def measured_rate(time: NDArray, values: NDArray) -> float:
    """Samples per second within the gap-free stretches: steps over elapsed time.

    Not ``1 / median step``, which the float64 rounding of Unix timestamps
    biases: near 1.58e9 s a timestamp resolves 2**-22 s, so exact 1 ms steps
    are stored as 4194 or 4195 of those, and ``1 / median step`` reads
    1000.07 Hz for an exact 1000 Hz.

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        Timestamps in seconds.
    values : NDArray, shape (n_time, n_channels)
        The samples, whose non-finite rows and timestamp gaps end a stretch.

    Returns
    -------
    float
        The rate in Hz; NaN when no stretch has two samples.
    """
    stretches = gap_free_stretches(time, values)
    n_steps = int(np.sum(stretches[:, 1] - stretches[:, 0] - 1))
    elapsed = float(np.sum(time[stretches[:, 1] - 1] - time[stretches[:, 0]]))
    return n_steps / elapsed if elapsed > 0 else math.nan


def choose_zugaro_channel(
    raw_referenced: NDArray,
    time: NDArray,
    sampling_frequency: float,
    electrode_ids: NDArray,
) -> tuple[dict, NDArray, Exception | None]:
    """Choose and filter Zugaro's channel among the band's CA1 electrodes.

    A candidate with no finite sample is excluded with that reason before
    ``best_ripple_channel`` runs on the rest, which treats a row with any NaN
    as unobserved on every channel. Any error in choosing or filtering the
    channel is Zugaro's alone: it is returned, not raised, so the other
    detectors still run.

    Parameters
    ----------
    raw_referenced : NDArray, shape (n_time, n_channels)
        The candidates' referenced raw LFP at the band's timestamps.
    time : NDArray, shape (n_time,)
        Timestamps in seconds.
    sampling_frequency : float
        Nominal rate in Hz.
    electrode_ids : NDArray, shape (n_channels,)
        Each column's electrode.

    Returns
    -------
    channel : dict
        ``electrode_id`` (None when no channel was chosen), ``scores`` (every
        candidate's, NaN where it has none) and ``excluded`` (with reasons),
        plus ``error`` when the channel could not be chosen or filtered.
    zugaro_lfp : NDArray, shape (n_time, 1)
        The chosen channel band-passed by ``zero_phase_bandpass`` at
        ``ZUGARO_BAND_HZ``; all NaN after an error.
    error : Exception or None
        The error, such as ``NoUsableChannelError``, or None.
    """
    has_finite = np.isfinite(raw_referenced).any(axis=0)
    excluded = {int(e): "no finite sample" for e in electrode_ids[~has_finite]}
    scores: dict[int, float] = dict.fromkeys(excluded, math.nan)
    channel: dict[str, Any] = {
        "electrode_id": None,
        "scores": scores,
        "excluded": excluded,
    }
    try:
        if not has_finite.any():
            raise NoUsableChannelError("No candidate channel has a finite sample.")
        candidates = (
            raw_referenced if has_finite.all() else raw_referenced[:, has_finite]
        )
        choice = best_ripple_channel(
            candidates, time, sampling_frequency, electrode_ids[has_finite]
        )
        channel = {
            "electrode_id": choice.electrode_id,
            "scores": dict(sorted((choice.scores | scores).items())),
            "excluded": dict(sorted((choice.excluded | excluded).items())),
        }
        column = int(np.flatnonzero(electrode_ids == choice.electrode_id)[0])
        zugaro_lfp = zero_phase_bandpass(
            raw_referenced[:, [column]],
            time,
            sampling_frequency,
            ZUGARO_BAND_HZ,
            ZUGARO_FILTER_ORDER,
        )
    except Exception as error:  # Zugaro's failure, not the epoch's
        unobserved = np.full((time.size, 1), np.nan)
        return channel | {"error": repr(error)}, unobserved, error
    return channel, zugaro_lfp, None


def detection_channels(
    ripple_band: NDArray,
    speed: NDArray,
    unobserved: NDArray[np.bool_],
    sampling_frequency: float,
    electrode_group_names: NDArray,
) -> TetrodeSelection:
    """The band's tetrodes the four detectors read, and Zugaro chooses among.

    The one place an epoch's detecting tetrodes are chosen: rule R-T
    (``ripple_tetrodes.select_ripple_tetrodes``), on a band with one channel
    per tetrode (``check_one_channel_per_tetrode``).

    Parameters
    ----------
    ripple_band : NDArray, shape (n_time, n_channels)
        The stored band within the position span, one channel per tetrode.
    speed : NDArray, shape (n_time,)
        Head speed in cm/s on the band's times.
    unobserved : NDArray of bool, shape (n_time,)
        The artifact mask on the band's times.
    sampling_frequency : float
        The band's nominal rate in Hz.
    electrode_group_names : NDArray, shape (n_channels,)
        Each column's electrode group (its tetrode).

    Returns
    -------
    TetrodeSelection
        ``keep`` is True for each kept column of ``ripple_band`` and
        ``raw_referenced``.

    Raises
    ------
    TetrodeSelectionError
        When the rule fails the epoch closed.
    """
    check_one_channel_per_tetrode(electrode_group_names)
    return select_ripple_tetrodes(ripple_band, speed, unobserved, sampling_frequency)


def filter_detected_events(
    results: Mapping[str, pd.DataFrame | Exception], artifact_mask: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame | Exception], dict[str, int | None]]:
    """Every detector's events after the post-detection filter.

    The one place detected events are vetoed. Today the filter drops each
    event that overlaps the artifact intervals
    (``drop_overlapping_events``: closed, touching included) and renumbers
    the rest 1..n. A detector's error passes through.

    Parameters
    ----------
    results : Mapping
        ``run_swr_detectors``' results, by detector.
    artifact_mask : pd.DataFrame
        ``start_time`` and ``end_time`` in seconds.

    Returns
    -------
    filtered : dict
        By detector, the kept events or the error.
    n_dropped : dict
        By detector, the events dropped; None for a detector that failed.
    """
    filtered: dict[str, pd.DataFrame | Exception] = {}
    n_dropped: dict[str, int | None] = {}
    for name, events in results.items():
        if isinstance(events, pd.DataFrame):
            filtered[name], n_dropped[name] = drop_overlapping_events(
                events, artifact_mask
            )
        else:
            filtered[name], n_dropped[name] = events, None
    return filtered, n_dropped


def detect_swr_epoch(
    nwb_file_name: str,
    epoch_name: str,
    *,
    artifact_dir: Path | None,
    fetch_inputs: Callable,
    fetch_position: Callable,
    fir_filter: Callable | None,
) -> tuple[dict, dict[str, Any]]:
    """One epoch's detection: its record, and what the Kay check and the
    outputs read.

    The detection half of the SWR runner's epoch, steps 1 to 8 of its
    docstring; ``run_epoch`` of ``scripts/detection/run_swr_detection.py``
    documents the fetchers, ``artifact_dir`` and ``fir_filter``.

    Returns
    -------
    record : dict
        The epoch's record: ``status`` ``"failed"`` with its ``reason`` when the
        band check, rule R-T or every detector fails it, else ``"ok"`` or
        ``"partial"`` with every detection field.
    detected : dict
        Empty when the epoch stops (no detector's events to write); else
        ``position_time`` and ``head_speed`` (the position's), ``span_s``,
        ``time``, ``ripple_band`` (the kept tetrodes'), ``zugaro_lfp``,
        ``unobserved`` (the artifact mask on ``time``), ``channels`` (the
        band's columns rule R-T kept), ``results`` (by detector, the filtered
        events or the error), ``succeeded`` (the detectors that ran) and
        ``yu`` (Yu's diagnostics, or its error).
    """
    # before any input is read: a configured artifact run that cannot serve
    # the epoch fails it
    artifact_mask = epoch_artifact_intervals(
        artifact_dir, swr_source.swr_epoch_id(nwb_file_name, epoch_name)
    )
    inputs = fetch_inputs(nwb_file_name, epoch_name)
    band_check: dict[str, Any] = {
        "max_abs_difference": None,
        "tolerance": None,
        "band_dtype": inputs["ripple_band_dtype"],
        "reference_overflow_count": inputs["reference_overflow_count"],
    }
    try:
        difference, tolerance = band_reproduction_error(inputs, fir_filter)
    except ValueError as error:  # such as a re-filter missing stored timestamps
        reason = f"The band check could not be completed: {error}"
        return {"status": "failed", "reason": reason, "band_check": band_check}, {}
    band_check["max_abs_difference"], band_check["tolerance"] = difference, tolerance
    if not difference <= tolerance:  # NaN fails too
        reason = (
            f"The re-filtered raw LFP differs from the stored band by up to "
            f"{difference:g}, more than the tolerance {tolerance:g}, so the "
            "referenced channels are not the ones the band was made from."
        )
        return {"status": "failed", "reason": reason, "band_check": band_check}, {}

    position_info = fetch_position(nwb_file_name, epoch_name)["position_info"]
    position_time = position_info.index.to_numpy(dtype=np.float64)
    head_speed = position_info["head_speed"].to_numpy(dtype=np.float64)
    # The band's timestamps ascend (get_ripple_band_inputs checks them against
    # the raw ones), so the span is one slice, and the arrays stay views.
    span_s, samples, speed = position_span_samples(inputs["time"], position_info)
    time = inputs["time"][samples]
    ripple_band = inputs["ripple_band"][samples]
    raw_referenced = inputs["raw_referenced"][samples]
    electrode_ids = inputs["electrode_ids"]
    reference_ids = inputs["reference_ids"]
    electrode_group_names = inputs["electrode_group_names"]
    sampling_frequency = inputs["sampling_frequency"]
    unobserved = interval_mask(time, artifact_mask)

    try:
        selection = detection_channels(
            ripple_band, speed, unobserved, sampling_frequency, electrode_group_names
        )
    except TetrodeSelectionError as error:
        failed: dict[str, Any] = {
            "status": "failed",
            "reason": f"Rule R-T failed the epoch closed: {error}",
            "band_check": band_check,
        }
        if error.selection is not None:  # None: the rule could not start
            failed["tetrode_selection"] = error.selection.record(
                electrode_ids, electrode_group_names, reference_ids
            )
        return failed, {}
    tetrode_selection = selection.record(
        electrode_ids, electrode_group_names, reference_ids
    )
    channels = selection.keep
    if not channels.all():  # a copy, made only when a channel is left out
        ripple_band = ripple_band[:, channels]
        raw_referenced = raw_referenced[:, channels]
        electrode_ids = electrode_ids[channels]
        # each kept electrode with its own reference; no reference is dropped
        reference_ids = reference_ids[channels]
        electrode_group_names = electrode_group_names[channels]

    zugaro_channel, zugaro_lfp, channel_error = choose_zugaro_channel(
        raw_referenced, time, sampling_frequency, electrode_ids
    )
    results = run_swr_detectors(
        time, ripple_band, zugaro_lfp, speed, sampling_frequency, unobserved=unobserved
    )
    if channel_error is not None:
        # Zugaro was given an unobserved channel, which it refuses; its entry
        # is the error that left it without a filtered channel instead
        results["zugaro"] = channel_error
    zugaro_events = results["zugaro"]
    # read at once: pandas attrs do not reliably survive a copy or a concat
    zugaro_dropped = (
        int(zugaro_events.attrs["n_dropped_over_maximum_duration"])
        if isinstance(zugaro_events, pd.DataFrame)
        else None
    )
    results, n_dropped = filter_detected_events(results, artifact_mask)
    succeeded = [
        name for name, events in results.items() if isinstance(events, pd.DataFrame)
    ]
    try:
        yu = yu_diagnostics(
            time, ripple_band, speed, sampling_frequency, unobserved=unobserved
        )
    except ValueError as error:  # where Yu itself cannot estimate its threshold
        yu = {"error": repr(error)}

    record = {
        "status": (
            "ok"
            if len(succeeded) == len(results)
            else "partial"
            if succeeded
            else "failed"
        ),
        "detectors": {
            name: "ok" if name in succeeded else repr(events)
            for name, events in results.items()
        },
        "nwb_file_name": nwb_file_name,
        "epoch_name": epoch_name,
        "produced_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": provenance_record(repository_root())
        | {"numpy_version": np.__version__, "scipy_version": scipy.__version__},
        "electrode_ids": electrode_ids,
        "reference_ids": reference_ids,
        "tetrode_selection": tetrode_selection,
        "zugaro_channel": zugaro_channel,
        "band_check": band_check,
        # the scalars; the histogram arrays go to the epoch's Yu sidecar
        "yu_diagnostics": {
            name: value for name, value in yu.items() if not isinstance(value, list)
        },
        "sampling": {
            "nominal": sampling_frequency,
            "measured": measured_rate(time, ripple_band),
        },
        "lfp_filter_name": inputs["lfp_filter_name"],
        "lfp_units": inputs["lfp_units"],
        "lfp_conversion": inputs["lfp_conversion"],
        "position_span_s": span_s,
        "n_events": {
            name: len(events) if isinstance(events, pd.DataFrame) else None
            for name, events in results.items()
        },
        "zugaro_dropped_over_150ms": zugaro_dropped,
        "artifacts": {
            "run_id": None if artifact_dir is None else artifact_dir.name,
            "n_intervals": len(artifact_mask),
            # the masked time within the LFP rows read
            "masked_s": masked_seconds(artifact_mask.clip(time[0], time[-1])),
            "n_dropped": n_dropped,
        },
        # the distinct electrode groups (tetrodes) of the detecting electrodes;
        # their anatomy is not checked here, hence "unknown" below
        "n_detecting_tetrodes": int(np.unique(electrode_group_names).size),
        "meets_published_tetrode_criterion": "unknown",
        "input_sha256": {
            "time": array_sha256(time),
            "ripple_band": array_sha256(ripple_band),
            "raw_referenced": array_sha256(raw_referenced),
        },
    }
    if not succeeded:
        record["reason"] = "Every detector failed; see detectors."
        return record, {}

    return record, {
        "position_time": position_time,
        "head_speed": head_speed,
        "span_s": span_s,
        "time": time,
        "ripple_band": ripple_band,
        "zugaro_lfp": zugaro_lfp,
        "unobserved": unobserved,
        "channels": channels,
        "results": results,
        "succeeded": succeeded,
        "yu": yu,
    }
