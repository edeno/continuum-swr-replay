"""One epoch's Carey detection, on the SWR source run's inputs.

``detect_carey_epoch`` is the Carey runner's epoch
(``scripts/detection/run_carey_detection.py``, whose docstring lists the steps)
up to its outputs: the band cut to the position span and checked against the
SWR source run (its electrodes and its input hashes), the one ripple channel
the Zugaro rule chooses (``choose_carey_channel``, required to equal the SWR
run's Zugaro channel) filtered from its raw LFP (``carey_ripple_signal``), the
raw theta channel (``fetch_theta``), the artifact mask, the decode's marks
checked against its encoding model, the samples outside the decode span made
unobserved, ``run_carey_detector`` with its theta gate, the epoch's record, and
the observed stretches (``observed_stretches.stretch_table``). The runner
stamps and writes the tables.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.detection.detection_inputs import (
    marks_sha256,
    position_span_samples,
)
from continuum_swr_replay.analysis.detection.observed_stretches import stretch_table
from continuum_swr_replay.analysis.detection.swr_detectors import (
    carey_channel_column,
    carey_observed_stretches,
    carey_ripple_signal,
    choose_carey_channel,
    run_carey_detector,
    tetrode_spike_counts,
)
from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_definition.artifact_intervals import (
    epoch_artifact_intervals,
)
from continuum_swr_replay.decoding.encoding_model import check_marks_match_encoding
from continuum_swr_replay.intervals import (
    interval_mask,
    masked_seconds,
)
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.io import array_sha256
from continuum_swr_replay.runs.provenance import provenance_record

__all__ = ["detect_carey_epoch"]


def detect_carey_epoch(
    nwb_file_name: str,
    epoch_name: str,
    *,
    artifact_dir: Path | None,
    fetch_inputs: Callable,
    fetch_position: Callable,
    fetch_swr_inputs: Callable,
    fetch_marks: Callable,
    fetch_theta: Callable,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """One epoch's record, and its tables (none for a failed epoch).

    ``run_epoch`` of ``scripts/detection/run_carey_detection.py`` documents the
    fetchers and ``artifact_dir``.

    Returns
    -------
    record : dict
        ``status`` ``"ok"``, or ``"failed"`` with a ``reason`` (inputs other
        than the SWR run's) or the detector's ``error``.
    tables : dict
        ``events`` (the detector's event table) and ``observed`` (its observed
        stretches, scope ``"carey"``); empty for a failed epoch.
    """
    identifier = swr_source.swr_epoch_id(nwb_file_name, epoch_name)
    inputs = fetch_inputs(nwb_file_name, epoch_name)
    position_info = fetch_position(nwb_file_name, epoch_name)["position_info"]
    # the band's timestamps ascend, so the span is one slice, as the SWR
    # runner cuts it
    span_s, samples, speed = position_span_samples(inputs["time"], position_info)
    time = inputs["time"][samples]
    ripple_band = inputs["ripple_band"][samples]

    swr_run = fetch_swr_inputs(identifier)
    swr_run_id = pinned_runs.SWR_INVENTORY_RUN
    electrode_ids = np.asarray(inputs["electrode_ids"], dtype=np.int64)
    kept_ids = np.asarray(swr_run["kept_electrode_ids"], dtype=np.int64)
    kept = np.isin(electrode_ids, kept_ids)
    if not np.array_equal(electrode_ids, swr_run["band_electrode_ids"]) or (
        kept.sum() != kept_ids.size
    ):
        reason = (
            f"The band holds electrodes {electrode_ids.tolist()}, not the band "
            f"{list(swr_run['band_electrode_ids'])} SWR run {swr_run_id} read with "
            f"its kept tetrodes {kept_ids.tolist()}."
        )
        return {"status": "failed", "reason": reason}, {}
    if not kept.all():  # a copy, made only when a tetrode is left out
        ripple_band = ripple_band[:, kept]
    # the kept electrodes' referenced raw LFP, in the band's column order
    raw_kept = inputs["raw_referenced"][samples][:, kept]
    input_sha256 = {
        "time": array_sha256(time),
        "ripple_band": array_sha256(ripple_band),
        "raw_referenced": array_sha256(raw_kept),
    }
    for name, sha in input_sha256.items():
        recorded = swr_run["input_sha256"][name]
        if sha != recorded:
            reason = (
                f"The {name} hash {sha[:12]} is not the {recorded[:12]} SWR run "
                f"{swr_run_id} recorded: these are not the inputs it chose its "
                "tetrodes on."
            )
            return {
                "status": "failed",
                "reason": reason,
                "input_sha256": input_sha256,
                "swr_input_sha256": dict(swr_run["input_sha256"]),
            }, {}
    sampling_frequency = float(inputs["sampling_frequency"])
    kept_in_order = electrode_ids[kept]
    channel_id = choose_carey_channel(raw_kept, time, sampling_frequency, kept_in_order)
    swr_choice = swr_run["zugaro_channel_id"]
    if swr_choice is None or channel_id != int(swr_choice):
        reason = (
            f"The Zugaro rule chooses electrode {channel_id} on these inputs, but SWR "
            f"run {swr_run_id} recorded {swr_choice} for Zugaro: the run and the "
            "rule disagree."
        )
        return {"status": "failed", "reason": reason}, {}
    raw_channel = carey_channel_column(raw_kept, kept_in_order, channel_id)
    ripple_channel = carey_ripple_signal(raw_channel, time, sampling_frequency)
    theta = fetch_theta(nwb_file_name, epoch_name, time)
    theta_lfp = np.asarray(theta["theta_lfp"], dtype=np.float64)

    artifact_mask = epoch_artifact_intervals(artifact_dir, identifier)
    unobserved = interval_mask(time, artifact_mask)

    marks = fetch_marks(identifier)
    spike_times = marks["spike_times"]
    spike_waveform_features = marks["spike_waveform_features"]
    check_marks_match_encoding(
        marks["encoding_model"], spike_times, spike_waveform_features
    )
    # The marks were loaded over the decode span only: outside it a zero count
    # means no spike was loaded, not that none fired. Those samples join the
    # mask; half a step at each edge keeps float rounding off an edge sample.
    decode_lo, decode_hi = marks["record"]["decode_span_s"]
    half_step = 0.5 / sampling_frequency
    outside_decode = (time < decode_lo - half_step) | (time > decode_hi + half_step)
    unobserved = unobserved | outside_decode
    spike_counts = tetrode_spike_counts(spike_times, time)
    events = run_carey_detector(
        time,
        ripple_channel,
        spike_counts,
        speed,
        sampling_frequency,
        unobserved=unobserved,
        theta_lfp=theta_lfp,
    )

    record: dict[str, Any] = {
        "status": "ok",
        "nwb_file_name": nwb_file_name,
        "epoch_name": epoch_name,
        "produced_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": provenance_record(repository_root())
        | {"numpy_version": np.__version__, "scipy_version": scipy.__version__},
        "electrode_ids": electrode_ids[kept],
        "n_multiunit_tetrodes": len(spike_times),
        "sampling_frequency": sampling_frequency,
        "position_span_s": span_s,
        "decode_span_s": [decode_lo, decode_hi],
        # the LFP samples outside the decode span, as samples / nominal rate
        "seconds_outside_decode_span": int(np.count_nonzero(outside_decode))
        / sampling_frequency,
        "input_sha256": input_sha256,
        "ripple_channel": {
            "electrode_id": int(channel_id),
            "swr_run_zugaro_channel": int(swr_choice),
            "raw_sha256": array_sha256(raw_channel),
            "n_unobserved_after_filter": int(
                np.count_nonzero(~np.isfinite(ripple_channel))
            ),
        },
        "theta": {
            name: theta[name]
            for name in ("electrode_id", "reference_id", "lfp_merge_id")
        }
        | {
            "band_filter_name": theta["band_filter_name"],
            "sha256": array_sha256(theta_lfp),
            "n_nonfinite": int(np.count_nonzero(~np.isfinite(theta_lfp))),
        },
        "marks": marks["record"]
        | {"sha256": marks_sha256(spike_times, spike_waveform_features)},
        "artifacts": {
            "run_id": None if artifact_dir is None else artifact_dir.name,
            "n_intervals": len(artifact_mask),
            # the masked time within the LFP rows read
            "masked_s": masked_seconds(artifact_mask.clip(time[0], time[-1])),
        },
    }
    if isinstance(events, Exception):
        record["status"] = "failed"
        record["error"] = repr(events)
        return record, {}
    record["n_events"] = len(events)
    record["n_dropped_overlapping_unobserved"] = int(
        events.attrs["n_dropped_overlapping_unobserved"]
    )

    observed = stretch_table(
        time,
        {
            "carey": carey_observed_stretches(
                time, ripple_channel, spike_counts, theta_lfp, unobserved
            )
        },
    )
    return record, {"events": events, "observed": observed}
