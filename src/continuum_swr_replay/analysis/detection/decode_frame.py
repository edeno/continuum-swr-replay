"""An epoch's decode frame, as a decode makes it.

A decode's ``data_over_time`` frame is made from the decode's results, the
epoch's loaded data and its environment by the NonLocal 4-state detector's
runner (``RUNNER``, a ``decoding.fit.DecodeRunner``: its detector classes and
arguments, its config, its aggregation ``nonlocal_events.get_data_over_time``
and its saved-decode reader), from the data a decode reads
(:func:`load_epoch_data`), by :func:`organize_results`. The decode driver
(``scripts/decoding/run_decoding_bandit.py``) and the frame remake
(``frame_remake``) make it the same way.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from non_local_detector.environment import Environment

from continuum_swr_replay.analysis.detection.nonlocal_events import (
    get_data_over_time,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    with_swr_source,
)
from continuum_swr_replay.analysis.event_definition.decode_masks import (
    hpc_artifact_intervals,
    hpc_ripple_power_inputs,
)
from continuum_swr_replay.data_loaders import load_data
from continuum_swr_replay.data_types import SessionData
from continuum_swr_replay.decoding.config import (
    NonLocalDecodingConfig,
    nonlocal_detector_classes,
)
from continuum_swr_replay.decoding.fit import DecodeRunner
from continuum_swr_replay.decoding.results import load_results
from continuum_swr_replay.decoding.transitions import nonlocal_detector_kwargs
from continuum_swr_replay.tables.versions import EVENT_RULES_ATTR, EVENT_RULES_VERSION


def organize_results(
    runner: DecodeRunner,
    data: SessionData,
    results: xr.Dataset,
    env: Environment,
    nwb_file_name: str,
    epoch_name: str,
    brain_area: str,
    non_local_threshold: float | None = None,
) -> tuple[pd.DataFrame, xr.DataArray]:
    """Organize decoding results and compute derived measures.

    ``runner.aggregate`` gets ``non_local_threshold`` unless it is None.

    For HPC, ``data_over_time`` is then read through the SWR source
    (``analyzed_time.with_swr_source``): ``SWR_event`` holds the configured Kay
    inventory's labels and ``swr_observed`` its coverage, and the stored
    ripples' labels and counts are gone.
    """
    time_diffs = np.diff(results.time.values)
    if len(time_diffs) == 0:
        raise ValueError(
            "Time array must have at least 2 elements to compute sampling frequency"
        )
    if np.any(time_diffs <= 0):
        n_bad = np.sum(time_diffs <= 0)
        bad_indices = np.where(time_diffs <= 0)[0][:5]
        bad_values = time_diffs[bad_indices]
        raise ValueError(
            f"Time array must be strictly increasing with positive differences. "
            f"Found {n_bad}/{len(time_diffs)} non-positive differences. "
            f"First problematic indices: {bad_indices.tolist()}, values: {bad_values.tolist()}"
        )

    median_dt = np.median(time_diffs)
    if median_dt <= 1e-10:
        raise ValueError(
            f"Median time difference too small ({median_dt}), cannot compute sampling frequency"
        )

    sampling_frequency = 1 / median_dt
    threshold = (
        {}
        if non_local_threshold is None
        else {"non_local_threshold": non_local_threshold}
    )
    data_over_time, posterior = runner.aggregate(
        data,
        results,
        env,
        nwb_file_name,
        epoch_name,
        brain_area,
        sampling_frequency=sampling_frequency,
        **threshold,
    )
    # the rules its non-local and MUA labels were made by; the read refuses
    # a frame with another stamp
    data_over_time.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    if brain_area == "HPC":
        # SWR_event from the SWR source, so the decode's provenance is the
        # analyses' source: the stored ripples' labels and counts are replaced.
        # The decode keeps every event it decoded; the analyses' read drops
        # the ones the artifact mask reaches, each with its reason. Its labels
        # are checked against the threshold they were made at.
        data_over_time = with_swr_source(
            data_over_time, drop_masked_events=False, **threshold
        )

    return data_over_time, posterior


def load_epoch_data(
    logger: logging.Logger,
    nwb_file_name: str,
    epoch_name: str,
    ripple_detector_name: str,
    brain_area: str,
) -> tuple[Any, SessionData]:
    """An epoch's artifact mask (None unless HPC) and its ``load_data``, as a
    decode reads them: the same for a fresh decode, a resume and a frame remake
    (``frame_remake.remake_epoch_frame``).

    An HPC epoch fails closed, before anything is loaded, unless the SWR source
    names both its Kay inventory and its artifact run
    (``hpc_artifact_intervals``); its mask then masks MUA detection, and
    ``SWR_zscore`` is the inventory's Kay consensus over R-T's tetrodes.
    """
    artifact_mask = None
    if brain_area == "HPC":
        # fail closed, before anything is loaded: an HPC decode's masks and
        # SWR labels need the SWR source's inventory and artifact runs
        artifact_mask = hpc_artifact_intervals(nwb_file_name, epoch_name)
    logger.info("Loading data...")
    data = load_data(
        nwb_file_name,
        epoch_name,
        ripple_detector_name=ripple_detector_name,
        mua_artifact_intervals=(
            None if artifact_mask is None else {"HPC": artifact_mask}
        ),
        # SWR_zscore: the inventory's Kay consensus, R-T's tetrodes, the
        # mask out of its normalization and NaN inside it
        ripple_power=(
            None
            if artifact_mask is None
            else hpc_ripple_power_inputs(nwb_file_name, epoch_name)
        ),
    )
    return artifact_mask, data


RUNNER = DecodeRunner(
    detector_classes=nonlocal_detector_classes(),
    config_class=NonLocalDecodingConfig,
    detector_kwargs=nonlocal_detector_kwargs,
    aggregate=get_data_over_time,
    load_saved=load_results,
    file_suffix="",
    # Persist the per-timebin log-likelihood: the spike-evidence reality
    # analysis reads it.
    hpc_log_likelihood=True,
    start_banner=" START ",
    decoding_label="Decoding",
)
"""The NonLocal 4-state detector's decode
(``decode_epoch`` of ``scripts/decoding/run_decoding_bandit.py``)."""
