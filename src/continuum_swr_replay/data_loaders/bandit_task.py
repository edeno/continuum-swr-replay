"""Main data loading orchestrator for the spatial bandit task.

This module provides the primary `load_data()` function that orchestrates
loading all data types for a given session and epoch: position tracking,
neural spikes, LFP signals, task events, and computed task variables.

Functions
---------
load_data
    Load all data for a session and epoch (main entry point).

Notes
-----
This is the recommended way to load data for analysis. It coordinates
all submodules (position, spikes, lfp, events, trials, task_variables)
and ensures temporal alignment across all data types.

Time-indexed data is restricted to the time range of the position samples,
and all time-indexed data uses seconds as the time unit. The hardware events
(pokes, pumps, lights), and the well visits and trials made from them, are read
over the lab's interval ``"<epoch> noPrePostTrialTimes"``, which can start
before the first complete position sample; without that interval, over the
position range.

See Also
--------
get_epoch_info : Get list of all available sessions and epochs
get_training_timepoints : Select time points for decoder training

"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ..data_types import (
        DIOEventData,
        PositionInfoDict,
        RippleData,
        SessionData,
        SpikeDataDict,
        ThetaData,
    )

from .events import load_dios
from .lfp import (
    filter_ripple_lfp_time,
    get_multiunit,
    get_ripple,
    get_theta,
    ripple_band_electrode_ids,
    with_ripple_power,
)
from .position import get_epoch_position_info
from .spikes import filter_spike_times, get_electrode_group_info, get_spike_data
from .task_variables import make_task_variables
from .trials import (
    make_port_experiences_df,
    make_trials_df_from_well_visits,
    make_well_visits_df,
)


def _process_spike_data(
    spike_data: SpikeDataDict,
    position_index: pd.Index,
    should_load: Callable[[str], bool],
    result: dict[str, Any],
) -> None:
    """Process raw spike data and add to result dict.

    Filters spike times to position bounds and adds requested keys to result.
    """
    from ..data_types import SessionDataKeys

    spike_data["spike_times"], spike_data["spike_waveform_features"] = (
        filter_spike_times(
            spike_data["spike_times"],
            spike_data["spike_waveform_features"],
            position_index,
        )
    )
    if should_load(SessionDataKeys.SPIKE_TIMES):
        result["spike_times"] = spike_data["spike_times"]
    if should_load(SessionDataKeys.SPIKE_WAVEFORM_FEATURES):
        result["spike_waveform_features"] = spike_data["spike_waveform_features"]


def _process_ripple_data(
    ripple_data: RippleData,
    position_index: pd.Index,
    should_load: Callable[[str], bool],
    result: dict[str, Any],
    *,
    ripple_power: Mapping[str, Any] | None = None,
    band_electrode_ids: NDArray[np.int64] | None = None,
) -> None:
    """Process raw ripple data and add to result dict.

    With `ripple_power` (``swr_source.ripple_power_inputs``), both consensus
    traces are the SWR source's covariate on the band within the position
    span (``lfp.with_ripple_power``); without it, Spyglass's.
    """
    filtered_ripple = filter_ripple_lfp_time(ripple_data, position_index)
    if ripple_power is not None:
        if band_electrode_ids is None:
            raise ValueError("ripple_power needs the band's electrode ids")
        filtered_ripple = with_ripple_power(
            filtered_ripple,
            ripple_power,
            band_electrode_ids=band_electrode_ids,
            position_span_s=(float(position_index[0]), float(position_index[-1])),
        )
    for key, value in filtered_ripple.items():
        if should_load(key):
            result[key] = value


def _process_theta_data(
    theta_data: ThetaData,
    should_load: Callable[[str], bool],
    result: dict[str, Any],
) -> None:
    """Process theta data and add requested keys to result dict."""
    for key, value in theta_data.items():
        if should_load(key):
            result[key] = value


def _process_multiunit_data(
    spike_times: dict[str, Any],
    position_info: pd.DataFrame,
    should_load: Callable[[str], bool],
    result: dict[str, Any],
    artifact_intervals: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Process multiunit data and add requested keys to result dict.

    ``artifact_intervals`` (by brain area) are masked as ``get_multiunit``
    masks them.
    """
    from ..data_types import SessionDataKeys

    if not any(
        should_load(key)
        for key in [
            SessionDataKeys.HSE_TIMES,
            SessionDataKeys.MULTIUNIT_FIRING_RATE,
            SessionDataKeys.MULTIUNIT_RATE_ZSCORE,
        ]
    ):
        return

    multiunit_data = get_multiunit(
        spike_times, position_info, artifact_intervals=artifact_intervals
    )
    for key, value in multiunit_data.items():
        if should_load(key):
            result[key] = value


def _process_behavioral_data(
    dio_events: DIOEventData,
    position_data: PositionInfoDict,
    should_load: Callable[[str], bool],
    result: dict[str, Any],
) -> None:
    """Process DIO events and compute behavioral data (well visits, trials, task variables)."""
    from ..data_types import SessionDataKeys

    # Add DIO events to result if requested
    for key, value in dio_events.items():
        if should_load(key):
            result[key] = value

    # Sequential: well visits, trials, task variables (depend on each other)
    if not (
        should_load(SessionDataKeys.WELL_VISITS)
        or should_load(SessionDataKeys.TRIALS)
        or should_load(SessionDataKeys.PORT_EXPERIENCES)
        or should_load(SessionDataKeys.TASK_VARIABLES)
    ):
        return

    well_visits = make_well_visits_df(
        dio_events["beam_breaks"], dio_events["pump_events"]
    )

    if should_load(SessionDataKeys.WELL_VISITS):
        result["well_visits"] = well_visits

    if (
        should_load(SessionDataKeys.TRIALS)
        or should_load(SessionDataKeys.PORT_EXPERIENCES)
        or should_load(SessionDataKeys.TASK_VARIABLES)
    ):
        trials_df = make_trials_df_from_well_visits(well_visits)

        if should_load(SessionDataKeys.TRIALS):
            result["trials"] = trials_df

        if should_load(SessionDataKeys.PORT_EXPERIENCES):
            result["port_experiences"] = make_port_experiences_df(
                well_visits, trials_df
            )

        if should_load(SessionDataKeys.TASK_VARIABLES):
            task_variables_df = make_task_variables(
                position_info=position_data["position_info"],
                trials_df=trials_df,
                track_graph=position_data["track_graph"],
            )
            result["task_variables"] = task_variables_df


def load_data(
    nwb_file_name: str,
    epoch_name: str,
    ripple_detector_name: str = "Kay",
    include: frozenset[str] | None = None,
    mua_artifact_intervals: Mapping[str, pd.DataFrame] | None = None,
    ripple_power: Mapping[str, Any] | None = None,
) -> SessionData:
    """Load data for a given session and epoch with selective loading.

    This is the main entry point for loading data. It orchestrates loading
    of position, spikes, LFP, task events, and computes derived task variables.

    Selective loading allows you to load only the data needed for specific
    analyses, improving performance and reducing memory usage.

    Parameters
    ----------
    nwb_file_name : str
        NWB file name (e.g., "chimi20200212_.nwb")
    epoch_name : str
        Epoch name (e.g., "02_r1")
    ripple_detector_name : str, optional
        Ripple detector name (currently only "Kay" is supported)
    include : frozenset[str] | None, optional
        Set of SessionDataKeys to load. If None (default), loads all data.
        Use DataLoadingPreset for common configurations or create custom sets.
        Position data (position_info, track_graph) is always loaded: the
        time-indexed data are cut to the span of its samples. The hardware
        events, well visits and trials are read over the lab's interval
        ``"<epoch> noPrePostTrialTimes"`` instead (its span when the database
        has none), so they can begin before the first position sample
    mua_artifact_intervals : Mapping[str, pd.DataFrame], optional
        By brain area, closed ``[start_time, end_time]`` intervals (seconds)
        that multiunit (HSE) detection treats as artifact: left out of its
        normalization, and any HSE overlapping one dropped
        (``lfp.get_multiunit_hse``). The HPC decoders pass the artifact mask
        for HPC; by default nothing is masked.
    ripple_power : Mapping, optional
        The SWR source's ripple-power inputs (``swr_source.ripple_power_inputs``:
        the inventory's band and kept tetrodes, its sampling rate and the
        artifact mask). Given, ``ripple_consensus_trace`` and
        ``zscored_ripple_consensus_trace`` are the Kay detector's consensus over
        the kept tetrodes, z-scored with the mask left out and NaN inside it
        (``lfp.with_ripple_power``); by default they are Spyglass's, over every
        CA1 tetrode and all time. The HPC decoders pass it.

    Returns
    -------
    SessionData
        TypedDict containing all loaded and computed data. Includes:
        - Position data: position_info, track_graph, linearization info
        - Neural data: spike_times, spike_waveform_features
        - LFP data: ripple and theta band signals and metrics
        - Multiunit activity: hse_times, multiunit_firing_rate, multiunit_rate_zscore
        - Task events: beam_breaks, pump_events, light_events
        - Behavioral data: well_visits, trials, task_variables
        - Metadata: electrode_group_info

        See `continuum_swr_replay.data_types.SessionData` for
        complete field documentation.

    See Also
    --------
    get_epoch_info : Get list of all available sessions
    get_training_timepoints : Select time points for decoder training
    get_epoch_position_info : Position loading (called internally)
    get_spike_data : Spike loading (called internally)

    Examples
    --------
    Load all data (backward compatible):

    >>> data = load_data("chimi20200212_.nwb", "02_r1")
    >>> data.keys()
    dict_keys(['position_info', 'track_graph', 'spike_times', ...])

    Load minimal data for basic decoding:

    >>> from continuum_swr_replay.data_types import DataLoadingPreset
    >>> data = load_data("chimi20200212_.nwb", "02_r1",
    ...                  include=DataLoadingPreset.MINIMAL)
    >>> data.keys()
    dict_keys(['position_info', 'track_graph', 'linear_edge_order',
               'linear_edge_spacing', 'spike_times', 'spike_waveform_features'])

    Load custom subset of data:

    >>> from continuum_swr_replay.data_types import SessionDataKeys
    >>> data = load_data(
    ...     "chimi20200212_.nwb", "02_r1",
    ...     include={SessionDataKeys.POSITION_INFO, SessionDataKeys.SPIKE_TIMES, SessionDataKeys.RIPPLE_TIMES, SessionDataKeys.TRIALS}
    ... )

    Extend a preset with additional keys:

    >>> custom = DataLoadingPreset.NEURAL | {SessionDataKeys.TRIALS, SessionDataKeys.TASK_VARIABLES}
    >>> data = load_data("chimi20200212_.nwb", "02_r1", include=custom)

    Access position data:

    >>> pos = data['position_info']
    >>> pos[['head_position_x', 'head_position_y', 'linear_position']].head()
       head_position_x  head_position_y  linear_position
    0     125.3              85.7            42.5
    1     126.1              86.2            43.8
    ...

    Check which brain areas have spike data:

    >>> list(data['spike_times'].keys())
    ['HPC', 'mPFC']  # OFC not recorded in this session

    Access hippocampal spike data:

    >>> hpc_spikes = data['spike_times']['HPC']
    >>> print(f"Number of tetrodes: {len(hpc_spikes)}")
    Number of tetrodes: 8
    >>> print(f"Total spikes: {sum(len(st) for st in hpc_spikes)}")
    Total spikes: 45231

    Get trial information:

    >>> trials = data['trials']
    >>> trials[['movement_start_time', 'end_time', 'is_reward', 'from_well', 'to_well']].head(3)
       movement_start_time  end_time  is_reward  from_well  to_well
    0   1234.5     1240.2    True       0          3
    1   1241.0     1247.8    False      3          1
    2   1249.3     1256.1    True       1          4

    Access task variables:

    >>> task_vars = data['task_variables']
    >>> task_vars[['trial_number', 'path_progress', 'dist_to_goal']].head()
       trial_number  path_progress  dist_to_goal
    0     1           0.00           85.3
    1     1           0.12           72.1
    2     1           0.25           58.7
    ...

    Get ripple times:

    >>> ripples = data['ripple_times']
    >>> print(f"Number of ripples: {len(ripples)}")
    Number of ripples: 342
    >>> ripples[['start_time', 'end_time', 'duration']].head(3)
       start_time  end_time  duration
    0   1235.123   1235.248   0.125
    1   1237.891   1238.012   0.121
    2   1242.456   1242.598   0.142

    """
    from ..data_types import SessionDataKeys

    # Helper to check if we should load this key
    def should_load(key: str) -> bool:
        return include is None or key in include

    # Always load position data (required for time bounds)
    position_data = get_epoch_position_info(nwb_file_name, epoch_name)

    # Initialize result with position data (always included)
    result: dict = {
        "position_info": position_data["position_info"],
        "track_graph": position_data["track_graph"],
        "linear_edge_order": position_data["linear_edge_order"],
        "linear_edge_spacing": position_data["linear_edge_spacing"],
    }

    # Load and process spike data. Multiunit-derived outputs (HSE_TIMES,
    # MULTIUNIT_FIRING_RATE, MULTIUNIT_RATE_ZSCORE) depend on spike_times,
    # so load spike_data internally when any of them is requested even if
    # the caller did not include SPIKE_TIMES itself.
    spike_times_for_multiunit: dict[str, Any] | None = None
    multiunit_keys = (
        SessionDataKeys.HSE_TIMES,
        SessionDataKeys.MULTIUNIT_FIRING_RATE,
        SessionDataKeys.MULTIUNIT_RATE_ZSCORE,
    )
    if (
        should_load(SessionDataKeys.SPIKE_TIMES)
        or should_load(SessionDataKeys.SPIKE_WAVEFORM_FEATURES)
        or any(should_load(key) for key in multiunit_keys)
    ):
        spike_data = get_spike_data(nwb_file_name)
        _process_spike_data(
            spike_data, position_data["position_info"].index, should_load, result
        )
        spike_times_for_multiunit = spike_data["spike_times"]

    # Load and process ripple data
    if any(
        should_load(key)
        for key in [
            SessionDataKeys.RIPPLE_TIMES,
            SessionDataKeys.RIPPLE_FILTERED_LFPS,
            SessionDataKeys.RIPPLE_LFPS,
            SessionDataKeys.RIPPLE_CONSENSUS_TRACE,
            SessionDataKeys.ZSCORED_RIPPLE_CONSENSUS_TRACE,
        ]
    ):
        ripple_data = get_ripple(nwb_file_name, epoch_name, ripple_detector_name)
        _process_ripple_data(
            ripple_data,
            position_data["position_info"].index,
            should_load,
            result,
            ripple_power=ripple_power,
            band_electrode_ids=(
                None
                if ripple_power is None
                else ripple_band_electrode_ids(nwb_file_name, epoch_name)
            ),
        )

    # Load and process theta data
    if any(
        should_load(key)
        for key in [
            SessionDataKeys.THETA_FILTERED_LFP,
            SessionDataKeys.THETA_PHASE,
            SessionDataKeys.THETA_POWER,
        ]
    ):
        theta_data = get_theta(nwb_file_name, epoch_name)
        _process_theta_data(theta_data, should_load, result)

    # Load and process DIO events and behavioral data
    if any(
        should_load(key)
        for key in [
            SessionDataKeys.BEAM_BREAKS,
            SessionDataKeys.PUMP_EVENTS,
            SessionDataKeys.LIGHT_EVENTS,
            SessionDataKeys.WELL_VISITS,
            SessionDataKeys.TRIALS,
            SessionDataKeys.PORT_EXPERIENCES,
            SessionDataKeys.TASK_VARIABLES,
        ]
    ):
        # The hardware events are read over the lab's whole interval, so a visit
        # that starts before the first complete position sample keeps its first
        # poke, its reward and its place in the visit order. Without that
        # interval, over the span of the position samples.
        dio_time_range = position_data["no_pre_post_trial_interval"]
        if dio_time_range is None:
            dio_time_range = tuple(
                position_data["position_info"].index.to_numpy()[[0, -1]]
            )
        dio_events = load_dios(nwb_file_name, dio_time_range)
        _process_behavioral_data(dio_events, position_data, should_load, result)

    # Process multiunit data (depends on spike_times being loaded internally)
    if spike_times_for_multiunit is not None:
        _process_multiunit_data(
            spike_times_for_multiunit,
            position_data["position_info"],
            should_load,
            result,
            artifact_intervals=mua_artifact_intervals,
        )

    # Load electrode group info
    if should_load(SessionDataKeys.ELECTRODE_GROUP_INFO):
        result["electrode_group_info"] = get_electrode_group_info(nwb_file_name)

    # Return result dict - type checkers will validate it matches SessionData
    # The dict is built dynamically based on the include parameter
    return result  # type: ignore[return-value]
