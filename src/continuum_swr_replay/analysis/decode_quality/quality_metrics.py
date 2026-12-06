"""Quality metrics for hippocampal decoding analysis.

This module provides functions for evaluating the quality of clusterless
hippocampal decoding results. Metrics assess whether the decoder accurately
tracks the animal's position during local states, whether non-local events
occur in biologically expected contexts (SWR, theta sequences), and whether
state classifications are internally consistent.

All functions operate on the ``data_over_time`` DataFrame produced by
:func:`~continuum_swr_replay.analysis.detection.nonlocal_events.get_data_over_time`,
which is already saved as pickle files for all sessions, read through the SWR
source (``analyzed_time.read_dot_with_swr_source``, or ``load_data_over_time``).

Excluded time
-------------
Nothing in excluded time is analyzed. The read marks those bins with
``in_excluded_time``, and every ``compute_*`` function requires that column
(:func:`_analyzed_rows`). A point-wise statistic (an error, a mean, a
calibration bin, a correlation) leaves the excluded rows out. A function that
labels runs of bins (collapse episodes) keeps the rows and treats the excluded bins as a gap that breaks a run:
removing the rows would join the runs on either side.

Design Principles
-----------------
- **Graph-based distances**: Decoding error uses ``abs(ahead_behind_distance)``,
  which is computed via ``non_local_detector.analysis.get_ahead_behind_distance``
  using track-graph shortest paths.
- **Continuous metrics**: All functions return continuous values.

Main Functions
--------------
compute_local_decoding_error
    Decoding error (graph distance) during local state.
local_decoding_error_statistics
    That error, each animal's median over its sessions, the mean over animals.
compute_state_fraction_during_movement
    Fraction of movement time in each decoder state.
session_state_fractions
    Each session's state fractions, moving and immobile.
state_fraction_statistics
    Those fractions, each animal's mean over its sessions, the mean over animals.
session_decoder_quality
    Each session's Local-state error and state fractions, the stored inputs of
    the two statistics over sessions.
compute_non_local_event_context
    Classification of non-local events by neural context (SWR, theta, neither).
compute_calibration_curve
    Relationship between decoder confidence and error.
calibration_curve_statistics
    That relationship over sessions: median and interquartile range.
animal_distance_by_local_probability
    That relationship by animal: the mean over an animal's sessions, then over
    animals.

Examples
--------
>>> from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
...     compute_local_decoding_error,
... )
>>> from continuum_swr_replay.analysis.detection.nonlocal_events import (
...     load_data_over_time,
... )
>>> from continuum_swr_replay.paths import processed_data_dir
>>> # The analyzed epochs, with the SWR source's labels
>>> data = load_data_over_time(processed_data_dir())
>>> errors = compute_local_decoding_error(data)

"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import find_objects, label

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    analyzed_bins,
    immobile_analyzed_bins,
)
from continuum_swr_replay.analysis.shared_statistics import animal_session_values
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    SAMPLING_FREQUENCY,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS_DAY

logger = logging.getLogger(__name__)

_DEFAULT_GROUP_COLS = list(SESSION_COLUMNS_DAY)


def _analyzed_rows(data: pd.DataFrame) -> np.ndarray:
    """The rows outside excluded time: the one analyzed-time rule for a bin.

    Every ``compute_*`` function applies this at entry. A point-wise statistic
    keeps only these rows. A run-labeling function ANDs this into its run
    condition per session, so an excluded bin breaks a run instead of being
    removed.

    Parameters
    ----------
    data : pd.DataFrame
        A ``data_over_time`` frame read through the SWR source, which adds
        ``in_excluded_time`` (``analyzed_time.with_swr_source``).

    Returns
    -------
    np.ndarray of bool, shape (n_rows,)
        True where the row lies outside excluded time.

    Raises
    ------
    KeyError, TypeError
        As :func:`~.analyzed_time.analyzed_bins`, which this is: a missing or
        non-boolean column is refused.
    """
    return analyzed_bins(data)


def _run_slices(labeled: np.ndarray) -> list[slice]:
    """The slice of each run ``scipy.ndimage.label`` numbered, in label order.

    On a 1-D mask each label is one contiguous run, so label ``i`` is exactly
    the bins of the ``i - 1``-th slice.

    Parameters
    ----------
    labeled : np.ndarray of int, shape (n_time,)
        Labels from ``label`` with at least one run.

    Returns
    -------
    list of slice
        One slice per label ``1..n_runs``.
    """
    return [run for (run,) in find_objects(labeled)]


def _run_durations_sec(
    labeled: np.ndarray, times: np.ndarray, sampling_frequency: float
) -> np.ndarray:
    """Duration of each labeled run: last minus first bin time, plus one bin.

    Parameters
    ----------
    labeled : np.ndarray of int, shape (n_time,)
        Labels from ``label`` with at least one run.
    times : np.ndarray, shape (n_time,)
        Bin times in seconds.
    sampling_frequency : float
        Bins per second.

    Returns
    -------
    np.ndarray, shape (n_runs,)
        Duration in seconds, in label order.
    """
    runs = _run_slices(labeled)
    first = np.array([run.start for run in runs])
    last = np.array([run.stop - 1 for run in runs])
    return times[last] - times[first] + 1.0 / sampling_frequency


def compute_local_decoding_error(
    data: pd.DataFrame,
    local_prob_threshold: float = 0.5,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute decoding error during local state for each session.

    Filters timebins where ``Local_prob > local_prob_threshold`` and computes
    ``abs(ahead_behind_distance)`` (graph-based shortest-path distance between
    decoded and actual position).

    Parameters
    ----------
    data : pd.DataFrame
        ``data_over_time`` DataFrame with columns: ``Local_prob``,
        ``ahead_behind_distance``, ``animal``, ``day``, ``epoch``.
    local_prob_threshold : float, optional
        Minimum ``Local_prob`` to consider a timebin as local state.
    group_cols : list[str] | None, optional
        Session grouping columns, by default ``["animal", "day", "epoch"]``.

    Returns
    -------
    pd.DataFrame
        One row per session with columns: ``median_error_cm``,
        ``p90_error_cm``, ``mean_error_cm``, ``n_local_bins``.

    """
    if group_cols is None:
        group_cols = list(_DEFAULT_GROUP_COLS)

    local_mask = (data["Local_prob"] > local_prob_threshold) & _analyzed_rows(data)
    local_data = data.loc[local_mask].copy()
    local_data["error_cm"] = local_data["ahead_behind_distance"].abs()

    if local_data.empty:
        return pd.DataFrame(
            columns=group_cols
            + ["median_error_cm", "p90_error_cm", "mean_error_cm", "n_local_bins"]
        )

    return (
        local_data.groupby(group_cols, sort=False)["error_cm"]
        .agg(
            median_error_cm="median",
            p90_error_cm=lambda x: np.nanpercentile(x, 90),
            mean_error_cm="mean",
            n_local_bins="count",
        )
        .reset_index()
    )


def local_decoding_error_statistics(error_df: pd.DataFrame) -> dict[str, float]:
    """The typical Local-state decoding error, session -> animal -> mean over
    animals.

    Parameters
    ----------
    error_df : pd.DataFrame, shape (n_sessions, n_columns)
        :func:`compute_local_decoding_error`'s table, one row per session
        (epoch) with ``animal``, ``day``, ``epoch`` and ``median_error_cm``.

    Returns
    -------
    statistics : dict
        - ``n_sessions``: the sessions with a finite median error.
        - ``median_error_cm``: each session's median error, each animal's
          median over its sessions, then the mean over animals, in cm. A
          session without a finite error is not one of its animal's sessions.
    """
    rows = error_df.dropna(subset=["median_error_cm"])
    per_animal = animal_session_values(
        rows["median_error_cm"], rows["animal"], rows[["day", "epoch"]], "median"
    )
    return {"n_sessions": len(rows), "median_error_cm": float(per_animal.mean())}


def compute_state_fraction_during_movement(
    data: pd.DataFrame,
    speed_threshold: float = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    local_prob_threshold: float = 0.5,
    sampling_frequency: float = SAMPLING_FREQUENCY,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Fraction of movement time in each decoder state, plus collapse detection.

    During movement (``head_speed > speed_threshold``), computes the fraction
    of time the decoder spends in each state (Local, No-Spike, Non-Local
    Continuous, Non-Local Fragmented). Also detects episodes where the local
    state collapses (``Local_prob < local_prob_threshold``) during movement.

    Parameters
    ----------
    data : pd.DataFrame
        ``data_over_time`` DataFrame.
    speed_threshold : float, optional
        Minimum ``head_speed`` (cm/s) to consider the animal as moving.
    local_prob_threshold : float, optional
        Threshold below which local state is considered collapsed.
    sampling_frequency : float, optional
        Sampling rate in Hz.
    group_cols : list[str] | None, optional
        Session grouping columns.

    Returns
    -------
    pd.DataFrame
        One row per session with columns: ``local_fraction``,
        ``nospike_fraction``, ``nonlocal_continuous_fraction``,
        ``nonlocal_fragmented_fraction``, ``n_moving_bins``,
        ``max_collapse_duration_sec``, ``n_collapse_episodes``.

    """
    if group_cols is None:
        group_cols = list(_DEFAULT_GROUP_COLS)

    is_moving_full = (data["head_speed"] > speed_threshold) & _analyzed_rows(data)

    if not is_moving_full.any():
        return pd.DataFrame(
            columns=group_cols
            + [
                "local_fraction",
                "nospike_fraction",
                "nonlocal_continuous_fraction",
                "nonlocal_fragmented_fraction",
                "n_moving_bins",
                "max_collapse_duration_sec",
                "n_collapse_episodes",
            ]
        )

    def _session_stats(group: pd.DataFrame) -> pd.Series:
        # Moving bins outside excluded time: the means leave the excluded bins
        # out, and the collapse runs below treat them as gaps.
        analyzed = _analyzed_rows(group)
        is_moving = (group["head_speed"] > speed_threshold).to_numpy() & analyzed
        n_moving = int(is_moving.sum())
        moving_block = group.loc[is_moving]
        result = {
            "local_fraction": moving_block["Local_prob"].mean(),
            "nospike_fraction": moving_block["No-Spike_prob"].mean(),
            "nonlocal_continuous_fraction": moving_block[
                "Non-Local_Continuous_prob"
            ].mean(),
            "nonlocal_fragmented_fraction": moving_block[
                "Non-Local_Fragmented_prob"
            ].mean(),
            "n_moving_bins": n_moving,
        }

        # Label on the FULL timeline so immobile rows and excluded rows act
        # as gaps that break collapse runs. Filtering first and labeling on
        # the filtered frame would treat 5 cm/s | 0 cm/s | 5 cm/s as one
        # contiguous moving stretch and merge two 1-bin events into
        # one 3-second event.
        collapsed_and_moving = (
            group["Local_prob"] < local_prob_threshold
        ).to_numpy() & is_moving
        times = group.index.to_numpy()
        labeled, n_episodes = label(collapsed_and_moving)
        if n_episodes > 0:
            episode_durations = _run_durations_sec(labeled, times, sampling_frequency)
            result["max_collapse_duration_sec"] = float(episode_durations.max())
            result["n_collapse_episodes"] = n_episodes
        else:
            result["max_collapse_duration_sec"] = 0.0
            result["n_collapse_episodes"] = 0

        return pd.Series(result)

    return (
        data.groupby(group_cols, sort=False)
        .apply(
            _session_stats,
            include_groups=False,
        )
        .reset_index()
    )


def compute_non_local_event_context(
    data: pd.DataFrame,
    theta_power_threshold: float = 2.0,
    group_cols: list[str] | None = None,
    event_col: str = "non_local_event",
) -> pd.DataFrame:
    """Classify events by neural context (SWR, theta, neither).

    Each event is classified as:
    - **SWR-associated**: strict positive-duration overlap with a
      whole-event-speed-eligible sharp-wave ripple
    - **Theta-associated**: high theta power (no SWR overlap)
    - **Neither**: no SWR, low theta power

    For theta-associated events, computes circular statistics on theta phase
    to check whether activity clusters at specific theta phases.

    Parameters
    ----------
    data : pd.DataFrame
        ``data_over_time`` DataFrame, read through the SWR source, which holds
        its event labels to the whole-event speed rule and the Non-Local
        probability contract.
    theta_power_threshold : float, optional
        Z-score threshold for high theta power.
    group_cols : list[str] | None, optional
        Session grouping columns.
    event_col : str, optional
        Event label column, by default ``"non_local_event"``.

    Returns
    -------
    pd.DataFrame
        One row per session with columns: ``n_events``,
        ``frac_swr``, ``frac_theta``, ``frac_neither``, ``theta_mrl``,
        ``theta_mean_angle``.

    """
    if group_cols is None:
        group_cols = list(_DEFAULT_GROUP_COLS)
    # Event-based: the read zeroes every event label in excluded time and
    # renormalizes ``theta_power_zscore`` outside the artifact mask, so the
    # events here are the analyzed ones. The rows are kept: removing some
    # could only cut an event, never drop it.
    _analyzed_rows(data)

    event_group_cols = group_cols + [event_col]
    non_local = data.loc[data[event_col] > 0]

    if non_local.empty:
        return pd.DataFrame(
            columns=group_cols
            + [
                "n_events",
                "frac_swr",
                "frac_theta",
                "frac_neither",
                "theta_mrl",
                "theta_mean_angle",
            ]
        )

    def _circular_mean(phases: pd.Series) -> float:
        """Circular mean via complex exponentials.

        Drops non-finite phases before averaging. ``_nearest`` in
        ``detection.nonlocal_events`` returns NaN when no theta sample is
        within tolerance of an event timebin; without this filter,
        ``np.exp(1j * NaN) = NaN`` and ``np.mean`` propagates NaN to
        the per-event mean phase. That single NaN then poisons the
        session-level ``np.mean(np.exp(1j * phases))``, masking
        otherwise-valid theta locking across every other event in
        the session. Returns NaN only if no finite phase exists.
        """
        arr = phases.to_numpy()
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return float("nan")
        return float(np.angle(np.mean(np.exp(1j * finite))))

    event_summary = (
        non_local.groupby(event_group_cols, sort=False)
        .agg(
            mean_theta_power=("theta_power_zscore", "mean"),
            circular_mean_theta_phase=("theta_phase", _circular_mean),
        )
        .reset_index()
    )

    # Strict positive-duration interval overlap with any SWR. The
    # previous label-based ``(SWR_event > 0).any()`` aggregator counted
    # boundary-touch contact (a single shared timestamp from the
    # inclusive ``get_labels`` writer) as overlap, which conflicts
    # with ``classify_swr_overlap`` / ``get_overlap_times`` and
    # inflates ``frac_swr``. Use the shared event-bound overlap helper
    # so this stays consistent with the rest of the SWR-overlap path.
    from continuum_swr_replay.analysis.event_definition.nonlocal_event_rule import (
        event_strict_overlap_keys,
    )

    swr_overlap_keys = (
        event_strict_overlap_keys(
            data,
            event_col,
            "SWR_event",
            session_cols=tuple(group_cols),
        )
        if "SWR_event" in data.columns
        else set()
    )
    if swr_overlap_keys:
        keys_iter = zip(
            *(event_summary[c].to_numpy() for c in group_cols),
            event_summary[event_col].to_numpy(),
            strict=True,
        )
        event_summary["has_swr"] = [tuple(k) in swr_overlap_keys for k in keys_iter]
    else:
        event_summary["has_swr"] = False

    event_summary["is_swr"] = event_summary["has_swr"]
    event_summary["is_theta"] = ~event_summary["has_swr"] & (
        event_summary["mean_theta_power"] > theta_power_threshold
    )
    event_summary["is_neither"] = ~event_summary["is_swr"] & ~event_summary["is_theta"]

    def _session_context(group: pd.DataFrame) -> pd.Series:
        n = len(group)
        result = {
            "n_events": n,
            "frac_swr": group["is_swr"].sum() / n,
            "frac_theta": group["is_theta"].sum() / n,
            "frac_neither": group["is_neither"].sum() / n,
        }

        theta_events = group.loc[group["is_theta"]]
        # Restrict to events with a finite per-event mean phase. The
        # per-event ``_circular_mean`` drops NaN-phase samples, but a
        # whole event whose every theta-phase sample was NaN
        # (e.g. ``_nearest`` returned NaN for every bin) still emits
        # ``circular_mean_theta_phase = NaN``. Without this filter,
        # ``np.mean(np.exp(1j * phases))`` propagates that NaN to the
        # session-level ``theta_mrl`` and ``theta_mean_angle``,
        # masking otherwise-valid locking across all other events in
        # the session. Apply the ``>= 3`` threshold to the count of
        # finite-phase events so the gate matches what's actually
        # being averaged.
        finite_phases = theta_events["circular_mean_theta_phase"].to_numpy()
        finite_phases = finite_phases[np.isfinite(finite_phases)]
        if finite_phases.size >= 3:
            mean_vector = np.mean(np.exp(1j * finite_phases))
            result["theta_mrl"] = float(np.abs(mean_vector))
            result["theta_mean_angle"] = float(np.angle(mean_vector))
        else:
            result["theta_mrl"] = np.nan
            result["theta_mean_angle"] = np.nan

        return pd.Series(result)

    return (
        event_summary.groupby(group_cols, sort=False)
        .apply(
            _session_context,
            include_groups=False,
        )
        .reset_index()
    )


def compute_calibration_curve(
    data: pd.DataFrame,
    n_bins: int = 10,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Calibration: decoding error should decrease as local probability increases.

    Bins timebins by ``Local_prob`` decile and computes median error per bin.
    A well-calibrated decoder shows monotonically decreasing error with
    increasing confidence. Also computes a linear regression slope of error
    vs. probability (should be negative).

    Parameters
    ----------
    data : pd.DataFrame
        ``data_over_time`` DataFrame.
    n_bins : int, optional
        Number of bins for ``Local_prob``.
    group_cols : list[str] | None, optional
        Session grouping columns.

    Returns
    -------
    pd.DataFrame
        One row per (session, prob_bin) with columns: ``prob_bin_center``,
        ``median_error_cm``, ``n_bins_in_group``, ``calibration_slope``,
        ``is_monotonic_decreasing``.

    """
    if group_cols is None:
        group_cols = list(_DEFAULT_GROUP_COLS)

    needed_cols = group_cols + ["Local_prob", "ahead_behind_distance"]
    working = data.loc[_analyzed_rows(data), needed_cols].copy()
    # Drop rows with NaN ``Local_prob`` BEFORE binning. ``np.digitize``
    # returns ``len(bin_edges)`` for NaN inputs, which after the
    # ``.clip(0, n_bins-1)`` below maps every NaN row into the
    # *highest* probability bin (e.g. ``prob_bin_center=0.95``).
    # Decoder errors at NaN-Local_prob timepoints (often crashes /
    # data drops) would then dominate the highest bin's median error.
    working = working.dropna(subset=["Local_prob"])
    working["error_cm"] = working["ahead_behind_distance"].abs()
    # Also drop rows where the decoded error is NaN (e.g. timebins
    # outside the linearized track). Otherwise a probability bin
    # that happens to contain only NaN-error rows yields
    # ``median_error_cm = NaN`` with ``n_bins_in_group = 0``, which
    # then poisons ``stats.linregress`` (NaN slope) and
    # ``np.diff(errors) <= 0`` (False monotonicity). A session with
    # otherwise usable calibration bins loses the diagnostic. Drop the
    # NaN-error rows before binning so each emitted bin reflects
    # actual decoded errors.
    working = working.dropna(subset=["error_cm"])

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    working["prob_bin"] = np.digitize(working["Local_prob"], bin_edges[1:-1])
    working["prob_bin"] = working["prob_bin"].clip(0, n_bins - 1)
    working["prob_bin_center"] = bin_centers[working["prob_bin"]]

    binned_group_cols = group_cols + ["prob_bin", "prob_bin_center"]
    binned = (
        working.groupby(binned_group_cols, sort=False)["error_cm"]
        .agg(median_error_cm="median", n_bins_in_group="count")
        .reset_index()
    )

    def _add_session_stats(group: pd.DataFrame) -> pd.DataFrame:
        sorted_group = group.sort_values("prob_bin_center")
        errors = sorted_group["median_error_cm"].to_numpy()

        if len(errors) >= 2:
            slope, _, _, _, _ = stats.linregress(
                sorted_group["prob_bin_center"], errors
            )
            diffs = np.diff(errors)
            is_monotonic = bool(np.all(diffs <= 0))
        else:
            slope = np.nan
            is_monotonic = True

        group = group.copy()
        group["calibration_slope"] = slope
        group["is_monotonic_decreasing"] = is_monotonic
        return group

    return (
        binned.groupby(group_cols, sort=False)
        .apply(
            _add_session_stats,
            include_groups=False,
        )
        .reset_index()
    )


def calibration_curve_statistics(calibration: pd.DataFrame) -> pd.DataFrame:
    """The calibration curve over sessions: median and interquartile range.

    Parameters
    ----------
    calibration : pd.DataFrame, shape (n_session_bins, n_columns)
        :func:`compute_calibration_curve`'s table: one row per session and
        ``Local_prob`` bin, with ``prob_bin_center`` and ``median_error_cm``.

    Returns
    -------
    curve : pd.DataFrame, shape (n_prob_bins, 3)
        Indexed by ``prob_bin_center`` (ascending): ``median``, ``q25`` and
        ``q75`` over the sessions with that bin of their median error, in cm.
        Sessions are pooled, not balanced by animal.
    """
    grouped = calibration.groupby("prob_bin_center")["median_error_cm"]
    return pd.DataFrame(
        {
            "median": grouped.median(),
            "q25": grouped.quantile(0.25),
            "q75": grouped.quantile(0.75),
        }
    )


def animal_distance_by_local_probability(
    calibration: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How far the decoded place is from the animal in each Local-probability
    bin, by animal: the project's averaging rule.

    The distance is each session's median, in a bin of ``Local_prob``, of the
    distance along the track between the animal and the maximum of the position
    estimate conditional on the non-local states (:func:`compute_calibration_curve`'s
    ``median_error_cm``). An animal's value in a bin is the median over its
    sessions of each session's median
    (``shared_statistics.animal_session_values``; a mean over sessions is
    carried by the few sessions with a large value); then the mean over
    animals, with the smallest and largest animal. Not a calibration: no stated
    probability is compared with a frequency.

    Parameters
    ----------
    calibration : pd.DataFrame
        :func:`compute_calibration_curve`'s table over sessions: ``animal``,
        ``day``, ``epoch``, ``prob_bin_center`` and ``median_error_cm``, one row
        per session and bin.

    Returns
    -------
    by_animal : pd.DataFrame, shape (n_prob_bins, n_animals)
        Each animal's value (cm), indexed by ``prob_bin_center`` (ascending),
        a column per animal.
    statistics : pd.DataFrame, shape (n_prob_bins, 4)
        Indexed by ``prob_bin_center``: ``animal_mean``, ``animal_min``,
        ``animal_max`` (cm) and ``n_animals``.
    """
    by_animal = pd.DataFrame(
        {
            center: animal_session_values(
                rows["median_error_cm"],
                rows["animal"],
                rows[["day", "epoch"]],
                "median",
            )
            for center, rows in calibration.groupby("prob_bin_center")
        }
    ).T.sort_index()
    by_animal.index.name = "prob_bin_center"
    statistics = pd.DataFrame(
        {
            "animal_mean": by_animal.mean(axis=1),
            "animal_min": by_animal.min(axis=1),
            "animal_max": by_animal.max(axis=1),
            "n_animals": by_animal.notna().sum(axis=1),
        }
    )
    return by_animal, statistics


#: The decoder states' probability columns, in the order the state-fraction
#: statistics report them.
STATE_PROBABILITY_COLUMNS = (
    "Local_prob",
    "No-Spike_prob",
    "Non-Local_Continuous_prob",
    "Non-Local_Fragmented_prob",
)


#: :func:`compute_state_fraction_during_movement`'s column for each state.
_MOVING_FRACTION_COLUMNS = {
    "Local_prob": "local_fraction",
    "No-Spike_prob": "nospike_fraction",
    "Non-Local_Continuous_prob": "nonlocal_continuous_fraction",
    "Non-Local_Fragmented_prob": "nonlocal_fragmented_fraction",
}

#: The bins a state fraction is taken over: moving and immobile.
MOVEMENT_STATES = ("moving", "immobile")


def session_state_fractions(
    data: pd.DataFrame,
    speed_threshold: float = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    group_cols: list[str] | None = None,
    in_visit: np.ndarray | None = None,
) -> pd.DataFrame:
    """Each session's decoder state fractions, moving and immobile.

    A session's fraction of a state is the mean of its probability over the
    session's bins outside excluded time: moving bins are those faster than
    ``speed_threshold`` (:func:`compute_state_fraction_during_movement`),
    immobile bins those slower than it (strictly, the project's immobility
    rule; a bin at the threshold or without a speed is in neither) and, given
    ``in_visit``, inside a well visit, as the analyses take immobile time.

    Parameters
    ----------
    data : pd.DataFrame
        ``data_over_time`` read through the SWR source, with ``head_speed``,
        ``in_excluded_time``, the :data:`STATE_PROBABILITY_COLUMNS` and the
        session columns.
    speed_threshold : float, optional
        Speed (cm/s) between moving and immobile.
    group_cols : list[str] | None, optional
        Session grouping columns, by default ``["animal", "day", "epoch"]``.
    in_visit : np.ndarray of bool, shape (n_rows,), optional
        Whether each row is inside a well visit
        (``event_definition.well_visits.in_well_visit``); the immobile bins are
        those inside one. None takes every immobile bin (the decoder-validation
        figure, which draws from pooled frames without their visits).

    Returns
    -------
    fractions : pd.DataFrame, shape (n_sessions, n_group_cols + 8)
        One row per session with a moving or an immobile bin: the session
        columns, and ``<movement>_<state column>`` for each of
        :data:`MOVEMENT_STATES` and :data:`STATE_PROBABILITY_COLUMNS`
        (``moving_Local_prob``, ...). A session with no bin of one movement
        state has NaN fractions for it.
    """
    if group_cols is None:
        group_cols = list(_DEFAULT_GROUP_COLS)
    prob_cols = list(STATE_PROBABILITY_COLUMNS)

    moving = compute_state_fraction_during_movement(
        data, speed_threshold=speed_threshold, group_cols=group_cols
    )
    moving = moving[group_cols + [_MOVING_FRACTION_COLUMNS[c] for c in prob_cols]]
    moving.columns = group_cols + [f"moving_{c}" for c in prob_cols]

    is_immobile = immobile_analyzed_bins(data, speed_threshold)
    if in_visit is not None:
        is_immobile = is_immobile & np.asarray(in_visit, dtype=bool)
    immobile = (
        data.loc[is_immobile]
        .groupby(group_cols, sort=False)[prob_cols]
        .mean()
        .add_prefix("immobile_")
        .reset_index()
    )
    return moving.merge(immobile, on=group_cols, how="outer", validate="one_to_one")


def state_fraction_statistics(session_fractions: pd.DataFrame) -> pd.DataFrame:
    """The decoder state fractions, moving and immobile, session -> animal ->
    mean over animals.

    Parameters
    ----------
    session_fractions : pd.DataFrame, shape (n_sessions, n_columns)
        :func:`session_state_fractions`'s table, with ``animal``, ``day`` and
        ``epoch``.

    Returns
    -------
    fractions : pd.DataFrame, shape (2, 4)
        Index :data:`MOVEMENT_STATES`; one column per state, named as
        :data:`STATE_PROBABILITY_COLUMNS`. Each value is each session's
        fraction, each animal's mean over its sessions, then the mean over
        animals. A session without a fraction (no bin of the movement state)
        is not one of its animal's sessions.
    """
    return pd.DataFrame(
        [
            [
                animal_session_values(
                    session_fractions[f"{movement}_{col}"],
                    session_fractions["animal"],
                    session_fractions[["day", "epoch"]],
                    "mean",
                ).mean()
                for col in STATE_PROBABILITY_COLUMNS
            ]
            for movement in MOVEMENT_STATES
        ],
        index=list(MOVEMENT_STATES),
        columns=list(STATE_PROBABILITY_COLUMNS),
    )


def session_decoder_quality(
    data: pd.DataFrame,
    group_cols: list[str] | None = None,
    in_visit: np.ndarray | None = None,
) -> pd.DataFrame:
    """Each session's Local-state decoding error and its state fractions.

    The inputs of :func:`local_decoding_error_statistics` and
    :func:`state_fraction_statistics`, one row per session, so they can be
    stored per epoch and summarized without the decode frames.

    Parameters
    ----------
    data : pd.DataFrame
        ``data_over_time`` read through the SWR source.
    group_cols : list[str] | None, optional
        Session grouping columns, by default ``["animal", "day", "epoch"]``.
    in_visit : np.ndarray of bool, shape (n_rows,), optional
        The well-visit mask of :func:`session_state_fractions`' immobile bins;
        the decoding error and the moving fractions are over all time.

    Returns
    -------
    quality : pd.DataFrame, shape (n_sessions, n_columns)
        :func:`compute_local_decoding_error`'s columns and
        :func:`session_state_fractions`'s, joined on the session columns; a
        session missing from one has NaN in its columns.
    """
    if group_cols is None:
        group_cols = list(_DEFAULT_GROUP_COLS)
    return compute_local_decoding_error(data, group_cols=group_cols).merge(
        session_state_fractions(data, group_cols=group_cols, in_visit=in_visit),
        on=group_cols,
        how="outer",
        validate="one_to_one",
    )
