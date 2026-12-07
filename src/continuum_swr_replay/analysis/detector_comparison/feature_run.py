"""The event features run's tables.

What ``scripts/detector_comparison/run_event_features.py`` writes for each epoch
(:data:`TABLE_DTYPES`: ``features``, :data:`FEATURE_DTYPES`; ``pair_membership``;
``rejection``) and where (:func:`output_paths`). The run
the events summary reads is ``pinned_runs.EVENT_FEATURES_RUN``; the run the derived
measures read is ``pinned_runs.STATE_SPACE_FEATURES_RUN``.
Design: ``docs/design/replay_detection_comparison/04-event-features.md``.
"""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np

from continuum_swr_replay.analysis.detector_comparison.features import (
    STOP_CONTEXT_DTYPES,
)
from continuum_swr_replay.analysis.detector_comparison.overlap import MATCH_DTYPES
from continuum_swr_replay.analysis.detector_comparison.schema import (
    INVENTORY_DTYPES,
)
from continuum_swr_replay.analysis.detector_comparison.selection import (
    REJECTION_DTYPES,
)
from continuum_swr_replay.runs.io import output_path

__all__ = [
    "FEATURE_DTYPES",
    "MS_DTYPES",
    "TABLE_DTYPES",
    "output_paths",
]

MS_DTYPES: Mapping[str, object] = MappingProxyType(
    {
        "ms_n_windows": "Int64",
        "ms_n_windows_decoded": "Int64",
        "ms_n_windows_with_center": "Int64",
        "ms_spread_cm_mean": np.float64,
        "ms_extent_cm": np.float64,
        "ms_distance_cm_mean": np.float64,
        "ms_frac_windows_kept": np.float64,
    }
)
"""The ``ms_features`` columns; ``ms_n_windows`` is missing, not 0, in an epoch
with no memoryless run."""

FEATURE_DTYPES: Mapping[str, object] = MappingProxyType(
    {
        **INVENTORY_DTYPES,
        "duration_stratum": object,
        "first_row": np.int64,
        "n_rows": np.int64,
        "n_spikes": "Int64",
        "n_active_tetrodes": "Int64",
        "n_tetrodes": np.int64,
        "spike_rate_hz": np.float64,
        "ripple_z_max": np.float64,
        "ripple_z_mean": np.float64,
        "mua_z_max": np.float64,
        "mua_z_mean": np.float64,
        "linear_position_cm": np.float64,
        "track_segment_id": "Int64",
        "patch_id": "Int64",
        "evidence_dll": np.float64,
        "evidence_n_valid_rows": "Int64",
        "evidence_valid_fraction": np.float64,
        "evidence_unscorable": object,
        "previous_gap_s": np.float64,
        "next_gap_s": np.float64,
        **STOP_CONTEXT_DTYPES,
        "time_in_stop_s": np.float64,
        "time_since_arrival_s": np.float64,
        "ss_local_prob_mean": np.float64,
        "ss_no_spike_prob_mean": np.float64,
        "ss_continuous_prob_mean": np.float64,
        "ss_fragmented_prob_mean": np.float64,
        "ss_nonlocal_prob_max": np.float64,
        "ss_frac_rows_nonlocal": np.float64,
        "ss_extent_cm": np.float64,
        "ss_distance_cm_mean": np.float64,
        "ss_hpd_cm_mean": np.float64,
        "ss_n_runs_nonlocal": "Int64",
        "ss_longest_run_nonlocal_s": np.float64,
        "ss_nearest_event_gap_s": np.float64,
        "ss_disagreement": object,
        **MS_DTYPES,
    }
)
"""One row per compared event: the inventory schema's columns, the span's
stratum (a label of ``DURATION_STRATUM_LABELS``, in that order), and every
feature."""

TABLE_DTYPES: Mapping[str, Mapping[str, object]] = MappingProxyType(
    {
        "features": FEATURE_DTYPES,
        "pair_membership": MATCH_DTYPES,
        "rejection": REJECTION_DTYPES,
    }
)
"""Every table an epoch writes, with its columns and dtypes."""


def output_paths(identifier: str, output_dir: Path) -> dict[str, Path]:
    """Every table an epoch can write, by name."""
    return {name: output_path(identifier, output_dir, name) for name in TABLE_DTYPES}
