"""The decode's settings and the event thresholds every layer reads.

What belongs here is a parameter of the decode or of the event definition
(sampling rate, place bins, model settings, the non-local and immobility
thresholds) that foundation code needs too. Analysis-only settings are in
``analysis/constants.py``; the task and recording facts (NWB file lists, wells,
patches, track segments) are in ``data_loaders/constants.py``.

Constants
---------
SAMPLING_FREQUENCY : int
    Decoding sampling frequency (500 Hz). All temporal analyses use this rate.
DECODE_SAMPLE_S : float
    The decode's time step, ``1 / SAMPLING_FREQUENCY`` (0.002 s).
NON_LOCAL_DEAD_TIME_SAMPLES, NON_LOCAL_DEAD_TIME_S : int, float
    The time after a non-local event's end that cannot give a recorded start,
    the dead time of the rate models' exposure: one decode sample (0.002 s).
NON_LOCAL_MIN_GAP_SAMPLES, NON_LOCAL_MIN_GAP_S : int, float
    The shortest end-to-start gap of the non-local events: two decode samples
    (0.004 s).
DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC : float
    Whole-event speed threshold (4.0 cm/s) shared by Non-Local, SWR, and MUA
    analysis cohorts. Every event sample must be finite and strictly below it.
    Running is speed at or above it, the complement of immobile; a missing
    speed is neither.
ROOT_DIR : Path
    Root directory of the project (parent of src/).
PROCESSED_DATA_DIR : Path
    The processed-data root, kept for notebooks and exploratory scripts:
    ``paths.processed_data_dir()``, resolved at each attribute access (``from
    ... import PROCESSED_DATA_DIR`` binds it at that import). Library code and
    scripts call ``paths.processed_data_dir()``.
FIGURE_DIR : Path
    Directory for saving generated figures.
PLACE_BIN_SIZE_1D : float
    Spatial bin size for 1D decoding (2.0 cm).
PLACE_BIN_SIZE_2D : float
    Spatial bin size for 2D decoding (3.5 cm).
POSITION_STD : float
    Spatial uncertainty standard deviation (~3.536 cm, derived from sqrt(12.5)).
WAVEFORM_STD : float
    Waveform feature space standard deviation (24.0 µV) for clusterless decoding.
BLOCK_SIZE : int
    GPU processing block size (1024) for memory management.
LOCAL_POSITION_STD : float
    Gaussian kernel standard deviation (2.5 cm) for the non-local detector's
    Local-state spatial representation. ``> 0`` gives a multi-bin Local state.
PROBABILITY_THRESHOLDS : list
    Probability thresholds for posterior analysis [0.50, 0.80, 0.95].
DEFAULT_NON_LOCAL_THRESHOLD : float
    The probability (0.8) above which the decoder is in a state: the non-local
    events' threshold on the summed non-local probability, and the one every
    per-state rule uses (Local, No-Spike, a state's bouts); the canonical
    decode's ``data_over_time`` file is named for it.
NON_LOCAL_MINIMUM_DURATION_S : float
    Nominal minimum duration (0.015 s) of a non-local event.

Notes
-----
All constants use type hints with Final[] to indicate they should not be
modified.

See Also
--------
continuum_swr_replay.data_types : TypedDict definitions for data structures
continuum_swr_replay.data_loaders.constants : Task-specific constants
continuum_swr_replay.visualization.palettes : COLORS, the event-type colors
continuum_swr_replay.decoding.config : the detector class decoding each brain area
continuum_swr_replay.decoding.identifiers : TrainingType and the decode identifier

Examples
--------
>>> from continuum_swr_replay.parameters import PLACE_BIN_SIZE_1D
>>> PLACE_BIN_SIZE_1D
2.0

"""

from pathlib import Path
from typing import Final

import numpy as np

from continuum_swr_replay.paths import ROOT_DIR, processed_data_dir

# Decoding sampling frequency in samples per second
SAMPLING_FREQUENCY = 500

DECODE_SAMPLE_S: Final[float] = 1 / SAMPLING_FREQUENCY
"""The decode's time step (s): 2 ms at ``SAMPLING_FREQUENCY`` = 500 Hz."""

NON_LOCAL_DEAD_TIME_SAMPLES: Final[int] = 1
"""The decode samples after a non-local event's end that cannot give a
recorded start: the dead time of the rate models' exposure. An event is a run
of samples above the threshold, and its end is its last sample above it, at
time ``t``. The sample at ``t + 2 ms`` is below the threshold (else the event
would not have ended), so the earliest sample that can start the next event
is ``t + 4 ms`` (``NON_LOCAL_MIN_GAP_SAMPLES``). A start recorded at a sample
stands for a crossing of the threshold in the sample interval before it, so
a start recorded at ``t + 4 ms`` stands for a crossing in ``(t + 2, t + 4]``
ms: that interval is at-risk time, and only ``(t, t + 2]`` ms cannot give a
recorded start. DECIDED (lead, 2026-11-30 14:17: "ok take 4 ms out"; 15:57:
"Okay 2 ms"): the dead time is one sample, 2 ms; the 4 ms is the minimum
gap, not the dead time."""

NON_LOCAL_DEAD_TIME_S: Final[float] = NON_LOCAL_DEAD_TIME_SAMPLES * DECODE_SAMPLE_S
"""The dead time after a non-local event's end (s): 0.002 s, see
``NON_LOCAL_DEAD_TIME_SAMPLES``. The rate models leave ``[event start, event
end + NON_LOCAL_DEAD_TIME_S)`` out of the at-risk time."""

NON_LOCAL_MIN_GAP_SAMPLES: Final[int] = 2
"""The fewest decode samples from a non-local event's end to the next start:
the sample right after the end is below the threshold, so the next start is
two samples after the end at the earliest. A start closer to the end before
it cannot come from the event rule."""

NON_LOCAL_MIN_GAP_S: Final[float] = NON_LOCAL_MIN_GAP_SAMPLES * DECODE_SAMPLE_S
"""The shortest end-to-start gap of the non-local events (s): 0.004 s, see
``NON_LOCAL_MIN_GAP_SAMPLES``."""

EXAMPLE_NWB_FILE: Final[str] = "wilbur20210329_.nwb"
EXAMPLE_EPOCH: Final[str] = "02_r1"
"""The example session drawn in Figure 2's panels a and b, whose recording
``scripts/decoding/store_example_session.py`` stores by default."""

DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC = 4.0
"""The speed (cm/s) that divides immobile from running.

Immobile is a finite speed strictly below it: the whole-event threshold of the
Non-Local, SWR, and MUA analysis events, every event-bin speed below it.
Running is a speed at or above it, the complement of immobile; a missing
speed is neither (the lead's definition, 2026-12-06)."""

# Data directories and definitions. ROOT_DIR, the project root
# (continuum-swr-replay/, not src/), is defined in paths beside the data roots.
FIGURE_DIR = ROOT_DIR / "paper" / "figures"

# Multiunit High Synchrony Event (HSE) detection parameters
HSE_MINIMUM_DURATION_SEC: Final[float] = 0.015  # 15 ms minimum event duration
HSE_ZSCORE_THRESHOLD: Final[float] = 2.0  # Z-score threshold for event detection
HSE_CLOSE_EVENT_THRESHOLD_SEC: Final[float] = (
    0.0  # Gap to merge adjacent events (0 = no merging)
)

# Spatial binning parameters (in cm)
PLACE_BIN_SIZE_1D: Final[float] = 2.0
PLACE_BIN_SIZE_2D: Final[float] = 3.5

# Decoding model parameters
POSITION_STD: Final[float] = float(np.sqrt(12.5))  # ~3.536 cm spatial uncertainty
WAVEFORM_STD: Final[float] = 24.0  # Waveform feature space standard deviation (µV)
BLOCK_SIZE: Final[int] = 2**10  # GPU processing block size (1024)
# Local-state spatial representation: Gaussian kernel std (cm) applied over
# shortest-path track-graph distance, giving the Local state a multi-bin
# (rather than single-bin) position representation in the non-local detector.
LOCAL_POSITION_STD: Final[float] = 2.5

PROBABILITY_THRESHOLDS: Final[list[float]] = [0.50, 0.80, 0.95]

DEFAULT_NON_LOCAL_THRESHOLD: Final[float] = 0.8
"""The probability (0-1) above which the decoder is in a state, strictly above.

The non-local events' rule applies it to the summed non-local probability
(``nonlocal_event_rule``); every rule that calls a time bin Local, No-Spike or
non-local by its probability uses this one value (``state_by_signal``,
``no_spike_periods``, ``participation``'s Local rest, the state-evidence
bouts, Figure 2's Local SWR)."""

NON_LOCAL_MINIMUM_DURATION_S: Final[float] = 0.015
"""Nominal minimum duration (s) of a non-local event.

``get_confident_times`` converts it to a sample count (7 samples on the decode
grid); the memoryless sweep applies it as a first-to-last timestamp span
(``docs/known_issues/nonlocal_minimum_duration_rounding.md``)."""


def __getattr__(name: str) -> Path:
    # PROCESSED_DATA_DIR is resolved when read, not bound at import.
    if name == "PROCESSED_DATA_DIR":
        return processed_data_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Sampling and thresholds
    "SAMPLING_FREQUENCY",
    "DECODE_SAMPLE_S",
    "NON_LOCAL_DEAD_TIME_SAMPLES",
    "NON_LOCAL_DEAD_TIME_S",
    "NON_LOCAL_MIN_GAP_SAMPLES",
    "NON_LOCAL_MIN_GAP_S",
    "DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC",
    "PROBABILITY_THRESHOLDS",
    "DEFAULT_NON_LOCAL_THRESHOLD",
    "NON_LOCAL_MINIMUM_DURATION_S",
    # HSE detection parameters
    "HSE_MINIMUM_DURATION_SEC",
    "HSE_ZSCORE_THRESHOLD",
    "HSE_CLOSE_EVENT_THRESHOLD_SEC",
    # Directories
    "ROOT_DIR",
    "PROCESSED_DATA_DIR",  # noqa: F822 -- resolved by __getattr__
    "FIGURE_DIR",
    # Spatial binning parameters
    "PLACE_BIN_SIZE_1D",
    "PLACE_BIN_SIZE_2D",
    # Decoding model parameters
    "POSITION_STD",
    "WAVEFORM_STD",
    "BLOCK_SIZE",
    "LOCAL_POSITION_STD",
]
