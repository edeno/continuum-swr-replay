"""What the memoryless comparison figure commits to, and its checks.

Supplementary Figure S1 (``scripts/figures/generate_supp_figure01.py``) says
things about the sliding-window detector's settings and about what each detector
does with each simulated event of its panel a. This module holds those claims
as data (:data:`CAPTION_SETTINGS`, :data:`EXAMPLES`, :data:`EXAMPLE_GROUPS`),
the checks that stop the figure when the code or the data contradict them
(:func:`check_caption_settings`, :func:`check_recording_claims`), the two lists
of events the panels draw from a decode (:func:`sliding_events`,
:func:`simulated_events`) and the writer of the labeled recording's numbers
(:func:`write_recording_numbers`). The drawings are in
``visualization.memoryless_comparison_panels``.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from continuum_swr_replay.analysis.detection.memoryless_sequence.comparison_simulation import (
    FAR_REPLAY,
    FAR_REPLAY_EVENT,
    FAST_REPLAY,
    FAST_REPLAY_EVENT,
    FRAGMENTED_EVENT,
    REMOTE_STATIONARY_EVENT,
    REPLAY_EVENTS,
    SHORT_PATH,
    SHORT_PATH_EVENT,
    SHORT_REPLAY,
    SHORT_REPLAY_EVENT,
    SILENCE_EVENT,
    SWEEP_EVENT,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.config import (
    MemorylessSequenceConfig,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.recording_statistics import (
    best_dispersion_cm,
    bound_error_ms,
    dominant_state,
    duration_ratio,
    is_reported,
    verdict,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.shuffle import (
    DEFAULT_N_SHUFFLES,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.sweep import (
    overlaps,
)
from continuum_swr_replay.runs.provenance import described_commit

CAPTION_SETTINGS = {
    "n_shuffles": 100,
    "window_ms": 80.0,
    "stride_ms": 5.0,
    "speed_threshold_cm_per_s": 4.0,
    "dispersion_threshold_cm": 12.0,
    "minimum_duration_ms": 100.0,
}
"""The sliding-window detector's settings that the legend states. They are
method, not results, so the legend types them; :func:`check_caption_settings`
stops if the code moves."""


def check_caption_settings(config: MemorylessSequenceConfig) -> None:
    """Stop when a setting the legend states is no longer the code's."""
    actual = {
        "n_shuffles": DEFAULT_N_SHUFFLES,
        "window_ms": 1000 * config.window_duration_s,
        "stride_ms": 1000 * config.stride_s,
        "speed_threshold_cm_per_s": config.speed_threshold_cm_per_s,
        "dispersion_threshold_cm": config.dispersion_threshold_cm,
        "minimum_duration_ms": 1000 * config.minimum_duration_s,
    }
    moved = {
        k: (v, actual[k])
        for k, v in CAPTION_SETTINGS.items()
        if not np.isclose(v, actual[k])
    }
    if moved:
        raise RuntimeError(
            f"The legend states settings the code no longer uses (legend, code): "
            f"{moved}. Rewrite the legend and CAPTION_SETTINGS."
        )


@dataclass(frozen=True)
class Example:
    """One column of panel a."""

    event: int  # row of the recording's ``event_times``
    name: str
    simulated: str  # what the simulated spikes do
    expected: str  # the sliding-window detector's verdict the figure commits to
    group: str  # a key of EXAMPLE_GROUPS: the heading the column sits under


EXAMPLES = (
    Example(
        FAR_REPLAY_EVENT,
        "Distant",
        f"{FAR_REPLAY.path_cm:.0f} cm in {1000 * FAR_REPLAY.duration_s:.0f} ms",
        "found",
        "both",
    ),
    Example(SWEEP_EVENT, "At animal", "the whole track", "found", "both"),
    Example(
        SHORT_REPLAY_EVENT,
        "Brief",
        f"{1000 * SHORT_REPLAY.duration_s:.0f} ms",
        "found",
        "both",
    ),
    Example(
        SHORT_PATH_EVENT,
        "Short path",
        f"{SHORT_PATH.path_cm:.0f} cm",
        "declined",
        "state_space_only",
    ),
    Example(
        REMOTE_STATIONARY_EVENT,
        "Stationary",
        "one remote position",
        "declined",
        "state_space_only",
    ),
    Example(
        FAST_REPLAY_EVENT,
        "Fast",
        f"{FAST_REPLAY.path_cm:.0f} cm in {1000 * FAST_REPLAY.duration_s:.0f} ms",
        "declined",
        "state_space_only",
    ),
    Example(
        FRAGMENTED_EVENT,
        "Random order",
        "Fragmented state",
        "declined",
        "no_trajectory",
    ),
)
"""Panel a's columns, each a simulated event named for what sets it apart, under
the headings of :data:`EXAMPLE_GROUPS`. The sweep, the random-order event and the
place held still are Figure 1's examples; the others are drawn into its run."""

EXAMPLE_GROUPS = {
    "both": "Both detectors report",
    "state_space_only": "Only the state-space model reports",
    "no_trajectory": "Not a trajectory",
}
"""The heading over each run of columns. The first two hold replays: the ones the
sliding-window detector reports and the ones it does not. The last holds spikes
at scattered positions, which are not at the animal's position and are no
trajectory either: the state-space model reports them, in its Fragmented state,
which is how it tells them from a replay. :func:`check_recording_claims` stops
unless the detectors do what each heading says."""


def sliding_events(decoded: dict) -> list[tuple[float, float]]:
    """The sliding-window detector's events under the published definition.

    A candidate sequence that meets the duration and dispersion criteria and
    passes the shuffle, from its first window's midpoint to its last's.
    """
    midpoint_s, runs = decoded["midpoint_s"], decoded["candidates"].runs
    return [
        (float(midpoint_s[runs[i, 0]]), float(midpoint_s[runs[i, 1]]))
        for i in np.flatnonzero(is_reported(decoded))
    ]


def simulated_events(decoded: dict) -> list[tuple[float, float]]:
    """When simulated spiking represents a place other than the animal's: every
    labeled event but the silence, in time order."""
    return sorted(tuple(decoded["event_times"][event]) for event in REPLAY_EVENTS)


def check_recording_claims(decoded: dict, config: MemorylessSequenceConfig) -> None:
    """Stop rather than draw panels whose headers and framing the data contradict.

    The figure commits to the sliding-window detector's verdict on each example
    (:data:`EXAMPLES`), to the short path and the place held still being
    declined for too little dispersion, to the reports it does make being
    longer than the events, and to the state-space model reporting every
    simulated replay and nothing over the silence.
    """
    for example in EXAMPLES:
        got = verdict(decoded, example.event)
        if got != example.expected:
            raise RuntimeError(
                f"The figure says the sliding-window detector {example.expected} "
                f"the {example.name.lower()!r} example; the data say {got}."
            )
        reported = example.expected == "found"
        if reported != (example.group == "both"):
            raise RuntimeError(
                f"The {example.name.lower()!r} example sits under "
                f"{EXAMPLE_GROUPS[example.group]!r} but is expected {example.expected}."
            )
    if dominant_state(decoded, FRAGMENTED_EVENT) != "Non-Local Fragmented":
        raise RuntimeError(
            "The figure says the state-space model reports the random-order event in "
            "its Fragmented state; its most probable state there is "
            f"{dominant_state(decoded, FRAGMENTED_EVENT)!r}."
        )
    for event in (SHORT_PATH_EVENT, REMOTE_STATIONARY_EVENT):
        if not best_dispersion_cm(decoded, event) < config.dispersion_threshold_cm:
            raise RuntimeError(
                f"Event {event} is said to be declined for too little dispersion, "
                "but a candidate overlapping it clears the threshold."
            )
    for event in (SWEEP_EVENT, SHORT_REPLAY_EVENT, FAR_REPLAY_EVENT):
        if not duration_ratio(decoded, event) > 1.0:
            raise RuntimeError(
                f"The sliding window's report of event {event} is said to be too "
                "long; it is not."
            )
    if not np.isfinite(bound_error_ms(decoded, REPLAY_EVENTS)):
        raise RuntimeError(
            "The state-space model is said to report every simulated replay; it "
            "misses one."
        )
    silence = tuple(decoded["event_times"][SILENCE_EVENT])
    if any(
        overlaps(reported, silence)
        for reported in (*decoded["state_space_intervals"], *sliding_events(decoded))
    ):
        raise RuntimeError("A detector reports an event over the silence.")


def write_recording_numbers(
    numbers: dict, n_neurons: int, path: Path, produced_by: str
) -> None:
    """Save ``recording_numbers`` with the provenance the sweeps' CSVs carry.

    ``produced_by`` is the script's ``runs.provenance.produced_by``.
    """
    path.write_text(
        json.dumps(
            {
                "produced_by": produced_by,
                "produced_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": described_commit(),
                "n_neurons": n_neurons,
                "numbers": numbers,
            },
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )
