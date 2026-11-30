"""Carey's candidate detector on one epoch's shared inputs.

The settings are the package defaults; a tetrode's multiunit train is one
unit, binned onto the LFP's samples by the MUA rule; the ripple signal is one
channel; the theta gate reads one raw theta channel; the artifact mask is
left out of the joint score's and the theta envelope's scaling, and the events
it overlaps are dropped.
"""

from __future__ import annotations

import inspect
from functools import cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from ripple_detection import Carey_candidate_detector, filter_ripple_band
from ripple_detection.simulate import simulate_session, simulate_time

from continuum_swr_replay.analysis.detection import swr_detectors
from continuum_swr_replay.analysis.detection.swr_detectors import (
    CAREY_SETTINGS,
    DETECTOR_SETTINGS,
    MissingCareyInputError,
    carey_observed_stretches,
    carey_ripple_channel,
    carey_rule,
    carey_rule_problem,
    run_carey_detector,
    tetrode_spike_counts,
)

FS = 1000.0
"""Hz: the LFP grid Carey runs on."""

INJECTED_RIPPLE_TIMES = [5.0, 10.0, 15.0, 20.0, 25.0]
"""Seconds: the five ripple-plus-burst events injected into 30 s."""

N_TETRODES = 20
"""Simulated multiunit trains, one per tetrode."""

TETRODE_RATE_HZ = (10.0, 40.0)
"""Each simulated tetrode's baseline multiunit rate, drawn in this range.

At these rates the 30 s session gives exactly the five injected events and no
spurious one (the package's default 0.5-5 Hz units at 20 units give 13)."""

INPUT_PARAMETERS = frozenset({"theta_lfp", "ripple_score", "normalization_mask"})
"""Keyword parameters that are inputs, not settings: the theta channel is an
input of each epoch; the ripple score is formed from the band; the
normalization mask comes from the artifact mask."""

THETA_HZ = 8.0
"""The planted theta's frequency, inside the gate's 6-10 Hz band."""

QUIET_THETA_AMPLITUDE = 0.1
"""The theta channel's background: an 8 Hz sine whose amplitude changes by
10 % over 20 s, so its envelope's z-score stays within +/-1.5 and no sample
is at or above the threshold of 2."""


def _theta(time: NDArray, strong: list[tuple[float, float]]) -> NDArray:
    """A raw theta channel: the quiet background, and amplitude 1 inside ``strong``.

    ``strong`` holds ``(start_s, end_s)`` windows on the time of the record's
    first sample.
    """
    elapsed = time - time[0]
    amplitude = QUIET_THETA_AMPLITUDE * (1 + 0.1 * np.sin(2 * np.pi * elapsed / 20.0))
    for start_s, end_s in strong:
        amplitude[(elapsed >= start_s) & (elapsed <= end_s)] = 1.0
    return amplitude * np.sin(2 * np.pi * THETA_HZ * elapsed)


def _spike_times(multiunit: NDArray, time: NDArray) -> list[NDArray]:
    """Each column's counts as spike times, every spike on its sample's time."""
    return [np.repeat(time, column.astype(int)) for column in multiunit.T]


@cache
def _simulated_epoch() -> SimpleNamespace:
    """A 30 s immobile session at 1000 Hz, as ``run_carey_detector`` takes it.

    Cached, so the arrays are shared: copy before changing them.
    """
    time = simulate_time(30_000, FS)
    session = simulate_session(
        time,
        INJECTED_RIPPLE_TIMES,
        n_units=N_TETRODES,
        baseline_rate=TETRODE_RATE_HZ,
        rng=0,
    )
    return SimpleNamespace(
        time=time,
        # one channel, as Carey reads: of the four simulated, the second gives
        # exactly the five injected events and no spurious one
        band=filter_ripple_band(session.lfps, sampling_frequency=FS)[:, [1]],
        theta=_theta(time, []),
        spike_times=_spike_times(session.multiunit, time),
        multiunit=session.multiunit,
        speed=session.speed,
        windows=session.ripple_windows,
    )


def _no_mask(n_time: int) -> NDArray[np.bool_]:
    return np.zeros(n_time, dtype=bool)


def _overlapping(events: pd.DataFrame, start_s: float, end_s: float) -> NDArray:
    """Whether each event shares any time with ``[start_s, end_s]``."""
    return (events["start_time"].to_numpy() <= end_s) & (
        events["end_time"].to_numpy() >= start_s
    )


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_settings_are_the_package_defaults():
    """Every setting is the detector's own default, and every setting is set."""
    parameters = inspect.signature(Carey_candidate_detector).parameters
    defaults = {
        name: parameter.default
        for name, parameter in parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and name not in INPUT_PARAMETERS
    }
    assert dict(CAREY_SETTINGS) == defaults


def test_settings_are_read_only_and_apart_from_the_four():
    with pytest.raises(TypeError):
        CAREY_SETTINGS["low_threshold"] = 2.0  # type: ignore[index]
    assert "carey" not in DETECTOR_SETTINGS


# ---------------------------------------------------------------------------
# Binning each tetrode's spikes onto the LFP grid
# ---------------------------------------------------------------------------


def test_spikes_are_binned_by_the_mua_rule_and_not_in_a_gap():
    """Bin ``i`` holds ``time[i] <= s < time[i + 1]``; ``time[-1]`` is in the last.

    The step from 3 to 10 is a gap (median step 1): a spike within one median
    step of 3 is in sample 3's bin, one beyond it is in the gap and not
    counted. Spikes outside the grid are not counted either.
    """
    time = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    first = np.array([-0.5, 0.0, 3.0, 3.5, 4.0, 7.0, 12.0, 12.5])
    second = np.array([2.5, 10.0])

    counts = tetrode_spike_counts([first, second], time)

    np.testing.assert_array_equal(
        counts,
        [[1, 0], [0, 0], [0, 1], [2, 0], [0, 1], [0, 0], [1, 0]],
    )


def test_spikes_on_their_samples_reproduce_the_counts():
    """Column order is the marks' order, and no spike is lost on a regular grid."""
    epoch = _simulated_epoch()

    counts = tetrode_spike_counts(epoch.spike_times, epoch.time)

    assert counts.shape == (epoch.time.size, N_TETRODES)
    np.testing.assert_array_equal(counts, epoch.multiunit)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def test_finds_the_injected_events_each_with_five_active_tetrodes():
    epoch = _simulated_epoch()
    counts = tetrode_spike_counts(epoch.spike_times, epoch.time)

    events = run_carey_detector(
        epoch.time,
        epoch.band,
        counts,
        epoch.speed,
        FS,
        unobserved=_no_mask(epoch.time.size),
        theta_lfp=epoch.theta,
    )

    assert isinstance(events, pd.DataFrame)
    assert len(events) == len(INJECTED_RIPPLE_TIMES)
    for start_s, end_s in epoch.windows:
        assert _overlapping(events, start_s, end_s).sum() == 1
    assert (events["n_active_units"] >= CAREY_SETTINGS["minimum_active_units"]).all()
    assert events.index.name == "event_number"
    np.testing.assert_array_equal(events.index, np.arange(1, len(events) + 1))


def test_the_mask_leaves_the_scaling_and_drops_what_it_overlaps(monkeypatch):
    """The mask's complement is the normalization sample; an event it touches is
    dropped and the rest are renumbered 1..n."""
    epoch = _simulated_epoch()
    counts = tetrode_spike_counts(epoch.spike_times, epoch.time)
    unobserved = (epoch.time >= 14.9) & (epoch.time <= 15.1)
    calls = []

    def spy(*args, **settings):
        calls.append(settings)
        return Carey_candidate_detector(*args, **settings)

    monkeypatch.setattr(swr_detectors, "Carey_candidate_detector", spy)

    events = run_carey_detector(
        epoch.time,
        epoch.band,
        counts,
        epoch.speed,
        FS,
        unobserved=unobserved,
        theta_lfp=epoch.theta,
    )

    (settings,) = calls
    np.testing.assert_array_equal(settings.pop("normalization_mask"), ~unobserved)
    np.testing.assert_array_equal(settings.pop("theta_lfp"), epoch.theta)
    assert settings == CAREY_SETTINGS
    assert isinstance(events, pd.DataFrame)
    assert len(events) == len(INJECTED_RIPPLE_TIMES) - 1
    assert events.attrs["n_dropped_overlapping_unobserved"] == 1
    assert not _overlapping(events, 14.9, 15.1).any()
    np.testing.assert_array_equal(events.index, np.arange(1, len(events) + 1))
    assert events.index.name == "event_number"


def test_no_event_spans_a_nan_stretch_or_a_gap_and_neither_is_observed():
    """NaN band over the 10 s event, a 20 ms timestamp gap in the 20 s one."""
    epoch = _simulated_epoch()
    keep = (epoch.time < 19.990) | (epoch.time > 20.010)
    time = epoch.time[keep]
    band = epoch.band[keep].copy()
    nan_rows = (time >= 9.9) & (time <= 10.1)
    band[nan_rows] = np.nan
    counts = tetrode_spike_counts(epoch.spike_times, time)
    unobserved = _no_mask(time.size)

    theta = epoch.theta[keep]
    events = run_carey_detector(
        time,
        band,
        counts,
        epoch.speed[keep],
        FS,
        unobserved=unobserved,
        theta_lfp=theta,
    )
    stretches = carey_observed_stretches(time, band, counts, theta, unobserved)

    assert isinstance(events, pd.DataFrame)
    assert not _overlapping(events, 9.9, 10.1).any()
    spans_gap = (events["start_time"] < 19.990) & (events["end_time"] > 20.010)
    assert not spans_gap.any()
    starts_s, ends_s = time[stretches[:, 0]], time[stretches[:, 1] - 1]
    assert not ((starts_s <= 10.1) & (ends_s >= 9.9)).any()
    assert not ((starts_s < 19.990) & (ends_s > 20.010)).any()
    np.testing.assert_allclose(
        np.column_stack([starts_s, ends_s]),
        [[0.0, 9.899], [10.101, 19.989], [20.011, 29.999]],
    )
    # a spike in the gap is not counted on the sample before it
    before_gap = np.flatnonzero(time == epoch.time[19_989])[0]
    np.testing.assert_array_equal(counts[before_gap], epoch.multiunit[19_989])


def test_observed_stretches_drop_short_blocks_and_the_mask():
    """A block shorter than the minimum duration is unobserved; so is the mask.

    The mask splits a block without shortening what is left below the minimum:
    Carey splits its blocks only at NaN rows and gaps, so a short piece left by
    the mask is still observed.
    """
    time = np.arange(1_000) / FS
    band = np.ones((1_000, 1))
    band[100] = np.nan  # rows 0-99 stay, a 100-sample block
    band[110] = np.nan  # rows 101-109: 9 samples, under the 20 the minimum spans
    counts = np.zeros((1_000, 5), dtype=int)
    theta = np.ones(1_000)
    unobserved = np.zeros(1_000, dtype=bool)
    unobserved[500:990] = True  # leaves rows 990-999, 10 samples

    stretches = carey_observed_stretches(time, band, counts, theta, unobserved)

    np.testing.assert_array_equal(stretches, [[0, 100], [111, 500], [990, 1_000]])


def test_a_short_theta_run_is_not_observed():
    """The theta filter needs more than its pad length (15 samples): a run of
    finite theta samples no longer than that is missing to the detector, and
    so is a NaN theta sample."""
    time = np.arange(1_000) / FS
    band = np.ones((1_000, 1))
    counts = np.zeros((1_000, 5), dtype=int)
    theta = np.ones(1_000)
    theta[[200, 216]] = np.nan  # rows 201-215: 15 samples, too short to filter
    unobserved = np.zeros(1_000, dtype=bool)

    stretches = carey_observed_stretches(time, band, counts, theta, unobserved)

    np.testing.assert_array_equal(stretches, [[0, 200], [217, 1_000]])


# ---------------------------------------------------------------------------
# The theta gate
# ---------------------------------------------------------------------------


def _detect_with_theta(theta: NDArray, unobserved: NDArray | None = None):
    epoch = _simulated_epoch()
    counts = tetrode_spike_counts(epoch.spike_times, epoch.time)
    return run_carey_detector(
        epoch.time,
        epoch.band,
        counts,
        epoch.speed,
        FS,
        unobserved=_no_mask(epoch.time.size) if unobserved is None else unobserved,
        theta_lfp=theta,
    )


def test_a_candidate_during_strong_theta_is_not_accepted():
    """Strong theta over 14-16 s (2 of 30 s: z about 3.7) removes the 15 s
    event alone; with the quiet channel it is found."""
    epoch = _simulated_epoch()

    quiet = _detect_with_theta(_theta(epoch.time, []))
    strong = _detect_with_theta(_theta(epoch.time, [(14.0, 16.0)]))

    assert isinstance(quiet, pd.DataFrame) and isinstance(strong, pd.DataFrame)
    assert _overlapping(quiet, 14.9, 15.1).sum() == 1
    assert not _overlapping(strong, 13.0, 17.0).any()
    assert len(strong) == len(quiet) - 1


def test_the_theta_z_score_is_over_the_whole_record_given():
    """The same strong theta at 14-16 s, and more of it at 0.5-4 s and 26-29.5 s:
    9 of the 30 s are strong, so their z-score is about 1.5, under 2, and the
    15 s event is kept. Theta far from it decides its fate, so the statistics
    are those of the whole record."""
    epoch = _simulated_epoch()

    events = _detect_with_theta(
        _theta(epoch.time, [(0.5, 4.0), (14.0, 16.0), (26.0, 29.5)])
    )

    assert isinstance(events, pd.DataFrame)
    assert _overlapping(events, 14.9, 15.1).sum() == 1


def test_masked_samples_leave_the_theta_z_score():
    """As the package treats them: the unobserved samples are out of the theta
    envelope's mean and standard deviation (``normalization_mask``). Masking
    the far theta leaves 2 strong seconds in 21.5, so the 15 s event is
    removed again."""
    epoch = _simulated_epoch()
    elapsed = epoch.time - epoch.time[0]
    unobserved = ((elapsed >= 0.5) & (elapsed <= 4.0)) | (
        (elapsed >= 26.0) & (elapsed <= 29.5)
    )

    events = _detect_with_theta(
        _theta(epoch.time, [(0.5, 4.0), (14.0, 16.0), (26.0, 29.5)]), unobserved
    )

    assert isinstance(events, pd.DataFrame)
    assert not _overlapping(events, 13.0, 17.0).any()
    assert _overlapping(events, 9.9, 10.1).sum() == 1


@pytest.mark.parametrize("theta", [None, "all_nan"])
def test_an_epoch_with_no_theta_signal_is_refused(theta):
    """Not run without the gate: no theta channel, or one with no finite sample."""
    epoch = _simulated_epoch()
    if theta == "all_nan":
        theta = np.full(epoch.time.size, np.nan)

    with pytest.raises(MissingCareyInputError, match="theta"):
        _detect_with_theta(theta)


# ---------------------------------------------------------------------------
# One ripple channel
# ---------------------------------------------------------------------------


def test_more_than_one_ripple_channel_is_refused():
    epoch = _simulated_epoch()
    counts = tetrode_spike_counts(epoch.spike_times, epoch.time)

    with pytest.raises(MissingCareyInputError, match="one ripple channel"):
        run_carey_detector(
            epoch.time,
            np.column_stack([epoch.band[:, 0], epoch.band[:, 0]]),
            counts,
            epoch.speed,
            FS,
            unobserved=_no_mask(epoch.time.size),
            theta_lfp=epoch.theta,
        )


def test_the_ripple_channel_is_exactly_the_given_electrodes_column():
    band = np.arange(12, dtype=float).reshape(4, 3)

    column = carey_ripple_channel(band, np.array([2, 5, 9]), 5)

    np.testing.assert_array_equal(column, band[:, [1]])


def test_a_ripple_channel_not_in_the_band_is_refused():
    with pytest.raises(MissingCareyInputError, match="electrode 7"):
        carey_ripple_channel(np.zeros((4, 3)), np.array([2, 5, 9]), 7)


# ---------------------------------------------------------------------------
# The rule a Carey run is checked against
# ---------------------------------------------------------------------------


def test_a_run_made_by_the_current_rule_passes():
    assert carey_rule_problem(carey_rule()) is None


def test_a_run_without_the_theta_gate_or_the_one_channel_is_refused():
    """The settings of run fa6537e48bcf, made before the gate: no theta
    settings, no channel rule and no theta source."""
    old = {
        "carey_settings": {
            name: value
            for name, value in carey_rule()["carey_settings"].items()
            if name not in ("theta_band", "theta_threshold")
        },
        "adaptations": ["no theta restriction"],
    }

    problem = carey_rule_problem(old)

    assert problem is not None
    assert "carey_settings" in problem
    assert "ripple_channel_rule" in problem
    assert "theta_source" in problem


# ---------------------------------------------------------------------------
# The package's errors are returned, not an empty table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_tetrodes", "has_spikes", "message"),
    [
        (4, True, "minimum_active_units is 5 but multiunit has 4"),
        (N_TETRODES, False, "multiunit contains no spikes"),
    ],
)
def test_too_few_tetrodes_or_no_spikes_is_the_package_error(
    n_tetrodes, has_spikes, message
):
    epoch = _simulated_epoch()
    counts = tetrode_spike_counts(epoch.spike_times[:n_tetrodes], epoch.time)
    if not has_spikes:
        counts = np.zeros_like(counts)

    result = run_carey_detector(
        epoch.time,
        epoch.band,
        counts,
        epoch.speed,
        FS,
        unobserved=_no_mask(epoch.time.size),
        theta_lfp=epoch.theta,
    )

    assert isinstance(result, ValueError)
    assert message in str(result)


# --- _mask_intervals before it read contiguous_true_runs (frozen at ba2961a5) --
# The mask's runs were read through ``gap_free_stretches`` on a NaN-for-False
# column, which also splits a run at a timestamp gap. This is that function as
# it was, copied verbatim (docstring dropped). The gap holds no sample, so the
# events Carey keeps, which begin and end on samples, are the same either way.


def _frozen_mask_intervals(time: NDArray, mask: NDArray[np.bool_]) -> pd.DataFrame:
    runs = swr_detectors.gap_free_stretches(time, np.where(mask, 0.0, np.nan))
    return pd.DataFrame(
        {"start_time": time[runs[:, 0]], "end_time": time[runs[:, 1] - 1]},
        dtype=np.float64,
    )


def test_mask_runs_drop_the_events_the_gap_split_runs_dropped():
    """Same kept events and drop count, with runs spanning gaps or not."""
    rng = np.random.default_rng(5)
    n_spanning = 0
    for _ in range(200):
        n_time = int(rng.integers(2, 400))
        steps = np.full(n_time - 1, 0.001)
        gaps = rng.random(n_time - 1) < 0.03
        steps[gaps] = rng.uniform(0.002, 0.5, gaps.sum())
        time = np.concatenate([[0.0], np.cumsum(steps)])
        mask = rng.random(n_time) < rng.choice([0.0, 0.05, 0.5, 0.95, 1.0])
        first = rng.integers(0, n_time, 50)
        last = np.minimum(first + rng.integers(0, 40, 50), n_time - 1)
        events = pd.DataFrame(
            {"start_time": time[first], "end_time": time[last], "peak": first},
            index=pd.RangeIndex(1, 51, name="event_number"),
        )

        old_runs = _frozen_mask_intervals(time, mask)
        new_runs = swr_detectors._mask_intervals(time, mask)
        n_spanning += len(new_runs) < len(old_runs)
        old_kept, old_dropped = swr_detectors.drop_overlapping_events(events, old_runs)
        new_kept, new_dropped = swr_detectors.drop_overlapping_events(events, new_runs)
        assert new_dropped == old_dropped
        pd.testing.assert_frame_equal(new_kept, old_kept, check_exact=True)
    assert n_spanning > 0  # some masked runs did span a gap
