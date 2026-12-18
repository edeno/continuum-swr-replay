"""Every threshold of the visit, tracking and noise rules, at exactly its value
and just either side of it, on the functions the run of analysis-only intervals
and the session cache call (``analysis_only_run.visit_rule_intervals``,
``visit_end_rule.classify_session_bouts``, ``noise_rules.same_size_mark_blocks``,
``analysis_exclusions.epoch_exclusions``). Each test's name says which side of
the threshold is in and which is out. The DeepLabCut likelihood (0.95) is in
``test_visit_rules.py`` beside the missing-likelihood rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.event_definition import noise_rules as nr
from continuum_swr_replay.analysis.event_definition import visit_rules as vr

EPS = 1e-9
PORT_XY = np.array([[0.0, 0.0]] + [[500.0, 500.0]] * 5)


# ---------------------------------------------------------------- rule 1


def _second_bout(distance_cm: float, angle_deg: float) -> pd.DataFrame:
    """Rule 1 on a visit of two bouts at port 0: a real poke at the port point,
    then a bout `distance_cm` from it pointing `angle_deg` away."""
    bouts = pd.DataFrame(
        {"start_time": [10.0, 15.0], "end_time": [11.0, 16.0], "port": [0, 0]}
    )
    geometry = pd.DataFrame(
        {
            "head_x_median": [0.0, -distance_cm],
            "head_y_median": [0.0, 0.0],
            "angle_from_port_deg": [0.0, angle_deg],
            "filled_in": [False, False],
            "n_samples": [50, 50],
        }
    )
    return vr.turned_around_bouts(bouts, geometry, PORT_XY).iloc[1]


def test_turned_around_distance_12_cm_is_a_real_poke_and_above_it_is_turned_around():
    assert vr.TURNED_AROUND_DISTANCE_CM == 12.0
    at = _second_bout(12.0, 180.0)
    assert at["distance_from_port_cm"] == 12.0
    assert at["is_real"] and not at["is_turned_around"]
    below = _second_bout(12.0 - EPS, 180.0)
    assert below["is_real"] and not below["is_turned_around"]
    above = _second_bout(12.0 + EPS, 180.0)
    assert not above["is_real"] and above["is_turned_around"]


def test_turned_around_angle_90_degrees_is_kept_and_above_it_is_turned_around():
    assert vr.TURNED_AROUND_ANGLE_DEG == 90.0
    assert not _second_bout(20.0, 90.0)["is_turned_around"]
    assert not _second_bout(20.0, 90.0 - EPS)["is_turned_around"]
    assert _second_bout(20.0, 90.0 + EPS)["is_turned_around"]


# ---------------------------------------------------------------- rule 2

DT = 0.02
TIME = np.round(np.arange(0.0, 40.0, DT), 6)


def _excursion(distance_cm: float, n_samples: int) -> pd.DataFrame:
    """A visit at port 0 from 10 to 30 s, a return poke at 25 s; from 15 s the
    animal is `distance_cm` along the track from the well for `n_samples`
    samples (of 0.02 s), else at the well."""
    distance = np.zeros((TIME.size, 6))
    first = int(round(15.0 / DT))
    distance[first : first + n_samples, 0] = distance_cm
    bouts = pd.DataFrame(
        {"start_time": [10.0, 25.0], "end_time": [11.0, 30.0], "port": [0, 0]}
    )
    visits = pd.DataFrame(
        {"port": [0], "arrival_time": [10.0], "departure_time": [30.0]}
    )
    return vr.excursion_intervals(TIME, distance, bouts, np.array([True, True]), visits)


def test_time_away_beyond_50_cm_is_far_at_50_cm_it_is_not():
    assert vr.EXCURSION_DISTANCE_CM == 50.0
    assert _excursion(50.0, 60).empty
    assert _excursion(50.0 - EPS, 60).empty
    assert len(_excursion(50.0 + EPS, 60)) == 1


def test_time_away_for_1_s_is_masked_one_sample_less_is_not():
    assert vr.EXCURSION_MIN_DURATION_S == 1.0
    n = int(round(1.0 / DT))  # 50 samples of 0.02 s
    masked = _excursion(60.0, n)
    assert len(masked) == 1 and masked["far_duration_s"].iloc[0] == pytest.approx(1.0)
    assert len(_excursion(60.0, n + 1)) == 1
    assert _excursion(60.0, n - 1).empty


# ---------------------------------------------------------------- rule 3


def _stretch(duration_s: float, displacement_cm: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start_s": [100.0],
            "end_s": [100.0 + duration_s],
            "duration_s": [duration_s],
            "displacement_cm": [displacement_cm],
        }
    )


def _tracked(stretches, pokes=(), heads=()) -> pd.DataFrame:
    return vr.tracking_intervals(
        stretches, vr.camera_gaps(np.zeros(1)), np.asarray(pokes), np.asarray(heads)
    )


def test_a_lost_stretch_of_2_s_that_moved_is_masked_one_shorter_is_not():
    assert vr.LOST_STRETCH_MIN_DURATION_S == 2.0
    assert list(_tracked(_stretch(2.0, 30.0))["reason"]) == ["lost_tracking_moved"]
    assert len(_tracked(_stretch(2.0 + EPS, 30.0))) == 1
    assert _tracked(_stretch(2.0 - EPS, 30.0)).empty


def test_a_long_lost_stretch_whose_ends_are_10_cm_apart_is_masked_closer_is_not():
    assert vr.LOST_STRETCH_MIN_DISPLACEMENT_CM == 10.0
    assert len(_tracked(_stretch(3.0, 10.0))) == 1
    assert len(_tracked(_stretch(3.0, 10.0 + EPS))) == 1
    assert _tracked(_stretch(3.0, 10.0 - EPS)).empty


def test_a_first_poke_with_the_head_beyond_10_cm_masks_its_stretch_at_10_cm_not():
    assert vr.LOST_AT_POKE_MIN_HEAD_DISTANCE_CM == 10.0
    short = _stretch(0.1, 0.0)  # neither long nor moved
    assert _tracked(short, [100.05], [10.0]).empty
    assert _tracked(short, [100.05], [10.0 - EPS]).empty
    held = _tracked(short, [100.05], [10.0 + EPS])
    assert list(held["reason"]) == ["lost_tracking_at_first_poke"]


def _closest_bout(distance_cm: float) -> pd.DataFrame:
    """The rule on one visit at port 0 whose closest bout is `distance_cm`
    from the port point (the other one far)."""
    bouts = pd.DataFrame(
        {
            "start_time": [10.0, 15.0],
            "end_time": [11.0, 16.0],
            "port": [0, 0],
            "distance_from_port_cm": [distance_cm, 47.0],
        }
    )
    visits = pd.DataFrame(
        {"port": [0], "arrival_time": [10.0], "departure_time": [16.0]}
    )
    return vr.head_never_at_port_intervals(bouts, visits)


def test_a_visit_whose_closest_bout_is_12_cm_away_is_kept_farther_is_labeled():
    assert vr.HEAD_AT_PORT_MAX_CM == vr.TURNED_AROUND_DISTANCE_CM == 12.0
    assert _closest_bout(12.0).empty
    assert _closest_bout(12.0 - EPS).empty
    assert list(_closest_bout(12.0 + EPS)["reason"]) == ["head_never_at_port"]


def test_a_camera_step_of_0_5_s_is_a_gap_a_shorter_one_is_not():
    assert vr.CAMERA_GAP_MIN_S == 0.5
    assert len(vr.camera_gaps(np.array([100.0, 100.5]))) == 1
    assert len(vr.camera_gaps(np.array([100.0, 100.5 + EPS]))) == 1
    assert vr.camera_gaps(np.array([100.0, 100.5 - 1e-6])).empty


# ---------------------------------------------------------------- noise rule N2


def _n2(levels: dict[int, float], n_tetrodes: int = 3) -> pd.DataFrame:
    """N2 on 40 windows where every tetrode's excess is 0 but at the windows
    of `levels` (window -> excess on every tetrode)."""
    counts = np.zeros((n_tetrodes, 40))
    for window, level in levels.items():
        counts[:, window] = level
    return nr.same_size_mark_blocks(
        100.0 + np.arange(40.0),
        counts,
        np.arange(n_tetrodes),
        np.zeros(n_tetrodes, dtype=np.int64),
    )


def test_n2_core_of_15_for_5_windows_fires_below_15_or_for_4_windows_not():
    assert (nr.N2_CORE, nr.NOISE_CORE_RUN) == (15.0, 5)
    core = range(10, 15)
    assert len(_n2(dict.fromkeys(core, 15.0))) == 1
    assert len(_n2(dict.fromkeys(core, 15.0 + EPS))) == 1
    assert _n2(dict.fromkeys(core, 15.0 - EPS)).empty
    assert _n2(dict.fromkeys(range(10, 14), 15.0)).empty


def test_n2_extension_level_7_5_extends_a_block_below_it_does_not():
    assert nr.N2_EXT == 7.5
    core = dict.fromkeys(range(10, 15), 20.0)
    assert _n2({**core, 15: 7.5})["n_windows"].tolist() == [6]
    assert _n2({**core, 15: 7.5 + EPS})["n_windows"].tolist() == [6]
    assert _n2({**core, 15: 7.5 - EPS})["n_windows"].tolist() == [5]


def test_n2_needs_3_tetrodes_up_to_20_and_15_percent_above():
    assert (nr.N2_MIN_TETRODES, nr.N2_FRAC) == (3, 0.15)
    assert nr.n2_tetrodes_needed(20) == 3  # 0.15 * 20 = 3 exactly
    assert nr.n2_tetrodes_needed(21) == 4  # ceil(3.15)
    assert nr.n2_tetrodes_needed(5) == 3


# ---------------------------------------------------------------- the reach


def _labeled(reason: str, window_end: float) -> str:
    intervals = ax.widened(
        pd.DataFrame({"start_time": [10.0], "end_time": [11.0], "reason": [reason]})
    )
    return str(
        ax.exclusion_labels(np.array([9.0]), np.array([window_end]), intervals)[0]
    )


def test_n2_reaches_0_3_s_a_window_ending_there_is_labeled_one_before_is_not():
    assert ax.REACH_S["noise_n2"] == 0.3
    assert _labeled("noise_n2", 10.0 - 0.3) == "noise_n2"
    assert _labeled("noise_n2", 10.0 - 0.3 + EPS) == "noise_n2"
    assert _labeled("noise_n2", 10.0 - 0.3 - EPS) == ""


def test_a_behavioral_reason_reaches_nothing_a_window_ending_at_it_is_labeled():
    assert ax.REACH_S["camera_gap"] == 0.0
    assert _labeled("camera_gap", 10.0) == "camera_gap"
    assert _labeled("camera_gap", 10.0 - EPS) == ""
