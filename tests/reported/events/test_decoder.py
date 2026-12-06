"""The events summary's builder ``reported/events/decoder.py``: the decoder's accuracy, state fractions and calibration.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.reported.events import (
    common,
    decoder,
)
from tests.support._events_values import (
    NAN,
    _by_key,
    _numbers,
)


def _quality_sessions() -> pd.DataFrame:
    """Four sessions, two of animal a (errors 1 and 9) and two of b (3 and
    none); every state fraction distinct, so a fraction filed under another
    state or movement fails. b's second session has no immobile bin."""
    return pd.DataFrame(
        {
            "animal": ["a", "a", "b", "b"],
            "day": [1, 2, 1, 2],
            "epoch": "02_r1",
            "median_error_cm": [1.0, 9.0, 3.0, NAN],
            "moving_Local_prob": [0.9, 0.8, 0.7, 0.95],
            "moving_No-Spike_prob": [0.05, 0.1, 0.2, 0.0],
            "moving_Non-Local_Continuous_prob": [0.03, 0.06, 0.07, 0.01],
            "moving_Non-Local_Fragmented_prob": [0.02, 0.04, 0.03, 0.04],
            "immobile_Local_prob": [0.5, 0.3, 0.4, NAN],
            "immobile_No-Spike_prob": [0.2, 0.3, 0.25, NAN],
            "immobile_Non-Local_Continuous_prob": [0.21, 0.22, 0.23, NAN],
            "immobile_Non-Local_Fragmented_prob": [0.09, 0.18, 0.12, NAN],
        }
    )


def test_decoding_error_values_are_the_median_over_sessions_with_an_error():
    numbers = _numbers(decoder.decoding_error_values(_quality_sessions(), "s"))
    # a's median of 1 and 9 is 5, b's only error 3: their mean 4 (the median
    # over the three pooled sessions would be 3)
    assert numbers == {"decoding_error_median_cm": 4.0, "decoding_error_sessions": 3}


def test_state_fraction_values_name_each_movement_and_state():
    numbers = _numbers(
        decoder.state_fraction_values(_quality_sessions(), "s")
        + decoder.immobile_state_fraction_values(_quality_sessions(), "s")
    )
    assert numbers == {
        # each animal's mean over its sessions, then the mean over animals:
        # moving Local a (0.9, 0.8) 0.85, b (0.7, 0.95) 0.825
        "state_fraction_moving_local": pytest.approx((0.85 + 0.825) / 2),
        "state_fraction_moving_no_spike": pytest.approx((0.075 + 0.1) / 2),
        "state_fraction_moving_continuous": pytest.approx((0.045 + 0.04) / 2),
        "state_fraction_moving_fragmented": pytest.approx((0.03 + 0.035) / 2),
        # immobile: b's session without an immobile bin is not one of its
        # sessions, so b's value is its first session's
        "state_fraction_immobile_local": pytest.approx((0.4 + 0.4) / 2),
        "state_fraction_immobile_no_spike": pytest.approx((0.25 + 0.25) / 2),
        "state_fraction_immobile_continuous": pytest.approx((0.215 + 0.23) / 2),
        "state_fraction_immobile_fragmented": pytest.approx((0.135 + 0.12) / 2),
    }
    values = _by_key(
        decoder.state_fraction_values(_quality_sessions(), "s")
        + decoder.immobile_state_fraction_values(_quality_sessions(), "s")
    )
    for key, value in values.items():
        if "_immobile_" in key:
            assert value.figures == common.TAGS["state_fractions_immobile"].figures
            assert "inside a well visit" in value.description
        else:
            assert value.figures == common.TAGS["state_fractions"].figures


def test_calibration_values_are_each_bins_mean_over_animals_of_session_medians():
    """Animal a has three sessions, with distances 10 - k, 20 - k and 60 - k in
    bin k: its value is their median, 20 - k (their mean would be 30 - k);
    animal b has one, 5 - k/2. The value is the mean over animals, not over the
    four sessions pooled, with the smallest and largest animal."""
    centers = (np.arange(10) + 0.5) / 10
    rows = [
        {"animal": animal, "day": 1, "epoch": epoch, "prob_bin_center": c,
         "median_error_cm": value(k)}
        for animal, epoch, value in (
            ("a", 1, lambda k: 10.0 - k),
            ("a", 2, lambda k: 20.0 - k),
            ("a", 3, lambda k: 60.0 - k),
            ("b", 1, lambda k: 5.0 - k / 2),
        )
        for k, c in enumerate(centers)
    ]  # fmt: skip
    calibration = pd.DataFrame(rows).sample(frac=1.0, random_state=0)

    values = _by_key(decoder.calibration_values(calibration, "s"))

    for k, word in enumerate(decoder.CALIBRATION_BINS):
        key = f"calibration_error_bin_{word}"
        a, b = 20.0 - k, 5.0 - k / 2
        assert values[key].value == pytest.approx((a + b) / 2)
        assert values[f"{key}_animal_min"].value == pytest.approx(min(a, b))
        assert values[f"{key}_animal_max"].value == pytest.approx(max(a, b))
    description = values["calibration_error_bin_one"].description
    assert "centered on 0.05 (bin 1 of 10)" in description
    assert "mean over animals" in description and "calibrat" not in description
    assert {v.figures for v in values.values()} == {("S2d",)}
    with pytest.raises(ValueError, match="has 9 bins, not 10"):
        decoder.calibration_values(
            calibration[calibration["prob_bin_center"] != centers[3]], "s"
        )
