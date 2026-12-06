"""The events summary's builder ``reported/events/class_structure.py``: the classes' structure: states by signal, the modes and the steps.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.data_loaders.epoch_register import analyzed_animals
from continuum_swr_replay.reported.events import (
    class_structure,
    common,
)
from tests.support._events_values import (
    _by_key,
    _numbers,
    step_fits,
)


def test_state_by_signal_values_are_the_two_shares_at_each_detection_level():
    """For ripple power and MUA, the share of non-local and of Local time at or
    above the detection level (2 z both), each with its animal range, tagged to
    question 2b.5 and no figure; the analysis test's table."""
    from tests.analysis.event_properties.test_state_by_signal import _stored

    epochs = {
        ("a", "1"): {(-1.0, "local"): 2, (0.0, "local"): 2, (0.0, "non_local"): 1,
                     (2.0, "non_local"): 3},
        ("b", "1"): {(1.0, "local"): 1, (3.0, "local"): 1, (3.0, "non_local"): 1},
    }  # fmt: skip
    ripple = _stored(epochs)
    counts = pd.concat([ripple, ripple.assign(signal="mua")], ignore_index=True)
    values = _by_key(class_structure.state_by_signal_values(counts, "s"))
    assert len(values) == 2 * 2 * 3
    for word in ("ripple", "mua"):
        assert values[f"{word}_nonlocal_share_at_detection_level"].value == (
            pytest.approx((3 / 4 + 1) / 2)
        )
        assert values[f"{word}_local_share_at_detection_level"].value == (
            pytest.approx(1 / 4)
        )
        assert values[f"{word}_local_share_at_detection_level_animal_max"].value == (
            pytest.approx(0.5)
        )
    assert {v.figures for v in values.values()} == {()}
    assert {v.questions for v in values.values()} == {("2b.5",)}


def test_class_distribution_values_count_the_animals_with_one_mode():
    animals = list(analyzed_animals())
    distribution = pd.DataFrame(
        {
            "animal": [*animals, "pooled", animals[0]],
            "power": ["peak"] * len(animals) + ["peak", "mean"],
            "dip_p": [0.5, 0.6, 0.01, 0.9, 0.04, 0.9, 0.9],
            "main_mode_z": [1.0, 2.0, 0.9, 1.5, 1.2, 9.0, -9.0],
        }
    )
    assert _numbers(class_structure.class_distribution_values(distribution, "s")) == {
        "ripple_peak_animals_unimodal": 3,
        "ripple_peak_mode_animal_min": 0.9,
        "ripple_peak_mode_animal_max": 2.0,
    }
    with pytest.raises(ValueError, match="one row for each of 5 animals"):
        class_structure.class_distribution_values(distribution.iloc[1:], "s")


def _signal_counts() -> pd.DataFrame:
    """Each analyzed animal (i = 0 to 4), one epoch: by ripple power, 100 bins
    below 2 z of which i + 1 non-local and 100 above of which 9 - i; by MUA,
    100 bins below 2 z of which 2 non-local and 10 above of which i + 1."""
    rows = []
    for i, animal in enumerate(analyzed_animals()):
        for signal, cells in (
            ("ripple_power", ((-np.inf, 2.0, 100, i + 1), (2.0, np.inf, 100, 9 - i))),
            ("mua", ((-np.inf, 2.0, 100, 2), (2.0, np.inf, 10, i + 1))),
        ):
            for low, high, n_bins, n_nonlocal in cells:
                rows += [
                    (f"{animal}_e", animal, signal, low, high, 0.0, 0.2, n_bins - n_nonlocal),
                    (f"{animal}_e", animal, signal, low, high, 0.8, 1.0, n_nonlocal),
                ]  # fmt: skip
    return pd.DataFrame(
        rows,
        columns=[
            "epoch_id", "animal", "signal", "signal_low", "signal_high",
            "probability_low", "probability_high", "n_bins",
        ],
    )  # fmt: skip


def test_nonlocal_power_values_give_the_share_of_nonlocal_time_below_the_threshold():
    assert _numbers(class_structure.nonlocal_power_values(_signal_counts(), "s")) == {
        "nonlocal_time_below_swr_threshold_fraction": pytest.approx(0.3),
        "nonlocal_time_below_swr_threshold_fraction_animal_min": pytest.approx(0.1),
        "nonlocal_time_below_swr_threshold_fraction_animal_max": pytest.approx(0.5),
    }


def test_nonlocal_mua_values_give_the_share_above_the_level_and_below_it():
    """Above 2 z of MUA, (i + 1) / 10 of the bins are non-local; of the
    non-local bins, 2 / (2 + i + 1) have MUA below 2 z. Tagged with the MUA
    panel of Figure 2's supplement."""
    values = _by_key(class_structure.nonlocal_mua_values(_signal_counts(), "s"))
    below = [2 / (3 + i) for i in range(5)]
    assert {k: v.value for k, v in values.items()} == {
        "nonlocal_share_mua_above_level": pytest.approx(0.3),
        "nonlocal_share_mua_above_level_animal_min": pytest.approx(0.1),
        "nonlocal_share_mua_above_level_animal_max": pytest.approx(0.5),
        "nonlocal_time_below_mua_level_fraction": pytest.approx(np.mean(below)),
        "nonlocal_time_below_mua_level_fraction_animal_min": pytest.approx(min(below)),
        "nonlocal_time_below_mua_level_fraction_animal_max": pytest.approx(max(below)),
        "mua_level_z": 2.0,
    }
    assert {v.figures for v in values.values()} == {common.TAGS["nonlocal_mua"].figures}
    assert "2 z" in values["nonlocal_share_mua_above_level"].description


def test_class_step_values_name_the_properties_with_the_most_steps():
    animals = list(analyzed_animals())
    steps = step_fits()
    values = _by_key(class_structure.class_step_values(steps, "s"))
    assert {key: value.value for key, value in values.items()} == {
        "step_other_properties_criterion_animals_max": 3,
    }
    description = values["step_other_properties_criterion_animals_max"].description
    assert description.endswith("attained by spatial extent, replay speed")
    # spike evidence's step has its own builder: it alone reads the spike-evidence run
    evidence = _by_key(class_structure.class_step_evidence_values(steps, "s"))
    assert {key: value.value for key, value in evidence.items()} == {
        "step_evidence_criterion_animals": 2,
        "step_evidence_criterion_animals_same_sign": 4,
        "step_evidence_criterion_share_median": 0.3,
    }
    assert {value.function for value in evidence.values()} == {
        "class_step_evidence_values"
    }
    for build in (
        class_structure.class_step_values,
        class_structure.class_step_evidence_values,
    ):
        with pytest.raises(ValueError, match="one fit for each of 5 animals"):
            build(steps[steps.animal != animals[0]], "s")
