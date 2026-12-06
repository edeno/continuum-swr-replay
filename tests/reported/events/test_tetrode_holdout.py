"""The events summary's builder ``reported/events/tetrode_holdout.py``: the held-out tetrode score, participation and the likelihood advantage.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_properties import low_rate_places
from continuum_swr_replay.reported.events import (
    tetrode_holdout,
)
from tests.support._events_values import (
    _by_key,
    _events,
    _numbers,
)


def _windows(rows) -> pd.DataFrame:
    """One epoch per animal: (animal, group, kind, participation, spike rate)."""
    return pd.DataFrame(
        rows, columns=["animal", "group", "kind", "participation", "spike_rate_hz"]
    ).assign(epoch_id=lambda t: t["animal"] + "1")


def test_participation_values_name_each_group_window_and_measure():
    table = _windows(
        [
            ("a", "no SWR", "event", 0.6, 300.0),
            ("a", "no SWR", "control", 0.3, 100.0),
            ("b", "no SWR", "event", 0.4, 200.0),
            ("b", "no SWR", "control", 0.5, 100.0),
            ("a", "SWR", "event", 0.8, 900.0),
            ("a", "SWR", "control", 0.3, 100.0),
            ("b", "SWR", "event", 0.6, 700.0),
            ("b", "SWR", "control", 0.4, 100.0),
            # an event with no control
            ("b", "SWR", "event", 0.6, 700.0),
        ]
    )
    numbers = _numbers(tetrode_holdout.participation_values(table, "s"))
    assert numbers["non_swr_event_participation"] == pytest.approx(0.5)
    assert numbers["non_swr_control_participation"] == pytest.approx(0.4)
    assert numbers["non_swr_participation_animals_above_rest"] == 1
    assert numbers["non_swr_spike_rate_hz_animals_above_rest"] == 2
    assert numbers["swr_event_spike_rate_hz"] == pytest.approx(800.0)
    assert numbers["swr_participation_animals"] == 2
    assert numbers["participation_events_without_control"] == 1


def test_likelihood_advantage_values_are_the_animal_mean_and_its_interval():
    table = pd.DataFrame(
        {
            "animal": ["a", "a", "b", "b", "c", "a", "b", "c"],
            "epoch_id": ["a1", "a1", "b1", "b1", "c1", "a1", "b1", "c1"],
            "group": ["no SWR"] * 5 + ["SWR"] * 3,
            "D_spike": [0.2, 0.4, 0.5, np.nan, 0.9, 1.0, 1.2, 1.4],
        }
    )
    numbers = _numbers(tetrode_holdout.likelihood_advantage_values(table, "s"))
    # no SWR: a 0.3, b 0.5 (its NaN unscored), c 0.9
    assert numbers["non_swr_likelihood_advantage_per_spike"] == pytest.approx(
        (0.3 + 0.5 + 0.9) / 3
    )
    assert numbers["non_swr_likelihood_advantage_events"] == 5
    assert numbers["non_swr_likelihood_advantage_events_scored"] == 4
    assert numbers["swr_likelihood_advantage_per_spike"] == pytest.approx(1.2)
    assert (
        numbers["swr_likelihood_advantage_per_spike_ci_low"]
        < 1.2
        < numbers["swr_likelihood_advantage_per_spike_ci_high"]
    )


def test_tetrode_holdout_values_name_each_estimate_and_group():
    rows = []
    for animal, epoch, gain in (("a", "a1", 0.4), ("b", "b1", 0.6), ("c", "c1", 0.8)):
        for group in ("no SWR", "SWR"):
            for kind, value in (("event", gain), ("control", 0.0)):
                rows.append(
                    {
                        "animal": animal,
                        "epoch_id": epoch,
                        "group": group,
                        "kind": kind,
                        "gain_per_spike": value,
                        "spiking_gain_per_spike": value + 0.1,
                        "silent_gain_per_spike": -0.1,
                        "agreement_per_spike": value / 2,
                    }
                )
    values = tetrode_holdout.tetrode_holdout_values(pd.DataFrame(rows), "s")
    numbers = _numbers(values)
    by_key = _by_key(values)
    # Figure 2i and the supplement's panel S2g draw the events' gain, S2g
    # alone its parts in the bins with and without a spike; no figure draws
    # the controls' gain or the agreement
    agreement = {k for k in by_key if "agreement" in k or "control" in k}
    assert {by_key[k].figures for k in agreement} == {()}
    parts = {k for k in by_key if "spiking" in k or "silent" in k}
    assert {by_key[k].figures for k in parts} == {("S2i",)}
    assert {v.figures for k, v in by_key.items() if k not in agreement | parts} == {
        ("2j", "S2i")
    }
    assert {v.questions for v in values} == {("2c.3",)}
    assert numbers["non_swr_heldout_gain_per_spike"] == pytest.approx(0.6)
    assert numbers["swr_heldout_spiking_gain_per_spike"] == pytest.approx(0.7)
    assert numbers["swr_heldout_silent_gain_per_spike"] == pytest.approx(-0.1)
    silent = by_key["non_swr_heldout_silent_gain_per_spike"].description
    assert "silent" in silent and "need not add" in silent
    assert (
        "need not add" in by_key["non_swr_heldout_spiking_gain_per_spike"].description
    )
    assert numbers["non_swr_heldout_control_gain_per_spike"] == pytest.approx(0.0)
    assert numbers["swr_heldout_events_scored"] == 3
    # the agreement: the same statistic over agreement_per_spike
    assert numbers["non_swr_heldout_agreement_per_spike"] == pytest.approx(0.3)
    assert numbers["swr_heldout_agreement_per_spike_ci_low"] < 0.3
    assert numbers["swr_heldout_control_agreement_per_spike"] == pytest.approx(0.0)
    description = by_key["non_swr_heldout_agreement_per_spike"].description
    assert "no place preference" in description
    assert "not a zero reference" not in description
    # every held-out tetrode value says the windows' time is not held out
    assert all(
        "choice of time is not held out" in v.description
        for k, v in by_key.items()
        if k.endswith("_per_spike")
    )
    # the controls share the animal's own place: no zero reference for the
    # agreement, one for the gain
    control = by_key["swr_heldout_control_agreement_per_spike"].description
    assert "animal's own place" in control and "not a zero reference" in control
    assert "not a zero reference" not in (
        by_key["swr_heldout_control_gain_per_spike"].description
    )
    # six estimates, three values each, two groups; two counts
    assert len(numbers) == 6 * 3 * 2 + 2


_WIDTHS = (10.0, 30.0, 70.0, 150.0, 250.0)
"""One event of each group per animal in each width bin of Figure 2h."""


_BIN_AGREEMENT = (0.4, 0.2, 0.1, 0.0, -0.1)
"""Each width bin's agreement per spike."""


def _extra_windows() -> pd.DataFrame:
    """The held-out tetrode run's windows, with its extra scores: animals a, b, c (k = 1,
    2, 3), one epoch each, for each group one event in each width bin
    (:data:`_WIDTHS`, ids 100 on) and its control. In an event: the gain 0.1k
    (SWR 0.5 more), 0.7 of it from the rate term; the agreement by bin
    (:data:`_BIN_AGREEMENT`), half from the rate term, its reference -0.2
    (none in the widest bin of animal a's no-SWR events, no donor); mark
    information 0.3 and spike information 0.5 (0.2 and 0.4 in the controls)."""
    rows = []
    event_id = 100
    for k, animal in enumerate("abc", start=1):
        for group in ("no SWR", "SWR"):
            for width, agreement in zip(_WIDTHS, _BIN_AGREEMENT, strict=True):
                gain = 0.1 * k + (0.5 if group == "SWR" else 0.0)
                null = (
                    np.nan if (animal, group, width) == ("a", "no SWR", 250.0) else -0.2
                )
                for kind, mark, spike in (("event", 0.3, 0.5), ("control", 0.2, 0.4)):
                    rows.append(
                        {
                            "animal": animal, "epoch_id": f"{animal}1",
                            "event_id": event_id, "group": group, "kind": kind,
                            "hpd_cm": width, "gain_per_spike": gain,
                            "gain_rate_per_spike": 0.7 * gain,
                            "gain_mark_per_spike": 0.3 * gain,
                            "agreement_per_spike": agreement,
                            "agreement_rate_per_spike": agreement / 2,
                            "agreement_mark_per_spike": agreement / 2,
                            "agreement_null_per_spike": null,
                            "hpd_null_cm": np.nan if np.isnan(null) else width,
                            "agreement_minus_null_per_spike": agreement - null,
                            "mark_information_per_spike": mark,
                            "spike_information_per_spike": spike,
                        }
                    )  # fmt: skip
                event_id += 1
    return pd.DataFrame(rows)


def test_shared_content_values_are_the_agreement_its_reference_and_shares():
    values = _by_key(tetrode_holdout.shared_content_values(_extra_windows(), "s"))
    numbers = {key: value.value for key, value in values.items()}
    key = "non_swr_shared_content_{}_{}"
    for bin_word, agreement in zip(
        (
            "below_twenty_five_cm", "twenty_five_to_fifty_cm", "fifty_to_hundred_cm",
            "hundred_to_two_hundred_cm", "two_hundred_cm_or_more",
        ),
        _BIN_AGREEMENT,
        strict=True,
    ):  # fmt: skip
        assert numbers[key.format(bin_word, "agreement_per_spike")] == pytest.approx(
            agreement
        )
        assert numbers[key.format(bin_word, "reference_per_spike")] == pytest.approx(
            -0.2
        )
        assert numbers[
            key.format(bin_word, "agreement_minus_reference_per_spike")
        ] == pytest.approx(agreement + 0.2)
        # one event in five per animal and epoch
        assert numbers[key.format(bin_word, "share_of_events_animal_mean")] == (
            pytest.approx(0.2)
        )
        assert numbers[key.format(bin_word, "share_of_events")] == pytest.approx(0.2)
    widest = "two_hundred_cm_or_more"
    assert numbers[key.format(widest, "events")] == 3
    assert numbers[key.format(widest, "width_matched_events")] == 2
    assert (
        numbers[
            key.format("below_twenty_five_cm", "agreement_minus_reference_per_spike")
            + "_animals_positive"
        ]
        == 3
    )
    # no figure draws them by width: they are for the text
    for name, value in values.items():
        assert value.questions == ("2c.3",)
        assert value.figures == (), name
    # five bins, two groups: agreement and reference (three values each), the
    # difference (four), the share positive (three), the share pooled and by
    # animal (four), the epochs, the events and the reference's events
    assert len(values) == 5 * 2 * (3 + 3 + 4 + 3 + 4 + 3)
    assert (
        "95 % HPD length"
        in values[key.format(widest, "agreement_per_spike")].description
    )


def test_tetrode_holdout_extra_values_split_the_evidence():
    values = _by_key(
        tetrode_holdout.tetrode_holdout_extra_values(_extra_windows(), "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    # no SWR: gains 0.1, 0.2, 0.3; SWR 0.6, 0.7, 0.8
    assert numbers["non_swr_heldout_gain_rate_per_spike"] == pytest.approx(0.14)
    assert numbers["swr_heldout_gain_mark_per_spike"] == pytest.approx(0.21)
    # each animal's median event over the bins: agreement 0.1
    assert numbers["swr_heldout_agreement_rate_per_spike"] == pytest.approx(0.05)
    assert numbers["swr_heldout_agreement_reference_per_spike"] == pytest.approx(-0.2)
    assert numbers["swr_heldout_agreement_minus_reference_per_spike"] == (
        pytest.approx(0.3)
    )
    assert (
        numbers["swr_heldout_agreement_minus_reference_per_spike_animals_positive"] == 3
    )
    assert numbers["non_swr_heldout_mark_information_per_spike"] == pytest.approx(0.3)
    assert numbers["non_swr_heldout_control_mark_information_per_spike"] == (
        pytest.approx(0.2)
    )
    assert numbers["non_swr_heldout_mark_information_minus_control_per_spike"] == (
        pytest.approx(0.1)
    )
    assert numbers["swr_heldout_spike_information_minus_control_per_spike"] == (
        pytest.approx(0.1)
    )
    assert numbers["swr_heldout_control_spike_information_per_spike"] == (
        pytest.approx(0.4)
    )
    # six measures of the events (three values; the difference four), two of
    # the controls (three) and two paired (four), two groups
    assert len(values) == 2 * (5 * 3 + 4 + 2 * 3 + 2 * 3 + 2 * 4)
    # Figure 2i draws the agreement minus the reference (over another event's
    # place); no figure draws the rest
    drawn = {k for k in values if "_heldout_agreement_minus_reference_per_spike" in k}
    assert len(drawn) == 2 * 4
    assert {values[k].figures for k in drawn} == {("2j",)}
    assert {v.figures for k, v in values.items() if k not in drawn} == {()}
    assert {v.questions for v in values.values()} == {("2c.3",)}
    # none of the canonical run's keys is made again
    assert not set(values) & {
        f"{w}_heldout_{n}_per_spike"
        for w in ("swr", "non_swr")
        for n in ("gain", "spiking_gain", "silent_gain", "control_gain", "agreement",
                  "control_agreement")
    }  # fmt: skip


def test_low_rate_values_split_the_events_by_their_place_rate():
    """The narrowest event of each group and animal is decoded at a low-rate
    place (rank 0.05), the others at rank 0.5; of the canonical events, the two
    no-SWR events of animal a's first epoch are low-rate events."""
    windows = _extra_windows()
    events = _events().assign(event_id=range(13))
    ranked = windows[windows["kind"] == "event"]
    place_rate = pd.concat(
        [
            ranked[["event_id", "animal", "epoch_id", "group"]].assign(
                start_place_rate_rank=np.where(ranked["hpd_cm"] == 10.0, 0.05, 0.5),
                end_place_rate_rank=np.where(ranked["hpd_cm"] == 10.0, 0.0, 0.5),
            ),
            pd.DataFrame(
                {
                    "event_id": range(13),
                    "animal": events["animal"],
                    "epoch_id": events["animal"] + events["epoch"],
                    "group": np.where(events["is_swr"], "SWR", "no SWR"),
                    "start_place_rate_rank": [0.05, 0.05] + [0.5] * 11,
                    "end_place_rate_rank": [0.05, 0.05] + [0.5] * 11,
                }
            ),
        ],
        ignore_index=True,
    )
    values = _by_key(tetrode_holdout.low_rate_values(place_rate, events, windows, "s"))
    numbers = {key: value.value for key, value in values.items()}
    shares = low_rate_places.low_rate_share_statistics(place_rate)
    assert numbers["non_swr_low_rate_share_animal_mean"] == pytest.approx(
        shares.loc["no SWR", "share_animal_mean"]
    )
    # animal a: e1 2 of 2, e2 0 of 1, a1 1 of 5: mean 0.4; b and c lower
    assert numbers["non_swr_low_rate_share_animal_max"] == pytest.approx(0.4)
    assert numbers["non_swr_low_rate_events"] == 5
    # SWR: each animal 1 of 5 in its window epoch, none in its other epoch
    assert numbers["swr_low_rate_share_animal_mean"] == pytest.approx(0.1)
    assert numbers["swr_place_rate_first_tenth_share"] == pytest.approx(0.1)
    assert numbers["swr_place_rate_sixth_tenth_share"] == pytest.approx(0.9)
    assert numbers["swr_place_rate_tenth_tenth_share"] == pytest.approx(0.0)
    # without a's two low-rate events: a 1/2, b 2/5, c 2/4
    assert numbers["non_swr_fraction_animal_mean_without_low_rate"] == pytest.approx(
        (0.5 + 0.4 + 0.5) / 3
    )
    assert numbers["nonlocal_events_without_low_rate"] == 11
    # the agreement minus the reference is not split by place group
    assert not [k for k in values if "_heldout_agreement" in k]
    assert numbers["swr_low_rate_heldout_gain_mark_per_spike"] == pytest.approx(0.21)
    assert numbers["swr_other_place_heldout_mark_information_per_spike"] == (
        pytest.approx(0.3)
    )
    assert numbers["non_swr_low_rate_heldout_events_scored"] == 3
    # no figure draws these
    for name, value in values.items():
        assert value.questions == ("2c.3",)
        assert value.figures == (), name
    # two groups: five share values, ten tenths; the fraction and its events;
    # three measures x two places x two groups x four, and the events scored
    assert len(values) == 2 * (5 + 10) + 2 + 3 * 2 * 2 * 4 + 2 * 2


def test_resolved_content_values_name_the_share_with_no_swr_by_width():
    """The analysis test's events (``test_resolved_content``): among the
    resolved events 5/12 have no SWR, among the wide ones 3/4."""
    from tests.analysis.event_properties.test_resolved_content import (
        _events_and_windows,
    )

    values = _by_key(
        tetrode_holdout.resolved_content_values(*_events_and_windows(), "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    assert numbers["non_swr_fraction_animal_mean_resolved"] == pytest.approx(5 / 12)
    assert numbers["non_swr_fraction_animal_min_resolved"] == pytest.approx(1 / 3)
    assert numbers["non_swr_fraction_animal_mean_wide"] == pytest.approx(3 / 4)
    assert numbers["nonlocal_events_resolved"] == 6
    assert numbers["nonlocal_events_wide"] == 3
    assert numbers["resolved_share_animal_mean"] == pytest.approx(31 / 48)
    assert numbers["nonlocal_events_without_width"] == 1
    assert len(values) == 2 * 4 + 4
    assert {v.questions for v in values.values()} == {("2b.2",)}
    assert {v.figures for v in values.values()} == {()}
    assert "200 cm" in values["non_swr_fraction_animal_mean_resolved"].description
