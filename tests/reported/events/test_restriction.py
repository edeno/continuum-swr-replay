"""The events summary's builder ``reported/events/restriction.py``: the restriction decoders.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_evidence import (
    restriction_totals,
    restriction_windows,
)
from continuum_swr_replay.analysis.event_evidence.restriction_totals import (
    RESTRICTION_FIGURE_EVENT_GROUP,
    RESTRICTION_FIGURE_INSIDE_SWR,
    RESTRICTION_FIGURE_OUTSIDE_EVENTS,
    RESTRICTION_FIGURE_OUTSIDE_SWR,
    SWR_ALLOWED_FIGURE_DECODERS,
    SWR_ALLOWED_FIGURE_DIFFERENCES,
)
from continuum_swr_replay.reported.events import (
    common,
    restriction,
)
from tests.support._events_values import (
    _by_key,
    _immobile_time_sums,
    _numbers,
    _restriction_windows,
    _swr_allowed_inputs,
)
from tests.support._restriction_tables import time_sums


def test_restriction_window_values_name_each_window_contrast_and_score():
    windows = _restriction_windows()
    groups = restriction.restriction_window_values(windows, "s")
    # of the window values, only the counts after the visit read the visits
    assert [v.key for v in groups.after_visit] == [
        f"restriction_canonical_{word}_events_outside_swr_after_visit"
        for word in ("non_swr", "swr")
    ]
    values = _by_key([*groups.windows, *groups.after_visit])
    # every key names the canonical events
    assert all(key.startswith("restriction_canonical_") for key in values)
    numbers = {key: value.value for key, value in values.items()}
    assert numbers["restriction_canonical_non_swr_events_full_minus_swr_per_spike"] == (
        pytest.approx(4.0)
    )
    assert numbers["restriction_canonical_swr_events_swr_minus_none_per_spike"] == (
        pytest.approx(6.0)
    )
    assert numbers["restriction_canonical_swr_events_full_minus_none_per_spike"] == (
        pytest.approx(5.0)
    )
    assert numbers["restriction_canonical_swr_events_full_minus_swr_per_spike"] == (
        pytest.approx(-1.0)
    )
    assert numbers[
        "restriction_canonical_non_swr_controls_full_minus_swr_per_spike"
    ] == (pytest.approx(-0.2))
    assert numbers["restriction_canonical_swr_controls_full_minus_swr_per_spike"] == (
        pytest.approx(0.2)
    )
    assert numbers[
        "restriction_canonical_non_swr_events_full_minus_swr_two_sided_per_spike"
    ] == pytest.approx(8.0)
    assert (
        numbers[
            "restriction_canonical_swr_events_full_minus_swr_two_sided_per_spike_ci_low"
        ]
        < -2.0
        < numbers[
            "restriction_canonical_swr_events_full_minus_swr_two_sided_per_spike_ci_high"
        ]
    )
    assert (
        numbers[
            "restriction_canonical_swr_events_full_minus_swr_per_spike_animals_positive"
        ]
        == 0
    )
    assert (
        numbers[
            "restriction_canonical_swr_controls_full_minus_swr_per_spike_animals_positive"
        ]
        == 3
    )
    assert numbers["restriction_canonical_non_swr_controls"] == 4
    assert numbers["restriction_canonical_non_swr_controls_scored"] == 3
    assert numbers["restriction_canonical_swr_events_scored"] == 3
    assert numbers["restriction_canonical_animals"] == 3
    # outside SWRs, per spike: no SWR 1, 2, 3; SWR 0.25, 0.5, 0.75
    key = "restriction_canonical_{}_events_outside_swr_full_minus_swr{}_per_spike"
    assert numbers[key.format("non_swr", "")] == pytest.approx(2.0)
    assert numbers[key.format("swr", "")] == pytest.approx(0.5)
    assert numbers[key.format("swr", "_two_sided")] == pytest.approx(1.0)
    assert values[key.format("swr", "")].unit == "nats per spike"
    # per second: no SWR 4, 8, 12; SWR 1, 2, 3
    key = "restriction_canonical_{}_events_outside_swr_full_minus_swr{}_per_s"
    assert numbers[key.format("non_swr", "")] == pytest.approx(8.0)
    assert numbers[key.format("swr", "")] == pytest.approx(2.0)
    assert numbers[key.format("swr", "_two_sided")] == pytest.approx(4.0)
    assert numbers[key.format("swr", "") + "_animals_positive"] == 3
    assert values[key.format("swr", "")].unit == "nats per s"
    assert numbers["restriction_canonical_swr_events_outside_swr_scored_per_s"] == 3
    assert numbers["restriction_canonical_swr_events_outside_swr_scored_per_spike"] == 3
    assert numbers["restriction_canonical_swr_events_outside_swr_without_spikes"] == 0
    assert numbers["restriction_canonical_non_swr_events_outside_swr_after_visit"] == 0
    # two families x six comparisons x (estimate, two bounds, animals positive),
    # two counts for each kind and group, and the animals; outside SWRs, two
    # families x two units x two groups x four, the two groups' events scored
    # per unit, and the two groups' events without spikes and after the visit
    assert len(numbers) == 2 * 6 * 4 + 2 * 4 + 1 + 2 * 2 * 2 * 4 + 2 * 2 + 2 * 2
    assert {v.questions for v in values.values()} == {("2c.3",)}
    # no figure draws these
    assert {v.figures for v in values.values()} == {()}
    # the summary says what they are over (``over``), once
    assert not any(
        "start inside a well visit" in v.description for v in values.values()
    )


def test_restriction_heldout_event_values_are_the_canonical_statistic():
    """The canonical windows' events, read as held-out events: the same
    statistic as the canonical values outside SWRs. Figure 2j's third axis
    draws the no-SWR events' gain, with their counts; the SWR events' values
    are for the text."""
    windows = _restriction_windows()
    events = windows[windows["kind"] == "event"]
    values = _by_key(restriction.restriction_heldout_event_values(events, "s"))
    numbers = {key: value.value for key, value in values.items()}
    key = "restriction_heldout_{}_events_outside_swr_full_minus_swr_per_spike"
    # outside SWRs, per spike: no SWR 1, 2, 3; SWR 0.25, 0.5, 0.75
    assert numbers[key.format("non_swr")] == pytest.approx(2.0)
    assert numbers[key.format("swr")] == pytest.approx(0.5)
    assert numbers[key.format("swr") + "_ci_low"] < 0.5
    assert numbers[key.format("swr") + "_animals_positive"] == 3
    assert values[key.format("swr")].unit == "nats per spike"
    assert numbers["restriction_heldout_non_swr_events"] == 3
    assert numbers["restriction_heldout_swr_events_outside_swr_scored_per_spike"] == 3
    assert numbers["restriction_heldout_swr_events_outside_swr_without_spikes"] == 0
    # per group: the estimate, two bounds, animals positive, the events, those
    # scored and those without spikes
    assert len(numbers) == 2 * 7
    assert {k for k, v in values.items() if v.figures == ("2k",)} == {
        k for k in values if k.startswith("restriction_heldout_non_swr_")
    }
    assert {v.figures for v in values.values()} == {(), ("2k",)}
    assert {v.questions for v in values.values()} == {("2c.3",)}
    canonical = _numbers(restriction.restriction_window_values(windows, "s").windows)
    for word in ("non_swr", "swr"):
        assert numbers[key.format(word)] == pytest.approx(
            canonical[
                f"restriction_canonical_{word}_events_outside_swr_full_minus_swr_per_spike"
            ]
        )


def test_restriction_agreement_values_are_the_shares_found_again():
    """Canonical events: animal a 2 of 2 no-SWR found and 0 of 1 SWR; animal b
    1 of 1 SWR. Held-out events: animal a 1 of 2 no-SWR with a canonical
    partner, animal b 1 of 1 SWR."""
    canonical = pd.DataFrame(
        {
            "epoch_id": ["a1", "a1", "a1", "b1"],
            "animal": ["a", "a", "a", "b"],
            "group": ["no SWR", "no SWR", "SWR", "SWR"],
            "shares_bin_with_heldout": [True, True, False, True],
        }
    )
    heldout = pd.DataFrame(
        {
            "epoch_id": ["a1", "a1", "b1"],
            "animal": ["a", "a", "b"],
            "group": ["no SWR", "no SWR", "SWR"],
            "shares_bin_with_canonical": [True, False, True],
        }
    )
    values = _by_key(restriction.restriction_agreement_values(heldout, canonical, "s"))
    numbers = {key: value.value for key, value in values.items()}
    # each epoch's share, each animal's mean, the mean over animals: a 2/3, b 1
    # (pooled over the four events: 3/4)
    assert numbers["restriction_canonical_events_found_again"] == pytest.approx(5 / 6)
    assert numbers["restriction_canonical_non_swr_events_found_again"] == 1.0
    assert numbers["restriction_canonical_swr_events_found_again"] == 0.5
    assert numbers["restriction_canonical_events_found_again_animal_min"] == (
        pytest.approx(2 / 3)
    )
    assert numbers["restriction_canonical_events_found_again_animal_max"] == 1.0
    # a 1/2, b 1 (pooled: 2/3)
    assert numbers["restriction_heldout_events_with_canonical"] == pytest.approx(0.75)
    assert numbers["restriction_heldout_non_swr_events_with_canonical"] == 0.5
    assert numbers["restriction_heldout_swr_events_with_canonical"] == 1.0
    assert numbers["restriction_heldout_events"] == 3
    assert values["restriction_canonical_events_found_again"].kind == "fraction"
    # two sets x three groups x (share, lowest and highest animal), the events
    assert len(numbers) == 2 * 3 * 3 + 1
    assert {v.figures for v in values.values()} == {()}
    assert {v.questions for v in values.values()} == {("2c.3",)}


def _outside_swr_inputs() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Animals a (epochs a1, a2), b (b1, b2) and c (c1, c2), 10 bins of 1 s
    outside SWRs inside a well visit each, 5 spikes, ``full - swr`` there of 20,
    40, 60, 80, 50 and 70 (two-sided twice that); 4 of the bins and 2 of the
    spikes in event windows, with a third of the gain. Of that, the selected
    no-SWR events hold 10, 16, 30, 32, 25 and 28 inside the visit (more outside
    it, which never counts), and the selected SWR events a fifth of the gain in
    their time outside the SWR. Time outside a visit and SWR bins never count;
    the summary selects the windows (an event that starts outside a visit,
    planted here, is not handed to the builder). Returns the time sums, the
    time steps and the selected windows."""
    rows, windows = [], []
    for epoch, gain, in_events in (
        ("a1", 20.0, 10.0),
        ("a2", 40.0, 16.0),
        ("b1", 60.0, 30.0),
        ("b2", 80.0, 32.0),
        ("c1", 50.0, 25.0),
        ("c2", 70.0, 28.0),
    ):
        rows += [
            (epoch, "immobile_outside_swr", True, True, 4, 2, 0.0, gain / 3),
            (epoch, "immobile_outside_swr", True, False, 6, 3, 0.0, 2 * gain / 3),
            (epoch, "immobile_outside_swr", False, False, 7, 7, 0.0, 1000.0),
            (epoch, "immobile_in_swr", True, True, 5, 5, 0.0, 1000.0),
        ]
        windows += [
            (epoch, "event", "no SWR", in_events, in_events + 50, f"{epoch}n"),
            (epoch, "event", "SWR", gain / 5, gain / 5, f"{epoch}s"),
            (epoch, "event", "no SWR", 1000.0, 1000.0, f"{epoch}away"),
        ]
    windows = pd.DataFrame(
        windows,
        columns=["epoch_id", "kind", "group", "in_visit", "outside", "event_id"],
    )
    columns = dict.fromkeys(
        (
            *restriction_windows.OUTSIDE_SWR_COLUMNS,
            *restriction_windows.BIN_FACT_COLUMNS,
        ),
        0.0,
    )
    windows = windows.assign(
        n_bins_excluded=0, animal=windows["epoch_id"].str[0], **columns
    )
    # 2 spikes outside SWRs in each window, so that the windows have a value
    # per spike there (Figure 2j's third axis)
    windows["n_spikes_outside_swr"] = 2
    for suffix, scale in (("", 1.0), ("_two_sided", 2.0)):
        windows[f"full{suffix}_outside_swr"] = scale * windows["outside"]
        windows[f"full{suffix}_outside_swr_in_visit"] = scale * windows["in_visit"]
    selected = windows[~windows["event_id"].str.endswith("away")]
    bin_s = pd.Series(1.0, index=["a1", "a2", "b1", "b2", "c1", "c2"])
    return time_sums(rows), bin_s, selected


def test_restriction_outside_swr_values_are_the_gain_and_its_share_in_a_visit():
    """The gain outside SWRs and its shares, on :func:`_outside_swr_inputs`."""
    sums, bin_s, selected = _outside_swr_inputs()
    groups = restriction.restriction_outside_swr_values(sums, bin_s, selected, "s")
    values = _by_key([*groups.with_events, *groups.outside_events])
    numbers = {key: value.value for key, value in values.items()}
    key = "restriction_outside_swr_full_minus_swr"
    # the values over the time no held-out event holds are a group of their own
    assert {v.key for v in groups.outside_events} == {
        f"{key}{family}_outside_heldout_events_{unit}{end}"
        for family in ("", "_two_sided")
        for unit in ("per_spike", "per_s")
        for end in ("", "_ci_low", "_ci_high", "_animals_positive")
    }
    # a: median of 2 and 4 = 3; b: of 6 and 8 = 7; c: of 5 and 7 = 6
    assert numbers[f"{key}_per_s"] == pytest.approx(16 / 3)
    assert numbers[f"{key}_per_s_ci_low"] < 16 / 3 < numbers[f"{key}_per_s_ci_high"]
    assert numbers[f"{key}_two_sided_per_s"] == pytest.approx(32 / 3)
    # per spike, twice that: 5 spikes over 10 s
    assert numbers[f"{key}_per_spike"] == pytest.approx(32 / 3)
    assert values[f"{key}_per_spike"].unit == "nats per spike"
    assert numbers[f"{key}_per_s_animals_positive"] == 3
    assert numbers[f"{key}_epochs_positive"] == 6
    assert numbers[f"{key}_epochs"] == 6
    # shares 0.5 and 0.4 in every animal: each animal's median 0.45
    assert numbers[f"{key}_share_in_heldout_non_swr_events"] == pytest.approx(0.45)
    assert numbers[f"{key}_two_sided_share_in_heldout_non_swr_events"] == pytest.approx(
        0.45
    )
    assert values[f"{key}_share_in_heldout_non_swr_events"].kind == "fraction"
    # the rest: two thirds of the gain (animal medians 30, 70, 60 nats) over 6 s
    # and 3 spikes
    rest = 2 / 3 * 160 / 3
    assert numbers[f"{key}_outside_heldout_events_per_s"] == pytest.approx(rest / 6)
    assert numbers[f"{key}_outside_heldout_events_per_spike"] == pytest.approx(rest / 3)
    assert numbers[f"{key}_two_sided_outside_heldout_events_per_s"] == pytest.approx(
        2 * rest / 6
    )
    assert numbers[f"{key}_outside_heldout_events_per_s_animals_positive"] == 3
    # the SWR events' time outside the SWR: a fifth of each epoch's gain
    assert numbers[f"{key}_share_in_heldout_swr_events_outside_swr"] == pytest.approx(
        0.2
    )
    assert numbers[f"{key}_two_sided_share_in_heldout_swr_events_outside_swr"] == (
        pytest.approx(0.2)
    )
    # elsewhere: 1 - 0.5 - 0.2 and 1 - 0.4 - 0.2 in every animal, median 0.35
    assert numbers[f"{key}_share_outside_heldout_events"] == pytest.approx(0.35)
    assert numbers[f"{key}_two_sided_share_outside_heldout_events"] == (
        pytest.approx(0.35)
    )
    # a quantity: below 0 where the full decoder does worse
    assert values[f"{key}_share_outside_heldout_events"].kind == "quantity"
    assert (
        numbers[f"{key}_share_outside_heldout_events_ci_low"]
        <= 0.35
        <= numbers[f"{key}_share_outside_heldout_events_ci_high"]
    )
    # per family: per spike and per second, the gain and the rest (four each),
    # the epochs (two), and three shares (three each)
    assert len(numbers) == 2 * (2 * 2 * 4 + 2 + 3 * 3)
    # Figure 2j draws the filter family's gain per spike, and per spike
    # outside every held-out event; the shares are for the text, with no figure
    drawn = {
        f"{key}{where}_per_spike{end}"
        for where in ("", "_outside_heldout_events")
        for end in ("", "_ci_low", "_ci_high", "_animals_positive")
    }
    assert {k for k, v in values.items() if v.figures == ("2k",)} == drawn
    assert {v.figures for k, v in values.items() if k not in drawn} == {()}


def test_restriction_immobile_values_are_each_decoders_gain_and_the_share():
    bin_s = pd.Series(1.0, index=["a1", "b1", "c1"])
    values = _by_key(
        restriction.restriction_immobile_values(_immobile_time_sums(), bin_s, "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    assert numbers["restriction_immobile_swr_minus_none_per_s"] == pytest.approx(
        6.5 / 3
    )
    assert numbers["restriction_immobile_full_minus_none_per_s"] == pytest.approx(
        9.2 / 3
    )
    assert numbers["restriction_immobile_full_minus_swr_per_s"] == pytest.approx(0.9)
    assert numbers["restriction_immobile_full_minus_none_two_sided_per_s"] == (
        pytest.approx(18.4 / 3)
    )
    # per spike, half that: 20 spikes over 10 s
    assert numbers["restriction_immobile_full_minus_swr_per_spike"] == (
        pytest.approx(0.45)
    )
    assert numbers["restriction_immobile_swr_minus_none_per_spike"] == (
        pytest.approx(6.5 / 6)
    )
    assert values["restriction_immobile_swr_minus_none_per_spike"].unit == (
        "nats per spike"
    )
    assert numbers["restriction_immobile_full_minus_swr_per_s_animals_positive"] == 3
    assert numbers["restriction_immobile_epochs_full_above_swr_only"] == 3
    assert numbers["restriction_immobile_epochs"] == 3
    share = (2 / 3 + 3 / 4 + 0.7) / 3
    assert numbers["restriction_immobile_share_captured_by_swr_only"] == (
        pytest.approx(share)
    )
    assert values["restriction_immobile_share_captured_by_swr_only"].kind == "fraction"
    # per family: three gains x two units x four, the epochs above, the share
    # and its bounds; and the epochs
    assert len(numbers) == 2 * (3 * 2 * 4 + 1 + 3) + 1
    # no panel of Figure 2 draws them (Figure 2k compares the full and the
    # SWR-only decoders inside and outside SWRs); Figure 2's supplement, panel
    # l, draws the SWR-only and full decoders' gains per spike, filter family
    drawn = {
        f"restriction_immobile_{contrast}_per_spike{end}"
        for contrast in ("swr_minus_none", "full_minus_none")
        for end in ("", "_ci_low", "_ci_high", "_animals_positive")
    }
    for name, value in values.items():
        assert value.figures == (("S2l",) if name in drawn else ()), name
    assert {v.questions for v in values.values()} == {("2c.3",)}
    # the summary says what they are over (``over``), once
    assert not any("inside a well visit" in v.description for v in values.values())


def test_restriction_figure_statistics_are_the_tagged_values():
    """Figure 2j's statistics are the rows the drawn values are made from."""
    sums, bin_s, windows = _outside_swr_inputs()
    statistics = restriction_totals.restriction_figure_statistics(windows, sums, bin_s)
    outside = statistics.outside
    groups = restriction.restriction_outside_swr_values(sums, bin_s, windows, "s")
    numbers = _numbers(groups.with_events)
    key = "restriction_outside_swr_full_minus_swr"
    for measure, name in (
        (RESTRICTION_FIGURE_OUTSIDE_SWR, "per_spike"),
        ("share_in_no_swr_events", "share_in_heldout_non_swr_events"),
        ("share_in_swr_events_outside_swr", "share_in_heldout_swr_events_outside_swr"),
        ("share_outside_events", "share_outside_heldout_events"),
    ):
        np.testing.assert_allclose(
            outside.loc[("filter", measure), "estimate"], numbers[f"{key}_{name}"]
        )
    numbers = _numbers(groups.outside_events)
    np.testing.assert_allclose(
        outside.loc[("filter", RESTRICTION_FIGURE_OUTSIDE_EVENTS), "estimate"],
        numbers[f"{key}_outside_heldout_events_per_spike"],
    )
    numbers = _numbers(restriction.restriction_inside_swr_values(sums, bin_s, "s"))
    np.testing.assert_allclose(
        statistics.inside.loc[("filter", RESTRICTION_FIGURE_INSIDE_SWR), "estimate"],
        numbers["restriction_inside_swr_full_minus_swr_per_spike"],
    )
    # the events' gain, on windows that carry their spikes outside SWRs
    events = _restriction_windows()
    events = events[events["kind"] == "event"]
    statistics = restriction_totals.restriction_figure_statistics(events, sums, bin_s)
    numbers = _numbers(restriction.restriction_heldout_event_values(events, "s"))
    np.testing.assert_allclose(
        statistics.events.loc[RESTRICTION_FIGURE_EVENT_GROUP, "estimate"],
        numbers[
            "restriction_heldout_non_swr_events_outside_swr_full_minus_swr_per_spike"
        ],
    )


def test_restriction_inside_swr_values_are_the_gain_in_swrs_inside_a_visit():
    """In SWRs: full - swr is 5, 3 and 4 nats over 10 spikes and 5 s per
    epoch; per spike 0.5, 0.3, 0.4 and per second twice that. The same
    statistic, interval and epoch counts as the gain outside SWRs, both score
    families, question 2c.3; the filter family's gain per spike (and its
    interval and animals) is drawn on Figure 2j."""
    bin_s = pd.Series(1.0, index=["a1", "b1", "c1"])
    values = _by_key(
        restriction.restriction_inside_swr_values(_immobile_time_sums(), bin_s, "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    key = "restriction_inside_swr_full_minus_swr"
    assert numbers[f"{key}_per_spike"] == pytest.approx(0.4)
    assert numbers[f"{key}_per_s"] == pytest.approx(0.8)
    assert numbers[f"{key}_two_sided_per_spike"] == pytest.approx(0.8)
    assert numbers[f"{key}_per_spike_animals_positive"] == 3
    assert numbers[f"{key}_epochs_positive"] == 3
    assert numbers[f"{key}_epochs"] == 3
    assert values[f"{key}_per_spike"].unit == "nats per spike"
    assert values[f"{key}_per_s"].unit == "nats per s"
    assert numbers[f"{key}_per_spike_ci_low"] <= 0.4
    # per family: two units x four, and the epochs (two)
    assert len(numbers) == 2 * (2 * 4 + 2)
    drawn = {
        f"{key}_per_spike{end}"
        for end in ("", "_ci_low", "_ci_high", "_animals_positive")
    }
    for name, value in values.items():
        assert value.questions == ("2c.3",)
        assert value.figures == (("2k",) if name in drawn else ())
    assert "inside SWRs" in values[f"{key}_per_spike"].description


def test_restriction_swr_allowed_values_compare_the_fourth_decoder():
    """On :func:`_swr_allowed_inputs`: each contrast of the fourth decoder over
    each time, per spike and per second, both families, with the statistic,
    interval and epoch counts of the gain inside SWRs; and the full minus the
    SWR-allowed decoder in the held-out no-SWR events. Figure 2's supplement
    (S2l) draws the filter family's gains per spike of
    ``SWR_ALLOWED_FIGURE_*`` and the held-out events' value."""
    sums, bin_s, events = _swr_allowed_inputs()
    values = _by_key(
        restriction.restriction_swr_allowed_values(events, sums, bin_s, "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    # inside SWRs: per spike 0.4, 0.2, 0.3 and 0.1; per second twice that
    key = "restriction_inside_swr_{}{}_{}"
    assert numbers[key.format("full_minus_swr_allowed", "", "per_spike")] == (
        pytest.approx(0.3)
    )
    assert numbers[key.format("full_minus_swr_allowed", "", "per_s")] == (
        pytest.approx(0.6)
    )
    assert numbers[key.format("swr_allowed_minus_swr", "", "per_spike")] == (
        pytest.approx(0.1)
    )
    assert numbers[key.format("swr_allowed_minus_swr", "_two_sided", "per_spike")] == (
        pytest.approx(0.2)
    )
    # swr_allowed - none in SWRs: 21, 25, 22 over 10 spikes
    assert numbers[key.format("swr_allowed_minus_none", "", "per_spike")] == (
        pytest.approx(6.8 / 3)
    )
    # outside SWRs: the SWR-allowed decoder is the SWR-only decoder there
    key = "restriction_outside_swr_{}_per_spike"
    assert numbers[key.format("full_minus_swr_allowed")] == pytest.approx(0.5)
    assert numbers[key.format("swr_allowed_minus_swr")] == pytest.approx(0.0)
    assert numbers[key.format("swr_allowed_minus_swr") + "_animals_positive"] == 0
    # all immobile time (20 spikes, 10 s): full - swr_allowed 9, 7, 8 nats
    key = "restriction_immobile_{}_per_spike"
    assert numbers[key.format("full_minus_swr_allowed")] == pytest.approx(0.4)
    assert numbers[key.format("swr_allowed_minus_swr")] == pytest.approx(0.05)
    assert numbers[key.format("swr_allowed_minus_none")] == pytest.approx(6.8 / 6)
    assert numbers["restriction_immobile_full_minus_swr_allowed_epochs"] == 3
    assert numbers["restriction_immobile_full_minus_swr_allowed_epochs_positive"] == 3
    assert values[key.format("full_minus_swr_allowed")].unit == "nats per spike"
    assert values["restriction_immobile_full_minus_swr_allowed_per_s"].unit == (
        "nats per s"
    )
    canonical = _numbers(restriction.restriction_immobile_values(sums, bin_s, "s"))
    # the held-out no-SWR events outside SWRs: three quarters of 1, 2, 3
    key = "restriction_heldout_non_swr_events_outside_swr_full_minus_swr_allowed"
    assert numbers[f"{key}_per_spike"] == pytest.approx(1.5)
    assert numbers[f"{key}_per_spike_animals_positive"] == 3
    # nine contrasts over a time, two families: per spike four values, per
    # second six; the held-out events' four
    assert len(numbers) == 9 * 2 * (4 + 6) + 4
    ends = ("", "_ci_low", "_ci_high", "_animals_positive")
    drawn = (
        {
            f"restriction_{time}_{contrast}_per_spike{end}"
            for time in ("inside_swr", "outside_swr", "immobile")
            for contrast in ("full_minus_swr_allowed", "swr_allowed_minus_swr")
            for end in ends
        }
        | {
            f"restriction_immobile_swr_allowed_minus_none_per_spike{end}"
            for end in ends
        }
        | {f"{key}_per_spike{end}" for end in ends}
    )
    for name, value in values.items():
        assert value.questions == ("2c.3",)
        assert value.figures == (("S2l",) if name in drawn else ()), name
    # no key of the canonical builders is made again
    canonical_keys = set(canonical) | set(
        _numbers(restriction.restriction_inside_swr_values(sums, bin_s, "s"))
    )
    assert not canonical_keys & set(numbers)
    assert "SWR-allowed decoder" in values[f"{key}_per_spike"].description


def test_swr_allowed_statistics_are_the_tagged_values():
    """Figure 2's supplement, panel l, draws the rows the S2l values are made
    from."""
    sums, bin_s, events = _swr_allowed_inputs()
    statistics = restriction_totals.swr_allowed_statistics(events, sums, bin_s)
    numbers = _numbers(
        restriction.restriction_swr_allowed_values(events, sums, bin_s, "s")
    )
    for time in ("inside_swr", "outside_swr", "immobile"):
        for measure in SWR_ALLOWED_FIGURE_DIFFERENCES:
            assert statistics.times.loc[
                (time, "filter", measure), "estimate"
            ] == pytest.approx(numbers[f"restriction_{time}_{measure}"])
    # the SWR-only and full decoders' gains are the canonical builder's values
    numbers |= _numbers(restriction.restriction_immobile_values(sums, bin_s, "s"))
    for measure in SWR_ALLOWED_FIGURE_DECODERS:
        assert statistics.times.loc[
            ("immobile", "filter", measure), "estimate"
        ] == pytest.approx(numbers[f"restriction_immobile_{measure}"])
    assert statistics.events.loc[
        RESTRICTION_FIGURE_EVENT_GROUP, "estimate"
    ] == pytest.approx(
        numbers[
            "restriction_heldout_non_swr_events_outside_swr_full_minus_swr_allowed"
            "_per_spike"
        ]
    )


def _part_time_sums() -> pd.DataFrame:
    """Animals a, b, c, one epoch each, bins of 1 s outside SWRs inside a well
    visit, one spike a bin, ``full - swr`` per bin by part: 4 bins within
    100 ms of the scoring mask at 0 nats, 3 bins beyond 100 ms at k nats each
    (k = 1, 2, 3 for a, b, c), 2 beyond 250 ms at 2k, 1 beyond 500 ms at 4k,
    all sampled under 10 s but the last, sampled 60 s or more; and in each
    epoch 1 bin where SWR detection was not observed (b's has 2), at 100 nats,
    which never counts."""
    rows, observed, margin, sampling = [], [], [], []
    for k, epoch in enumerate(("a1", "b1", "c1"), start=1):
        for n_bins, nats, beyond, sampled, seen in (
            (4, 0.0, 0.0, 0.0, True),
            (3, 3.0 * k, 0.1, 0.0, True),
            (2, 4.0 * k, 0.25, 0.0, True),
            (1, 4.0 * k, 0.5, 60.0, True),
            (2 if epoch == "b1" else 1, 100.0, 0.5, 60.0, False),
        ):
            rows.append(
                (epoch, "immobile_outside_swr", True, False, n_bins, n_bins, 0.0, nats)
            )
            observed.append(seen)
            margin.append(beyond)
            sampling.append(sampled)
    return time_sums(
        rows,
        swr_observed=observed,
        beyond_swr_margin_s=margin,
        place_sampling_at_least_s=sampling,
    )


def test_restriction_outside_swr_part_values_are_the_gain_over_each_part():
    bin_s = pd.Series(1.0, index=["a1", "b1", "c1"])
    values = _by_key(
        restriction.restriction_outside_swr_part_values(_part_time_sums(), bin_s, "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    stem = "restriction_outside_swr"
    assert numbers[f"{stem}_not_observed_bins"] == 4
    assert numbers[f"{stem}_not_observed_epochs"] == 3
    # beyond 100 ms: bins of 3k, 2k, 4k over 6 bins, so 11k / 6 per spike;
    # animals 11/6, 22/6, 33/6, mean 22/6
    key = f"{stem}_beyond_hundred_ms_full_minus_swr"
    assert numbers[f"{key}_per_spike"] == pytest.approx(22 / 6)
    assert numbers[f"{key}_per_s"] == pytest.approx(22 / 6)
    assert numbers[f"{key}_two_sided_per_spike"] == pytest.approx(44 / 6)
    assert numbers[f"{key}_epochs_positive"] == 3
    assert numbers[f"{key}_epochs"] == 3
    assert numbers[f"{stem}_beyond_hundred_ms_share_of_bins"] == pytest.approx(0.6)
    # beyond 250 ms: 4k and 4k over 3 bins (mean 16 / 3); beyond 500 ms: 4k
    # over 1 bin
    assert numbers[f"{stem}_beyond_quarter_s_full_minus_swr_per_spike"] == (
        pytest.approx(16 / 3)
    )
    assert numbers[f"{stem}_beyond_half_s_full_minus_swr_per_spike"] == (
        pytest.approx(8.0)
    )
    assert numbers[f"{stem}_beyond_half_s_share_of_bins"] == pytest.approx(0.1)
    # sampled at least 10 s and at least 60 s: the last bin only
    assert numbers[f"{stem}_sampled_ten_s_full_minus_swr_per_spike"] == (
        pytest.approx(8.0)
    )
    assert numbers[f"{stem}_sampled_minute_full_minus_swr_per_s"] == (
        pytest.approx(8.0)
    )
    assert values[f"{key}_per_spike"].unit == "nats per spike"
    assert values[f"{stem}_beyond_hundred_ms_share_of_bins"].kind == "fraction"
    assert "100 ms" in values[f"{key}_per_spike"].description
    share = values[f"{stem}_sampled_minute_share_of_bins"].description
    assert "60 s" in share and "no interval is given" in share
    assert "lowest animal's value" in share
    lowest = values[f"{stem}_sampled_minute_share_of_bins_animal_min"].description
    assert "lowest of the animals' values of the share" in lowest and "60 s" in lowest
    assert "SWR detection was observed" in values[f"{key}_per_spike"].description
    assert numbers[f"{stem}_beyond_hundred_ms_share_of_bins_animal_min"] == (
        pytest.approx(0.6)
    )
    # per part: two families x (two units x four + two epoch counts), and the
    # share with the animals' lowest; and the two counts left out
    assert len(numbers) == 5 * (2 * (2 * 4 + 2) + 2) + 2
    # Figure 2's supplement draws the gain per spike away from the SWRs in the
    # filter family (panel S2e); the gain at well-sampled places is for the text
    drawn = {
        k
        for k in values
        if "_beyond_" in k
        and "_full_minus_swr_per_spike" in k
        and "_two_sided" not in k
    }
    assert len(drawn) == 3 * 4
    assert {
        k
        for k, v in values.items()
        if v.figures == common.TAGS["nonlocal_restriction_distance"].figures
    } == drawn
    assert {v.figures for k, v in values.items() if k not in drawn} == {()}
    assert {v.questions for v in values.values()} == {("2c.3",)}


def test_the_gain_outside_swrs_leaves_out_the_bins_without_ripple_signal():
    """The headline's bins are those observed: 10 per epoch, 11k nats."""
    bin_s = pd.Series(1.0, index=["a1", "b1", "c1"])
    groups = restriction.restriction_outside_swr_values(
        _part_time_sums(), bin_s, _restriction_windows().iloc[:0], "s"
    )
    numbers = _numbers(groups.with_events)
    assert numbers["restriction_outside_swr_full_minus_swr_per_spike"] == (
        pytest.approx(22 / 10)
    )
    headline = _by_key(groups.with_events)[
        "restriction_outside_swr_full_minus_swr_per_spike"
    ]
    assert "where SWR detection was observed" in headline.description
