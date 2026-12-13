"""Content-weighted rates (``content/content_weighted_rates.py``).

Every number here is of hand-made rows; no real event is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.content.content_weighted_rates import (
    REMOTE,
    axis_cells,
    content_weighted_rates,
    match_events_to_bins,
    summarize_content_weighted_rates,
)
from continuum_swr_replay.analysis.replay_models.observed_cells import OPEN_ENDED_CELL

CLASSES = ["current", "near_well", "far_well"]
KEY = ("rat0", "20200101", "02_r1")


def _bins(
    starts, ends, counts, exposure, clock, *, rewarded=1.0, visits=None
) -> pd.DataFrame:
    n = len(starts)
    return pd.DataFrame(
        {
            "bin_start_s": np.asarray(starts, dtype=float),
            "bin_end_s": np.asarray(ends, dtype=float),
            vc.RESPONSE: np.asarray(counts, dtype=float),
            vc.EXPOSURE: np.asarray(exposure, dtype=float),
            sf.UNIT: visits if visits is not None else [0] * n,
            sf.ARRIVAL: np.asarray(clock, dtype=float),
            sf.LEAVING: np.full(n, 1.0),
            sf.REWARD: np.full(n, rewarded),
            sf.VISIT_REWARDED: np.full(n, rewarded),
        }
    )


def _shares(starts, shares, ids=None) -> pd.DataFrame:
    shares = np.asarray(shares, dtype=float)
    return pd.DataFrame(
        {
            "event_id": ids if ids is not None else list(range(len(starts))),
            "event_start_s": np.asarray(starts, dtype=float),
            **{c: shares[:, j] for j, c in enumerate(CLASSES)},
        }
    )


def _hand():
    """Two bins, at 1 s and at 5 s after arrival, in a rewarded visit: the
    first counts two starts (one all on the current arm, one half current and
    half on the other well's arm of its patch), the second one (all on the
    other patches' well arms)."""
    bins = _bins([100.0, 104.0], [100.015, 104.015], [2, 1], [2.0, 4.0], [1.0, 5.0])
    shares = _shares(
        [100.005, 100.01, 104.012],
        [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]],
    )
    return {KEY: vc.CohortRows("SWR", bins, {})}, {KEY: shares}


def _weighted(cohort, shares, **kwargs):
    return content_weighted_rates(
        cohort,
        shares,
        CLASSES,
        min_at_risk_s=kwargs.pop("min_at_risk_s", 0.5),
        **kwargs,
    )


def _cell_of(t: float) -> int:
    return int(sf.cell_index(np.array([t]), axis_cells("arrival")[1], name="t")[0])


def _at(table, cell, grouping, content, state="rewarded"):
    row = table[
        (table["state"] == state)
        & (table["cell"] == cell)
        & (table["grouping"] == grouping)
        & (table["content"] == content)
    ]
    assert len(row) == 1
    return row.iloc[0]


def test_events_add_their_shares_and_the_classes_add_to_the_event_rate() -> None:
    """An event all on the current arm adds 1 to current and 0 elsewhere; a
    half-and-half event adds 0.5 and 0.5; per cell the classes' rates, and
    the two-way split's, add up to the event rate."""
    table = _weighted(*_hand())
    first, second = _cell_of(1.0), _cell_of(5.0)
    assert _at(table, first, "classes", "current")["content_events"] == 1.5
    assert _at(table, first, "classes", "near_well")["content_events"] == 0.5
    assert _at(table, first, "classes", "far_well")["content_events"] == 0
    assert _at(table, first, "two_way", "current")["rate"] == pytest.approx(1.5 / 2)
    assert _at(table, first, "two_way", REMOTE)["rate"] == pytest.approx(0.5 / 2)
    assert _at(table, second, "two_way", "current")["rate"] == 0.0
    assert _at(table, second, "two_way", REMOTE)["rate"] == pytest.approx(1 / 4)
    with_rate = table[table["why_no_rate"] == ""]
    for _, rows in with_rate.groupby(["state", "cell", "grouping"]):
        assert rows["rate"].sum() == pytest.approx(rows["event_rate"].iloc[0])
    row = _at(table, first, "classes", "current")
    assert (row["events"], row["at_risk_s"], row["visits"]) == (2, 2.0, 1)
    assert row["event_rate"] == pytest.approx(1.0)


def test_every_cell_keeps_its_row_with_the_reason() -> None:
    """A cell with too little at-risk time, or the open-ended last cell, keeps
    its counts and says why; nothing is dropped."""
    cohort, shares = _hand()
    table = _weighted(cohort, shares, min_at_risk_s=3.0)
    n_cells = axis_cells("arrival")[0].size
    assert len(table) == 3 * n_cells * (2 + len(CLASSES))
    first = _at(table, _cell_of(1.0), "classes", "current")
    assert first["why_no_rate"] == "fewer than 3 at-risk seconds"
    assert np.isnan(first["rate"]) and first["content_events"] == 1.5
    assert _at(table, _cell_of(5.0), "classes", "current")["why_no_rate"] == ""
    last = table[table["cell"] == n_cells - 1]
    assert (last["why_no_rate"] == OPEN_ENDED_CELL).all()


def test_an_event_goes_to_the_cell_and_state_of_the_bin_that_counts_it() -> None:
    """The event's cell and reward state are its bin's, whatever its own
    clock; a start at the bin's end belongs to it, a start within the
    tolerance of the bin's start to the bin before."""
    bins = _bins([100.0, 100.015], [100.015, 100.03], [1, 0], [1.0, 1.0], [1.0, 9.0])
    shares = _shares([100.015], [[1.0, 0.0, 0.0]])
    table = _weighted({KEY: vc.CohortRows("SWR", bins, {})}, {KEY: shares})
    assert _at(table, _cell_of(1.0), "classes", "current")["content_events"] == 1.0
    assert _at(table, _cell_of(9.0), "classes", "current")["content_events"] == 0.0


def test_an_event_the_rate_side_does_not_count_is_refused() -> None:
    """A start the rate side does not count (here at its bin's first instant,
    in no bin with a count) is refused, as is a start in no bin at all."""
    cohort, _ = _hand()
    shares = _shares([100.005, 100.01, 104.0], np.eye(3))
    with pytest.raises(ValueError, match="match no bin that counts a start"):
        _weighted(cohort, {KEY: shares})
    shares = _shares([100.005, 100.01, 102.0], np.eye(3))
    with pytest.raises(ValueError, match="match no bin that counts a start"):
        _weighted(cohort, {KEY: shares})


def test_a_counted_start_must_match_exactly_one_event() -> None:
    """Two events in a bin that counts one start, a counted start with no
    event, or an event listed twice is refused."""
    cohort, shares = _hand()
    extra = _shares([100.005, 100.01, 104.012, 104.013], np.eye(4)[:, :3])
    with pytest.raises(ValueError, match="another number of starts"):
        _weighted(cohort, {KEY: extra})
    with pytest.raises(ValueError, match="another number of starts"):
        _weighted(cohort, {KEY: shares[KEY].iloc[:2]})
    twice = shares[KEY].assign(event_id=[0, 0, 1])
    with pytest.raises(ValueError, match="listed twice"):
        _weighted(cohort, {KEY: twice})


def test_shares_that_do_not_sum_to_one_are_refused() -> None:
    """A cell's summed content must be its number of events."""
    cohort, shares = _hand()
    shares[KEY].loc[0, "current"] = 0.9
    with pytest.raises(ValueError, match="summed content differs"):
        _weighted(cohort, shares)


def test_the_inputs_must_be_one_event_kind_and_the_same_sessions() -> None:
    cohort, shares = _hand()
    with pytest.raises(ValueError, match="other sessions"):
        _weighted(cohort, {("rat0", "20200101", "04_r2"): shares[KEY]})
    with pytest.raises(ValueError, match="current"):
        content_weighted_rates(cohort, shares, CLASSES[1:])
    mixed = {
        **cohort,
        ("rat1", "x", "y"): vc.CohortRows("No SWR", cohort[KEY].rows, {}),
    }
    with pytest.raises(ValueError, match="one event kind"):
        _weighted(mixed, {**shares, ("rat1", "x", "y"): shares[KEY]})


def test_the_mean_over_animals_is_over_the_animals_with_a_rate() -> None:
    """Two animals: the mean of their rates where both have one; where one
    has too little time (below the 0.5 s set here), the other's rate alone,
    the animal without one named."""
    cohort, shares = _hand()
    other = ("rat1", "20200101", "02_r1")
    bins = cohort[KEY].rows.assign(**{vc.EXPOSURE: [4.0, 0.1]})
    cohort[other] = vc.CohortRows("SWR", bins, {})
    shares[other] = shares[KEY]
    summary = summarize_content_weighted_rates(_weighted(cohort, shares))
    first, second = _cell_of(1.0), _cell_of(5.0)
    pick = summary[
        (summary["grouping"] == "two_way") & (summary["state"] == "rewarded")
    ]
    row = pick[(pick["cell"] == first) & (pick["content"] == "current")].iloc[0]
    assert row["estimate"] == pytest.approx((1.5 / 2 + 1.5 / 4) / 2)
    assert row["n_animals"] == 2 and row["content_events"] == 3.0
    row = pick[(pick["cell"] == second) & (pick["content"] == REMOTE)].iloc[0]
    assert row["estimate"] == pytest.approx(1.0 / 4.0)
    assert row["n_animals_with_value"] == 1 and row["animals_without_rate"] == "rat1"


def test_events_without_bins_are_refused_with_a_value_error() -> None:
    bins = pd.DataFrame({"bin_start_s": [], "bin_end_s": [], "count": []})
    events = pd.DataFrame({"event_id": ["e1"], "event_start_s": [1.0]})
    with pytest.raises(ValueError, match="match no bin that counts a start"):
        match_events_to_bins(bins, events, where="s")
