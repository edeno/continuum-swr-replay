"""How often a well is replayed by the visits since its last visit, on tables
small enough to check by hand."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models.content import well_replay_rates as wrr

KEY = ("a1", "20200101", "02_r1")
#: The wells of a session's six visits: patch 1 (wells 0, 1), patch 2 (2, 3),
#: patch 1 again.
PORT = np.array([0, 1, 2, 3, 2, 0])


def _bins(seconds: dict[int, float], kind: str = "SWR") -> SimpleNamespace:
    """Two bins per visit, half of its seconds each, and one outside a visit's
    list of events."""
    rows = [(v, s / 2) for v, s in seconds.items() for _ in range(2)]
    frame = pd.DataFrame(rows, columns=["well_visit_id", "exposure"])
    return SimpleNamespace(rows=frame.astype({"well_visit_id": float}), kind=kind)


def _content(events: list[tuple[int, dict[int, float]]]) -> pd.DataFrame:
    """Each event as (visit, its share on each arm)."""
    rows = [
        (float(visit), arm, share.get(arm, 0.0))
        for visit, share in events
        for arm in range(9)
    ]
    return pd.DataFrame(rows, columns=[cc.VISIT, cc.ARM, cc.RESPONSE])


def test_the_wells_of_other_patches_at_each_visit_by_hand():
    seconds = {0: 1.0, 1: 1.0, 2: 2.0, 3: 4.0, 4: 1.0, 5: 3.0}
    content = _content([(3, {0: 0.25, 1: 0.5, 3: 0.25}), (3, {0: 1.0}), (5, {2: 0.5})])
    got = wrr.well_visits(_bins(seconds).rows, content, PORT)
    got = got.set_index(["visit", "well"]).sort_index()
    # visits 0 and 1 have no other patch's well visited yet; wells 4, 5 never
    assert list(got.index) == [(2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1), (5, 2), (5, 3)]  # fmt: skip
    assert got["since"].tolist() == [2, 1, 3, 2, 4, 3, 1, 2]
    assert got["at_risk_s"].tolist() == [2.0, 2.0, 4.0, 4.0, 1.0, 1.0, 3.0, 3.0]
    np.testing.assert_allclose(got["content"], [0, 0, 1.25, 0.5, 0, 0, 0.5, 0])


def test_an_event_in_a_visit_without_time_at_risk_is_refused():
    with pytest.raises(ValueError, match="no time at risk"):
        wrr.well_visits(_bins({0: 1.0}).rows, _content([(3, {0: 1.0})]), PORT)


def _runs(kind: str = "SWR", animal: str = "a1"):
    """A session where well 0 is replayed at 3 visits since (1.25 in 4 s) and
    well 1 at 2 (0.5 in 4 s); the wells never replayed have no own rate."""
    key = (animal, *KEY[1:])
    seconds = {0: 1.0, 1: 1.0, 2: 2.0, 3: 4.0, 4: 1.0, 5: 3.0}
    content = _content([(3, {0: 0.25, 1: 0.5, 3: 0.25}), (3, {0: 1.0})])
    return {key: _bins(seconds, kind)}, {key: content}, {key: PORT}


def test_the_replay_is_against_the_wells_own_rate_by_hand():
    rates = wrr.well_replay_rates(*_runs()).set_index("first")
    # own rates over 7 s at the visits 2, 3, 4: 1.25 / 7 and 0.5 / 7
    # 1 visit since: well 1 at visit 2 (2 s), nothing replayed
    assert rates.loc[1, "content"] == 0 and np.isnan(rates.loc[1, "log_ratio"])
    assert rates.loc[1, "expected"] == pytest.approx(0.5 / 7 * 2)
    # 2 since: well 0 at visit 2 (2 s) and well 1 at visit 3 (4 s, 0.5)
    expected = 1.25 / 7 * 2 + 0.5 / 7 * 4
    assert rates.loc[2, "log_ratio"] == pytest.approx(np.log(0.5 / expected))
    # 3 to 5: well 0 at visits 3 and 4 (5 s, 1.25), well 1 at visit 4 (1 s)
    expected = 1.25 / 7 * 5 + 0.5 / 7 * 1
    assert rates.loc[3, "log_ratio"] == pytest.approx(np.log(1.25 / expected))
    # the expected content is the content, over the cells
    assert rates["expected"].sum() == pytest.approx(rates["content"].sum())
    assert rates.loc[6, "why_no_value"] and rates.loc[6, "well_visits"] == 0


def test_the_slope_recovers_a_planted_change_whatever_the_wells_rates():
    """Content made exactly at ``rate[well] * seconds * 1.2 ** log2(since)``:
    the slope is log 1.2, and a well replayed ten times more, or a longer
    visit, does not move it."""
    rng = np.random.default_rng(0)
    since = rng.integers(1, 60, 400)
    well = rng.integers(0, 4, 400)
    seconds = rng.uniform(0.5, 9.0, 400)
    rate = np.array([0.02, 0.2, 0.05, 0.01])[well]
    table = pd.DataFrame(
        {
            "session": np.where(np.arange(400) < 200, "s1", "s2"),
            "well": well,
            "since": since,
            "at_risk_s": seconds,
            "content": rate * seconds * 1.2 ** np.log2(since),
        }
    )
    assert wrr._slope(table) == pytest.approx(np.log(1.2))
    same = table.assign(since=2)
    assert np.isnan(wrr._slope(same))


def test_the_summary_has_the_kinds_and_their_paired_difference():
    """Two animals: SWR 0.4 and 0.8, no SWR 0.1 and 0.3; the difference is of
    each animal's own two values."""
    slopes = pd.DataFrame(
        [("a1", "SWR", 0.4), ("a2", "SWR", 0.8), ("a1", "No SWR", 0.1), ("a2", "No SWR", 0.3)],
        columns=["animal", "kind", "log_ratio"],
    )  # fmt: skip
    got = wrr.summarize_well_replay_slopes(slopes).set_index("kind")
    assert got["log_ratio"].to_dict() == pytest.approx(
        {"SWR": 0.6, "No SWR": 0.2, wrr.DIFFERENCE: 0.4}
    )
    half = 12.706204736 * np.std([0.3, 0.5], ddof=1) / np.sqrt(2)
    assert got.loc[wrr.DIFFERENCE, "log_ratio_low"] == pytest.approx(0.4 - half)
    assert (got["n_animals"] == 2).all() and (got["n_animals_above_zero"] == 2).all()


def test_the_rates_over_the_animals_keep_each_cell_and_count_missing_animals():
    parts = [
        wrr.well_replay_rates(*_runs(kind, animal))
        for kind in ("SWR", "No SWR")
        for animal in ("a1", "a2")
    ]
    got = wrr.summarize_well_replay_rates(pd.concat(parts, ignore_index=True))
    swr = got[got["kind"] == "SWR"].set_index("first")
    assert list(swr.index) == [first for first, _ in wrr.CELLS]
    one = parts[0].set_index("first")
    assert swr.loc[2, "log_ratio"] == pytest.approx(one.loc[2, "log_ratio"])
    assert swr.loc[2, "content"] == pytest.approx(2 * one.loc[2, "content"])
    assert swr.loc[1, "n_animals"] == 0 and np.isnan(swr.loc[1, "log_ratio"])
    difference = got[got["kind"] == wrr.DIFFERENCE].set_index("first")
    assert difference.loc[2, "log_ratio"] == pytest.approx(0.0)
