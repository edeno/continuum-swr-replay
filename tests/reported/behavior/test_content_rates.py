"""The behavior summary's observed rate of content by place, read from made-up
tables of a rate run and a content run: each ratio is the animals' lowest and
highest, by kind and place, and a run's note makes every value pending."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content.plain_shares import (
    ARM_CLASSES,
)
from continuum_swr_replay.reported.behavior import content_rates as cr
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.behavior.content_series import (
    OBSERVED_COUNT_SHARES,
    OBSERVED_SHARES,
    WELL_REPLAY_RATES,
    WELL_REPLAY_SLOPES,
    ContentRun,
)
from continuum_swr_replay.reported.behavior.rate import (
    LEAVING_CELL,
    LEAVING_REFERENCE,
    OBSERVED_COUNT_RATES,
    RateRun,
)
from continuum_swr_replay.reported.questions import tag_problems

KINDS = ("SWR", "No SWR")
ANIMALS = ("a1", "a2")
COUNT = "visits_since_patch_entry"
#: Each animal's events in the last cell before leaving; 8 in the reference
#: cell, each cell 2 at-risk seconds.
LAST_EVENTS = {"a1": 4.0, "a2": 2.0}
#: The share on the current well's arm in the last cell and in the reference
#: cell; the rest is spread evenly over the four other places.
CURRENT_SHARE = {"last": 0.6, "reference": 0.2}


def _shares_of(current: float) -> dict[str, float]:
    return {
        place: current if place == "current" else (1 - current) / 4
        for place in ARM_CLASSES
    }


def _clock_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rates, shares = [], []
    cells = {"last": LEAVING_CELL, "reference": LEAVING_REFERENCE}
    for kind in KINDS:
        for animal in ANIMALS:
            for j, (name, (start, end)) in enumerate(cells.items()):
                events = LAST_EVENTS[animal] if name == "last" else 8.0
                cell = {"animal": animal, "kind": kind, "axis": "leaving",
                        "state": "all", "cell_start_s": start, "cell_end_s": end}  # fmt: skip
                rates.append(
                    {**cell, "cell": j, "point": (start + end) / 2, "at_risk_s": 2.0,
                     "events": events, "rate": events / 2.0, "why_no_rate": ""}
                )  # fmt: skip
                row = {**cell, "events": events}
                for place, share in _shares_of(CURRENT_SHARE[name]).items():
                    row[f"share_{place}"] = share
                    row[f"events_with_{place}"] = events
                shares.append(row)
    return pd.DataFrame(rates), pd.DataFrame(shares)


def _count_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The first visit after a switch and two later ones, 10 at-risk seconds
    each: a1 has 4 events on the first and 2 on each later visit, a2 2 on
    each. On the first visit half of the content is on the current arm."""
    rates, shares = [], []
    for kind in KINDS:
        for animal in ANIMALS:
            for n in range(3):
                events = 4.0 if (animal == "a1" and n == 0) else 2.0
                key = {"animal": animal, "kind": kind, "count": COUNT, "n": float(n)}
                rates.append(
                    {**key, "at_risk_s": 10.0, "events": events,
                     "rate": events / 10.0, "why_no_rate": ""}
                )  # fmt: skip
                row = {**key, "events": events}
                for place, share in _shares_of(0.5 if n == 0 else 0.2).items():
                    row[f"share_{place}"] = share
                    row[f"events_with_{place}"] = events
                shares.append(row)
    return pd.DataFrame(rates), pd.DataFrame(shares)


def _well_replay() -> dict[str, pd.DataFrame]:
    """The replay by the visits since over the animals: the log ratio -1 at 1
    visit since and 0.2 at 21 to 40 (0.5 at a cell that is not reported), 0.1
    per doubling; the interval 0.1 below to 0.3 above."""
    kinds = (*KINDS, "SWR minus No SWR")

    def row(kind, value):
        return {"kind": kind, "log_ratio": value, "log_ratio_low": value - 0.1,
                "log_ratio_high": value + 0.3, "n_animals": 2,
                "n_animals_above_zero": 1}  # fmt: skip

    cells = {1.0: -1.0, 6.0: 0.5, 21.0: 0.2}
    return {
        WELL_REPLAY_RATES: pd.DataFrame(
            [{**row(k, v), "first": n} for k in kinds for n, v in cells.items()]
        ),
        WELL_REPLAY_SLOPES: pd.DataFrame([row(k, 0.1) for k in kinds]),
    }


def _runs(rate_note=None, content_note=None) -> tuple[RateRun, ContentRun]:
    rates, shares = _clock_tables()
    count_rates, count_shares = _count_tables()
    rate_run = RateRun(
        plan={},
        manifest={},
        tables={cr.OBSERVED_RATES: rates, OBSERVED_COUNT_RATES: count_rates},
        gains=pd.DataFrame(),
        paths=(),
        source="the rate run",
        heldout_source="",
        run_note=rate_note,
    )
    content_run = ContentRun(
        plan={},
        tables={
            OBSERVED_SHARES: shares,
            OBSERVED_COUNT_SHARES: count_shares,
            **_well_replay(),
        },
        gains=pd.DataFrame(),
        gain_summary=pd.DataFrame(),
        heldout_note=None,
        paths=(),
        source="the content run",
        heldout_source="",
        run_note=content_note,
    )
    return rate_run, content_run


def _values(**notes) -> dict:
    return {v.key: v for v in cr.content_rate_values(*_runs(**notes))}


def test_the_leaving_ratio_of_a_place_is_each_animal_s_content_rate_ratio():
    got = _values()
    key = "content_rate_observed_leaving_ratio_current_swr"
    # current arm: a1 4 * 0.6 / 2 over 8 * 0.2 / 2 = 1.5; a2 2 * 0.6 over 1.6
    assert got[f"{key}_highest"].value == pytest.approx(1.5)
    assert got[f"{key}_lowest"].value == pytest.approx(0.75)
    assert "(a2)" in got[f"{key}_lowest"].description
    assert got[f"{key}_animals"].value == 2
    assert got[f"{key}_animals_below_one"].value == 1
    # another place: a1 4 * 0.1 over 8 * 0.2 = 0.25; a2 0.125
    key = "content_rate_observed_leaving_ratio_far_well_no_swr"
    assert got[f"{key}_highest"].value == pytest.approx(0.25)
    assert got[f"{key}_lowest"].value == pytest.approx(0.125)
    assert got[f"{key}_animals_below_one"].value == 2


def test_the_first_visit_ratio_is_read_for_the_events_and_for_each_place():
    got = _values()
    # the events: a1 4 / 10 over 4 / 20 = 2; a2 2 / 10 over 4 / 20 = 1
    key = "content_rate_observed_first_visit_ratio_all_events_swr"
    assert got[f"{key}_highest"].value == pytest.approx(2.0)
    assert got[f"{key}_lowest"].value == pytest.approx(1.0)
    assert got[f"{key}_animals_below_one"].value == 0
    # the current arm: a1 4 * 0.5 / 10 over 4 * 0.2 / 20 = 5; a2 2.5
    key = "content_rate_observed_first_visit_ratio_current_swr"
    assert got[f"{key}_highest"].value == pytest.approx(5.0)
    assert got[f"{key}_lowest"].value == pytest.approx(2.5)
    # another place: a1 4 * 0.125 / 10 over 4 * 0.2 / 20 = 1.25; a2 0.625
    key = "content_rate_observed_first_visit_ratio_near_well_no_swr"
    assert got[f"{key}_highest"].value == pytest.approx(1.25)
    assert got[f"{key}_lowest"].value == pytest.approx(0.625)
    assert got[f"{key}_animals_below_one"].value == 1


def test_every_kind_and_place_has_its_four_values_with_known_tags():
    got = _values()
    places = len(ARM_CLASSES)
    replay = 5 * 3 * 3  # five values of three readings and three kinds
    assert len(got) == 4 * 2 * places + 4 * 2 * (places + 1) + replay
    assert all(v.pending is None for v in got.values())
    functions = {v.function for v in got.values()}
    assert functions == {
        "content_rate_leaving_values",
        "content_rate_first_visit_values",
        "well_replay_values",
    }
    names = ("content_rate_leaving", "content_rate_first_visit", "content_rate_recency")
    for name in names:
        assert tag_problems(TAGS[name].questions, TAGS[name].figures) == []


def test_the_replay_of_a_well_is_read_at_its_cells_and_per_doubling():
    got = _values()
    for word, log_ratio in (
        ("one_visit_since", -1.0),
        ("twenty_one_to_forty_visits_since", 0.2),
        ("per_doubling", 0.1),
    ):
        for kind in ("swr", "no_swr", "difference"):
            key = f"content_rate_well_replay_{word}_{kind}"
            assert got[key].value == pytest.approx(np.exp(log_ratio))
            assert got[f"{key}_low"].value == pytest.approx(np.exp(log_ratio - 0.1))
            assert got[f"{key}_high"].value == pytest.approx(np.exp(log_ratio + 0.3))
            assert got[f"{key}_animals"].value == 2
            assert got[f"{key}_animals_above_one"].value == 1


def test_a_note_of_either_run_makes_every_value_pending():
    got = _values(content_note="the content run is stale")
    assert all("the content run is stale" in v.pending for v in got.values())
    got = _values(rate_note="the rate run is stale")
    assert all("the rate run is stale" in v.pending for v in got.values())


def test_runs_of_other_events_are_refused():
    rate_run, content_run = _runs()
    shares = content_run.tables[OBSERVED_SHARES]
    shares["events"] = shares["events"] + 1
    with pytest.raises(ValueError, match="do not count the same events"):
        cr.content_rate_values(rate_run, content_run)
