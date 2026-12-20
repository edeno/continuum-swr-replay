"""The observed rate of content by place, on tables small enough to check by
hand: the content of a cell is its events times their mean share, its rate
that over the at-risk seconds, and the places' rates sum to the events' rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_rates as cr

PLACES = ("here", "there")


def _rates() -> pd.DataFrame:
    """One animal and kind, two leaving cells: 4 events in 2 s, 6 in 2 s; an
    open cell with no rate."""
    rows = [
        (0, 0.0, 0.25, 2.0, 4.0, 2.0, ""),
        (1, 0.25, 0.5, 2.0, 6.0, 3.0, ""),
        (2, 0.5, np.inf, 5.0, 1.0, np.nan, "open-ended cell"),
    ]
    columns = [
        "cell",
        "cell_start_s",
        "cell_end_s",
        "at_risk_s",
        "events",
        "rate",
        "why_no_rate",
    ]
    table = pd.DataFrame(rows, columns=columns)
    table["point"] = (table["cell_start_s"] + table["cell_end_s"]) / 2
    return table.assign(animal="a1", kind="SWR", axis="leaving", state="all")


def _shares(events=(5.0, 5.0, 1.0), here=(0.8, 0.5, 1.0)) -> pd.DataFrame:
    """The same cells in the content table. One event sits in the neighboring
    cell (5 and 5 events against the rate table's 4 and 6); the totals agree."""
    table = _rates()[["animal", "kind", "axis", "state", "cell_start_s", "cell_end_s"]]
    table = table.assign(events=list(events))
    table["share_here"] = list(here)
    table["share_there"] = 1 - table["share_here"]
    for place in PLACES:
        table[f"events_with_{place}"] = table["events"]
    return table


def test_the_content_of_a_cell_is_its_events_times_their_mean_share():
    got = cr.observed_content_rates(_rates(), _shares(), PLACES)
    assert len(got) == 3 * 2
    first = got[(got["cell"] == 0)].set_index("place")
    # 5 events with a mean share of 0.8 here: 4 events' worth, over 2 s
    assert first.loc["here", "content"] == pytest.approx(4.0)
    assert first.loc["here", "rate"] == pytest.approx(2.0)
    assert first.loc["there", "rate"] == pytest.approx(0.5)
    assert (first["events"] == 5).all()


def test_the_places_rates_sum_to_the_content_table_s_events_per_second():
    got = cr.observed_content_rates(_rates(), _shares(), PLACES)
    total = got.groupby("cell")["rate"].sum(min_count=1)
    assert total[0] == pytest.approx(5 / 2)
    assert total[1] == pytest.approx(5 / 2)


def test_a_cell_without_a_rate_has_no_content_rate():
    got = cr.observed_content_rates(_rates(), _shares(), PLACES)
    open_cell = got[got["cell"] == 2]
    assert open_cell["rate"].isna().all()
    assert (open_cell["why_no_rate"] == "open-ended cell").all()
    assert open_cell["content"].sum() == pytest.approx(1.0)


def test_a_cell_with_no_event_has_zero_content():
    rates = _rates()
    rates.loc[rates["cell"] == 0, "events"] = 0.0
    rates.loc[rates["cell"] == 1, "events"] = 10.0
    shares = _shares(events=(0.0, 10.0, 1.0), here=(np.nan, 0.5, 1.0))
    got = cr.observed_content_rates(rates, shares, PLACES)
    assert (got.loc[got["cell"] == 0, "content"] == 0).all()
    assert (got.loc[got["cell"] == 0, "rate"] == 0).all()


def test_the_rows_of_an_axis_the_rates_lack_are_not_read():
    extra = _shares().assign(axis="length")
    got = cr.observed_content_rates(
        _rates(), pd.concat([_shares(), extra], ignore_index=True), PLACES
    )
    assert set(got["axis"]) == {"leaving"}


def test_tables_of_other_events_are_refused():
    with pytest.raises(ValueError, match="do not count the same events"):
        cr.observed_content_rates(_rates(), _shares(events=(5.0, 6.0, 1.0)), PLACES)


def test_tables_of_other_cells_are_refused():
    shares = _shares()
    shares.loc[shares["cell_start_s"] == 0.25, "cell_end_s"] = 0.6
    with pytest.raises(ValueError, match="do not have the same cells"):
        cr.observed_content_rates(_rates(), shares, PLACES)


def test_shares_made_with_a_minimum_of_events_are_refused():
    shares = _shares(here=(np.nan, 0.5, 1.0))
    with pytest.raises(ValueError, match="minimum number of events"):
        cr.observed_content_rates(_rates(), shares, PLACES)


def _count_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two animals, one kind, the visits since a patch switch 0 to 2. Animal
    a2 has at-risk time and no event at the value 2 (no row of shares)."""
    rates = pd.DataFrame(
        [
            ("a1", 0, 10.0, 4.0),
            ("a1", 1, 10.0, 2.0),
            ("a1", 2, 30.0, 6.0),
            ("a2", 0, 5.0, 2.0),
            ("a2", 1, 5.0, 4.0),
            ("a2", 2, 15.0, 0.0),
        ],
        columns=["animal", "n", "at_risk_s", "events"],
    ).assign(kind="SWR", count="since", why_no_rate="")
    rates["rate"] = rates["events"] / rates["at_risk_s"]
    shares = pd.DataFrame(
        [
            ("a1", 0, 4.0, 0.5),
            ("a1", 1, 2.0, 0.5),
            ("a1", 2, 6.0, 0.5),
            ("a2", 0, 2.0, 1.0),
            ("a2", 1, 4.0, 0.25),
        ],
        columns=["animal", "n", "events", "share_here"],
    ).assign(kind="SWR", count="since")
    shares["share_there"] = 1 - shares["share_here"]
    for place in PLACES:
        shares[f"events_with_{place}"] = shares["events"]
    return rates, shares


def test_the_content_by_a_count_keeps_a_value_with_no_event():
    got = cr.observed_count_content_rates(*_count_tables(), PLACES)
    assert len(got) == 6 * 2
    empty = got[(got["animal"] == "a2") & (got["n"] == 2)]
    assert (empty["events"] == 0).all() and (empty["rate"] == 0).all()
    here = got[(got["animal"] == "a1") & (got["n"] == 0) & (got["place"] == "here")]
    assert here["rate"].item() == pytest.approx(4 * 0.5 / 10)


def test_a_value_of_the_count_the_rates_lack_is_refused():
    rates, shares = _count_tables()
    with pytest.raises(ValueError, match="do not count the same events"):
        cr.observed_count_content_rates(rates[rates["n"] < 2], shares, PLACES)
    shares = pd.concat(
        [shares, shares.iloc[[0]].assign(n=7, events=0.0)], ignore_index=True
    )
    with pytest.raises(ValueError, match="no at-risk time"):
        cr.observed_count_content_rates(rates, shares, PLACES)


def test_the_first_value_is_read_against_every_other_value_per_animal():
    table = cr.observed_count_content_rates(*_count_tables(), PLACES)
    got = cr.count_rate_ratios(table, "since", 0).set_index("place")
    # here, a1: 2 / 10 over (1 + 3) / 40 = 2; a2: 2 / 5 over (1 + 0) / 20 = 8
    assert got.loc["here", "lowest"] == pytest.approx(2.0)
    assert got.loc["here", "highest"] == pytest.approx(8.0)
    assert got.loc["here", "lowest_animal"] == "a1"
    assert got.loc["here", "n_animals"] == 2
    assert got.loc["here", "n_animals_below_one"] == 0
    # there, a1: the same 2; a2: 0 / 5 over 3 / 20 = 0
    assert got.loc["there", "lowest"] == pytest.approx(0.0)
    assert got.loc["there", "highest"] == pytest.approx(2.0)
    assert got.loc["there", "n_animals_below_one"] == 1


def test_the_events_themselves_are_read_as_one_place():
    rates, _ = _count_tables()
    got = cr.count_rate_ratios(rates.assign(place="all"), "since", 0, amount="events")
    # a1: 4 / 10 over 8 / 40 = 2; a2: 2 / 5 over 4 / 20 = 2
    assert got["lowest"].item() == pytest.approx(2.0)
    assert got["highest"].item() == pytest.approx(2.0)


def test_an_animal_without_a_rate_at_the_other_values_is_not_counted():
    rates, shares = _count_tables()
    table = cr.observed_count_content_rates(rates, shares, PLACES)
    table = table[~((table["animal"] == "a2") & (table["n"] > 0))]
    got = cr.count_rate_ratios(table, "since", 0).set_index("place")
    assert got.loc["here", "n_animals"] == 1
    with pytest.raises(ValueError, match="No row of the count"):
        cr.count_rate_ratios(table, "until", 0)
