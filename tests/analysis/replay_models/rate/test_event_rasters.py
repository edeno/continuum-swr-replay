"""Hand tests of the event rasters (``rate.event_rasters``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import event_rasters as er
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models


def _bins(rows):
    """Bins from tuples (visit, since, until, rew, visit rewarded, starts)."""
    columns = [
        rate_models.UNIT,
        rate_models.ARRIVAL,
        rate_models.LEAVING,
        rate_models.REWARD,
        rate_models.VISIT_REWARDED,
        rate_models.RESPONSE,
    ]
    return pd.DataFrame(rows, columns=columns)


def _cohort(kind="SWR"):
    """Visit 1, rewarded, 2 s long, its pump at 0.5 s: one start at 0.5 s and
    two in one bin at 1.0 s. Visit 2, rewarded, 1 s, no start. Visit 3,
    unrewarded, 0.6 s: one start at 0.3 s."""
    rows = _bins(
        [
            (1, 0.0, 2.0, 0, 1, 0),
            (1, 0.5, 1.5, 1, 1, 1),
            (1, 1.0, 1.0, 1, 1, 2),
            (1, 1.9, 0.1, 1, 1, 0),
            (2, 0.0, 1.0, 0, 1, 0),
            (2, 0.4, 0.6, 1, 1, 0),
            (3, 0.0, 0.6, 0, 0, 0),
            (3, 0.3, 0.3, 0, 0, 1),
        ]
    )
    return {("a1", "20200101", "02_r1"): rate_models.CohortRows(kind, rows, {})}


def test_visit_events_by_hand():
    visits, events = er.visit_events(_cohort())
    visits = visits.set_index("visit")
    assert visits.loc[1, "length_s"] == pytest.approx(2.0)
    assert visits.loc[1, "pump_s"] == pytest.approx(0.5) and visits.loc[1, "rewarded"]
    assert visits.loc[3, "length_s"] == pytest.approx(0.6)
    assert not visits.loc[3, "rewarded"] and np.isnan(visits.loc[3, "pump_s"])
    # a bin of two starts gives two rows, at its clocks
    np.testing.assert_allclose(sorted(events["since_s"]), [0.3, 0.5, 1.0, 1.0])
    assert set(events["kind"]) == {"SWR"}
    assert events.loc[events["since_s"] == 0.5, "until_s"].item() == pytest.approx(1.5)


def test_pool_density_by_hand():
    """Cells of 0.5 s, two row-bins: the rewarded block's visits sorted by
    length (visit 2, then visit 1), one per row-bin. Visit 1's row: one start
    in 0.5 to 1 s and two in 1 to 1.5 s over one visit at risk (2 and 4 per
    second); from 2 s on no visit is at risk (NaN). The unrewarded block has
    one visit, so one row-bin: its start at 0.3 s, 2 per second."""
    visits, events = er.visit_events(_cohort())
    table = er.pool_density(visits, events, "arrival", n_rows=2, width=0.5)
    rewarded = table[table["rewarded"]].set_index(["row_bin", "cell"])
    assert rewarded.loc[(1, 1), "rate"] == pytest.approx(2.0)
    assert rewarded.loc[(1, 2), "rate"] == pytest.approx(4.0)
    assert rewarded.loc[(1, 3), "events"] == 0 and rewarded.loc[(1, 3), "rate"] == 0
    assert (
        np.isnan(rewarded.loc[(1, 4), "rate"]) and rewarded.loc[(1, 4), "at_risk"] == 0
    )
    assert rewarded.loc[(0, 1), "rate"] == 0 and np.isnan(rewarded.loc[(0, 2), "rate"])
    assert rewarded.loc[(1, 0), "mean_length_s"] == pytest.approx(2.0)
    unrewarded = table[~table["rewarded"]].set_index(["row_bin", "cell"])
    assert set(unrewarded.index.get_level_values("row_bin")) == {0}
    assert unrewarded.loc[(0, 0), "rate"] == pytest.approx(2.0)
    assert np.isnan(unrewarded.loc[(0, 2), "rate"])
    # 16 cells of 0.5 s to 8 s
    assert table["cell"].max() == 15


def test_pool_density_on_the_leaving_clock():
    """By the time until leaving: visit 1's starts at 1.5 s and 1.0 s before
    leaving (one row-bin of the two rewarded visits: 1.0 s holds both)."""
    visits, events = er.visit_events(_cohort())
    table = er.pool_density(visits, events, "leaving", n_rows=1, width=0.5)
    rewarded = table[table["rewarded"]].set_index("cell")
    # cell 2 (1.0 to 1.5 s): visit 1 at risk only (visit 2 is 1 s long)
    assert rewarded.loc[2, "at_risk"] == 1 and rewarded.loc[2, "events"] == 2
    assert rewarded.loc[3, "events"] == 1


def test_the_example_session_is_the_middle_animals_most_typical():
    """Three animals with 2, 4 and 6 visits: the middle one is b; of b's
    sessions, the one nearest its medians."""
    rows = []
    for animal, sessions in (("a", [2]), ("b", [1, 2, 1]), ("c", [6])):
        for s, n in enumerate(sessions):
            rows += [(animal, f"2020010{s}", "02_r1", v) for v in range(n)]
    visits = pd.DataFrame(rows, columns=["animal", "session_date", "epoch", "visit"])
    events = visits.assign(kind="SWR")
    assert er.choose_example_session(visits, events) == ("b", "20200100", "02_r1")
