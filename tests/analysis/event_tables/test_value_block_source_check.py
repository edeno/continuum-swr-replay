"""The event x arm value block must be the ``qvals_table`` it was joined from
(``prepare_data._assert_value_block_matches_source``).

Three events at stops 1, 2 and 9. Stops 1 and 2 have a qvals row; stop 9 is
outside every modeled trial, so it has none and its value is missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_tables.prepare_data import (
    _assert_value_block_matches_source,
)
from continuum_swr_replay.data_loaders.constants import port_columns

BELIEF = "reward_belief_mean_candidate_arm_preoutcome"
PORTS = port_columns("reward_belief_mean")


def _qvals() -> pd.DataFrame:
    beliefs = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]])
    return pd.DataFrame(beliefs, columns=PORTS).assign(stop_id=[1, 2])


def _event_arm() -> pd.DataFrame:
    """Nine arm rows per event; a trunk arm of a modeled stop holds 0."""
    beliefs = [
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0, 0.0],
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.0, 0.0, 0.0],
        [np.nan] * 9,
    ]
    return pd.DataFrame(
        {
            "stop_id": np.repeat([1, 2, 9], 9),
            "candidate_arm": np.tile(np.arange(9), 3),
            BELIEF: np.concatenate(beliefs),
        }
    )


def test_equal_values_pass_and_a_stop_without_a_qvals_row_is_allowed():
    _assert_value_block_matches_source(_event_arm(), _qvals())


@pytest.mark.parametrize(
    ("value", "rows"),
    [(0.31, "1 leaf row.*0 of them missing"), (np.nan, "1 leaf row.*1 of them")],
    ids=["another value", "a missing value"],
)
def test_one_built_value_that_is_not_the_sources_is_refused(value, rows):
    table = _event_arm()
    table.loc[2, BELIEF] = value  # stop 1, arm 2: 0.3 in qvals
    with pytest.raises(ValueError, match=f"disagrees.*{rows}"):
        _assert_value_block_matches_source(table, _qvals())


def test_a_whole_missing_value_block_is_refused():
    table = _event_arm().assign(**{BELIEF: np.nan})
    with pytest.raises(ValueError, match="12 leaf row.*2 stop.*12 of them missing"):
        _assert_value_block_matches_source(table, _qvals())


@pytest.mark.parametrize(
    ("n_kept", "message"),
    [(1, "6 leaf row.*1 stop.*6 of them"), (0, "12 leaf row.*2 stop.*12 of them")],
)
def test_a_built_value_of_a_stop_without_a_qvals_row_is_refused(n_kept, message):
    with pytest.raises(ValueError, match=message):
        _assert_value_block_matches_source(_event_arm(), _qvals().iloc[:n_kept])


def test_tables_with_no_stop_in_common_are_refused():
    table = _event_arm().assign(**{BELIEF: np.nan})
    with pytest.raises(ValueError, match="no event's stop has a row in qvals_table"):
        _assert_value_block_matches_source(table, _qvals().assign(stop_id=[101, 102]))


def test_a_source_without_the_ports_beliefs_is_refused():
    with pytest.raises(ValueError, match="lacks required column"):
        _assert_value_block_matches_source(
            _event_arm(), _qvals().drop(columns=PORTS[3])
        )


@pytest.mark.parametrize(
    ("table", "qvals"),
    [
        (_event_arm(), None),
        (_event_arm().iloc[:0], _qvals()),
    ],
    ids=["no qvals table", "no events"],
)
def test_with_nothing_to_compare_the_check_passes(table, qvals):
    _assert_value_block_matches_source(table, qvals)
