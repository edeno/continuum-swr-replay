"""The content series' cohort step and its table of models: small hand cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content import content_series as cs


@pytest.mark.parametrize(
    "terms",
    [
        (cs.ARM_SESSION_KEY, cs.LEN_KEY, cs.ROLE_KEY),
        (cs.ARM_SESSION_KEY, ":prev_self", cs.ROLE_KEY),
        (cs.ARM_SESSION_KEY, cs.ROLE_KEY, cs.LEN_KEY, ":prev_self"),
        (cs.ARM_SESSION_KEY, cs.ROLE_KEY, ":prev_other", ":prev_self"),
    ],
)
def test_a_model_with_the_previous_event_or_length_terms_out_of_order_is_refused(
    terms,
):
    with pytest.raises(ValueError, match="order"):
        cs.ContentModel("x", "question", "?", terms, None)


def test_a_model_in_order_is_built():
    terms = (cs.ARM_SESSION_KEY, cs.ROLE_KEY, ":prev_self", ":prev_other", cs.LEN_KEY)
    assert cs.ContentModel("x", "question", "?", terms, None).terms == terms


def test_previous_only_when_it_differs_from_current() -> None:
    role = cs.assign_roles(
        np.array([1, 2, 1, 2, 7]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([2.0, 2.0, 1.0, np.nan, 7.0]),
    )
    assert role.tolist() == ["current", "previous", "current", "other_leaf", "trunk"]


def _candidates(n_events: int = 2) -> pd.DataFrame:
    """Nine rows per event, the current arm 1, the shares even."""
    return pd.DataFrame(
        {
            cs.UNIT: np.repeat([f"e{i}" for i in range(n_events)], 9),
            cs.ARM: np.tile(np.arange(9), n_events),
            "occupancy_well_arm": 1.0,
            cs.RESPONSE: 1.0 / 9.0,
        }
    )


def test_well_formed_candidates_pass() -> None:
    cs.check_candidates(_candidates())


@pytest.mark.parametrize(
    "change, match",
    [
        (
            lambda t: t.assign(candidate_arm=t[cs.ARM].replace({8: -1})),
            "outside the nine",
        ),
        (
            lambda t: t[~((t[cs.UNIT] == t[cs.UNIT].iloc[0]) & (t[cs.ARM] == 3))],
            "exactly one row",
        ),
        (lambda t: t.assign(occupancy_well_arm=6.0), "leaf arm of the visited well"),
        (lambda t: t.assign(arm_fraction=0.2), "sum to one"),
    ],
)
def test_the_track_rules_are_checked(change, match) -> None:
    """A junction place bin is not an arm; each well touches one leaf arm."""
    with pytest.raises(ValueError, match=match):
        cs.check_candidates(change(_candidates()))


def _random_session(seed: int, n_events: int = 200) -> pd.DataFrame:
    """One session's rows of both kinds, events in time order without overlap,
    the rows shuffled."""
    rng = np.random.default_rng(seed)
    visit = np.sort(rng.integers(0, 30, n_events))
    start = np.cumsum(rng.uniform(0.2, 1.0, n_events))
    end = start + rng.uniform(0.02, 0.15, n_events)
    kind = np.where(rng.random(n_events) < 0.5, "SWR", "No SWR")
    shares = rng.dirichlet(np.full(9, 0.3), n_events)
    rows = pd.DataFrame(
        {
            cs.UNIT: np.repeat([f"e{i}" for i in range(n_events)], 9),
            cs.KIND: np.repeat(kind, 9),
            cs.VISIT: np.repeat(visit, 9),
            cs.ARM: np.tile(np.arange(9), n_events),
            cs.RESPONSE: shares.ravel(),
            cs.EVENT_START: np.repeat(start, 9),
            cs.EVENT_END: np.repeat(end, 9),
        }
    )
    return rows.sample(frac=1.0, random_state=seed)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_previous_event_shares_match_a_loop_over_the_events(seed) -> None:
    """The vectorized step equals a plain loop: for each event, the latest
    earlier event of the same kind (of the other kind) in its visit."""
    rows = _random_session(seed)
    out = cs.previous_event_shares(rows)
    events = (
        rows.groupby(cs.UNIT)[[cs.KIND, cs.VISIT, cs.EVENT_START, cs.EVENT_END]]
        .first()
        .sort_values(cs.EVENT_START)
    )
    share = rows.set_index([cs.UNIT, cs.ARM])[cs.RESPONSE]
    expected = {c: {} for c in (cs.PREV_SELF, cs.PREV_OTHER)}
    lags = {c: {} for c in (cs.PREV_SELF_LAG, cs.PREV_OTHER_LAG)}
    last: dict = {}
    for eid, e in events.iterrows():
        other = "No SWR" if e[cs.KIND] == "SWR" else "SWR"
        for column, lag, k in (
            (cs.PREV_SELF, cs.PREV_SELF_LAG, e[cs.KIND]),
            (cs.PREV_OTHER, cs.PREV_OTHER_LAG, other),
        ):
            earlier = last.get((e[cs.VISIT], k))
            expected[column][eid] = earlier
            lags[lag][eid] = (
                np.nan if earlier is None else e[cs.EVENT_START] - earlier[1]
            )
        last[(e[cs.VISIT], e[cs.KIND])] = (eid, e[cs.EVENT_END])
    for column, lag in (
        (cs.PREV_SELF, cs.PREV_SELF_LAG),
        (cs.PREV_OTHER, cs.PREV_OTHER_LAG),
    ):
        want = np.array(
            [
                0.0
                if expected[column][u] is None
                else share[(expected[column][u][0], a)]
                for u, a in zip(rows[cs.UNIT], rows[cs.ARM], strict=True)
            ]
        )
        np.testing.assert_array_equal(out[column].to_numpy(), want)
        np.testing.assert_array_equal(
            out[lag].to_numpy(), rows[cs.UNIT].map(lags[lag]).to_numpy(dtype=float)
        )
