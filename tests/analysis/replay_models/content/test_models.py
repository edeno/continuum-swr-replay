"""The content series' cohort step and its table of models: small hand cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import models as content_models


@pytest.mark.parametrize(
    "terms",
    [
        (
            content_models.ARM_SESSION_KEY,
            content_models.LEN_KEY,
            content_models.ROLE_KEY,
        ),
        (content_models.ARM_SESSION_KEY, ":prev_self", content_models.ROLE_KEY),
        (
            content_models.ARM_SESSION_KEY,
            content_models.ROLE_KEY,
            content_models.LEN_KEY,
            ":prev_self",
        ),
        (
            content_models.ARM_SESSION_KEY,
            content_models.ROLE_KEY,
            ":prev_other",
            ":prev_self",
        ),
    ],
)
def test_a_model_with_the_previous_event_or_length_terms_out_of_order_is_refused(
    terms,
):
    with pytest.raises(ValueError, match="order"):
        content_models.ContentModel("x", "question", "?", terms, None)


def test_a_model_in_order_is_built():
    terms = (
        content_models.ARM_SESSION_KEY,
        content_models.ROLE_KEY,
        ":prev_self",
        ":prev_other",
        content_models.LEN_KEY,
    )
    assert content_models.ContentModel("x", "question", "?", terms, None).terms == terms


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
            content_cohort.UNIT: np.repeat([f"e{i}" for i in range(n_events)], 9),
            content_cohort.KIND: np.repeat(kind, 9),
            content_cohort.VISIT: np.repeat(visit, 9),
            content_cohort.ARM: np.tile(np.arange(9), n_events),
            content_cohort.RESPONSE: shares.ravel(),
            content_cohort.EVENT_START: np.repeat(start, 9),
            content_cohort.EVENT_END: np.repeat(end, 9),
        }
    )
    return rows.sample(frac=1.0, random_state=seed)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_previous_event_shares_match_a_loop_over_the_events(seed) -> None:
    """The vectorized step equals a plain loop: for each event, the latest
    earlier event of the same kind (of the other kind) in its visit."""
    rows = _random_session(seed)
    out = content_design.previous_event_shares(rows)
    events = (
        rows.groupby(content_cohort.UNIT)[
            [
                content_cohort.KIND,
                content_cohort.VISIT,
                content_cohort.EVENT_START,
                content_cohort.EVENT_END,
            ]
        ]
        .first()
        .sort_values(content_cohort.EVENT_START)
    )
    share = rows.set_index([content_cohort.UNIT, content_cohort.ARM])[
        content_cohort.RESPONSE
    ]
    expected = {c: {} for c in (content_models.PREV_SELF, content_models.PREV_OTHER)}
    lags = {
        c: {} for c in (content_models.PREV_SELF_LAG, content_models.PREV_OTHER_LAG)
    }
    last: dict = {}
    for eid, e in events.iterrows():
        other = "No SWR" if e[content_cohort.KIND] == "SWR" else "SWR"
        for column, lag, k in (
            (
                content_models.PREV_SELF,
                content_models.PREV_SELF_LAG,
                e[content_cohort.KIND],
            ),
            (content_models.PREV_OTHER, content_models.PREV_OTHER_LAG, other),
        ):
            earlier = last.get((e[content_cohort.VISIT], k))
            expected[column][eid] = earlier
            lags[lag][eid] = (
                np.nan
                if earlier is None
                else e[content_cohort.EVENT_START] - earlier[1]
            )
        last[(e[content_cohort.VISIT], e[content_cohort.KIND])] = (
            eid,
            e[content_cohort.EVENT_END],
        )
    for column, lag in (
        (content_models.PREV_SELF, content_models.PREV_SELF_LAG),
        (content_models.PREV_OTHER, content_models.PREV_OTHER_LAG),
    ):
        want = np.array(
            [
                0.0
                if expected[column][u] is None
                else share[(expected[column][u][0], a)]
                for u, a in zip(
                    rows[content_cohort.UNIT], rows[content_cohort.ARM], strict=True
                )
            ]
        )
        np.testing.assert_array_equal(out[column].to_numpy(), want)
        np.testing.assert_array_equal(
            out[lag].to_numpy(),
            rows[content_cohort.UNIT].map(lags[lag]).to_numpy(dtype=float),
        )
