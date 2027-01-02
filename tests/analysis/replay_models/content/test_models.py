"""The content series' cohort step and its table of models: small hand cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import summaries as css


@pytest.mark.parametrize(
    "terms",
    [
        (content_models.ARM_SESSION_KEY, ":prev_self", content_models.PLACE_KEY),
        (
            content_models.ARM_SESSION_KEY,
            content_models.PLACE_KEY,
            ":prev_other",
            ":prev_self",
        ),
    ],
)
def test_a_model_with_the_previous_event_terms_out_of_order_is_refused(terms):
    with pytest.raises(ValueError, match="order"):
        content_models.ContentModel("x", "question", "?", terms, None)


def test_a_model_in_order_is_built():
    terms = (
        content_models.ARM_SESSION_KEY,
        content_models.PLACE_KEY,
        ":prev_self",
        ":prev_other",
    )
    assert content_models.ContentModel("x", "question", "?", terms, None).terms == terms


def test_the_table_of_models_by_place():
    """The lead's decisions of 2026-12-11: the base adds each effect by place,
    every question's parent is C6 but those that extend another question,
    and the joint model has every question's terms but the supplemental
    ones."""
    models = content_models.MODELS
    places = content_cohort.EFFECT_PLACES
    assert list(models) == [
        *(f"C{k}" for k in range(7)),
        "Q-familiarity",
        "Q-history",
        "Q-value",
        "Q-surprise",
        "Q-relative-value",
        "Q-recency-and-switch",
        "Q-first-visit",
        "Q-drift",
        "Q-uncertainty",
        "Q-rule-change",
        "joint",
    ]
    added = {
        name: [t for t in spec.terms if t not in models[spec.parent].terms]
        for name, spec in models.items()
        if spec.parent is not None
    }
    assert added["C1"] == [content_models.PLACE_KEY]
    assert added["C2"] == [content_models.ARRIVAL_KEYS[p] for p in places]
    assert added["C3"] == [content_models.REW_KEYS[p] for p in places]
    assert added["C5"] == [content_models.LEAVING_KEYS[p] for p in places]
    assert added["C6"] == [content_models.CURRENT_WELL_KEY]
    assert added["Q-surprise"] == list(content_models.SURPRISE_KEYS.values())
    assert added["Q-relative-value"] == list(
        content_models.RELATIVE_VALUE_KEYS.values()
    )
    assert added["Q-recency-and-switch"] == [
        content_models.RECENCY_KEY,
        *content_models.NEVER_KEYS.values(),
        *content_models.PATCH_SWITCH_KEYS.values(),
    ]
    assert set(content_models.PATCH_SWITCH_KEYS) == {*places, "left_patch"}
    parents = {n: s.parent for n, s in models.items() if s.layer == "question"}
    assert parents == {
        "Q-familiarity": "C6",
        "Q-history": "Q-familiarity",
        "Q-value": "C6",
        "Q-surprise": "Q-value",
        "Q-relative-value": "Q-value",
        "Q-recency-and-switch": "C6",
        "Q-first-visit": "C6",
        "Q-drift": "C6",
        "Q-uncertainty": "Q-drift",
        "Q-rule-change": "C6",
    }
    joint = set(models["joint"].terms)
    assert content_models.UNCERTAINTY_KEY not in joint
    assert not joint & set(content_models.FIRST_VISIT_KEYS.values())
    assert not joint & set(content_models.RELATIVE_VALUE_KEYS.values())
    for name in ("Q-history", "Q-surprise", "Q-recency-and-switch", "Q-rule-change"):
        assert set(models[name].terms) <= joint
    # no length-adjusted model, no previous-well term
    every = {t for m in content_models.ALL_MODELS.values() for t in m.terms}
    assert not any("len" in t or "prev_well" in t for t in every)


def test_every_simple_coefficient_that_is_read_is_a_read_slope():
    """The design requires a penalty of the columns of ``READ_SLOPES``: every
    simple coefficient of the readings is among them."""
    read = {column for _, column, _ in css.ESTIMANDS.values() if column}
    assert read <= set(content_models.READ_SLOPES)


def test_the_variants_and_reduced_forms():
    joint = content_models.MODELS["joint"].terms
    variants = content_models.VARIANTS
    first = variants[content_models.FIRST_VISIT_MODEL].terms
    assert len(first) == len(joint)
    for p, key in content_models.PATCH_SWITCH_KEYS.items():
        assert key not in first
        assert first[joint.index(key)] == content_models.FIRST_VISIT_KEYS[p]
    assert variants[content_models.BEFORE_SWITCH_MODEL].terms == (
        *joint,
        content_models.BEFORE_SWITCH_KEY,
    )
    assert content_models.NOT_NESTED == (content_models.FIRST_VISIT_MODEL,)
    leaving, drift = content_models.REDUCED_FORMS.values()
    assert set(joint) - set(leaving.terms) == {
        content_models.LEAVING_KEYS["near_well"],
        content_models.LEAVING_KEYS["far_trunk"],
    }
    assert set(joint) - set(drift.terms) == set(content_models.DRIFT_KEYS.values())
    assert set(drift.terms) - set(joint) == {content_models.DRIFT_FAR_KEY}
    # the reduced forms are not models of the run
    assert not set(content_models.REDUCED_FORMS) & set(content_models.ALL_MODELS)


def test_every_term_of_every_model_builds():
    settings = sf.VisitRateSettings()
    for spec in (
        *content_models.ALL_MODELS.values(),
        *content_models.REDUCED_FORMS.values(),
    ):
        pairs = content_models.model_term_pairs(spec, settings)
        assert [k for k, _ in pairs][0] == content_models.ARM_SESSION_KEY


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
