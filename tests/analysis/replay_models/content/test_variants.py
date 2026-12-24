"""The variants of the content series' joint model (``content.models.VARIANTS``):
their columns, readings, held-out comparisons and simulated truths.

The lead's decision (2026-12-03): the uncertainty slope leaves the joint
model (``joint:unc`` keeps it, ``joint:unc-visited`` adds it on the visited
far wells), and two more variants are built for experiments: the value as a
smooth (``joint:value-smooth``) and a slope on the log evidence count on the
visited far wells (``joint:evidence``). The lead's decisions of 2026-12-11 add
``joint:first-visit`` (not nested) and ``joint:before-switch``. Every fitted
number here is a simulation number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.content import (
    summaries as css,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    evidence_count,
)
from tests.support._content_series_tables import draw_shares, synthetic_sessions

KEYS = (("a1", "20200101", "02_r1"), ("a1", "20200101", "04_r2"))
ANIMAL = rate_models.VisitRateSettings(fit_by="animal")
ARM_EFFECTS = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.5, -0.3, -0.4])
#: A light model of the base's first levels: the arm effects and the places.
C1 = content_models.MODELS["C1"].terms


def _light(name: str, *added: str) -> content_models.ContentModel:
    return content_models.ContentModel(name, "question", name, (*C1, *added), "C1")


@pytest.fixture(scope="module")
def cohort() -> cc.ContentCohort:
    table, pe, visits = synthetic_sessions(KEYS, n_visits=80, swr_share=0.0, seed=11)
    return cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )


@pytest.fixture(scope="module")
def staying_cohort() -> cc.ContentCohort:
    """A cohort whose walks stay in their patch at 3 visits in 4, as the
    animals do: 57 of its 301 events come before the session's first patch
    switch, and 73 are first visits after one. (The walk of :func:`cohort`
    leaves the patch at 4 visits in 5: 6 of its 481 events come before the
    first switch, so in each fold of the joint model, whose missing values
    leave out the session's first events, the level after a patch switch
    has no event on its other side and is left out by the support rule.)"""
    table, pe, visits = synthetic_sessions(
        KEYS, n_visits=50, swr_share=0.0, seed=11, stay=0.75
    )
    return cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )


def _drawn(cohort, eta_of=None, seed=11) -> dict:
    rows = pd.concat(list(cohort.kind_rows("No SWR").values()), ignore_index=True)
    eta = ARM_EFFECTS[rows[cc.ARM].to_numpy()]
    if eta_of is not None:
        eta = eta + eta_of(rows)
    return cc.session_rows(draw_shares(rows, eta, n_bins=1, seed=seed))


# --- The columns ------------------------------------------------------------------


def test_the_value_on_the_smooths_rows_by_hand():
    rows = pd.DataFrame(
        {
            cc.UNIT: [1, 1, 1, 1, 2, 2],
            cc.LEAF: [1, 1, 1, 0, 1, 0],
            cc.VALUE_ARM: [0.2, 0.6, np.nan, 0.0, np.nan, 0.0],
        }
    )
    # event 1: a leaf row's own value; its mean 0.4 on the leaf row without one
    # and on the trunk row; event 2 has no value: 0.5 everywhere
    np.testing.assert_allclose(
        content_design.value_within_event(rows), [0.2, 0.6, 0.4, 0.4, 0.5, 0.5]
    )
    # a straight line on it is the value slope's (the deviation within the
    # event) plus a constant within each event: its limit is the value slope
    line = 3.0 * content_design.value_within_event(
        rows
    ) - 3.0 * content_design.within_event_deviation(rows, cc.VALUE_ARM)
    spread = pd.Series(line).groupby(rows[cc.UNIT].to_numpy()).agg(np.ptp)
    assert (spread < 1e-12).all()


def test_the_log_evidence_count_is_on_the_visited_far_well_rows(cohort):
    rows = cohort.rows
    visited = rows[cc.FAR_VISITED].to_numpy() == 1
    expected = np.log1p(
        evidence_count(
            rows.loc[visited, cc.VALUE_ARM], rows.loc[visited, cc.UNCERT_ARM]
        )
    )
    np.testing.assert_allclose(rows.loc[visited, cc.EVIDENCE_ARM], expected)
    assert (rows.loc[~visited, cc.EVIDENCE_ARM] == 0).all()
    # the synthetic beliefs are Beta's: their counts are the visits plus the prior
    assert np.isfinite(expected).all() and (expected > 0).all()
    # joint:evidence reads its deviation within the event over those rows
    zero = dict.fromkeys(
        (content_design.SURPRISE_CENTER, *content_design.LEVEL_CENTERS.values()), 0.0
    )
    out = content_design.event_columns(rows, "joint:evidence", ANIMAL, centers=zero)
    np.testing.assert_allclose(
        out[content_models.EVIDENCE_VISITED],
        content_design.within_event_deviation(rows, cc.EVIDENCE_ARM, cc.FAR_VISITED),
    )
    assert content_models.VALUE_WITHIN_EVENT in content_design.event_columns(
        rows, "joint:value-smooth", ANIMAL, centers=zero
    )


# --- The fits and their readings --------------------------------------------------


def test_the_smooth_of_a_planted_straight_line_holds_that_line(cohort):
    slope = -4.0  # per unit of value, on the leaf rows

    def eta_of(rows):
        return slope * content_design.within_event_deviation(rows, cc.VALUE_ARM)

    sessions = _drawn(cohort, eta_of)
    fit = content_fit.fit_content_series(
        sessions,
        model=_light("smooth", content_models.VALUE_SMOOTH_KEY),
        kind="No SWR",
        settings=ANIMAL,
    )
    assert fit.records[0].status == "converged"
    curve = css.value_curves(fit, seed=0)
    assert curve["point"].tolist() == list(sf.VALUE_GRID)
    assert (curve["axis"] == cc.VALUE_ARM).all()
    truth = slope * (curve["point"] - sf.VALUE_REFERENCE)
    with_rows = curve["rows"] > 0
    assert with_rows.sum() >= 5
    inside = (curve["low"] <= truth) & (truth <= curve["high"])
    assert inside[with_rows].all()
    # the counts are of the leaf rows: every leaf row in one cell
    leaf = sum(int((r[cc.LEAF] == 1).sum()) for r in sessions.values())
    assert curve["rows"].sum() == leaf


def test_a_planted_evidence_slope_is_recovered_and_read(cohort):
    slope = 3.0  # per unit of log(n + 1), on the visited far-well rows

    def eta_of(rows):
        return slope * content_design.within_event_deviation(
            rows, cc.EVIDENCE_ARM, cc.FAR_VISITED
        )

    sessions = _drawn(cohort, eta_of)
    fit = content_fit.fit_content_series(
        sessions,
        model=_light("evidence", content_models.EVIDENCE_VISITED_KEY),
        kind="No SWR",
        settings=ANIMAL,
    )
    (raw,) = css.unit_estimands(
        fit, "evidence_visited_arm", scale="per_raw_unit"
    ).itertuples()
    assert raw.why_no_value == ""
    assert abs(raw.estimate - slope) < 2.576 * raw.se
    assert abs(raw.estimate - slope / 2) > 2.576 * raw.se


# --- (e) The comparisons of the variants against the joint model -------------------


def test_the_comparisons_name_each_variant_against_the_joint_model():
    names = {c.name: c for c in csc.COMPARISONS}
    for variant in content_models.VARIANTS.values():
        comparison = names[f"{variant.name} against joint"]
        nested = variant.name not in content_models.NOT_NESTED
        assert comparison.reading == ("adjusted" if nested else "rival")
        assert (comparison.model, comparison.against) == (variant.name, "joint")
    assert names["joint:value-smooth against joint"].replaced == (
        content_models.VALUE_KEY,
    )
    # the first visit's step against the joint model without the switch curves
    step = names[
        f"{content_models.FIRST_VISIT_MODEL} against {csc.PATCH_SWITCH_DROP.name}"
    ]
    assert step.reading == "adjusted"
    assert set(content_models.MODELS["joint"].terms) - set(
        csc.PATCH_SWITCH_DROP.terms
    ) == set(content_models.PATCH_SWITCH_KEYS.values())
    # the old forms of the uncertainty's readings are gone
    assert "Q-uncertainty" not in csc.DROP_ONE
    for gone in ("UNCERTAINTY_AGAINST_RECENCY", "UNCERTAINTY_BEYOND_RECENCY"):
        assert not hasattr(csc, gone)
    assert not any("without Q-uncertainty" in name for name in names)
    # the arms not visited recently: the recency curve and the patch-switch
    # curves, Q-recency-and-switch's adjusted reading
    assert csc.NOT_VISITED_RECENTLY_TERMS == (
        content_models.RECENCY_KEY,
        *content_models.PATCH_SWITCH_KEYS.values(),
    )
    group = csc.NOT_VISITED_RECENTLY_MODEL
    assert set(content_models.MODELS["joint"].terms) - set(group.terms) == set(
        csc.NOT_VISITED_RECENTLY_TERMS
    )
    assert names[csc.NOT_VISITED_RECENTLY].against == group.name
    assert set(content_models.VARIANTS) <= {m.name for m in csc.compared_models()}
    # the two reduced forms: checks of the held-out stage only
    for reduced in content_models.REDUCED_FORMS.values():
        comparison = names[f"joint against {reduced.name}"]
        assert comparison.reading == "group"
        assert reduced in csc.compared_models()


@pytest.mark.slow
@pytest.mark.parametrize("variant", content_models.VARIANTS)
def test_each_variant_comparison_gives_a_gain_on_a_small_cohort(
    staying_cohort, variant
):
    """On :func:`staying_cohort`, the folds with the penalties held at the
    full fits' (a REML search per model, not per fold). One variant a test, so
    that they can run at the same time."""
    sessions = _drawn(staying_cohort)
    scores = csc.heldout_scores(
        sessions,
        models=["joint", variant],
        kind="No SWR",
        settings=ANIMAL,
        heldout=sc.HeldoutSettings(n_folds=2, penalties="held"),
    )
    comparisons = [
        c for c in csc.COMPARISONS if c.against == "joint" and c.model == variant
    ]
    assert len(comparisons) == 1
    gains = csc.heldout_gains(scores, comparisons)
    assert len(gains) == 1
    assert (gains["why_no_gain"] == "").all()
    assert np.isfinite(gains["gain_nats"]).all()


# --- (f) The simulation's scenarios and truths --------------------------------------


def test_every_effect_plants_the_joint_models_terms():
    planted = sim.SCENARIOS["every_effect"].planted
    assert set(planted) == {
        k for k in sim.EFFECTS if k in content_models.MODELS["joint"].terms
    }
    assert content_models.UNCERTAINTY_KEY not in planted
    assert content_models.UNCERTAINTY_VISITED_KEY not in planted
    assert not set(planted) & set(content_models.FIRST_VISIT_KEYS.values())
    assert sim.SCENARIOS["value_only"].planted == (content_models.VALUE_KEY,)
    assert sim.SCENARIOS["uncertainty_only"].planted == (
        content_models.UNCERTAINTY_VISITED_KEY,
    )
    assert not any("no_length" in name for name in sim.SCENARIOS)


@pytest.mark.parametrize("scenario", ["value_only", "nothing"])
def test_the_truth_of_the_variants_readings(cohort, scenario):
    sessions = cohort.kind_rows("No SWR")
    truth = sim.truth_table(sessions, scenario, seed=1, settings=ANIMAL)
    context = sim.animal_context(sessions, seed=1)
    planted = sim.SCENARIOS[scenario]
    slope = (
        context.slope(content_models.VALUE_KEY)
        if content_models.VALUE_KEY in planted.planted
        else 0.0
    )
    part = truth[(truth["reading"] == "value_curves") & (truth["fit_by"] == "animal")]
    assert part["point"].tolist() == list(sf.VALUE_GRID)
    assert (part["name"] == cc.VALUE_ARM).all()
    expected = slope * (part["point"] - sf.VALUE_REFERENCE)
    np.testing.assert_allclose(part["truth"], expected)
    evidence = truth[
        (truth["reading"] == "values") & (truth["name"] == "evidence_visited_arm")
    ]
    assert set(evidence["scale"]) == set(css.SCALES)
    assert (evidence["truth"] == 0.0).all()
