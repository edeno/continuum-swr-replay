"""The variants of the joint model, shared by the rate and the content series.

The lead's decision (2026-12-03): in the behavior model the uncertainty is
``value (1 - value) / (n + 1)``, ``n`` the evidence count, so the uncertainty
slope leaves the joint model of both series (and of the kind model, which
uses the rate's table); it stays as an alternative model, ``joint:unc``,
compared against ``joint``. Here: the table's mechanism
(``series_form.series_models(..., supplemental=...)``,
``series_form.variant``), the evidence count
(``visit_covariates.evidence_count``), and ``joint:unc``'s fit against the
OLD joint model's, pinned before the change.

The pinned fits (:data:`PINNED`) were made with the joint model as it was
before the change (``python tests/analysis/replay_models/test_series_variants.py
joint`` on the code before it); ``joint:unc`` less the recency's terms, which
came later, must give the same coefficients (:func:`old_joint`). Every fitted
number here is a simulation number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    evidence_count,
)
from tests.support._content_series_tables import draw_shares, synthetic_sessions
from tests.support._event_history_simulation import drawn_cohort
from tests.support._visit_rate_cohorts import KEYS

PINNED = Path(__file__).parent / "data" / "old_joint_pinned.json"
#: The tolerance of the comparison with the pinned coefficients.
ATOL = 1e-8
#: pinned on the arrival basis before the cap (0 to 20 s, 43 functions)
ANIMAL = rate_models.VisitRateSettings(fit_by="animal", arrival_range_s=20.0)


def _rate_cohort() -> dict:
    """Two sessions of one day whose events are drawn forward, with synthetic
    visit covariates (value and uncertainty drawn apart)."""
    return drawn_cohort(KEYS[:2], seed=5, n_visits=60, covariates={"first_switch": 3})


def _content_sessions() -> dict:
    """Two sessions of synthetic No SWR events, their shares drawn under the
    arm effects alone (one draw per event)."""
    keys = (("a1", "20200101", "02_r1"), ("a1", "20200101", "04_r2"))
    table, pe, visits = synthetic_sessions(keys, n_visits=80, swr_share=0.0, seed=11)
    rows = pd.concat(
        list(
            cc.content_rows(
                table,
                pe,
                visits,
                reference_log_duration=cc.reference_log_duration(table),
            )
            .kind_rows("No SWR")
            .values()
        ),
        ignore_index=True,
    )
    effects = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.5, -0.3, -0.4])
    drawn = draw_shares(rows, effects[rows[cc.ARM].to_numpy()], n_bins=1, seed=11)
    return cc.session_rows(drawn)


def old_joint() -> rate_models.SeriesModel:
    """``joint:unc`` without the recency's terms: the joint model as it was
    pinned, given whole."""
    unc = rate_models.VARIANTS["joint:unc"]
    recency = (rate_models.RECENCY_KEY, rate_models.NEVER_KEY)
    return sf.variant(
        rate_models.MODELS["joint"],
        ":unc without the recency",
        unc.question,
        [t for t in unc.terms if t not in recency],
    )


def fitted(model, families=("rate", "content")) -> dict[str, dict]:
    """The coefficients of the fit of ``model`` (a name, or a model given
    whole) at the animal in each of ``families``, by family."""
    fits = {}
    if "rate" in families:
        fits["rate"] = rate_fit.fit_visit_rate(
            _rate_cohort(), model=model, kind="SWR", settings=ANIMAL
        )
    if "content" in families:
        fits["content"] = content_fit.fit_content_series(
            _content_sessions(), model=model, kind="No SWR", settings=ANIMAL
        )
    out = {}
    for family, fit in fits.items():
        (record,) = fit.records
        out[family] = {
            "status": record.status,
            "terms": list(fit.spec.terms),
            "coef_names": list(record.coef_names),
            "coef": [float(c) for c in record.coef],
        }
    return out


# --- The table's mechanism ------------------------------------------------------


def test_the_joint_terms_leave_out_only_what_supplemental_questions_alone_add():
    questions = [
        ("Q-a", ("a",), "", "B"),
        ("Q-b", ("d", "b"), "", "Q-d"),
        ("Q-d", ("d",), "", "B"),
        ("Q-c", ("c",), "", "B"),
    ]
    assert sf.joint_terms(("x",), questions) == ("x", "a", "d", "b", "c")
    # Q-b's drift-like "d" stays: Q-d adds it too
    assert sf.joint_terms(("x",), questions, ("Q-b",)) == ("x", "a", "d", "c")
    assert sf.joint_terms(("x",), questions, ("Q-b", "Q-a")) == ("x", "d", "c")
    with pytest.raises(ValueError, match="names no question"):
        sf.joint_terms(("x",), questions, ("Q-z",))


def test_a_variant_is_named_by_its_parent_and_of_its_class_and_layer():
    joint = rate_models.MODELS["joint"]
    spec = sf.variant(joint, ":x", "q", (*joint.terms, rate_models.UNCERTAINTY_KEY))
    assert type(spec) is rate_models.SeriesModel
    assert (spec.name, spec.layer, spec.parent) == ("joint:x", "joint", "joint")
    assert spec.added(rate_models.MODELS) == (rate_models.UNCERTAINTY_KEY,)


# --- (a) The joint model has no uncertainty term ---------------------------------


def test_the_joint_model_of_each_family_has_no_uncertainty_term():
    assert rate_models.UNCERTAINTY_KEY not in rate_models.MODELS["joint"].terms
    assert rate_models.UNCERTAINTY_KEY not in ek.KIND_MODELS["joint"].terms
    assert ek.KIND_MODELS["joint"].terms == rate_models.MODELS["joint"].terms
    for key in (content_models.UNCERTAINTY_KEY, content_models.UNCERTAINTY_VISITED_KEY):
        assert key not in content_models.MODELS["joint"].terms
    # every other question's terms are there; the drift too, which the
    # uncertainty's questions also add
    for family, models in (
        ("rate", rate_models.MODELS),
        ("content", content_models.MODELS),
    ):
        others = {
            t
            for spec in models.values()
            if spec.layer == "question"
            and spec.name not in ("Q-uncertainty",)
            and spec.name not in ("Q-uncertainty-drift", "Q-first-visit")
            and spec.name != "Q-relative-value"
            for t in spec.terms
        }
        assert others == set(models["joint"].terms), family
    # the uncertainty's question models stay, against their parents
    assert rate_models.MODELS["Q-uncertainty"].added(rate_models.MODELS) == (
        rate_models.UNCERTAINTY_KEY,
    )
    assert rate_models.MODELS["Q-uncertainty-drift"].parent == "Q-drift"
    assert content_models.MODELS["Q-uncertainty"].added(content_models.MODELS) == (
        content_models.UNCERTAINTY_KEY,
    )
    assert set(rate_models.SUPPLEMENTAL) == {
        "Q-uncertainty",
        "Q-uncertainty-drift",
        "Q-first-visit",
        "Q-relative-value",
    }
    # the content series by place: the first visit after a switch is
    # supplemental there too (decisions of 2026-12-11)
    assert content_models.SUPPLEMENTAL == (
        "Q-relative-value",
        "Q-first-visit",
        "Q-uncertainty",
    )


def test_the_variants_of_each_family():
    rate = {
        name: spec.added(rate_models.MODELS)
        for name, spec in rate_models.VARIANTS.items()
    }
    assert rate == {
        "joint:unc": (rate_models.UNCERTAINTY_KEY,),
        "joint:value-smooth": (rate_models.VALUE_SMOOTH_KEY,),
        "joint:evidence": (rate_models.EVIDENCE_KEY,),
        "joint:relative-value": (rate_models.RELATIVE_VALUE_KEY,),
        "joint:before-switch": (rate_models.BEFORE_SWITCH_KEY,),
        "joint:first-visit": (rate_models.FIRST_VISIT_KEY,),
    }
    content = {
        name: spec.added(content_models.MODELS)
        for name, spec in content_models.VARIANTS.items()
    }
    assert content == {
        "joint:unc": (content_models.UNCERTAINTY_KEY,),
        "joint:unc-visited": (content_models.UNCERTAINTY_VISITED_KEY,),
        "joint:value-smooth": (content_models.VALUE_SMOOTH_KEY,),
        "joint:evidence": (content_models.EVIDENCE_VISITED_KEY,),
        "joint:first-visit": tuple(content_models.FIRST_VISIT_KEYS.values()),
        "joint:relative-value": tuple(content_models.RELATIVE_VALUE_KEYS.values()),
        "joint:before-switch": (content_models.BEFORE_SWITCH_KEY,),
    }
    for variants, models, every, value in (
        (
            rate_models.VARIANTS,
            rate_models.MODELS,
            rate_models.ALL_MODELS,
            rate_models.VALUE_KEY,
        ),
        (
            content_models.VARIANTS,
            content_models.MODELS,
            content_models.ALL_MODELS,
            content_models.VALUE_KEY,
        ),
    ):
        joint = models["joint"]
        for spec in variants.values():
            assert spec.parent == "joint" and spec.layer == "joint"
            assert every[spec.name] is spec and spec.name not in models
        # the smooth takes the value slope's place; everything else is joint's
        smooth = variants["joint:value-smooth"]
        assert value not in smooth.terms
        assert [t for t in smooth.terms if t in joint.terms] == [
            t for t in joint.terms if t != value
        ]
        assert smooth.terms.index(smooth.added(models)[0]) == joint.terms.index(value)
    assert (
        content_models.UNCERTAINTY_VISITED["joint"]
        is content_models.VARIANTS["joint:unc-visited"]
    )
    # the rate's family resolves a variant by name (its fits are of ALL_MODELS)
    assert rate_fit.RATE_FAMILY.models is rate_models.ALL_MODELS


def test_the_value_smooth_is_a_curve_reml_chooses_in_both_families():
    rate = sf.curve_terms(rate_models.model_terms("joint:value-smooth", ANIMAL))
    assert rate_models.VALUE_SMOOTH_TERM in rate
    content = sf.curve_terms(content_models.model_terms("joint:value-smooth", ANIMAL))
    assert f"s({content_models.VALUE_WITHIN_EVENT})" in content
    lo, hi, n_basis = sf.VALUE_BASIS
    (smooth,) = rate_models.TERMS[rate_models.VALUE_SMOOTH_KEY].build(ANIMAL)
    assert (smooth.lo, smooth.hi, smooth.n_basis) == (lo, hi, n_basis)
    assert smooth.penalty == sf.START_LOG_PENALTY


# --- (b) joint:unc is the old joint model -------------------------------------------


def test_joint_unc_has_the_old_joint_models_terms_in_their_order():
    """The rate series', and the recency's two terms just before the patch
    switch's (the content series by place, of 2026-12-11, has new models: its
    old joint model is not one of them)."""
    stored = json.loads(PINNED.read_text())
    assert list(old_joint().terms) == stored["rate"]["terms"]
    assert set(rate_models.VARIANTS["joint:unc"].terms) - set(old_joint().terms) == {
        rate_models.RECENCY_KEY,
        rate_models.NEVER_KEY,
    }


@pytest.mark.slow
def test_joint_unc_gives_the_old_joint_models_coefficients():
    """The rate series' (the content series by place has new models)."""
    stored = json.loads(PINNED.read_text())
    now = fitted(old_joint(), families=("rate",))
    for family in ("rate",):
        assert now[family]["status"] == stored[family]["status"] == "converged"
        assert now[family]["coef_names"] == stored[family]["coef_names"]
        np.testing.assert_allclose(
            now[family]["coef"], stored[family]["coef"], rtol=0, atol=ATOL
        )


# --- (d) The evidence count ---------------------------------------------------------


def test_the_evidence_count_against_hand_values():
    # Beta(2, 3): mean 0.4, variance 2 * 3 / (25 * 6) = 0.04, n = 5
    # Beta(1, 1): mean 0.5, variance 1 / 12, n = 2
    # Beta(9, 1): mean 0.9, variance 9 / (100 * 11), n = 10
    value = np.array([0.4, 0.5, 0.9, np.nan, 0.3])
    variance = np.array([0.04, 1 / 12, 9 / 1100, 0.01, np.nan])
    n = evidence_count(value, variance)
    np.testing.assert_allclose(n[:3], [5.0, 2.0, 10.0], rtol=1e-12)
    assert np.isnan(n[3:]).all()
    # the uncertainty is value (1 - value) / (n + 1)
    np.testing.assert_allclose(value[:3] * (1 - value[:3]) / (n[:3] + 1), variance[:3])


@pytest.mark.parametrize(
    ("value", "variance", "message"),
    [
        ([0.5, 0.0, 1.0], [0.1, 0.1, 0.1], "2 rows with a value outside, 0 with"),
        ([0.5, 0.5], [0.0, -0.1], "0 rows with a value outside, 2 with"),
        ([1.2], [0.0], "1 rows with a value outside, 1 with"),
    ],
)
def test_the_evidence_count_refuses_a_value_outside_0_1_or_a_variance_not_above_0(
    value, variance, message
):
    with pytest.raises(ValueError, match=message):
        evidence_count(np.array(value), np.array(variance))


if __name__ == "__main__":
    PINNED.parent.mkdir(exist_ok=True)
    PINNED.write_text(json.dumps(fitted(sys.argv[1]), indent=1) + "\n")
