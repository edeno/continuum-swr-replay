"""The variants of the rate series' joint model (``rate.models.VARIANTS``):
their columns, readings, held-out comparisons and simulated truths.

The lead's decision (2026-12-03): the uncertainty leaves the joint model
(``joint:unc`` keeps it), and two more variants are built for experiments:
the value as a smooth (``joint:value-smooth``) and a slope on the log evidence
count (``joint:evidence``). Two are about the patch switch (the lead, 2026-12-11):
the visits before the next one (``joint:before-switch``) and one indicator of
the first visit after one (``joint:first-visit``). The scientific point of the smooth is checked here
on simulated data (acceptance test c, on the rate family; the content
family's smooth is checked for its limit in its own tests): with a planted
inverted-U value effect (``value (1 - value)``) and an uncertainty that is
``value (1 - value) / (n + 1)``, as in the behavior model, the uncertainty
slope gains beside a straight-line value and no longer does once the value
is a smooth. The fits of (c) are on B4 and the variants' own terms (the
light path of ``rate.models.on_b4``: the synthetic bins have no event
times). Every fitted number here is a simulation number.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.covariate_timing import (
    assert_predictor_timing,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import (
    simulation as sr,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    summaries as vst,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    BEFORE_PATCH_SWITCH,
    SINCE_PATCH_SWITCH,
    UNCERTAINTY,
    UNTIL_PATCH_SWITCH,
    VALUE,
    evidence_count,
)
from continuum_swr_replay.analysis.replay_models.visit_design import KIND_GIVEN_AN_EVENT
from tests.support._event_history_simulation import drawn_cohort
from tests.support._visit_rate_cohorts import ANIMAL, KEYS, planted_cohort

B4 = rate_models.MODELS["B4"].terms


def _model(name: str, *added: str) -> rate_models.SeriesModel:
    """B4 and ``added``: a model of the light path, given whole."""
    return rate_models.SeriesModel(name, "question", name, (*B4, *added), "B4")


LINE = _model("line", rate_models.VALUE_KEY)
SMOOTH = _model("smooth", rate_models.VALUE_SMOOTH_KEY)
LINE_UNC = _model("line+unc", rate_models.VALUE_KEY, rate_models.UNCERTAINTY_KEY)
SMOOTH_UNC = _model(
    "smooth+unc", rate_models.VALUE_SMOOTH_KEY, rate_models.UNCERTAINTY_KEY
)
EVIDENCE = _model("evidence", rate_models.VALUE_KEY, rate_models.EVIDENCE_KEY)

#: The gains of (c), each a model against the one without its own terms;
#: the smooth against the line it replaces, read as nested.
GAINS = (
    sc.Comparison(
        "smooth against line", "adjusted", "smooth", "q", "smooth", "line", ("value",)
    ),
    sc.Comparison(
        "line+unc against line", "adjusted", "line+unc", "q", "line+unc", "line"
    ),
    sc.Comparison(
        "smooth+unc against smooth",
        "adjusted",
        "smooth+unc",
        "q",
        "smooth+unc",
        "smooth",
    ),
)
#: A held-out gain within this many nats of zero is noise (the smooth of a
#: straight line, or a term with nothing of its own to add, is about 1 nat
#: below zero here).
NOISE_NATS = 3.0


def _with_belief(rows: pd.DataFrame, i: int, rng: np.random.Generator) -> pd.DataFrame:
    """Each visit's uncertainty as the behavior model makes it: ``value (1 -
    value) / (n + 1)``, ``n`` the visit's evidence count (2 to 29)."""
    visit = rows["well_visit_id"].to_numpy(dtype=int)
    n = rng.integers(2, 30, int(visit.max()) + 1)[visit]
    value = rows[VALUE].to_numpy(dtype=float)
    return rows.assign(**{UNCERTAINTY: value * (1.0 - value) / (n + 1)})


def _cohort(effect, seed: int = 3) -> dict:
    return planted_cohort(
        KEYS,
        n_visits=120,
        total=3000.0,
        seed=seed,
        effect=effect,
        covariates={"first_switch": 3},
        prepare=_with_belief,
        bin_s=0.1,
    )


def _gains(cohort: dict) -> dict[str, float]:
    scores = sc.heldout_scores(
        cohort,
        family=rc.RATE,
        models=[LINE, SMOOTH, LINE_UNC, SMOOTH_UNC],
        kind="SWR",
        settings=ANIMAL,
        heldout=sc.HeldoutSettings(penalties="reml"),
    )
    gains = rc.heldout_gains(scores, GAINS)
    assert (gains["why_no_gain"] == "").all()
    return dict(zip(gains["comparison"], gains["gain_nats"], strict=True))


# --- (c) The value as a smooth -----------------------------------------------------


@pytest.mark.slow
def test_the_smooth_of_a_planted_straight_line_is_that_line_and_gains_nothing():
    slope = 2.0  # per unit of value
    cohort = _cohort(lambda rows: slope * (rows[VALUE] - 0.5))
    fit = rate_fit.fit_visit_rate(cohort, model=SMOOTH, kind="SWR", settings=ANIMAL)
    curve = vst.value_curves(fit, seed=0)
    truth = slope * (curve["point"] - sf.VALUE_REFERENCE)
    assert ((curve["low"] <= truth) & (truth <= curve["high"])).all()
    # REML takes the curve to its limit, the straight line
    assert (curve["log_penalty"] > 15).all()
    # the counts along the value's axis are joined to each point: the
    # synthetic values are between 0.2 and 0.8
    visits = curve.filter(like="visits_").sum(axis=1)
    inside = curve["point"].between(0.25, 0.75)
    assert visits[inside].gt(0).all() and visits[~inside].eq(0).all()
    gains = _gains(cohort)
    assert gains["smooth against line"] < NOISE_NATS
    assert gains["line+unc against line"] < NOISE_NATS
    assert gains["smooth+unc against smooth"] < NOISE_NATS


@pytest.mark.slow
def test_with_an_inverted_u_the_uncertainty_gains_beside_a_line_and_not_a_smooth():
    """The behavior model's uncertainty, ``v (1 - v) / (n + 1)``, holds part
    of an inverted-U value effect: beside a straight-line value its slope
    gains, and once the value is a smooth it no longer does."""
    size = 8.0
    cohort = _cohort(lambda rows: size * rows[VALUE] * (1.0 - rows[VALUE]))
    fit = rate_fit.fit_visit_rate(cohort, model=SMOOTH, kind="SWR", settings=ANIMAL)
    curve = vst.value_curves(fit, seed=0)
    v = curve["point"].to_numpy()
    truth = size * (v * (1 - v) - 0.25)
    assert ((curve["low"] <= truth) & (truth <= curve["high"])).all()
    gains = _gains(cohort)
    assert gains["smooth against line"] > 100.0
    assert gains["line+unc against line"] > 10.0
    assert gains["smooth+unc against smooth"] < NOISE_NATS


# --- The log evidence count --------------------------------------------------------


def test_the_evidence_column_is_made_from_the_belief_and_filled_at_the_unit():
    cohort = planted_cohort(
        KEYS[:1],
        n_visits=60,
        total=1500.0,
        seed=1,
        covariates={"missing": (5, 6)},
        bin_s=0.1,
    )
    (key,) = cohort
    rows, _ = rate_fit.model_rows(cohort[key].rows, EVIDENCE, ANIMAL)
    expected = np.log1p(evidence_count(rows[VALUE], rows[UNCERTAINTY]))
    np.testing.assert_allclose(rows[rate_models.EVIDENCE], expected)
    missing = rows["well_visit_id"].isin([5, 6]).to_numpy()
    assert np.isnan(rows.loc[missing, rate_models.EVIDENCE]).all()
    # a model without the slope has no such column
    assert (
        rate_models.EVIDENCE
        not in rate_fit.model_rows(cohort[key].rows, LINE, ANIMAL)[0]
    )
    out, record = rate_fit.unit_rows({key: rows}, EVIDENCE, ANIMAL)
    scale = record["covariate_scale"][rate_models.EVIDENCE]
    visits = rows.drop_duplicates("well_visit_id")[rate_models.EVIDENCE].dropna()
    assert scale["visit_mean"] == pytest.approx(visits.mean())
    assert scale["visit_sd"] == pytest.approx(visits.std(ddof=0))
    filled = out[key].loc[missing, rate_models.EVIDENCE]
    np.testing.assert_allclose(filled, scale["visit_mean"])
    assert record["neutral_filled"][rate_models.EVIDENCE]["visits"] == 2
    # held-out rows take the training rows' mean
    given = {**scale, "visit_mean": 1.5}
    held, _ = rate_fit.unit_rows(
        {key: rows},
        EVIDENCE,
        ANIMAL,
        covariate_scale={**record["covariate_scale"], rate_models.EVIDENCE: given},
    )
    np.testing.assert_allclose(held[key].loc[missing, rate_models.EVIDENCE], 1.5)


def test_a_planted_evidence_slope_is_recovered_and_read_on_every_scale():
    slope = 0.6  # per unit of log(n + 1)

    def effect(rows):
        n = evidence_count(rows[VALUE], rows[UNCERTAINTY])
        return slope * (np.log1p(n) - np.log1p(n).mean())

    cohort = planted_cohort(
        KEYS,
        n_visits=100,
        total=3000.0,
        seed=2,
        effect=effect,
        covariates={"first_switch": 3},
        prepare=_with_belief,
        bin_s=0.1,
    )
    fit = rate_fit.fit_visit_rate(cohort, model=EVIDENCE, kind="SWR", settings=ANIMAL)
    values = pd.concat(
        [vst.unit_estimands(fit, rate_models.EVIDENCE, scale=s) for s in vst.SCALES]
    ).set_index("scale")
    assert (values["why_no_value"] == "").all()
    raw = values.loc["per_raw_unit"]
    assert abs(raw["estimate"] - slope) < 2.576 * raw["se"]
    assert abs(raw["estimate"] - slope / 2) > 2.576 * raw["se"]
    assert np.isfinite(values.loc["per_visit_sd", "estimate"])


# --- The patch switch: the visits before it, the first visit after it ---------------

BEFORE = _model("before", rate_models.PATCH_SWITCH_KEY, rate_models.BEFORE_SWITCH_KEY)
SINCE = _model("since", rate_models.PATCH_SWITCH_KEY)
FIRST = _model("first", rate_models.FIRST_VISIT_KEY)


def _patch_cohort(effect) -> dict:
    """Sessions of 120 visits, a new patch every seventh visit or so."""
    return planted_cohort(
        KEYS,
        n_visits=120,
        total=3000.0,
        seed=7,
        effect=effect,
        covariates={"first_switch": 3},
        bin_s=0.1,
    )


def _after(rows: pd.DataFrame) -> np.ndarray:
    """+0.6 on the first visit after a switch only."""
    return 0.6 * rate_models.first_visit(rows)


def _before(rows: pd.DataFrame) -> np.ndarray:
    """A fall to -0.6 at the last visit before a switch, over about 2 visits."""
    n = rows[UNTIL_PATCH_SWITCH].to_numpy(dtype=float)
    return -0.6 * np.exp(-n / 2.0) * (rows[BEFORE_PATCH_SWITCH] == 1).to_numpy()


def test_the_first_visit_column_is_one_on_the_first_visit_after_a_switch_only():
    cohort = _patch_cohort(None)
    rows, _ = rate_fit.model_rows(cohort[KEYS[0]].rows, FIRST, ANIMAL)
    visits = rows.drop_duplicates("well_visit_id").set_index("well_visit_id")
    since = visits[SINCE_PATCH_SWITCH]
    first = visits[rate_models.FIRST_VISIT]
    # the session's first visit has the count 0 and is after no switch
    assert since.loc[0] == 0 and first.loc[0] == 0
    assert first.loc[3] == 1
    np.testing.assert_array_equal(first.iloc[1:], (since.iloc[1:] == 0).astype(float))
    assert (
        rate_models.FIRST_VISIT
        not in rate_fit.model_rows(cohort[KEYS[0]].rows, SINCE, ANIMAL)[0]
    )


def test_the_curve_before_a_switch_describes_and_leaves_out_the_last_stay():
    # it reads the later visits: the timing rule takes it as descriptive only
    assert rate_models.TERMS[rate_models.BEFORE_SWITCH_KEY].descriptive
    with pytest.raises(ValueError, match="descriptive"):
        assert_predictor_timing([UNTIL_PATCH_SWITCH], in_visit_bin=True)
    cohort = _patch_cohort(None)
    (key, *_) = cohort
    rows, _ = rate_fit.model_rows(cohort[key].rows, BEFORE, ANIMAL)
    out, record = rate_fit.unit_rows({key: rows}, BEFORE, ANIMAL)
    applies = out[key][rate_models.APPLIES[UNTIL_PATCH_SWITCH]]
    np.testing.assert_array_equal(applies, rows[BEFORE_PATCH_SWITCH])
    last_stay = out[key].loc[applies == 0, "well_visit_id"].unique()
    assert last_stay.max() == rows["well_visit_id"].max()
    filled = record["neutral_filled"][UNTIL_PATCH_SWITCH]
    assert filled["not_applied"]["visits"] == len(last_stay)
    assert filled["missing"]["visits"] == 0


@pytest.mark.slow
def test_an_effect_before_a_switch_and_one_after_it_are_told_apart():
    """Both planted: the curve over the visits until the switch and the one
    over the visits since it each recover their own, the last and the first
    visit of a stay included; with the one after it planted only, the curve
    before it is flat."""

    def shapes(effect):
        cohort = _patch_cohort(effect)
        fit = rate_fit.fit_visit_rate(cohort, model=BEFORE, kind="SWR", settings=ANIMAL)
        rows = pd.concat([c.rows for c in cohort.values()])
        out = {}
        for count in (SINCE_PATCH_SWITCH, UNTIL_PATCH_SWITCH):
            curve = vst.count_shape_curves(fit, count, seed=0).set_index(count)
            out[count] = curve["estimate"]
        return out, rows

    both, rows = shapes(lambda r: _after(r) + _before(r))
    applied = rows[rows[BEFORE_PATCH_SWITCH] == 1]
    truth = _before(applied)
    n = applied[UNTIL_PATCH_SWITCH].to_numpy()
    for visits in (0.0, 1.0, 4.0):
        planted = truth[n == visits].mean() - truth.mean()
        assert abs(both[UNTIL_PATCH_SWITCH].loc[visits] - planted) < 0.15
    assert both[SINCE_PATCH_SWITCH].loc[0.0] > 0.3
    after_only, _ = shapes(_after)
    assert np.abs(after_only[UNTIL_PATCH_SWITCH].loc[:8.0]).max() < 0.15
    assert after_only[SINCE_PATCH_SWITCH].loc[0.0] > 0.3


@pytest.mark.slow
def test_the_first_visit_step_is_recovered_and_beats_the_curve_held_out():
    """A planted step on the first visit only: its slope is recovered, and the
    one indicator predicts held-out visits no worse than the curve."""
    cohort = _patch_cohort(_after)
    fit = rate_fit.fit_visit_rate(cohort, model=FIRST, kind="SWR", settings=ANIMAL)
    value = vst.unit_estimands(fit, rate_models.FIRST_VISIT, scale="per_raw_unit")
    assert (value["why_no_value"] == "").all()
    assert (abs(value["estimate"] - 0.6) < 3 * value["se"]).all()
    scores = sc.heldout_scores(
        cohort,
        family=rc.RATE,
        models=[FIRST, SINCE, rate_models.MODELS["B4"]],
        kind="SWR",
        settings=ANIMAL,
        heldout=sc.HeldoutSettings(penalties="reml"),
    )
    gains = rc.heldout_gains(
        scores,
        [
            sc.Comparison("step", "adjusted", "first", "q", "first", "B4"),
            sc.Comparison("rival", "rival", "first", "q", "first", "since"),
        ],
    )
    assert (gains["why_no_gain"] == "").all()
    gain = dict(zip(gains["comparison"], gains["gain_nats"], strict=True))
    assert gain["step"] > 10.0
    assert gain["rival"] > -NOISE_NATS


# --- (e) The comparisons of the variants against the joint model -------------------


def test_the_comparisons_name_each_variant_against_the_joint_model():
    names = {c.name: c for c in rc.COMPARISONS}
    for variant in rate_models.VARIANTS.values():
        comparison = names[f"{variant.name} against joint"]
        assert comparison.reading == (
            "rival" if variant.name == rate_models.FIRST_VISIT_MODEL else "adjusted"
        )
        assert (comparison.model, comparison.against) == (variant.name, "joint")
        assert comparison.question == variant.question
    assert names["joint:value-smooth against joint"].replaced == (
        rate_models.VALUE_KEY,
    )
    assert names["joint:unc against joint"].replaced == ()
    assert names["joint:first-visit against joint"].replaced == ()
    assert names["joint:before-switch against joint"].replaced == ()
    # the old adjusted reading of the uncertainty is gone, and so is its model
    assert "joint against joint without Q-uncertainty" not in names
    assert "Q-uncertainty" not in rc.DROP_ONE
    assert "Q-uncertainty-drift" not in rc.DROP_ONE
    compared = {m.name for m in rc.compared_models()}
    assert set(rate_models.VARIANTS) <= compared
    assert "joint without Q-uncertainty" not in compared
    # the figure's list and the supplement's
    assert all(label != "Uncertainty" for label, _ in rc.HELDOUT_TERMS)
    # the figure's list holds the first three; the two about the patch switch
    # are reported and drawn in no figure
    variants = (*rc.SUPPLEMENT_HELDOUT_TERMS, *rc.PATCH_SWITCH_HELDOUT_TERMS)
    assert [c for _, c in variants if c.endswith("against joint")] == [
        f"{name} against joint" for name in rate_models.VARIANTS
    ]
    # the step itself, beside every other question's term: its own gain
    step = names["joint:first-visit against joint without Q-patch-switch"]
    models = {m.name: m for m in rc.compared_models()}
    assert step.reading == "adjusted" and step.replaced == ()
    assert set(models[step.model].terms) - set(models[step.against].terms) == {
        rate_models.FIRST_VISIT_KEY
    }
    assert set(models[step.against].terms) < set(models[step.model].terms)
    for _, comparison in (*rc.HELDOUT_TERMS, *variants):
        assert comparison in names


def test_a_replaced_term_must_be_the_smaller_models_alone():
    scores = pd.DataFrame(
        {
            "model": ["a", "b"],
            "model_terms": ['["x", "y"]', '["x", "z"]'],
            "reason": ["", ""],
            "unit": ["u", "u"],
            "penalties": ["reml", "reml"],
            "fit_by": ["animal", "animal"],
            **{c: ["", ""] for c in ("kind", "animal")},
            **{c: [0, 0] for c in ("n_folds", "block_visits", "fold")},
        }
    )
    bad = sc.Comparison("a against b", "adjusted", "a", "q", "a", "b", ("x",))
    with pytest.raises(ValueError, match="replaced term"):
        rc.heldout_gains(scores, [bad])
    not_nested = sc.Comparison("a against b", "adjusted", "a", "q", "a", "b")
    with pytest.raises(ValueError, match="are not all terms"):
        rc.heldout_gains(scores, [not_nested])


@pytest.mark.slow
def test_each_variant_comparison_gives_a_gain_on_a_small_cohort():
    # enough visits before the first switch in each training fold for the level
    # of the curve over the visits since it (``support.MIN_UNITS``)
    cohort = drawn_cohort(
        KEYS[:2], seed=5, n_visits=60, covariates={"first_switch": 10}
    )
    scores = sc.heldout_scores(
        cohort,
        family=rc.RATE,
        models=["joint", *rate_models.VARIANTS],
        kind="SWR",
        settings=ANIMAL,
        heldout=sc.HeldoutSettings(n_folds=2, penalties="reml"),
    )
    comparisons = [
        c
        for c in rc.COMPARISONS
        if c.against == "joint" and c.model in rate_models.VARIANTS
    ]
    assert len(comparisons) == len(rate_models.VARIANTS)
    gains = rc.heldout_gains(scores, comparisons)
    assert len(gains) == len(rate_models.VARIANTS)
    assert (gains["why_no_gain"] == "").all()
    assert np.isfinite(gains["gain_nats"]).all()
    assert (gains["n_session_folds_with_gain"] == gains["n_session_folds"]).all()


# --- (f) The simulation's scenarios and truths --------------------------------------


def test_every_effect_scenarios_plant_the_joint_models_terms_and_not_the_uncertainty():
    joint = set(rate_models.MODELS["joint"].terms)
    assert set(sr.JOINT_EFFECTS) == {k for k in sr.EFFECTS if k in joint}
    assert rate_models.UNCERTAINTY_KEY not in sr.JOINT_EFFECTS
    for name in (
        "all_planted",
        "all_planted_no_event_rule",
        "kind_difference",
        "all_planted_independent",
        "all_planted_no_visit_term",
    ):
        assert sr.SCENARIOS[name].planted == sr.JOINT_EFFECTS, name
    assert sr.SCENARIOS["alone_uncertainty"].planted == (rate_models.UNCERTAINTY_KEY,)


@pytest.mark.parametrize("scenario", ["alone_value", "nothing_planted"])
def test_the_truth_of_the_variants_readings(scenario):
    cohort = planted_cohort(
        KEYS[:2], n_visits=60, total=1500.0, seed=4, covariates={}, bin_s=0.1
    )
    rows = {key: c.rows for key, c in cohort.items()}
    planted = dataclasses.replace(sr.SCENARIOS[scenario], noise="independent")
    scales = sr.scales_of(rows)
    truth = sr.truth_table(
        rows, planted, scales, animal="rat", fit_bys=["animal"], settings=ANIMAL
    )
    for kind in ("SWR", "No SWR"):
        of_kind = truth[truth["kind"] == kind]
        curve = of_kind[of_kind["reading"] == "value_curves"]
        assert curve["point"].tolist() == list(sf.VALUE_GRID)
        assert (curve["name"] == rate_models.VALUE_SMOOTH_TERM).all()
        slope = (
            scales.slope(rate_models.VALUE_KEY) if scenario == "alone_value" else 0.0
        )
        np.testing.assert_allclose(curve["truth"], slope * (curve["point"] - 0.5))
        (evidence,) = of_kind.loc[
            (of_kind["reading"] == "values")
            & (of_kind["name"] == rate_models.EVIDENCE),
            "truth",
        ]
        assert evidence == 0.0
    # the kind model's truth has them too, as SWR's less No SWR's
    kind = truth[truth["kind"] == KIND_GIVEN_AN_EVENT]
    assert (kind["reading"] == "value_curves").sum() == len(sf.VALUE_GRID)


# --- The value's readings in a model whose value is a smooth ----------------------


def test_a_smooth_value_beside_rew_value_gives_only_the_rew_value_readings():
    """``joint:value-smooth`` keeps ``rew:value`` and has no straight-line
    value slope: of the value's three summed readings it gives the
    difference between rewarded and unrewarded time only (the ``rew:value``
    slope per unit of value), on the raw and the visit scale; per SD of the
    value over the bins it has no value (no SD of the value in the design).
    The two that need the straight-line slope are not its readings."""
    spec = _model(
        "smooth+surprise", rate_models.VALUE_SMOOTH_KEY, rate_models.REW_X_VALUE_KEY
    )
    cohort = planted_cohort(
        KEYS, n_visits=80, total=2500.0, seed=6, covariates={}, bin_s=0.1
    )
    fit = rate_fit.fit_visit_rate(cohort, model=spec, kind="SWR", settings=ANIMAL)
    names = vst.model_estimands(fit)
    assert (
        vst.VALUE_REWARDED_LESS_UNREWARDED in names and rate_models.REW_X_VALUE in names
    )
    for absent in (vst.VALUE_IN_REWARDED_TIME, vst.VALUE_IN_UNREWARDED_TIME, VALUE):
        assert absent not in names
    with pytest.raises(ValueError, match="its value is a smooth") as error:
        vst.unit_estimands(fit, vst.VALUE_IN_REWARDED_TIME)
    assert "without rew:value" not in str(error.value)
    reading = {
        scale: vst.unit_estimands(
            fit, vst.VALUE_REWARDED_LESS_UNREWARDED, scale=scale
        ).iloc[0]
        for scale in vst.SCALES
    }
    product = vst.unit_estimands(
        fit, rate_models.REW_X_VALUE, scale="per_raw_unit"
    ).iloc[0]
    (record,) = fit.records
    design = fit.design_of(record)
    # rew:value per raw unit of the product: rew times (value - center), so
    # per raw unit of value in rewarded time
    raw = reading["per_raw_unit"]
    assert raw["why_no_value"] == "" and raw["estimate"] == pytest.approx(
        product["estimate"]
    )
    assert raw["se"] == pytest.approx(product["se"])
    visit_sd = record.model_settings["covariate_scale"][VALUE]["visit_sd"]
    visit = reading["per_visit_sd"]
    assert visit["estimate"] == pytest.approx(raw["estimate"] * visit_sd)
    assert visit["why_no_value"] == ""
    per_bin = reading["per_bin_sd"]
    assert np.isnan(per_bin["estimate"])
    assert per_bin["why_no_value"].startswith("not in the model: ")
    assert VALUE not in design.coef_names
    # a model with the straight-line slope and no rew:value keeps its message
    line = rate_fit.fit_visit_rate(cohort, model=LINE, kind="SWR", settings=ANIMAL)
    with pytest.raises(ValueError, match="without rew:value"):
        vst.unit_estimands(line, vst.VALUE_IN_REWARDED_TIME)
