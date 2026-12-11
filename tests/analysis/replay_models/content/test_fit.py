"""The content series: its rows, its table of models, its design and its fit."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression import design as regression_design
from continuum_swr_replay.analysis.regression.design import (
    build_design,
)
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Slope,
)
from continuum_swr_replay.analysis.replay_models import content_cohort, visit_covariates
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.content import (
    checks as cc,
)
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import (
    summaries as css,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.analysis.replay_models.test_content_cohort import _missing_session
from tests.analysis.replay_models.test_not_at_risk import KEY as NOT_AT_RISK_KEY
from tests.analysis.replay_models.test_not_at_risk import (
    _session as _not_at_risk_session,
)
from tests.support._content_series_tables import (
    draw_shares,
    synthetic_sessions,
)

KEY = ("a1", "20200101", "02_r1")


# --- The covariates, by hand ------------------------------------------------------


def test_the_recency_curve_acts_on_the_visited_other_leaf_rows_only():
    """Decision C11: an arm never visited has no trials since its last visit
    (its row holds a stand-in); its level is the familiarity curve's (C6), and
    the recency curve is zero there and on every row that is not another leaf
    arm."""
    sessions = _unit(n_visits=80)
    (rows,) = sessions.values()
    other = (rows[content_cohort.OTH] == 1).to_numpy()
    never = (rows[content_cohort.NEVER_X_OTH] == 1).to_numpy()
    assert never.any()
    np.testing.assert_array_equal(
        rows[content_cohort.OTH_VISITED], (other & ~never).astype(float)
    )
    # a visited other arm is one with a visit 1 back: the familiarity curve's
    # lag 1 holds the recency curve's level
    np.testing.assert_array_equal(
        rows[content_cohort.OTH_VISITED], rows[content_cohort.ARM_VISIT_LAGS[0]]
    )
    settings = rate_models.VisitRateSettings()
    own, _ = content_design.unit_rows(sessions, "Q-recency", settings)
    pooled = pd.concat(list(own.values()), ignore_index=True)
    design = content_design.build_content_design("Q-recency", pooled, settings)
    (term,) = [
        t
        for t in design.terms
        if t.kind == "smooth" and t.covariate == content_cohort.SINCE_VISIT
    ]
    X = design.build(pooled).X[:, term.columns]
    visited = pooled[content_cohort.OTH_VISITED].to_numpy() == 1
    assert not X[~visited].any()
    assert np.abs(X[visited]).max() > 0


# --- Missing covariates ----------------------------------------------------------


def test_the_deviation_of_an_event_with_one_missing_leaf_value_by_hand():
    table, pe, visits = _missing_session()
    rows = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    ).rows
    deviation = content_design.within_event_deviation(rows, content_cohort.VALUE_ARM)
    first = (rows[content_cohort.UNIT] == 1).to_numpy()
    raw = table.loc[
        table["event_id"] == 1, content_cohort.VALUE_ARM
    ].to_numpy()  # arms 0..8
    known = raw[1:6]  # arms 1 to 5 (arm 0 missing)
    expected = np.r_[0.0, known - known.mean(), 0.0, 0.0, 0.0]
    np.testing.assert_allclose(deviation[first], expected, atol=1e-15)
    # an event with no leaf value: every row neutral
    assert not deviation[(rows[content_cohort.UNIT] == 3).to_numpy()].any()


@pytest.mark.parametrize(
    ("model", "column", "filled"),
    [
        ("Q-value", content_cohort.VALUE_ARM, {"rows": 7, "events": 2}),
        ("Q-uncertainty", content_cohort.UNCERT_ARM, {"rows": 2, "events": 1}),
    ],
)
def test_the_unit_step_fills_a_missing_value_with_the_neutral_one_and_counts_it(
    model, column, filled
):
    table, pe, visits = _missing_session()
    sessions = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    ).kind_rows("No SWR")
    prepared, record = content_design.unit_rows(
        sessions, model, rate_models.VisitRateSettings()
    )
    (rows,) = prepared.values()
    (given,) = sessions.values()
    assert np.isfinite(rows[column]).all()
    np.testing.assert_array_equal(
        rows[column], content_design.within_event_deviation(given, column)
    )
    assert record["neutral_filled"] == {column: filled}
    scale = record["covariate_scale"][column]
    leaf = given[content_cohort.LEAF] == 1
    known = given.loc[leaf, column].dropna()
    assert scale["rows"] == content_cohort.LEAF
    assert scale["n_rows_known"] == len(known) == 18 - filled["rows"]
    np.testing.assert_allclose(scale["mean"], known.mean())
    np.testing.assert_allclose(
        scale["within_event_sd"], rows.loc[leaf, column].std(ddof=0)
    )


# --- The design --------------------------------------------------------------------


def _unit(seed=4, n_visits=60, swr_share=0.0, keys=(KEY,)):
    """The No SWR rows of synthetic sessions, by session."""
    table, pe, visits = synthetic_sessions(
        keys, n_visits=n_visits, swr_share=swr_share, seed=seed
    )
    cohort = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    )
    return cohort.kind_rows("No SWR")


def test_an_event_level_covariate_without_an_arm_indicator_is_refused():
    (rows,) = _unit().values()
    rows = rows.assign(log_time_since_visit_start=0.0, log_time_until_visit_end=0.0)
    terms = [
        Category(content_cohort.ARM, tuple(range(9)), 0, "none"),
        Slope(content_cohort.REWARD, -1.0),
    ]
    design = build_design(
        terms, rows, intercept=False, baseline=content_models.BASELINE
    )
    with pytest.raises(ValueError, match="reward_this_visit"):
        content_design.refuse_event_level_columns(design, rows)
    # on the current arm's row it is a column of the model
    terms[1] = Slope(content_cohort.REW_X_CUR, -1.0)
    design = build_design(
        terms, rows, intercept=False, baseline=content_models.BASELINE
    )
    content_design.refuse_event_level_columns(design, rows)


@pytest.mark.parametrize(
    ("model", "column"),
    [
        ("Q-value", content_cohort.VALUE_ARM),
        ("Q-uncertainty", content_cohort.UNCERT_ARM),
    ],
)
def test_a_constant_added_to_an_events_leaf_values_changes_nothing(model, column):
    """The value and uncertainty slopes are within the event's leaf arms: an
    event's mean leaf value does not act as a leaf-against-trunk contrast."""
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sessions = _unit(n_visits=40)
    rng = np.random.default_rng(0)
    shifted = {}
    for key, rows in sessions.items():
        events = pd.factorize(rows[content_cohort.UNIT])[0]
        shift = rng.normal(0.0, 1.0, events.max() + 1)[events]
        leaf = rows[content_cohort.LEAF].to_numpy() == 1
        shifted[key] = rows.assign(
            **{column: rows[column] + np.where(leaf, shift, 0.0)}
        )

    def design_matrix(given):
        prepared, _ = content_design.unit_rows(given, model, settings)
        rows = pd.concat(list(prepared.values()), ignore_index=True)
        return content_design.build_content_design(model, rows, settings).build(rows).X

    np.testing.assert_allclose(
        design_matrix(shifted), design_matrix(sessions), atol=1e-12
    )


@pytest.mark.parametrize(
    "model",
    [
        *content_models.MODELS,
        *(m.name for m in content_models.LENGTH_ADJUSTED.values()),
    ],
)
def test_every_model_builds_on_a_synthetic_unit(model):
    sessions = _unit(n_visits=80)
    settings = rate_models.VisitRateSettings()
    own, _ = content_design.unit_rows(sessions, model, settings)
    rows = pd.concat(list(own.values()), ignore_index=True)
    design = content_design.build_content_design(model, rows, settings)
    assert design.intercept_column is None
    assert not any(n.startswith("role[trunk]") for n in design.coef_names)


def test_the_length_variant_adds_len_on_each_role_level_and_each_read_slope():
    names = {
        t.column
        for t in content_models.model_terms(
            "joint:len", rate_models.VisitRateSettings()
        )
        if isinstance(t, Slope)
    }
    assert {*content_cohort.LEN_X_ROLE.values()} <= names
    # joint's read slopes (the previous event's are joint:prev's, and the
    # uncertainty slopes and the evidence count's are variants', which have
    # no length variant; the lead's decision of 2026-12-03)
    variants_only = (
        content_models.PREV_SELF,
        content_models.PREV_OTHER,
        content_cohort.UNCERT_ARM,
        content_models.UNCERT_VISITED,
        content_models.EVIDENCE_VISITED,
    )
    for column in content_models.READ_SLOPES:
        if column not in variants_only:
            assert f"{column}_x_len" in names
        else:
            assert f"{column}_x_len" not in names
    c3 = {
        t.column
        for t in content_models.model_terms("C3:len", rate_models.VisitRateSettings())
        if isinstance(t, Slope)
    }
    assert c3 == {
        content_cohort.REW_X_CUR,
        *content_cohort.LEN_X_ROLE.values(),
        f"{content_cohort.REW_X_CUR}_x_len",
    }


# --- The table of models ------------------------------------------------------------


def test_the_table_is_the_plans():
    assert list(content_models.MODELS) == [
        "C0",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "Q-history",
        "Q-value",
        "Q-recency",
        "Q-drift",
        "Q-uncertainty",
        "Q-patch-switch",
        "Q-rule-change",
        "joint",
    ]
    assert content_models.BASE == "C6"
    added = {
        name: spec.added(content_models.MODELS)
        for name, spec in content_models.MODELS.items()
    }
    assert added == {
        "C0": ("arm:session",),
        "C1": ("role",),
        "C2": ("s(t_arr, by = cur)",),
        "C3": ("rew:cur",),
        "C4": ("s(t_arr, by = rew:cur)",),
        "C5": ("s(t_leave, by = cur)",),
        "C6": ("s(log(k), by = V_arm:oth)",),
        "Q-history": ("s(log(k), by = R_arm)",),
        "Q-value": ("value_arm",),
        "Q-recency": ("s(log(since_visit), by = visited:oth)",),
        "Q-drift": ("s(trial, by = cur)",),
        "Q-uncertainty": ("uncert_arm",),
        "Q-patch-switch": ("s(since_patch_switch, by = left_patch)",),
        "Q-rule-change": ("s(since_rule_change, by = cur)",),
        "joint": (
            "s(log(k), by = R_arm)",
            "value_arm",
            "s(log(since_visit), by = visited:oth)",
            "s(trial, by = cur)",
            # not the uncertainty slope (the lead's decision of 2026-12-03:
            # content.models.SUPPLEMENTAL; it is joint:unc's)
            "s(since_patch_switch, by = left_patch)",
            "s(since_rule_change, by = cur)",
        ),
    }
    parents = {name: spec.parent for name, spec in content_models.MODELS.items()}
    assert parents["C0"] is None and parents["Q-uncertainty"] == "Q-drift"
    assert all(parents[f"C{i}"] == f"C{i - 1}" for i in range(1, 7))
    for name, spec in content_models.MODELS.items():
        if spec.layer != "base":
            assert set(content_models.MODELS[content_models.BASE].terms) <= set(
                spec.terms
            ), name
            assert spec.parent in ("C6", "Q-drift"), name
    assert {s.layer for s in content_models.MODELS.values()} == {
        "base",
        "question",
        "joint",
    }
    # the never-visited level is no term of any model: the familiarity
    # curve carries an arm never visited
    assert "never:oth" not in content_models.TERMS
    assert not any("never:oth" in m.terms for m in content_models.MODELS.values())


def test_every_model_but_c0_has_its_length_variant():
    assert set(content_models.LENGTH_ADJUSTED) == set(content_models.MODELS) - {"C0"}
    for name, variant in content_models.LENGTH_ADJUSTED.items():
        assert variant.name == f"{name}:len" and variant.parent == name
        assert variant.terms == (
            *content_models.MODELS[name].terms,
            content_models.LEN_KEY,
        )
    with pytest.raises(ValueError, match="no role level"):
        content_models.length_adjusted("C0")


def test_the_role_levels_are_per_day_in_an_animals_fit():
    """An animal's fit of two days has one copy of each role level per day
    (and no role level of the animal); a day's fit has the levels alone."""
    assert content_models.PER_DAY == (content_cohort.ROLE,)
    keys = (KEY, ("a1", "20200102", "02_r1"))
    sessions = _unit(n_visits=30, keys=keys)
    for fit_by, names in (
        (
            "animal",
            {f"role[{r}]@a1/{k[1]}" for r in ("current", "previous") for k in keys},
        ),
        ("day", {"role[current]", "role[previous]"}),
    ):
        fit = content_fit.fit_content_series(
            sessions,
            model="C1",
            kind="No SWR",
            settings=rate_models.VisitRateSettings(fit_by=fit_by),
        )
        for record in fit.records:
            roles = {n for n in record.coef_names if n.startswith("role[")}
            assert roles == names, fit_by


def _fit_bits(sessions, model: str) -> bytes:
    """A model's fit at the animal, then at its days (held): every record's
    content and each design's constants, as bytes (equal bytes are equal
    numbers, to the bit)."""
    animal = content_fit.fit_content_series(
        sessions,
        model=model,
        kind="No SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
    )
    day = content_fit.fit_content_series(
        sessions,
        model=model,
        kind="No SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
        animal_fit=animal,
    )
    out = []
    for fit in (animal, day):
        out.append(fit.records)
        for design in fit.designs.values():
            out.append(
                None
                if design is None
                else (
                    design.coef_names,
                    design.basis_record(),
                    design.standardization_record(),
                    design.log_penalty_record(),
                )
            )
    return pickle.dumps(out)


@pytest.mark.slow
@pytest.mark.parametrize("model", ["C6", "Q-recency"])
def test_a_fit_with_its_design_cache_is_the_fit_without_it(monkeypatch, model):
    """Each fit builds its designs with one ``DesignCache``: the records and
    the designs are those built without it, to the bit, and the cache was
    read (it holds pieces)."""
    sessions = _unit(n_visits=40, keys=(KEY, ("a1", "20200102", "02_r1")))
    caches = []

    class Recorded(regression_design.DesignCache):
        def __init__(self) -> None:
            super().__init__()
            caches.append(self)

    monkeypatch.setattr(content_fit, "DesignCache", Recorded)
    cached = _fit_bits(sessions, model)
    assert caches and all(len(c) and c.nbytes > 0 for c in caches)
    monkeypatch.setattr(content_fit, "DesignCache", lambda: None)
    assert _fit_bits(sessions, model) == cached


# --- A simulated unit ----------------------------------------------------------------

#: The planted levels, slope and arm effects of the simulated units.
LEVELS = {"current": 0.8, "previous": 0.4}
REW_SLOPE = 0.5
ARM_EFFECTS = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.5, -0.3, -0.4])
#: Tolerance in standard errors (99 %).
Z = 2.576


#: The planted levels and reward slope of the scalar recoveries: large
#: enough that one arm per event (:data:`ONE_DRAW`) has the power to tell
#: each from half of it.
STRONG = {"current": 1.6, "previous": 1.0, "rew": 1.2}
#: One draw per event: each event's whole content on one arm, drawn from its
#: expected shares. The one-draw likelihood is then the true one, so the
#: working SE is the estimate's spread and ``Z * se`` a 99 % interval (with
#: 20 bins per event it is 3 to 5 times the spread).
ONE_DRAW = 1


def _planted(
    rows: pd.DataFrame,
    settings: rate_models.VisitRateSettings,
    levels=None,
    rew=REW_SLOPE,
) -> dict:
    """The base's planted linear predictor and its arrival curve, centered
    over the current rows (as the model's curve is); ``levels`` the role
    levels (default :data:`LEVELS`), ``rew`` the reward slope."""
    levels = levels or LEVELS
    role = rows[content_cohort.ROLE].to_numpy()
    cur = rows[content_cohort.CUR].to_numpy()
    x = settings.axis(rows[content_cohort.ARRIVAL].to_numpy())
    raw = 1.5 * np.tanh(x)
    curve_mean = raw[cur == 1].mean()
    eta = ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
    eta = eta + levels["current"] * (role == "current")
    eta = eta + levels["previous"] * (role == "previous")
    eta = eta + rew * rows[content_cohort.REW_X_CUR].to_numpy()
    eta = eta + cur * (raw - curve_mean)
    return {"eta": eta, "curve": lambda t: 1.5 * np.tanh(settings.axis(t)) - curve_mean}


def _strong(rows: pd.DataFrame, settings: rate_models.VisitRateSettings) -> dict:
    """:func:`_planted` with the levels and reward slope of :data:`STRONG`."""
    return _planted(rows, settings, STRONG, STRONG["rew"])


def _simulated(eta_of, *, seed=11, n_visits=150, keys=None, n_bins=20):
    """Synthetic sessions with shares drawn under ``eta_of(rows)``, as
    multinomial counts over ``n_bins`` bins per event."""
    keys = keys or (KEY, ("a1", "20200101", "04_r2"))
    sessions = _unit(seed=seed, n_visits=n_visits, keys=keys)
    rows = pd.concat(list(sessions.values()), ignore_index=True)
    drawn = draw_shares(rows, eta_of(rows), n_bins=n_bins, seed=seed)
    return content_cohort.session_rows(drawn)


def _within(table: pd.DataFrame, truth: float) -> bool:
    (row,) = table.itertuples()
    return abs(row.estimate - truth) <= Z * row.se


def _recovered(table: pd.DataFrame, truth: float) -> None:
    """The estimate's 99 % interval holds the truth and not half of it (the
    recovery can fail)."""
    assert _within(table, truth), (table[["estimate", "se"]], truth)
    assert not _within(table, truth / 2), (table[["estimate", "se"]], truth)


def test_the_base_recovers_its_planted_levels_slope_and_curve():
    settings = rate_models.VisitRateSettings(fit_by="animal")
    planted = {}

    def eta_of(rows):
        planted.update(_strong(rows, settings))
        return planted["eta"]

    sessions = _simulated(eta_of, n_bins=ONE_DRAW)
    fit = content_fit.fit_content_series(
        sessions, model="C5", kind="No SWR", settings=settings
    )
    assert fit.records[0].status == "converged"
    _recovered(css.unit_estimands(fit, "role_current"), STRONG["current"])
    _recovered(css.unit_estimands(fit, "role_previous"), STRONG["previous"])
    _recovered(css.unit_estimands(fit, "rew:cur"), STRONG["rew"])
    curves = css.clock_curves(fit, seed=0)
    # on the grid where the visits have data (they last 3 to 8 s)
    arrival = curves[
        (curves["axis"] == content_cohort.ARRIVAL) & (curves["point"] <= 7.0)
    ]
    truth = planted["curve"](arrival["point"].to_numpy())
    inside = (arrival["low"] <= truth) & (truth <= arrival["high"])
    assert inside.all()
    # the planted curve is not flat: the band excludes zero somewhere
    assert ((arrival["low"] > 0) | (arrival["high"] < 0)).any()
    # and half of it leaves the band somewhere
    assert ((arrival["low"] > truth / 2) | (truth / 2 > arrival["high"])).any()


#: The planted value slope, per unit of value on the leaf rows.
VALUE_SLOPE = -4.0


def _with_value_slope(settings):
    def eta_of(rows):
        eta = _strong(rows, settings)["eta"]
        value = (
            rows[content_cohort.VALUE_ARM].to_numpy()
            * rows[content_cohort.LEAF].to_numpy()
        )
        return eta + VALUE_SLOPE * value

    return eta_of


def test_a_question_model_recovers_its_planted_slope():
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sessions = _simulated(_with_value_slope(settings), n_bins=ONE_DRAW)
    fit = content_fit.fit_content_series(
        sessions, model="Q-value", kind="No SWR", settings=settings
    )
    value = css.unit_estimands(fit, "value_arm", scale="per_raw_unit")
    _recovered(value, VALUE_SLOPE)
    # the role level beside it (C6's base has less power for it: its interval
    # holds the truth, and need not exclude half of it)
    assert _within(css.unit_estimands(fit, "role_current"), STRONG["current"])


@pytest.mark.slow
def test_the_joint_model_recovers_its_planted_slope_and_levels():
    """On ``joint:unc``, the joint model as it was with the uncertainty
    slope (the lead's decision of 2026-12-03; the same fit, term for term:
    tests/analysis/replay_models/test_series_variants.py)."""
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sessions = _simulated(_with_value_slope(settings), n_bins=ONE_DRAW)
    fit = content_fit.fit_content_series(
        sessions, model="joint:unc", kind="No SWR", settings=settings
    )
    assert fit.records[0].status == "converged"
    # beside the uncertainty slope the value slope's SE is about three times
    # Q-value's (1.3 per raw unit here): its interval holds the truth but
    # cannot exclude half of it (the two slopes recovered in one fit, with
    # that power: test_the_value_and_the_uncertainty_slopes_are_recovered_...)
    value = css.unit_estimands(fit, "value_arm", scale="per_raw_unit")
    assert _within(value, VALUE_SLOPE)
    assert _within(css.unit_estimands(fit, "role_current"), STRONG["current"])
    _recovered(css.unit_estimands(fit, "rew:cur"), STRONG["rew"])
    # a term with nothing planted: its interval holds zero
    assert _within(css.unit_estimands(fit, "uncert_arm"), 0.0)


def test_the_length_variant_is_read_at_len_zero():
    settings = rate_models.VisitRateSettings(fit_by="animal")
    length_slope = 1.2  # the current level grows with the event's length

    def eta_of(rows):
        eta = ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
        current = rows[content_cohort.CUR].to_numpy()
        return eta + current * (
            STRONG["current"] + length_slope * rows[content_cohort.LEN]
        )

    sessions = _simulated(eta_of, n_bins=ONE_DRAW)
    fit = content_fit.fit_content_series(
        sessions, model="C1:len", kind="No SWR", settings=settings
    )
    _recovered(css.unit_estimands(fit, "role_current"), STRONG["current"])
    record = fit.records[0]
    column = content_cohort.LEN_X_ROLE["current"]
    j = record.coef_names.index(column)
    sd = fit.design_of(record).column_sd(column)  # the column enters per its SD
    estimate, se = record.coef[j] / sd, np.sqrt(record.vcov[j][j]) / sd
    assert abs(estimate - length_slope) <= Z * se
    assert abs(estimate - length_slope / 2) > Z * se


# --- The readings over units --------------------------------------------------------


def _two_animals(model: str, fit_by: str) -> dict:
    """Each kind's fit of ``model`` on two synthetic animals of two days."""
    keys = tuple(
        (animal, day, "02_r1")
        for animal in ("a1", "a2")
        for day in ("20200101", "20200102")
    )
    table, pe, visits = synthetic_sessions(keys, n_visits=60, seed=21)
    cohort = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    )
    settings = rate_models.VisitRateSettings(fit_by=fit_by)
    fits = {}
    for kind in ("SWR", "No SWR"):
        rows = pd.concat(list(cohort.kind_rows(kind).values()), ignore_index=True)
        eta = (
            ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
            + 0.8 * rows[content_cohort.CUR].to_numpy()
        )
        sessions = content_cohort.session_rows(draw_shares(rows, eta, 20, seed=0))
        fits[kind] = content_fit.fit_content_series(
            sessions, model=model, kind=kind, settings=settings
        )
    return fits


def test_the_values_are_summarized_over_animals_for_each_kind_and_the_difference():
    fits = _two_animals("C1", "animal")
    values = pd.concat(
        [css.unit_estimands(fit, "role_current") for fit in fits.values()]
    )
    summary = sr.summarize_estimands(values, n_draws=200, seed=0)
    assert summary["tested"].tolist() == ["SWR", "No SWR", "SWR minus No SWR"]
    assert (summary["n_units"] == 2).all()
    assert (summary["n_units_without_value"] == 0).all()
    # each kind's value is the mean of its two animals' values, the
    # difference the mean of the animals' differences
    by = values.pivot(index="animal", columns="kind", values="estimate")
    expected = [by["SWR"].mean(), by["No SWR"].mean()]
    expected.append((by["SWR"] - by["No SWR"]).mean())
    np.testing.assert_allclose(summary["estimate"], expected)
    assert len(set(np.round(expected, 6))) == 3  # three different numbers


def test_the_curves_are_read_over_animals_and_over_days():
    fits = _two_animals("C2", "day")
    curves = css.clock_curves(fits["No SWR"], seed=0)
    over = sr.curve_over_animals(curves, n_draws=200, seed=0)
    assert len(over) == len(curves) // 4  # two animals of two days
    # at each point: the mean over the animals of each animal's mean over
    # its days
    animal_means = curves.groupby(["axis", "point", "animal"])["estimate"].mean()
    expected = animal_means.groupby(["axis", "point"]).mean()
    joined = over.set_index(["axis", "point"])["estimate"]
    np.testing.assert_allclose(joined.loc[expected.index], expected)
    # the spread over each animal's days, of each point
    spread = sr.spread_over_days(curves)
    assert set(spread["animal"]) == {"a1", "a2"}
    days = curves.groupby(["axis", "point", "animal"])["estimate"]
    spread = spread.set_index(["axis", "point", "animal"])
    np.testing.assert_allclose(spread["day_mean"], days.mean().loc[spread.index])
    np.testing.assert_allclose(spread["day_sd"], days.std(ddof=1).loc[spread.index])
    assert (spread["n_days"] == 2).all()
    assert spread["day_sd"].max() > 0  # the days differ


def test_a_curve_with_no_row_where_it_applies_has_its_reason():
    sessions = _unit(n_visits=40)
    sessions = {
        key: rows.assign(**{content_cohort.PATCH_SWITCH_APPLIES: 0.0})
        for key, rows in sessions.items()
    }
    fit = content_fit.fit_content_series(
        sessions,
        model="Q-patch-switch",
        kind="No SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
    )
    curves = css.count_effect_curves(fit, visit_covariates.SINCE_PATCH_SWITCH, seed=0)
    assert curves["estimate"].isna().all()
    assert curves["why_no_value"].str.startswith("term left out").all()
    level = css.unit_estimands(fit, "after_patch_switch")
    assert level["why_no_value"].str.startswith("term left out").all()


# --- The role levels per day (R1) ------------------------------------------------

#: Two recording days of one animal, two sessions each.
DAY_KEYS = (
    ("a1", "20200101", "02_r1"),
    ("a1", "20200101", "04_r2"),
    ("a1", "20200102", "02_r1"),
    ("a1", "20200102", "04_r2"),
)
#: The current level planted on each day.
DAY_CURRENT = {"20200101": 0.3, "20200102": 1.3}


def _per_day_sessions(seed: int = 31) -> dict:
    """Shares drawn with the current level planted per day and the previous
    level shared."""

    def eta_of(rows):
        day = rows["session_date"].map(DAY_CURRENT).to_numpy()
        role = rows[content_cohort.ROLE].to_numpy()
        eta = ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
        return (
            eta + day * (role == "current") + LEVELS["previous"] * (role == "previous")
        )

    return _simulated(eta_of, seed=seed, n_visits=100, keys=DAY_KEYS)


def test_an_animals_role_level_is_the_mean_of_its_day_levels():
    sessions = _per_day_sessions()
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=settings
    )
    (record,) = fit.records
    assert record.status == "converged"
    assert record.model_settings["role_levels_per_day"] is True
    copies = [n for n in record.coef_names if n.startswith("role[current]@")]
    assert copies == ["role[current]@a1/20200101", "role[current]@a1/20200102"]
    mean = float(np.mean(list(DAY_CURRENT.values())))
    current = css.unit_estimands(fit, "role_current")
    assert _within(current, mean)
    assert current["copies_left_out"].tolist() == [0]
    assert _within(css.unit_estimands(fit, "role_previous"), LEVELS["previous"])
    # each day's own level, read from the same fit
    days = css.day_levels(fit, "role_current")
    assert days["session_date"].tolist() == list(DAY_CURRENT)
    for row in days.itertuples():
        assert abs(row.estimate - DAY_CURRENT[row.session_date]) <= Z * row.se
        assert row.why_no_value == ""
    # the mean's SE is that of the mean of the copies, from the full covariance
    j = [record.coef_names.index(n) for n in copies]
    vcov = np.asarray(record.vcov)[np.ix_(j, j)]
    np.testing.assert_allclose(current["se"].iloc[0], np.sqrt(vcov.sum()) / 2)


def test_an_animals_role_level_is_the_unweighted_mean_of_unequal_days():
    # the first day has two sessions, the second one: twice the events
    sessions = {k: v for k, v in _per_day_sessions().items() if k != DAY_KEYS[3]}
    events = {
        day: sum(
            r[content_cohort.UNIT].nunique() for k, r in sessions.items() if k[1] == day
        )
        for day in DAY_CURRENT
    }
    assert events["20200101"] > 1.5 * events["20200102"]
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=settings
    )
    (record,) = fit.records
    copies = {
        day: record.coef[record.coef_names.index(f"role[current]@a1/{day}")]
        for day in DAY_CURRENT
    }
    (row,) = css.unit_estimands(fit, "role_current").itertuples()
    np.testing.assert_allclose(row.estimate, np.mean(list(copies.values())))
    weighted = sum(events[d] * copies[d] for d in copies) / sum(events.values())
    assert abs(row.estimate - weighted) > 0.1  # the weights would matter here
    assert abs(row.estimate - np.mean(list(DAY_CURRENT.values()))) <= Z * row.se


def test_a_day_fit_has_one_role_level_per_day():
    sessions = _per_day_sessions()
    settings = rate_models.VisitRateSettings(fit_by="day")
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=settings
    )
    assert len(fit.records) == 2
    for record in fit.records:
        assert "role[current]" in record.coef_names
        assert not any("@" in n and n.startswith("role[") for n in record.coef_names)
    current = css.unit_estimands(fit, "role_current")
    for row in current.itertuples():
        assert abs(row.estimate - DAY_CURRENT[row.session_date]) <= Z * row.se


def test_a_day_copy_without_support_is_left_out_of_the_mean_and_counted():
    sessions = _per_day_sessions()
    # no previous arm on the second day: its copy of the level has no rows
    sessions = {
        key: rows.assign(
            **{
                content_cohort.ROLE: rows[content_cohort.ROLE].replace(
                    "previous", "other_leaf"
                )
            }
        )
        if key[1] == "20200102"
        else rows
        for key, rows in sessions.items()
    }
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=settings
    )
    (record,) = fit.records
    assert "role[previous]@a1/20200102" in record.left_out
    previous = css.unit_estimands(fit, "role_previous")
    assert previous["copies_left_out"].tolist() == [1]
    assert np.isfinite(previous["estimate"].iloc[0])
    j = record.coef_names.index("role[previous]@a1/20200101")
    np.testing.assert_allclose(previous["estimate"].iloc[0], record.coef[j])
    days = css.day_levels(fit, "role_previous")
    assert days["why_no_value"].iloc[1].startswith("coefficient left out")


# --- The counts along the curves' axes --------------------------------------------


def test_each_curve_point_carries_the_events_and_rows_of_its_cell():
    sessions = _unit(n_visits=60)
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = content_fit.fit_content_series(
        sessions, model="joint", kind="No SWR", settings=settings, collinearity=False
    )
    rows = pd.concat(content_design.unit_rows(sessions, "joint", settings)[0].values())
    current = rows[rows[content_cohort.CUR] == 1]
    clocks = css.clock_curves(fit, seed=0)
    for clock in (content_cohort.ARRIVAL, content_cohort.LEAVING):
        on = clocks[clocks["axis"] == clock]
        # every current row is in one cell of each clock
        assert on["rows"].sum() == len(current)
        assert on["events"].sum() == current[content_cohort.UNIT].nunique()
        assert (on["events"] <= on["rows"]).all()
    drift = css.drift_curves(fit, seed=0)
    assert drift["rows"].sum() == len(current)
    lags = css.lag_curves(fit, seed=0)
    first = rows[rows[content_cohort.ARM_REWARD_LAGS[0]] != 0]
    assert lags.loc[lags["lag"] == 1, "rows"].item() == len(first)
    assert lags["rows"].is_monotonic_decreasing
    familiar = css.familiarity_curves(fit, seed=0)
    for k, column in zip(rate_models.LAGS, content_cohort.ARM_VISIT_LAGS, strict=True):
        assert familiar.loc[familiar["lag"] == k, "rows"].item() == int(
            (rows[column] == 1).sum()
        )
    assert familiar["rows"].is_monotonic_decreasing
    recency = css.recency_curves(fit, seed=0)
    visited = rows[rows[content_cohort.OTH_VISITED] == 1]
    assert recency["rows"].sum() == len(visited)
    switch = css.count_effect_curves(fit, visit_covariates.SINCE_PATCH_SWITCH, seed=0)
    applies = rows[rows[content_cohort.PATCH_SWITCH_APPLIES] == 1]
    assert switch["rows"].sum() == len(applies)


# --- The reward-effect curve (C4, decision C7) ---------------------------------------


def _reward_curve_columns(model: str = "C4"):
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sessions = _unit(n_visits=60)
    prepared, _ = content_design.unit_rows(sessions, model, settings)
    rows = pd.concat(list(prepared.values()), ignore_index=True)
    design = content_design.build_content_design(model, rows, settings)
    term = f"s({content_models.LOG_ARRIVAL}):{content_cohort.REW_X_CUR}=1"
    X = design.build(rows).X[:, design.by_name[term].columns]
    return rows, design, X


def test_the_reward_curve_is_zero_off_the_rewarded_current_rows_and_centered_on_them():
    rows, _, X = _reward_curve_columns()
    rewarded = rows[content_cohort.REW_X_CUR].to_numpy() == 1
    assert rewarded.any() and (~rewarded & (rows[content_cohort.CUR] == 1)).any()
    np.testing.assert_array_equal(X[~rewarded], 0.0)
    # each column sums to zero over the rows with rew:cur 1 (each event once)
    np.testing.assert_allclose(X[rewarded].sum(axis=0), 0.0, atol=1e-9)
    assert np.abs(X[rewarded]).max() > 0


def test_the_reward_curve_has_the_arrival_curves_basis_and_range():
    settings = rate_models.VisitRateSettings()
    (arrival,) = content_models.TERMS[content_models.ARRIVAL_KEY].build(settings)
    (reward,) = content_models.TERMS[content_models.REWARD_EFFECT_KEY].build(settings)
    assert (reward.column, reward.lo, reward.hi, reward.n_basis) == (
        arrival.column,
        arrival.lo,
        arrival.hi,
        arrival.n_basis,
    )
    assert reward.by.column == content_cohort.REW_X_CUR and reward.levels == (1,)
    # its penalty is chosen by REML (a curve of the model), not the weak one
    assert reward.penalty == arrival.penalty


def test_a_unit_with_no_rewarded_current_row_leaves_the_reward_curve_out():
    sessions = {
        k: r.assign(**{content_cohort.REWARD: 0.0, content_cohort.REW_X_CUR: 0.0})
        for k, r in _unit(n_visits=30).items()
    }
    keys, left = sf.unit_keys(
        content_models.MODELS["C4"],
        list(sessions.values()),
        content_fit._UNIT_KEY_RULES,
    )
    assert content_models.REWARD_EFFECT_KEY not in keys
    assert left == {
        content_models.REWARD_EFFECT_KEY: "the unit has no row of rew:cur 1"
    }


def test_the_reward_axis_counts_the_current_rows_in_each_reward_state():
    sessions = _unit(n_visits=60)
    settings = rate_models.VisitRateSettings()
    prepared, _ = content_design.unit_rows(sessions, "C4", settings)
    counts = content_design.axis_counts(list(prepared.values()), "C4", settings)[
        content_design.REWARD_AXIS
    ]
    rows = pd.concat(list(prepared.values()), ignore_index=True)
    current = rows[rows[content_cohort.CUR] == 1]
    state = rate_models.state_index(current)
    for k, name in enumerate(rate_models.STATES):
        assert sum(counts[f"events_{name}"]) == int((state == k).sum())
        assert counts[f"rows_{name}"] == counts[f"events_{name}"]
    assert "events" not in counts
    assert sum(counts["events_rewarded_after_pump"]) == int(
        (current[content_cohort.REW_X_CUR] == 1).sum()
    )


def _reward_curve_fit():
    """A unit with the reward effect on the current arm planted as a fall over
    time since arrival: ``REW_SLOPE + 1.2 exp(-t / 2)`` on the rows with
    ``rew:cur`` 1."""
    settings = rate_models.VisitRateSettings(fit_by="animal")

    def effect(t):
        return REW_SLOPE + 1.2 * np.exp(-np.asarray(t, dtype=float) / 2.0)

    def eta_of(rows):
        eta = _planted(rows, settings)["eta"]
        rewarded = rows[content_cohort.REW_X_CUR].to_numpy()
        # _planted adds REW_SLOPE on the rewarded rows; add the rest
        extra = effect(rows[content_cohort.ARRIVAL].to_numpy()) - REW_SLOPE
        return eta + rewarded * extra

    sessions = _simulated(eta_of, n_visits=200)
    fit = content_fit.fit_content_series(
        sessions, model="C5", kind="No SWR", settings=settings
    )
    return fit, sessions, effect


def test_the_reward_effect_curve_and_its_value_at_the_events_times_are_recovered():
    fit, sessions, effect = _reward_curve_fit()
    assert fit.records[0].status == "converged"
    curves = css.reward_effect_curves(fit, seed=0)
    # on the grid where rewarded rows have data
    counted = curves[curves["events_rewarded_after_pump"] > 0]
    assert len(counted) >= 5
    truth = effect(counted["time_since_arrival_s"].to_numpy())
    inside = (counted["low"] <= truth) & (truth <= counted["high"])
    assert inside.all(), counted[["time_since_arrival_s", "estimate", "low", "high"]]
    # the planted fall is seen: early the band is above the late level
    assert (counted["low"] > REW_SLOPE).any()
    assert (counted["why_no_value"] == "").all()
    # the value at the events' times: the effect averaged over every event's
    # time since arrival (rewarded or not), each event once
    rows = pd.concat(list(sessions.values()), ignore_index=True)
    times = rows.loc[rows[content_cohort.CUR] == 1, content_cohort.ARRIVAL].to_numpy()
    (row,) = css.unit_estimands(
        fit, css.REWARD_AT_EVENT_TIMES, cohort=sessions
    ).itertuples()
    assert row.why_no_value == ""
    assert abs(row.estimate - effect(times).mean()) <= Z * row.se


def test_the_value_at_the_events_times_is_the_mean_of_the_curve_at_those_times():
    fit, sessions, _ = _reward_curve_fit()
    (record,) = fit.records
    design = fit.design_of(record)
    rows = pd.concat(list(sessions.values()), ignore_index=True)
    times = rows.loc[rows[content_cohort.CUR] == 1, content_cohort.ARRIVAL].to_numpy()
    C = css.reward_effect_rows(design, times, fit.settings)
    c = design.contrast_on(C.mean(axis=0), record.coef_names)
    beta, V = np.asarray(record.coef), np.asarray(record.vcov)
    (row,) = css.unit_estimands(
        fit, css.REWARD_AT_EVENT_TIMES, cohort=sessions
    ).itertuples()
    np.testing.assert_allclose(row.estimate, c @ beta)
    np.testing.assert_allclose(row.se, np.sqrt(c @ V @ c))
    # rew:cur stays the reward level: the mean effect over the rewarded rows
    rewarded = rows.loc[
        rows[content_cohort.REW_X_CUR] == 1, content_cohort.ARRIVAL
    ].to_numpy()
    level = css.unit_estimands(fit, "rew:cur")["estimate"].item()
    curve_mean = css.reward_effect_rows(design, rewarded, fit.settings).mean(axis=0)
    np.testing.assert_allclose(
        design.contrast_on(curve_mean, record.coef_names) @ beta, level, atol=1e-8
    )


def test_the_value_at_the_events_times_needs_the_fits_rows():
    fit, sessions, _ = _reward_curve_fit()
    with pytest.raises(ValueError, match="needs the cohort rows"):
        css.unit_estimands(fit, css.REWARD_AT_EVENT_TIMES)
    (key, rows), *_ = sessions.items()
    with pytest.raises(ValueError, match="not the fit's"):
        css.unit_estimands(fit, css.REWARD_AT_EVENT_TIMES, cohort={key: rows.iloc[:-9]})
    with pytest.raises(ValueError, match="no coefficient of"):
        css.unit_estimands(
            content_fit.fit_content_series(
                sessions,
                model="C3",
                kind="No SWR",
                settings=rate_models.VisitRateSettings(fit_by="animal"),
            ),
            css.REWARD_AT_EVENT_TIMES,
            cohort=sessions,
        )


def test_a_unit_without_the_reward_curve_has_no_value_and_says_why():
    sessions = {
        k: r.assign(**{content_cohort.REWARD: 0.0, content_cohort.REW_X_CUR: 0.0})
        for k, r in _unit(n_visits=40).items()
    }
    fit = content_fit.fit_content_series(
        sessions,
        model="C4",
        kind="No SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
    )
    (row,) = css.unit_estimands(
        fit, css.REWARD_AT_EVENT_TIMES, cohort=sessions
    ).itertuples()
    assert np.isnan(row.estimate)
    assert row.why_no_value.startswith(rate_models.TERM_LEFT_OUT)
    curves = css.reward_effect_curves(fit, seed=0)
    assert curves["estimate"].isna().all()
    assert curves["why_no_value"].str.startswith(rate_models.TERM_LEFT_OUT).all()


# --- The previous event's shares (joint:prev, decision C8) ----------------------------


def _hand_events(events):
    """Nine rows per event from ``(event, kind, visit, start, end, arm)``:
    0.75 of the event's content on ``arm``, 0.25 on arm 8."""
    parts = []
    for event, kind, visit, start, end, arm in events:
        shares = np.full(9, 0.0)
        shares[arm] = 0.75
        shares[8] += 0.25
        parts.append(
            pd.DataFrame(
                {
                    content_cohort.UNIT: event,
                    content_cohort.KIND: kind,
                    content_cohort.VISIT: float(visit),
                    content_cohort.ARM: np.arange(9),
                    content_cohort.RESPONSE: shares,
                    content_cohort.EVENT_START: start,
                    content_cohort.EVENT_END: end,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


HAND_EVENTS = [
    (1, "SWR", 0, 1.0, 1.1, 0),  # the visit's first event: zeros
    (2, "No SWR", 0, 1.2, 1.3, 1),  # the first No SWR: other = event 1
    (3, "SWR", 0, 1.5, 1.6, 2),  # self = event 1, other = event 2 (between)
    (4, "SWR", 1, 5.0, 5.1, 3),  # another visit: nothing carries over
    (5, "No SWR", 2, 9.0, 9.2, 4),  # a visit of one kind only
    (6, "No SWR", 2, 9.2, 9.3, 5),  # self = event 5 (ended at its start)
]


def test_the_previous_events_shares_by_hand():
    table = _hand_events(HAND_EVENTS)
    out = content_design.previous_event_shares(table)
    assert list(out.columns) == [
        content_models.PREV_SELF,
        content_models.PREV_SELF_LAG,
        content_models.PREV_OTHER,
        content_models.PREV_OTHER_LAG,
    ]

    def of(event):
        return out.loc[(table[content_cohort.UNIT] == event).to_numpy()].reset_index(
            drop=True
        )

    def shares_of(arm):
        expected = np.zeros(9)
        expected[arm], expected[8] = 0.75, 0.25
        return expected

    for event in (1, 4, 5):
        assert (of(event)[content_models.PREV_OTHER] == 0).all()
    for event in (1, 4, 5):
        assert (of(event)[content_models.PREV_SELF] == 0).all()
        assert of(event)[content_models.PREV_SELF_LAG].isna().all()
    np.testing.assert_allclose(of(2)[content_models.PREV_OTHER], shares_of(0))
    np.testing.assert_allclose(of(2)[content_models.PREV_OTHER_LAG], 0.1)
    assert (of(2)[content_models.PREV_SELF] == 0).all()
    np.testing.assert_allclose(of(3)[content_models.PREV_SELF], shares_of(0))
    np.testing.assert_allclose(of(3)[content_models.PREV_SELF_LAG], 0.4)
    np.testing.assert_allclose(of(3)[content_models.PREV_OTHER], shares_of(1))
    np.testing.assert_allclose(of(3)[content_models.PREV_OTHER_LAG], 0.2)
    np.testing.assert_allclose(of(6)[content_models.PREV_SELF], shares_of(4))
    np.testing.assert_allclose(of(6)[content_models.PREV_SELF_LAG], 0.0)
    assert (of(6)[content_models.PREV_OTHER] == 0).all() and of(6)[
        content_models.PREV_OTHER_LAG
    ].isna().all()
    # the row order does not matter
    shuffled = table.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(
        content_design.previous_event_shares(shuffled).loc[table.index], out
    )


def test_overlapping_events_of_a_visit_are_refused():
    events = [*HAND_EVENTS, (7, "SWR", 2, 9.25, 9.4, 0)]
    with pytest.raises(ValueError, match="overlap"):
        content_design.previous_event_shares(_hand_events(events))


def test_the_previous_events_shares_join_both_kinds_by_session():
    table = _hand_events(HAND_EVENTS)
    by_kind = {
        kind: {KEY: table[table[content_cohort.KIND] == kind].reset_index(drop=True)}
        for kind in ("SWR", "No SWR")
    }
    out = content_design.with_previous_events(by_kind)
    swr = out["SWR"][KEY]
    third = swr[swr[content_cohort.UNIT] == 3]
    assert third[content_models.PREV_OTHER].tolist()[1] == 0.75  # event 2 was on arm 1
    pd.testing.assert_frame_equal(
        swr.drop(
            columns=[
                content_models.PREV_SELF,
                content_models.PREV_OTHER,
                content_models.PREV_SELF_LAG,
                content_models.PREV_OTHER_LAG,
            ]
        ),
        by_kind["SWR"][KEY],
    )


def test_a_left_out_event_stays_the_previous_event_of_its_visit():
    cohort, starts, _ = _not_at_risk_session()
    by_kind = content_design.with_previous_events(
        {kind: cohort.kind_rows(kind) for kind in ("SWR", "No SWR")}
    )
    rows = by_kind["No SWR"][NOT_AT_RISK_KEY]
    start = float(starts["No SWR"][NOT_AT_RISK_KEY]["event_start_s"].iloc[0])
    left = rows.loc[
        rows[content_cohort.EVENT_START] == start, content_cohort.UNIT
    ].iloc[0]
    later = rows[
        (rows[content_cohort.VISIT] == 1) & (rows[content_cohort.EVENT_START] > start)
    ]
    assert len(later)  # the visit has a later No SWR event
    first_later = later[
        later[content_cohort.EVENT_START] == later[content_cohort.EVENT_START].min()
    ]
    shares = rows.loc[
        rows[content_cohort.UNIT] == left, content_cohort.RESPONSE
    ].to_numpy()
    np.testing.assert_allclose(first_later[content_models.PREV_SELF].to_numpy(), shares)
    kept, _ = content_cohort.leave_out_not_at_risk(by_kind["No SWR"], starts["No SWR"])
    assert left not in set(kept[NOT_AT_RISK_KEY][content_cohort.UNIT])
    still = kept[NOT_AT_RISK_KEY][
        kept[NOT_AT_RISK_KEY][content_cohort.UNIT]
        == first_later[content_cohort.UNIT].iloc[0]
    ]
    np.testing.assert_allclose(still[content_models.PREV_SELF].to_numpy(), shares)


def test_only_joint_has_the_previous_events_variant():
    assert list(content_models.PREVIOUS_EVENT_ADJUSTED) == ["joint"]
    variant = content_models.PREVIOUS_EVENT_ADJUSTED["joint"]
    assert variant.name == "joint:prev" and variant.parent == "joint"
    assert variant.terms == (
        *content_models.MODELS["joint"].terms,
        content_models.PREV_TERM_KEYS[content_models.PREV_SELF],
        content_models.PREV_TERM_KEYS[content_models.PREV_OTHER],
    )
    assert not any(
        k in m.terms
        for m in content_models.MODELS.values()
        for k in content_models.PREV_TERM_KEYS.values()
    )
    slopes = {
        t.column
        for t in content_models.model_terms(
            "joint:prev", rate_models.VisitRateSettings()
        )
        if isinstance(t, Slope)
    }
    assert {content_models.PREV_SELF, content_models.PREV_OTHER} <= slopes


def test_the_comparison_of_joint_with_joint_prev_by_hand():
    unit = {"animal": "a", "session_date": "", "epoch": "", "fit_by": "animal"}
    table = pd.DataFrame(
        [
            {**unit, "kind": "SWR", "model": "joint", "settings": "s",
             "estimand_id": "rew:cur", "scale": "per_row_sd",
             "estimate": 0.30, "se": 0.10},
            {**unit, "kind": "SWR", "model": "joint:prev", "settings": "s",
             "estimand_id": "rew:cur", "scale": "per_row_sd",
             "estimate": 0.25, "se": 0.11},
            {**unit, "kind": "SWR", "model": "joint:prev", "settings": "s",
             "estimand_id": content_models.PREV_SELF, "scale": "per_row_sd",
             "estimate": 0.9, "se": 0.2},
            {**unit, "kind": "SWR", "model": "C6", "settings": "s",
             "estimand_id": "rew:cur", "scale": "per_row_sd",
             "estimate": 9.0, "se": 9.0},
        ]
    )  # fmt: skip
    out = css.compare_models(table)
    assert len(out) == 1  # the variant's own coefficient has no partner
    (row,) = out.to_dict("records")
    assert row["estimand_id"] == "rew:cur"
    assert (row["estimate_joint"], row["se_joint"]) == (0.30, 0.10)
    assert (row["estimate_joint_prev"], row["se_joint_prev"]) == (0.25, 0.11)
    np.testing.assert_allclose(row["difference"], -0.05)
    with pytest.raises(ValueError, match="twice"):
        css.compare_models(pd.concat([table, table.iloc[[0]]]))


def _prev_unit(seed: int = 4, n_visits: int = 60):
    """One kind's rows (all No SWR) with the previous event's columns, from
    shares that put 0.05 to 0.6 on a few arms."""
    table, pe, visits = synthetic_sessions(
        (KEY,), n_visits=n_visits, swr_share=0.0, seed=seed, no_overlap=True
    )
    cohort = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    )
    rows = cohort.kind_rows("No SWR")[KEY]
    rng = np.random.default_rng(seed)
    n = len(rows) // 9
    shares = rng.dirichlet(np.full(9, 0.3), n)
    shares = np.where(shares < 0.02, 0.0, shares)
    shares = shares / shares.sum(axis=1, keepdims=True)
    rows = rows.assign(**{content_cohort.RESPONSE: shares.ravel()})
    return content_design.with_previous_events({"No SWR": {KEY: rows}})["No SWR"]


def test_joint_prevs_columns_are_the_plain_shares_over_one_scale():
    """The previous event's design columns are each share divided by one SD:
    a row with no share stays exactly 0, a small share stays positive (no
    centering on the rows that held a share)."""
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sessions = _prev_unit()
    prepared, _ = content_design.unit_rows(sessions, "joint:prev", settings)
    rows = pd.concat(list(prepared.values()), ignore_index=True)
    design = content_design.build_content_design("joint:prev", rows, settings)
    X = design.build(rows).X
    for column in (content_models.PREV_SELF, content_models.PREV_OTHER):
        assert column in design.coef_names
        x = X[:, list(design.coef_names).index(column)]
        share = rows[column].to_numpy()
        held = share > 0
        np.testing.assert_array_equal(x[~held], 0.0)
        if held.any():
            assert (x[held] > 0).all()
            np.testing.assert_allclose(
                x[held] / share[held], 1 / design.column_sd(column)
            )
    small = (rows[content_models.PREV_SELF] > 0) & (
        rows[content_models.PREV_SELF] < 0.1
    )
    assert small.any()


def test_joint_prev_recovers_a_planted_plain_slope_on_the_previous_share():
    """Each event's shares drawn in time order from a softmax with ``beta``
    times the share the visit's previous event put on the arm: the slope per
    raw unit is ``beta`` within its interval (99 %), with its support met."""
    settings = rate_models.VisitRateSettings(fit_by="animal")
    beta = 2.0
    table, pe, visits = synthetic_sessions(
        (KEY,), n_visits=150, swr_share=0.0, seed=31, no_overlap=True
    )
    rows = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    ).kind_rows("No SWR")[KEY]
    rng = np.random.default_rng(5)
    eta0 = (
        ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
        + LEVELS["current"] * rows[content_cohort.CUR]
    )
    eta0 = eta0.to_numpy().reshape(-1, 9)
    events = rows.groupby(content_cohort.UNIT, sort=False).first()
    shares, last = np.zeros_like(eta0), {}
    for e in np.argsort(events[content_cohort.EVENT_START].to_numpy(), kind="stable"):
        visit = events[content_cohort.VISIT].iloc[e]
        previous = last.get(visit, np.zeros(9))
        p = np.exp(eta0[e] + beta * previous)
        shares[e] = rng.multinomial(20, p / p.sum()) / 20
        last[visit] = shares[e]
    drawn = rows.assign(**{content_cohort.RESPONSE: shares.ravel()})
    sessions = content_design.with_previous_events({"No SWR": {KEY: drawn}})["No SWR"]
    fit = content_fit.fit_content_series(
        sessions, model="joint:prev", kind="No SWR", settings=settings
    )
    assert fit.records[0].status == "converged"
    (row,) = css.unit_estimands(
        fit, content_models.PREV_SELF, scale="per_raw_unit"
    ).itertuples()
    assert row.why_no_value == ""
    assert abs(row.estimate - beta) <= Z * row.se, (row.estimate, row.se)
    assert row.estimate - Z * row.se > 0


# --- The reference arm of each session ---------------------------------------------

#: Three sessions of one animal over two days; the second has no content on
#: arm 0 when :func:`_arm_zero_sessions` empties it.
REF_KEYS = (KEY, ("a1", "20200101", "04_r2"), ("a1", "20200102", "02_r1"))


def _arm_zero_sessions(empty: tuple | None, seed: int = 11) -> dict:
    """Shares drawn under the arm effects, the current and the previous
    level and the reward step; with ``empty``, that session's arm 0 is given
    a log weight of -60, so no event puts content on it."""

    def eta_of(rows):
        role = rows[content_cohort.ROLE].to_numpy()
        eta = (
            ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
            + LEVELS["current"] * (role == "current")
            + LEVELS["previous"] * (role == "previous")
            + REW_SLOPE * rows[content_cohort.REW_X_CUR].to_numpy()
        )
        if empty is None:
            return eta
        own = (rows["session_date"] == empty[1]) & (rows["epoch"] == empty[2])
        return np.where(
            own.to_numpy() & (rows[content_cohort.ARM].to_numpy() == 0), -60.0, eta
        )

    return _simulated(eta_of, seed=seed, n_visits=80, keys=REF_KEYS)


def test_the_reference_arm_is_the_arm_with_the_most_content_ties_to_the_lowest():
    rows = pd.DataFrame(
        {
            content_cohort.ARM: np.tile(np.arange(9), 2),
            content_cohort.RESPONSE: [0, 0.5, 0, 0, 0, 0, 0, 0, 0.5]
            + [0, 0.5, 0, 0, 0, 0, 0, 0.5, 0],
        }
    )
    assert content_design.reference_arms({KEY: rows}) == {KEY: 1}
    tied = rows.assign(
        **{
            content_cohort.RESPONSE: rows[content_cohort.RESPONSE].where(
                rows[content_cohort.ARM] != 1, 0
            )
        }
    )
    tied.loc[[7, 17], content_cohort.RESPONSE] = [
        0.5,
        0.5,
    ]  # arms 7 and 8 hold 0.5 each
    assert content_design.reference_arms({KEY: tied}) == {KEY: 7}
    with_nan = rows.assign(
        **{
            content_cohort.RESPONSE: rows[content_cohort.RESPONSE].where(
                rows[content_cohort.ARM] != 8
            )
        }
    )
    assert content_design.reference_arms({KEY: with_nan}) == {KEY: 1}


def test_a_session_without_content_on_arm_0_keeps_its_events_as_eight_arm_events():
    """Only arm 0's rows of that session leave the fit; its events stay."""
    empty = REF_KEYS[1]
    sessions = _arm_zero_sessions(empty)
    rows = sessions[empty]
    assert rows.loc[rows[content_cohort.ARM] == 0, content_cohort.RESPONSE].sum() == 0
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = content_fit.fit_content_series(
        sessions, model="C3", kind="No SWR", settings=settings, collinearity=False
    )
    (record,) = fit.records
    assert record.status == "converged"
    entries = {(e["session_date"], e["epoch"]): e for e in record.sessions}
    for key, own in sessions.items():
        entry = entries[key[1:]]
        n_events = own[content_cohort.UNIT].nunique()
        assert entry["n_events"] == n_events
        assert entry["events_emptied_by_dropped_rows"] == 0
        if key == empty:
            name = f"{content_cohort.ARM}[0]@{'/'.join(key)}"
            assert entry["rows_dropped"] == {name: n_events}
            assert entry["n_rows"] == 8 * n_events
            assert record.left_out[name] == "no_finite_maximum"
        else:
            assert entry["rows_dropped"] == {}
            assert entry["n_rows"] == 9 * n_events


def _fit_with_references(sessions, fit_by, monkeypatch, old: bool):
    """C4 fitted with each session's reference the rule's, or arm 0 (the
    reference before the rule)."""
    with monkeypatch.context() as patch:
        if old:
            patch.setattr(
                content_fit, "reference_arms", lambda own: dict.fromkeys(own, 0)
            )
        return content_fit.fit_content_series(
            sessions,
            model="C4",
            kind="No SWR",
            settings=rate_models.VisitRateSettings(fit_by=fit_by),
            collinearity=False,
        )


@pytest.mark.parametrize("fit_by", ["animal", "day"])
def test_the_reference_arm_changes_no_fitted_share_and_no_reading(fit_by, monkeypatch):
    """Every session has content on arm 0: the fit with arm 0 the reference
    and the fit with the rule's reference have the same fitted shares, log
    likelihood, readings and non-arm coefficients; each session's arm effects
    differ by one constant."""
    sessions = _arm_zero_sessions(None)
    references = content_design.reference_arms(sessions)
    assert set(references.values()) != {0}  # the rule moves the reference
    old = _fit_with_references(sessions, fit_by, monkeypatch, old=True)
    new = _fit_with_references(sessions, fit_by, monkeypatch, old=False)
    assert len(old.records) == len(new.records) == (1 if fit_by == "animal" else 2)
    tol = {"rtol": 0, "atol": 1e-8}
    old_rows, new_rows = cc.fitted_rows(old, sessions), cc.fitted_rows(new, sessions)
    for unit, frame in new_rows.items():
        before = old_rows[unit]
        np.testing.assert_array_equal(
            frame[content_cohort.UNIT], before[content_cohort.UNIT]
        )
        np.testing.assert_allclose(frame[cc.PREDICTED], before[cc.PREDICTED], **tol)
        y = frame[content_cohort.RESPONSE].to_numpy()
        loglik = [np.sum(y * np.log(f[cc.PREDICTED])) for f in (frame, before)]
        np.testing.assert_allclose(*loglik, **tol)
    for estimand in ("role_current", "role_previous", "rew:cur"):
        a, b = css.unit_estimands(new, estimand), css.unit_estimands(old, estimand)
        np.testing.assert_allclose(a["estimate"], b["estimate"], **tol)
        np.testing.assert_allclose(a["se"], b["se"], **tol)
    a, b = css.clock_curves(new, seed=0), css.clock_curves(old, seed=0)
    np.testing.assert_allclose(a["estimate"], b["estimate"], **tol)
    np.testing.assert_allclose(a["low"], b["low"], atol=1e-6)
    for record, before in zip(new.records, old.records, strict=True):
        assert record.status == before.status == "converged"
        arm = [n.startswith(f"{content_cohort.ARM}[") for n in record.coef_names]
        shared = [n for n, a in zip(record.coef_names, arm, strict=True) if not a]
        assert shared == [
            n for n in before.coef_names if not n.startswith(content_cohort.ARM)
        ]
        coef = dict(zip(record.coef_names, record.coef, strict=True))
        coef_before = dict(zip(before.coef_names, before.coef, strict=True))
        np.testing.assert_allclose(
            [coef[n] for n in shared], [coef_before[n] for n in shared], atol=1e-7
        )
        for key in record.session_keys:
            suffix = "" if len(record.session_keys) == 1 else f"@{'/'.join(key)}"

            def effects(c, suffix=suffix):
                return np.array(
                    [c.get(f"{content_cohort.ARM}[{k}]{suffix}", 0.0) for k in range(9)]
                )

            shift = effects(coef) - effects(coef_before)
            np.testing.assert_allclose(shift, shift[0], atol=1e-7)
            assert effects(coef)[references[key]] == 0.0


# --- Each session's arm effects, each day's role levels --------------------------


def test_each_sessions_fitted_shares_read_its_own_arm_effects_and_days_levels():
    """Two sessions on two days, planted with different arm effects and
    different role levels: each session's fitted shares are the softmax of
    ITS arm coefficients and ITS day's role copies (by hand from the
    coefficients' names), and each copy is near its own day's planted level,
    not the other day's."""
    keys = (("a1", "20200101", "02_r1"), ("a1", "20200102", "02_r1"))
    arms = {keys[0]: ARM_EFFECTS, keys[1]: -ARM_EFFECTS[::-1]}
    levels = {
        "20200101": {"current": 0.3, "previous": 1.0},
        "20200102": {"current": 1.5, "previous": 0.2},
    }

    def eta_of(rows):
        key = rows[["animal", "session_date", "epoch"]].apply(tuple, axis=1)
        arm = rows[content_cohort.ARM].to_numpy()
        eta = np.array([arms[k][a] for k, a in zip(key, arm, strict=True)])
        for role in ("current", "previous"):
            on = (rows[content_cohort.ROLE] == role).to_numpy()
            day = rows["session_date"].map(lambda d, r=role: levels[d][r])
            eta = eta + on * day.to_numpy()
        return eta

    sessions = _simulated(eta_of, n_visits=120, keys=keys, n_bins=ONE_DRAW)
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=settings
    )
    (record,) = fit.records
    assert record.status == "converged" and not record.left_out
    coef = dict(zip(record.coef_names, record.coef, strict=True))
    se = dict(zip(record.coef_names, np.sqrt(np.diag(record.vcov)), strict=True))
    (frame,) = cc.fitted_rows(fit, sessions).values()
    for key in keys:
        rows = frame[frame["session_date"] == key[1]]
        session = "/".join(key)
        eta = np.array(
            [
                coef.get(f"{content_cohort.ARM}[{a}]@{session}", 0.0)
                + coef.get(f"role[{r}]@a1/{key[1]}", 0.0)
                for a, r in zip(
                    rows[content_cohort.ARM], rows[content_cohort.ROLE], strict=True
                )
            ]
        ).reshape(-1, 9)
        hand = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(rows[cc.PREDICTED].to_numpy(), hand.ravel())
    for day, other in (("20200101", "20200102"), ("20200102", "20200101")):
        for role in ("current", "previous"):
            name = f"role[{role}]@a1/{day}"
            assert abs(coef[name] - levels[day][role]) <= Z * se[name]
            assert abs(coef[name] - levels[other][role]) > Z * se[name]
    # each session's arm coefficients (against its reference arm) are its own
    for key, other in ((keys[0], keys[1]), (keys[1], keys[0])):
        session = "/".join(key)
        fitted = np.array(
            [coef.get(f"{content_cohort.ARM}[{a}]@{session}", 0.0) for a in range(9)]
        )
        reference = next(
            a for a in range(9) if f"{content_cohort.ARM}[{a}]@{session}" not in coef
        )
        own = arms[key] - arms[key][reference]
        swapped = arms[other] - arms[other][reference]
        assert np.sum((fitted - own) ** 2) < 0.25 * np.sum((fitted - swapped) ** 2)


# --- The value and the uncertainty slopes in one fit ------------------------------

#: A model of the role levels and both slopes (the joint model's two slopes,
#: without its curves, so that the fit is quick).
BOTH_SLOPES = content_models.ContentModel(
    "C1+value+uncertainty",
    "question",
    "both slopes in one fit",
    (
        content_models.ARM_SESSION_KEY,
        content_models.ROLE_KEY,
        content_models.VALUE_KEY,
        content_models.UNCERTAINTY_KEY,
    ),
    "C1",
)
#: The planted slopes, per SD of each deviation within the event over the
#: unit's leaf rows: of opposite signs and different sizes.
PER_SD = {content_cohort.VALUE_ARM: -0.9, content_cohort.UNCERT_ARM: 0.5}


def _deviation_by_hand(rows: pd.DataFrame, column: str) -> np.ndarray:
    """Each leaf row's value less its event's mean over the leaf rows; 0 on a
    trunk row (no value is missing here)."""
    leaf = rows[content_cohort.LEAF].to_numpy() == 1
    values = rows[column].to_numpy(dtype=float)
    out = np.zeros(len(rows))
    frame = pd.DataFrame(
        {"event": rows[content_cohort.UNIT].to_numpy()[leaf], "v": values[leaf]}
    )
    out[leaf] = values[leaf] - frame.groupby("event")["v"].transform("mean").to_numpy()
    return out


def test_the_value_and_the_uncertainty_slopes_are_recovered_in_one_fit():
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sd = {}

    def eta_of(rows):
        eta = _strong(rows, settings)["eta"]
        leaf = rows[content_cohort.LEAF].to_numpy() == 1
        for column, size in PER_SD.items():
            deviation = _deviation_by_hand(rows, column)
            sd[column] = deviation[leaf].std()
            eta = eta + size / sd[column] * deviation
        return eta

    sessions = _simulated(eta_of, n_bins=ONE_DRAW)
    # the two columns are on very different scales: swapping scales fails
    assert sd[content_cohort.VALUE_ARM] > 5 * sd[content_cohort.UNCERT_ARM]
    fit = content_fit.fit_content_series(
        sessions, model=BOTH_SLOPES, kind="No SWR", settings=settings
    )
    assert fit.records[0].status == "converged"
    planted = {
        ("value_arm", "per_row_sd"): PER_SD[content_cohort.VALUE_ARM],
        ("uncert_arm", "per_row_sd"): PER_SD[content_cohort.UNCERT_ARM],
        ("value_arm", "per_raw_unit"): PER_SD[content_cohort.VALUE_ARM]
        / sd[content_cohort.VALUE_ARM],
        ("uncert_arm", "per_raw_unit"): PER_SD[content_cohort.UNCERT_ARM]
        / sd[content_cohort.UNCERT_ARM],
    }
    for (estimand, scale), truth in planted.items():
        table = css.unit_estimands(fit, estimand, scale=scale)
        _recovered(table, truth)
        # neither the other slope's value nor its own on the other scale
        other = "uncert_arm" if estimand == "value_arm" else "value_arm"
        swapped = "per_raw_unit" if scale == "per_row_sd" else "per_row_sd"
        assert not _within(table, planted[(other, scale)])
        assert not _within(table, planted[(estimand, swapped)])


def test_a_fit_without_the_axis_counts_is_the_same_fit():
    """``count_axes=False`` leaves the counts out of the records and changes
    nothing else."""
    sessions = _unit(n_visits=30)
    settings = rate_models.VisitRateSettings(fit_by="session")
    with_counts, without = (
        content_fit.fit_content_series(
            sessions, model="C2", kind="No SWR", settings=settings, count_axes=c
        )
        for c in (True, False)
    )
    for a, b in zip(with_counts.records, without.records, strict=True):
        assert a.cohort_counts[content_design.AXIS_COUNTS]
        assert b.cohort_counts[content_design.AXIS_COUNTS] == {}
        np.testing.assert_array_equal(a.coef, b.coef)
        assert a.model_settings == b.model_settings


# --- The uncertainty on the visited other arms (joint:unc-visited) -------------------


def test_joint_unc_visited_is_joint_with_the_uncertainty_slope_restricted():
    """An alternative full model, not a change of joint: every term of joint
    and the uncertainty slope restricted to the visited other leaf arms (since
    the lead's decision of 2026-12-03 joint has no uncertainty slope of its
    own to replace)."""
    (variant,) = content_models.UNCERTAINTY_VISITED.values()
    assert list(content_models.UNCERTAINTY_VISITED) == ["joint"]
    assert variant.name == "joint:unc-visited" and variant.parent == "joint"
    assert content_models.ALL_MODELS["joint:unc-visited"] is variant
    joint = content_models.MODELS["joint"].terms
    assert variant.terms == (*joint, content_models.UNCERTAINTY_VISITED_KEY)
    assert "joint:unc-visited" not in content_models.MODELS
    assert "joint:unc-visited" not in content_models.LENGTH_ADJUSTED
    assert not any(
        content_models.UNCERTAINTY_VISITED_KEY in m.terms
        for m in content_models.MODELS.values()
    )
    (slope,) = [
        t
        for t in content_models.model_terms(variant, rate_models.VisitRateSettings())
        if isinstance(t, Slope) and t.column == content_models.UNCERT_VISITED
    ]
    assert slope.by.column == content_cohort.OTH_VISITED and slope.levels == (1,)


def test_the_restricted_uncertainty_is_its_deviation_over_the_visited_other_arms():
    """The design column: each visited other-leaf row's uncertainty less the
    mean over its event's visited other-leaf rows; 0 on every other row
    (current, previous, never-visited, trunk), by hand."""
    sessions = _unit(n_visits=80)
    (rows,) = sessions.values()
    prepared = content_design.event_columns(
        rows, "joint:unc-visited", rate_models.VisitRateSettings()
    )
    visited = rows[content_cohort.OTH_VISITED].to_numpy() == 1
    raw = rows[content_cohort.UNCERT_ARM].to_numpy(dtype=float)
    frame = pd.DataFrame(
        {"event": rows[content_cohort.UNIT].to_numpy()[visited], "v": raw[visited]}
    )
    expected = np.zeros(len(rows))
    expected[visited] = raw[visited] - frame.groupby("event")["v"].transform("mean")
    np.testing.assert_allclose(
        prepared[content_models.UNCERT_VISITED], expected, atol=1e-15
    )
    assert np.abs(expected[visited]).max() > 0
    # the uncertainty column itself is not replaced (no leaf slope reads it)
    np.testing.assert_array_equal(
        prepared[content_cohort.UNCERT_ARM], rows[content_cohort.UNCERT_ARM]
    )
    # joint:unc's uncertainty column is the leaf deviation, as before (the
    # joint model has no uncertainty slope since the lead's decision of
    # 2026-12-03)
    own = content_design.event_columns(
        rows, "joint:unc", rate_models.VisitRateSettings()
    )
    assert content_models.UNCERT_VISITED not in own
    np.testing.assert_allclose(
        own[content_cohort.UNCERT_ARM],
        content_design.within_event_deviation(rows, content_cohort.UNCERT_ARM),
    )


def test_a_constant_added_to_an_events_visited_other_uncertainty_changes_nothing():
    sessions = _unit(n_visits=80)
    (rows,) = sessions.values()
    settings = rate_models.VisitRateSettings()
    visited = rows[content_cohort.OTH_VISITED].to_numpy() == 1
    shift = rows[content_cohort.UNIT].map(lambda e: 0.01 * (e % 7)).to_numpy()
    moved = rows.assign(
        **{
            content_cohort.UNCERT_ARM: rows[content_cohort.UNCERT_ARM]
            + np.where(visited, shift, 0.0)
        }
    )
    a = content_design.event_columns(rows, "joint:unc-visited", settings)[
        content_models.UNCERT_VISITED
    ]
    b = content_design.event_columns(moved, "joint:unc-visited", settings)[
        content_models.UNCERT_VISITED
    ]
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_the_restricted_uncertainty_slope_is_read_on_both_scales():
    """``uncert_visited_arm``, per SD of its deviation over the unit's visited
    other-leaf rows and per raw unit, from a plain model with the slope (the
    joint model's recovery is the simulation's test)."""
    settings = rate_models.VisitRateSettings(fit_by="animal")
    model = content_models.ContentModel(
        "restricted",
        "question",
        "",
        (
            content_models.ARM_SESSION_KEY,
            content_models.ROLE_KEY,
            content_models.FAMILIARITY_KEY,
            content_models.UNCERTAINTY_VISITED_KEY,
        ),
        None,
    )
    size = 0.5
    sd = {}

    def eta_of(rows):
        eta = _strong(rows, settings)["eta"]
        prepared = content_design.event_columns(rows, model, settings)
        deviation = prepared[content_models.UNCERT_VISITED].to_numpy()
        on = rows[content_cohort.OTH_VISITED].to_numpy() == 1
        sd["visited"] = deviation[on].std()
        return eta + size / sd["visited"] * deviation

    sessions = _simulated(eta_of, n_bins=ONE_DRAW)
    fit = content_fit.fit_content_series(
        sessions, model=model, kind="No SWR", settings=settings
    )
    assert fit.records[0].status == "converged"
    scale = fit.records[0].model_settings["covariate_scale"][
        content_models.UNCERT_VISITED
    ]
    np.testing.assert_allclose(scale["within_event_sd"], sd["visited"])
    _recovered(css.unit_estimands(fit, "uncert_visited_arm"), size)
    _recovered(
        css.unit_estimands(fit, "uncert_visited_arm", scale="per_raw_unit"),
        size / sd["visited"],
    )


def test_the_belief_slopes_read_the_cohorts_belief_columns_in_order() -> None:
    """The cohort step fills the belief columns (``content_cohort.BELIEF_COLUMNS``)
    that the belief slopes read: the same columns, in the same order."""
    assert (
        tuple(column for _, column in content_models.BELIEF_SLOPES)
        == content_cohort.BELIEF_COLUMNS
    )
