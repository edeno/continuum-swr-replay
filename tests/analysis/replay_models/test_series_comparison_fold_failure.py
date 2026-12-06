"""A training fold's fit that the fitter refuses for one unit
(``sessions.UnitFitRefused``: a numerical failure, a design not identified, a
column too small, a category without its reference level's rows, a failed
penalty search) is recorded, not fatal:
that unit, model and fold is not scored, with the reason, and the other units,
models and folds are scored as without the failure. A full-data fit still
raises.

The refusal is forced through the family's ``fit`` (a stub that raises the
fitter's class for one unit and fold), not left to a numerical accident.
"""

from __future__ import annotations

import dataclasses
import json

import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.sessions import (
    DesignNotIdentified,
    NumericalFitFailure,
    UnitFitRefused,
)
from continuum_swr_replay.analysis.regression.terms import ColumnsTooSmall
from continuum_swr_replay.analysis.regression.units import without_value_column
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._visit_rate_cohorts import planted_cohort

from .content.test_content_series_comparison import KEYS as CONTENT_KEYS
from .content.test_content_series_comparison import _drawn

DAY = rate_models.VisitRateSettings(fit_by="day")
#: The folds' penalties of the tests that are not about them.
HELD = sc.HeldoutSettings(penalties="held")
RATE_KEYS = [
    ("rat", d, e) for d in ("20200101", "20200102") for e in ("02_r1", "04_r2")
]
FAILING_DAY = ("rat", "20200101")


def _message(unit: tuple[str, ...]) -> str:
    return (
        f"day {'/'.join(unit)}: at its first fit its fit ended as step limit "
        "reached, a numerical failure"
    )


def _failing(
    family: sc.HeldoutFamily,
    model: str,
    unit: tuple[str, ...],
    folds: set[int],
    refusal: type[ValueError] = NumericalFitFailure,
) -> sc.HeldoutFamily:
    """``family`` whose fit of ``model`` raises ``refusal`` for ``unit`` in
    the folds ``folds`` (counted by the fits of ``model`` whose training rows
    hold the unit, one per fold in the loop's order)."""
    calls = {"n": 0}

    def fit(train, **options):
        if options["model"].name == model and any(
            k[: len(unit)] == unit for k in train
        ):
            fold = calls["n"]
            calls["n"] += 1
            if fold in folds:
                raise refusal(_message(unit), unit=unit)
        return family.fit_series(train, **options)

    return dataclasses.replace(family, fit_series=fit)


@pytest.fixture(scope="module")
def rate_cohort() -> dict:
    cohort = planted_cohort(
        RATE_KEYS, n_visits=25, total=2500.0, seed=11, covariates={}, bin_s=0.1
    )
    return {
        key: dataclasses.replace(c, rows=c.rows.drop(columns="true_value"))
        for key, c in cohort.items()
    }


def _rate_full_fits(cohort: dict) -> dict:
    return {
        m.name: rc.RATE.fit_full(
            cohort, m, "SWR", dataclasses.replace(DAY, fit_by="animal")
        )
        for m in (rate_models.MODELS["B0"], rate_models.MODELS["B1"])
    }


def _rate_scores(cohort: dict, family: sc.HeldoutFamily) -> pd.DataFrame:
    return sc.heldout_scores(
        cohort,
        family=family,
        models=[rate_models.MODELS["B0"], rate_models.MODELS["B1"]],
        kind="SWR",
        settings=DAY,
        heldout=HELD,
        full_fits=_rate_full_fits(cohort),
    )


def _rate_fold_scores(cohort: dict, family: sc.HeldoutFamily) -> list[pd.DataFrame]:
    """:func:`_rate_scores` made one fold at a time (the runner's fold
    pieces)."""
    full_fits = _rate_full_fits(cohort)
    return [
        sc.heldout_fold_scores(
            cohort,
            family=family,
            models=[rate_models.MODELS["B0"], rate_models.MODELS["B1"]],
            kind="SWR",
            settings=DAY,
            heldout=HELD,
            full_fits=full_fits,
            fold=fold,
        )
        for fold in range(HELD.n_folds)
    ]


@pytest.fixture(scope="module")
def rate_plain(rate_cohort) -> pd.DataFrame:
    return _rate_scores(rate_cohort, rc.RATE)


@pytest.mark.parametrize(
    # UnitFitRefused itself: a category without its reference level's rows, a
    # failed penalty search
    "refusal",
    [NumericalFitFailure, DesignNotIdentified, ColumnsTooSmall, UnitFitRefused],
)
def test_a_refused_training_fit_is_not_scored_and_the_rest_is_unchanged(
    rate_cohort, rate_plain, refusal
):
    assert issubclass(refusal, sc.FOLD_FIT_REFUSALS)
    plain = rate_plain
    failing = _rate_scores(
        rate_cohort, _failing(rc.RATE, "B1", FAILING_DAY, {2}, refusal)
    )
    hit = (
        (failing["model"] == "B1")
        & (failing["fold"] == 2)
        & (failing["session_date"] == FAILING_DAY[1])
    )
    assert hit.sum() == 2  # the day's two sessions
    assert not failing.loc[hit, "scored"].any()
    assert failing.loc[hit, "log_likelihood"].isna().all()
    assert (
        failing.loc[hit, "reason"]
        == f"{sc.TRAINING_FIT_FAILED}: {_message(FAILING_DAY)}"
    ).all()
    # the held-out counts are still there
    pd.testing.assert_frame_equal(
        failing.loc[hit, ["n_bins", "n_events"]], plain.loc[hit, ["n_bins", "n_events"]]
    )
    # every other unit, model and fold: as without the failure
    assert len(failing) == len(plain)
    pd.testing.assert_frame_equal(failing.loc[~hit], plain.loc[~hit])


def test_the_gain_counts_the_failed_session_folds(rate_cohort):
    failing = _rate_scores(rate_cohort, _failing(rc.RATE, "B1", FAILING_DAY, {2}))
    step = rc.Comparison("B1 against B0", "step", "B1", "q", "B1", "B0")
    gains = rc.heldout_gains(failing, [step]).set_index("session_date")
    day = gains.loc[FAILING_DAY[1]]
    assert day.n_session_folds_without_gain == 2
    # the rate family counts it as not scored (its kinds are unchanged)
    assert json.loads(day.why_no_gain_by_session_fold) == {
        f"{sc.NOT_SCORED}: B1: {sc.TRAINING_FIT_FAILED}: {_message(FAILING_DAY)}": 2
    }
    assert pd.notna(day.gain_nats)  # from its other folds
    assert gains.loc["20200102"].n_session_folds_without_gain == 0


@pytest.fixture(scope="module")
def content_cohort() -> dict:
    return _drawn()


def test_a_content_unit_whose_every_training_fit_failed_has_no_value_and_is_counted(
    content_cohort,
):
    key, other = CONTENT_KEYS
    unit = key[:2]
    family = _failing(csc.CONTENT, "C1", unit, set(range(sc.N_FOLDS)))
    models = [csc.CONTENT.resolve(m) for m in ("C0", "C1")]
    full_fits = {
        m.name: csc.CONTENT.fit_full(
            content_cohort, m, "No SWR", dataclasses.replace(DAY, fit_by="animal")
        )
        for m in models
    }
    scores = sc.heldout_scores(
        content_cohort,
        family=family,
        models=models,
        kind="No SWR",
        settings=DAY,
        heldout=HELD,
        full_fits=full_fits,
    )
    mine = scores[(scores["model"] == "C1") & (scores["session_date"] == key[1])]
    assert len(mine) == sc.N_FOLDS and not mine["scored"].any()
    assert mine["reason"].str.startswith(f"{sc.TRAINING_FIT_FAILED}: day ").all()
    assert scores.loc[scores["session_date"] == other[1], "scored"].all()
    step = [c for c in csc.COMPARISONS if c.reading == "step"][:1]
    gains = csc.heldout_gains(scores, step).set_index("session_date")
    assert gains.loc[key[1]].why_no_gain == sc.TRAINING_FIT_FAILED
    assert json.loads(gains.loc[key[1]].why_no_gain_by_session_fold) == {
        f"{sc.TRAINING_FIT_FAILED}: C1: {_message(unit)}": sc.N_FOLDS
    }
    assert gains.loc[other[1]].why_no_gain == ""
    (summary,) = csc.gain_summary(gains.reset_index(), n_draws=0, seed=0).itertuples()
    assert summary.n_units_without_value == 1
    assert getattr(summary, without_value_column(sc.TRAINING_FIT_FAILED)) == 1
    assert getattr(summary, without_value_column(sc.NOT_SCORED)) == 0


def test_an_error_other_than_the_numerical_failure_still_raises(rate_cohort):
    def fit(train, **options):
        raise ValueError("some other error")

    with pytest.raises(ValueError, match="some other error"):
        _rate_scores(rate_cohort, dataclasses.replace(rc.RATE, fit_series=fit))


def test_a_refusal_naming_no_unit_still_raises(rate_cohort):
    def fit(train, **options):
        raise ColumnsTooSmall("a pooled design built before the units")

    with pytest.raises(ColumnsTooSmall):
        _rate_scores(rate_cohort, dataclasses.replace(rc.RATE, fit_series=fit))


@pytest.mark.parametrize(
    "refusal",
    [NumericalFitFailure, DesignNotIdentified, ColumnsTooSmall, UnitFitRefused],
)
def test_a_full_data_fit_that_is_refused_still_raises(rate_cohort, refusal):
    def fit_full(cohort, **options):
        raise refusal(_message(FAILING_DAY), unit=FAILING_DAY)

    family = dataclasses.replace(rc.RATE, fit_series=fit_full)
    with pytest.raises(refusal):
        sc.heldout_scores(
            rate_cohort,
            family=family,
            models=[rate_models.MODELS["B0"]],
            kind="SWR",
            settings=DAY,
        )


def _reml_day_scores(cohort: dict, family: sc.HeldoutFamily) -> pd.DataFrame:
    models = [rate_models.MODELS["B0"], rate_models.MODELS["B1"]]
    full_fits = {
        m.name: rc.RATE.fit_full(
            cohort, m, "SWR", dataclasses.replace(DAY, fit_by="animal")
        )
        for m in models
    }
    return sc.heldout_scores(
        cohort,
        family=family,
        models=models,
        kind="SWR",
        settings=DAY,
        heldout=sc.HeldoutSettings(penalties="reml"),
        full_fits=full_fits,
    )


@pytest.fixture(scope="module")
def reml_day_failing(rate_cohort) -> pd.DataFrame:
    return _reml_day_scores(rate_cohort, _failing(rc.RATE, "B1", FAILING_DAY, {2}))


def test_under_reml_at_a_day_a_failed_day_leaves_its_animals_other_days_without_gain(
    reml_day_failing,
):
    """REML penalties at a day: B1's day fails in fold 2, so B1's animal
    training fit (which chooses the penalties of its days) is made without
    that day while B0's keeps it; the animal's other day in fold 2 has no
    gain, with its own reason. The other folds keep theirs."""
    step = rc.Comparison("B1 against B0", "step", "B1", "q", "B1", "B0")
    gains = rc.heldout_gains(reml_day_failing, [step]).set_index("session_date")
    other = gains.loc["20200102"]
    why = json.loads(other.why_no_gain_by_session_fold)
    assert sum(why.values()) == 2  # the other day's two sessions, fold 2
    # the rate family counts it under "not scored", the message kept
    ((reason, n),) = why.items()
    assert reason.startswith(f"{sc.NOT_SCORED}: B1: {sc.PENALTY_ROWS_DIFFER}: ")
    assert other.n_session_folds_with_gain == other.n_session_folds - 2
    assert pd.notna(other.gain_nats)


def test_a_family_that_counts_failed_fits_apart_counts_the_penalty_rows_apart(
    reml_day_failing,
):
    columns = dataclasses.replace(
        rc.COLUMNS,
        no_gain_kinds=(
            sc.TRAINING_FIT_FAILED,
            sc.PENALTY_ROWS_DIFFER,
            *sc.NO_GAIN_KINDS,
        ),
    )
    step = rc.Comparison("B1 against B0", "step", "B1", "q", "B1", "B0")
    gains = sc.heldout_gains(reml_day_failing, [step], columns)
    other = gains.set_index("session_date").loc["20200102"]
    ((reason, n),) = json.loads(other.why_no_gain_by_session_fold).items()
    assert reason.startswith(f"{sc.PENALTY_ROWS_DIFFER}: ") and n == 2


def test_under_held_penalties_a_failed_day_leaves_the_other_days_their_gain(
    rate_cohort,
):
    failing = _rate_scores(rate_cohort, _failing(rc.RATE, "B1", FAILING_DAY, {2}))
    step = rc.Comparison("B1 against B0", "step", "B1", "q", "B1", "B0")
    gains = rc.heldout_gains(failing, [step]).set_index("session_date")
    assert gains.loc["20200102"].n_session_folds_without_gain == 0


def test_the_refused_training_fits_are_counted_by_model_and_fold(rate_cohort):
    failing = _rate_scores(rate_cohort, _failing(rc.RATE, "B1", FAILING_DAY, {2, 3}))
    assert sc.refused_fold_fits(failing) == {"B1": {2: 1, 3: 1}}


def test_a_model_whose_every_training_fit_is_refused_raises(rate_cohort):
    def fit(train, **options):
        if options["model"].name == "B1":
            unit = next(iter(train))[:2]
            raise NumericalFitFailure(_message(unit), unit=unit)
        return rc.RATE.fit_series(train, **options)

    with pytest.raises(ValueError, match=r"every training fit .*'B1'"):
        _rate_scores(rate_cohort, dataclasses.replace(rc.RATE, fit_series=fit))


def test_the_folds_made_apart_are_the_scores_and_the_check_spans_them(rate_cohort):
    """One fold at a time (the runner's fold pieces), the scores are those of
    every fold at once; the check that some training fit of each model was
    made reads every fold's scores: with every B1 fit of the animal refused
    in folds 0 to 3, fold 0 alone would refuse, the folds together do not
    (fold 4 is fitted); refused in every fold, the folds together refuse."""
    folds = _rate_fold_scores(rate_cohort, rc.RATE)
    pd.testing.assert_frame_equal(
        pd.concat(folds, ignore_index=True), _rate_scores(rate_cohort, rc.RATE)
    )
    four = _rate_fold_scores(
        rate_cohort, _failing(rc.RATE, "B1", ("rat",), {0, 1, 2, 3})
    )
    with pytest.raises(ValueError, match=r"every training fit .*day SWR rat.*'B1': 2"):
        sc.refuse_models_never_fitted(four[0])
    sc.refuse_models_never_fitted(pd.concat(four, ignore_index=True))
    every = _failing(rc.RATE, "B1", ("rat",), set(range(sc.N_FOLDS)))
    with pytest.raises(ValueError, match=r"every training fit .*'B1': 10"):
        sc.refuse_models_never_fitted(
            pd.concat(_rate_fold_scores(rate_cohort, every), ignore_index=True)
        )
    with pytest.raises(ValueError, match=r"fold must be in range\(5\)"):
        sc.heldout_fold_scores(
            rate_cohort,
            family=rc.RATE,
            models=["B0"],
            kind="SWR",
            settings=DAY,
            heldout=HELD,
            full_fits=_rate_full_fits(rate_cohort),
            fold=5,
        )
