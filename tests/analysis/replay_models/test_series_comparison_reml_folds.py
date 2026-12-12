"""Under ``penalties="reml"`` a fold's training fit takes nothing from the
full-data fit: its penalties are chosen by REML on the fold's training rows
from the terms' own start, so two full fits whose chosen log penalties differ
give the same fold fit. A fold whose penalty search fails is not scored in
that fold."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression import sessions as loop
from continuum_swr_replay.analysis.regression.penalty_search import (
    PenaltySearchNotConverged,
)
from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._visit_rate_cohorts import planted_cohort

from .content.test_comparison import _drawn

KEYS = [("rat", d, e) for d in ("20200101", "20200102") for e in ("02_r1", "04_r2")]
REML = sc.HeldoutSettings(penalties="reml")


@pytest.fixture(scope="module")
def rate_cohort() -> dict:
    cohort = planted_cohort(
        KEYS, n_visits=25, total=2500.0, seed=11, covariates={}, bin_s=0.1
    )
    return {
        key: dataclasses.replace(c, rows=c.rows.drop(columns="true_value"))
        for key, c in cohort.items()
    }


def _at_the_bound(full_fit, family: sc.HeldoutFamily, spec) -> tuple[object, str]:
    """``full_fit`` with its animal record's first REML curve moved to the
    upper bound (log penalty 20.0), or to 0.0 when REML chose that bound (the
    content C2 fit's curves on the test's small cohort), and that curve."""
    (record,) = full_fit.records
    curve = next(
        c
        for c in family.curves(spec, full_fit.settings)
        if record.log_penalty.get(c, {}).get("set") == PenaltySet.REML
    )
    at_bound = record.log_penalty[curve]["log_penalty"] >= 19.0
    moved = dict(record.log_penalty)
    moved[curve] = {
        **moved[curve],
        "log_penalty": 0.0 if at_bound else 20.0,
        "at_boundary": not at_bound,
    }
    return full_fit._replace(
        records=[dataclasses.replace(record, log_penalty=moved)]
    ), curve


def _training(cohort: dict, family: sc.HeldoutFamily) -> dict:
    """Fold 0's training rows of every session."""
    folds = sc.session_folds(cohort, REML, family)
    common = {
        key: np.ones(len(family.rows_of(key, c)), dtype=bool)
        for key, c in cohort.items()
    }
    train, _, _ = sc.fold_rows(cohort, folds, common, 0, list(cohort), family)
    return family.prepare(train)


def _same_fits(one, two) -> None:
    assert len(one.records) == len(two.records)
    for a, b in zip(one.records, two.records, strict=True):
        assert a.log_penalty == b.log_penalty
        np.testing.assert_array_equal(a.coef, b.coef)


@pytest.mark.parametrize("fit_by", ["animal", "day"])
def test_a_reml_fold_fit_does_not_read_the_full_fit_rate(rate_cohort, fit_by):
    spec = rate_models.MODELS["B4"]
    animal = rate_models.VisitRateSettings(fit_by="animal")
    full = rc.RATE.fit_full(rate_cohort, spec, "SWR", animal)
    moved, curve = _at_the_bound(full, rc.RATE, spec)
    train = _training(rate_cohort, rc.RATE)
    settings = rate_models.VisitRateSettings(fit_by=fit_by)
    one, two = (
        sc.fold_fit(train, spec, "SWR", settings, "reml", f, rc.RATE)
        for f in (full, moved)
    )
    _same_fits(one, two)
    _same_fits(one, sc.fold_fit(train, spec, "SWR", settings, "reml", None, rc.RATE))
    if fit_by == "animal":
        (record,) = two.records
        assert record.log_penalty[curve]["log_penalty"] != 20.0


def test_a_reml_fold_fit_does_not_read_the_full_fit_content():
    drawn = _drawn()
    spec = csc.CONTENT.resolve("C2")
    animal = rate_models.VisitRateSettings(fit_by="animal")
    (animal_name,) = {k[0] for k in drawn}
    one = {k: v for k, v in drawn.items() if k[0] == animal_name}
    full = csc.CONTENT.fit_full(one, spec, "No SWR", animal)
    moved, _ = _at_the_bound(full, csc.CONTENT, spec)
    train = _training(one, csc.CONTENT)
    fits = [
        sc.fold_fit(train, spec, "No SWR", animal, "reml", f, csc.CONTENT)
        for f in (full, moved)
    ]
    _same_fits(*fits)


def test_held_still_reads_and_checks_the_full_fit(rate_cohort):
    spec = rate_models.MODELS["B4"]
    train = _training(rate_cohort, rc.RATE)
    with pytest.raises((ValueError, AttributeError)):
        sc.fold_fit(
            train, spec, "SWR", rate_models.VisitRateSettings(), "held", None, rc.RATE
        )


def test_a_reml_fold_whose_penalty_search_fails_is_not_scored(rate_cohort, monkeypatch):
    """The warm search does not converge and the grid search fails: the
    fitter refuses the unit (``UnitFitRefused``), and the fold scores none
    of its sessions, with the reason; no other penalties are tried."""
    calls = []

    def not_converged(name):
        def search(*args, **kwargs):
            calls.append(name)
            raise PenaltySearchNotConverged(f"{name}: no stationary point")

        return search

    monkeypatch.setattr(loop, "refine_penalties", not_converged("warm"))
    monkeypatch.setattr(loop, "select_penalties", not_converged("grid"))
    scores = sc.heldout_fold_scores(
        rate_cohort,
        family=rc.RATE,
        models=[rate_models.MODELS["B4"]],
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
        heldout=REML,
        full_fits=None,
        fold=0,
    )
    assert not scores["scored"].any()
    assert scores["reason"].str.startswith(f"{sc.TRAINING_FIT_FAILED}: ").all()
    assert scores["reason"].str.contains("the penalty search failed").all()
    assert calls == ["warm", "grid"]  # one fit, no fit at other penalties
