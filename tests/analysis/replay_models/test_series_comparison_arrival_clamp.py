"""The held-out comparison clamps a held-out row's time since arrival at the
largest of its unit's training rows in the fold, before any model reads it
(``series_comparison.clamp_arrival_to_training``), and the score rows count
the rows clamped and the largest clamp."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._visit_rate_cohorts import planted_cohort

DAY1 = ("rat", "20200101", "02_r1")
DAY1_LATER = ("rat", "20200101", "04_r2")
DAY2 = ("rat", "20200102", "02_r1")

#: a stand-in family: a session's rows are its cohort entry
FAMILY = SimpleNamespace(rows_of=lambda key, entry: entry)


def _rows(t: list[float]) -> pd.DataFrame:
    return pd.DataFrame({sf.ARRIVAL: t, "other": np.arange(len(t), dtype=float)})


def _clamp(cohort: dict, folds: dict, fit_by: str, fold: int = 0):
    common = {key: np.ones(len(rows), dtype=bool) for key, rows in cohort.items()}
    held = {
        key: rows.loc[np.asarray(folds[key]) == fold].reset_index(drop=True)
        for key, rows in cohort.items()
    }
    return sc.clamp_arrival_to_training(
        cohort,
        {key: np.asarray(f) for key, f in folds.items()},
        common,
        fold,
        held,
        FAMILY,
        fit_by,
    )


def test_a_held_out_row_past_the_training_rows_is_clamped():
    # training rows (fold 1) reach 29.5 s; the held-out rows (fold 0) reach 50 s
    cohort = {DAY1: _rows([1.0, 50.0, 10.0, 29.5, 20.0])}
    folds = {DAY1: [0, 0, 1, 1, 0]}
    held, clamps = _clamp(cohort, folds, "session")
    np.testing.assert_array_equal(held[DAY1][sf.ARRIVAL], [1.0, 29.5, 20.0])
    np.testing.assert_array_equal(held[DAY1]["other"], [0.0, 1.0, 4.0])
    assert clamps[DAY1] == {"n_arrival_clamped": 1, "max_arrival_clamp_s": 20.5}
    # the stored rows are not changed
    assert cohort[DAY1][sf.ARRIVAL].max() == 50.0


def test_nothing_is_clamped_when_the_training_rows_reach_the_cap():
    cap = rate_models.VisitRateSettings().visit_time_cap_s
    cohort = {DAY1: _rows([5.0, 59.0, 60.0, 12.0])}
    folds = {DAY1: [0, 0, 1, 1]}
    held, clamps = _clamp(cohort, folds, "session")
    assert cap == 60.0
    pd.testing.assert_frame_equal(
        held[DAY1], cohort[DAY1].loc[[0, 1]].reset_index(drop=True)
    )
    assert clamps[DAY1] == {"n_arrival_clamped": 0, "max_arrival_clamp_s": 0.0}


def test_the_training_rows_of_the_whole_unit_set_the_clamp():
    # at the day, the other session of the day reaches 55 s in training; at
    # the session, this session's training rows reach 8 s only
    cohort = {
        DAY1: _rows([40.0, 8.0]),
        DAY1_LATER: _rows([3.0, 55.0]),
        DAY2: _rows([45.0, 30.0]),
    }
    folds = {DAY1: [0, 1], DAY1_LATER: [0, 1], DAY2: [0, 1]}
    _, by_day = _clamp(cohort, folds, "day")
    assert by_day[DAY1]["n_arrival_clamped"] == 0
    assert by_day[DAY2] == {"n_arrival_clamped": 1, "max_arrival_clamp_s": 15.0}
    _, by_session = _clamp(cohort, folds, "session")
    assert by_session[DAY1] == {"n_arrival_clamped": 1, "max_arrival_clamp_s": 32.0}


def test_a_unit_with_no_training_row_is_not_clamped():
    cohort = {DAY1: _rows([70.0, 3.0])}
    held, clamps = _clamp(cohort, {DAY1: [0, 0]}, "session")
    np.testing.assert_array_equal(held[DAY1][sf.ARRIVAL], [70.0, 3.0])
    assert clamps[DAY1]["n_arrival_clamped"] == 0


@pytest.fixture(scope="module")
def planted() -> dict:
    """A planted rate cohort of two sessions of one day (visits of 1.5 to 8
    s)."""
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200101", "04_r2")]
    cohort = planted_cohort(
        keys, n_visits=12, total=480.0, seed=3, covariates={}, bin_s=0.1
    )
    return {
        key: dataclasses.replace(entry, rows=entry.rows.drop(columns="true_value"))
        for key, entry in cohort.items()
    }


def test_the_scores_record_the_clamps(planted):
    """The held-out rows of fold 0 past 5 s in one session moved 40 s later:
    each is clamped at the session's largest training time since arrival."""
    heldout = sc.HeldoutSettings(penalties="reml")
    folds = sc.session_folds(planted, heldout, rc.RATE)
    key = next(iter(planted))
    rows = planted[key].rows.copy()
    late = (folds[key] == 0) & (rows[sf.ARRIVAL] > 5.0)
    assert late.any()
    rows.loc[late, sf.ARRIVAL] += 40.0
    top = rows.loc[folds[key] != 0, sf.ARRIVAL].max()
    cohort = {**planted, key: dataclasses.replace(planted[key], rows=rows)}
    scores = sc.heldout_fold_scores(
        cohort,
        family=rc.RATE,
        models=[rate_models.MODELS["B1"]],
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="session"),
        heldout=heldout,
        full_fits=None,
        fold=0,
    )
    assert set(sc.ARRIVAL_CLAMP_COLUMNS) <= set(scores.columns)
    mine = scores[(scores["session_date"] == key[1]) & (scores["epoch"] == key[2])]
    assert mine["n_arrival_clamped"].item() == int(late.sum())
    assert mine["max_arrival_clamp_s"].item() == pytest.approx(
        rows.loc[late, sf.ARRIVAL].max() - top
    )
    other = scores.drop(mine.index)
    assert (other["n_arrival_clamped"] == 0).all()
    assert scores["scored"].all()
    # the model scored the clamped rows: the same score as rows put there
    at_top = rows.copy()
    at_top.loc[late, sf.ARRIVAL] = top
    same = sc.heldout_fold_scores(
        {**planted, key: dataclasses.replace(planted[key], rows=at_top)},
        family=rc.RATE,
        models=[rate_models.MODELS["B1"]],
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="session"),
        heldout=heldout,
        full_fits=None,
        fold=0,
    )
    np.testing.assert_allclose(
        same["log_likelihood"], scores["log_likelihood"], rtol=0, atol=1e-10
    )
    assert (same["n_arrival_clamped"] == 0).all()
