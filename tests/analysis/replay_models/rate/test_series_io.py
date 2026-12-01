"""A fit stored and read back whole, and the kind model's rows from the two
kinds' cohort rows. Every fitted number is a simulation number."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ekm
from continuum_swr_replay.analysis.replay_models.rate import series_io
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import VALUE
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    clock_curves,
    unit_estimands,
)
from tests.support._event_history_simulation import simulate_session
from tests.support._visit_rate_cohorts import with_visit_covariates

KEYS = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]


@pytest.fixture(scope="module")
def sessions():
    return [simulate_session(key, n_visits=30, seed=i) for i, key in enumerate(KEYS)]


def _both_kinds(session):
    return [
        vr.cohort_rows(
            session.stop_table,
            session.events,
            session.port_experiences,
            kind=kind,
            excluded_intervals=session.excluded_intervals,
        )
        for kind in ("SWR", "No SWR")
    ]


def test_the_kind_rows_from_the_two_kinds_are_those_of_the_tables(sessions):
    for session in sessions:
        given = ekm.kind_cohort_rows(
            session.stop_table,
            session.events,
            session.port_experiences,
            excluded_intervals=session.excluded_intervals,
        )
        built = series_io.kind_cohort_from(*_both_kinds(session))
        assert built.kind == given.kind
        assert built.counts == given.counts
        pd.testing.assert_frame_equal(built.rows, given.rows)
        pd.testing.assert_frame_equal(built.design_rows, given.design_rows)


def test_the_kind_rows_refuse_other_bins_and_other_counts(sessions):
    swr, no_swr = _both_kinds(sessions[0])
    with pytest.raises(ValueError, match="SWR and No SWR"):
        series_io.kind_cohort_from(no_swr, swr)
    shorter = vr.CohortRows("No SWR", no_swr.rows.iloc[1:], no_swr.counts)
    with pytest.raises(ValueError, match="same bins"):
        series_io.kind_cohort_from(swr, shorter)
    counts = {**swr.counts, "events_selected": swr.counts["events_selected"] + 1}
    with pytest.raises(ValueError, match="counted starts"):
        series_io.kind_cohort_from(vr.CohortRows("SWR", swr.rows, counts), no_swr)


def test_a_stored_fit_reads_back_whole(sessions, tmp_path):
    cohort = {s.key: _both_kinds(s)[0] for s in sessions}
    fit = vr.fit_visit_rate(
        cohort, model="B4", kind="SWR", settings=vr.VisitRateSettings(fit_by="day")
    )
    path = tmp_path / "fit.pkl"
    records = series_io.save_fit(fit, path)
    back = series_io.load_fit(path)
    assert back.model == fit.model and back.kind == fit.kind
    assert back.settings == fit.settings
    assert back.animal_fit is not None
    assert back.family is vr.RATE_FAMILY and back.animal_fit.family is vr.RATE_FAMILY
    assert [r.coef for r in back.records] == [r.coef for r in fit.records]
    pd.testing.assert_frame_equal(clock_curves(back, seed=0), clock_curves(fit, seed=0))
    pd.testing.assert_frame_equal(unit_estimands(back), unit_estimands(fit))
    lines = records.read_text().splitlines()
    assert len(lines) == len(fit.records)
    first = json.loads(lines[0])
    assert first["model"] == "B4" and first["fit_by"] == "day"
    assert np.allclose(
        np.asarray(first["coef"], dtype=float),
        np.asarray(fit.records[0].coef, dtype=float),
        equal_nan=True,
    )


def test_a_file_that_is_not_a_stored_fit_is_refused(tmp_path):
    path = tmp_path / "other.pkl"
    pd.to_pickle({"format": 0}, path)
    with pytest.raises(ValueError, match="not a stored fit"):
        series_io.load_fit(path)


def _stored(sessions, tmp_path):
    cohort = {s.key: _both_kinds(s)[0] for s in sessions}
    fit = vr.fit_visit_rate(
        cohort, model="B0", kind="SWR", settings=vr.VisitRateSettings(fit_by="animal")
    )
    path = tmp_path / "fit.pkl"
    series_io.save_fit(fit, path)
    return path


def test_a_fit_of_another_family_definition_is_refused(sessions, tmp_path):
    path = _stored(sessions, tmp_path)
    with open(path, "rb") as handle:
        header = pickle.load(handle)
        body = handle.read()
    assert header["family"] == "rate" and header["family_digest"]
    header["family_digest"] = "another"
    path.write_bytes(pickle.dumps(header) + body)
    with pytest.raises(ValueError, match="family"):
        series_io.load_fit(path)


def test_a_fit_whose_class_moved_is_refused_with_a_message(sessions, tmp_path):
    path = _stored(sessions, tmp_path)
    with open(path, "rb") as handle:
        header = pickle.load(handle)
    # a pickle that names a class of a module that is gone
    path.write_bytes(pickle.dumps(header) + b"cno_such_module_now\nVisitRateFit\n.")
    with pytest.raises(ValueError, match="moved"):
        series_io.load_fit(path)


def test_the_kind_rows_carry_the_visit_covariates_and_two_starts_of_one_bin(
    sessions,
):
    swr, no_swr = _both_kinds(sessions[0])
    rows = [with_visit_covariates(c.rows, seed=1) for c in (swr, no_swr)]
    j = len(rows[0]) // 2
    counts = [np.zeros(len(rows[0])), np.zeros(len(rows[0]))]
    counts[0][[0, j]] = [1, 2]  # two SWR starts in bin j
    counts[1][j] = 1  # and one No SWR start
    given = [
        vr.CohortRows(
            c.kind,
            r.assign(**{vr.RESPONSE: n}),
            {"events_selected": int(n.sum()), "visit_covariates": {"n_visits": 30}},
        )
        for c, r, n in zip((swr, no_swr), rows, counts, strict=True)
    ]
    kind = series_io.kind_cohort_from(*given)
    assert len(kind.rows) == 4
    assert kind.rows[ekm.KIND_RESPONSE].tolist() == [1.0, 1.0, 1.0, 0.0]
    in_j = kind.rows.iloc[1:]
    assert (in_j["bin_start_s"] == rows[0]["bin_start_s"].iloc[j]).all()
    assert (in_j[VALUE] == rows[0][VALUE].iloc[j]).all()
    assert kind.counts["visit_covariates"] == {"n_visits": 30}
    assert (kind.counts["starts_swr"], kind.counts["starts_no_swr"]) == (3, 1)
    pd.testing.assert_frame_equal(kind.design_rows, given[0].rows)
