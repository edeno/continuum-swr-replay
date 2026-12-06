"""A fit stored and read back whole. Every fitted number is a simulation
number."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    clock_curves,
    unit_estimands,
)
from tests.support._event_history_simulation import simulate_session

KEYS = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]


@pytest.fixture(scope="module")
def sessions():
    return [simulate_session(key, n_visits=30, seed=i) for i, key in enumerate(KEYS)]


def _both_kinds(session):
    return [
        vc.cohort_rows(
            session.stop_table,
            session.events,
            session.port_experiences,
            kind=kind,
            excluded_intervals=session.excluded_intervals,
        )
        for kind in ("SWR", "No SWR")
    ]


def test_a_stored_fit_reads_back_whole(sessions, tmp_path):
    cohort = {s.key: _both_kinds(s)[0] for s in sessions}
    fit = vr.fit_visit_rate(
        cohort,
        model="B4",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
    )
    path = tmp_path / "fit.pkl"
    records = rate_io.save_fit(fit, path)
    back = rate_io.load_fit(path)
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
        rate_io.load_fit(path)


def _stored(sessions, tmp_path):
    cohort = {s.key: _both_kinds(s)[0] for s in sessions}
    fit = vr.fit_visit_rate(
        cohort,
        model="B0",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
    )
    path = tmp_path / "fit.pkl"
    rate_io.save_fit(fit, path)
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
        rate_io.load_fit(path)


def test_a_fit_whose_class_moved_is_refused_with_a_message(sessions, tmp_path):
    path = _stored(sessions, tmp_path)
    with open(path, "rb") as handle:
        header = pickle.load(handle)
    # a pickle that names a class of a module that is gone
    path.write_bytes(pickle.dumps(header) + b"cno_such_module_now\nVisitRateFit\n.")
    with pytest.raises(ValueError, match="moved"):
        rate_io.load_fit(path)
