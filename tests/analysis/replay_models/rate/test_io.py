"""A fit stored and read back whole. Every fitted number is a simulation
number."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.summaries import (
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
    fit = rate_fit.fit_visit_rate(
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
    assert (
        back.family is rate_fit.RATE_FAMILY
        and back.animal_fit.family is rate_fit.RATE_FAMILY
    )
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
    fit = rate_fit.fit_visit_rate(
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


#: The family digests the headers of the pinned rate run's fits hold
#: (``pinned_runs.RATE_SERIES_RUN``, ``real-draft6__response-real``; read from
#: its ``fits/chimi__swr__B4__animal.pkl`` and ``fits/chimi__kind__B4__animal.pkl``
#: on 2026-12-06).
PINNED_RUN_DIGESTS = {
    "rate": "17c8e4720be8c86c3d4bb9fb8b2b9c817aefe559a0074c1082dc3396a3330933",
    "event kind": "89bfde93633e6c348e4c721b13e6d2471e157d8c8518b84ff0f40f0a5508dc6e",
}


@pytest.mark.parametrize("name", sorted(PINNED_RUN_DIGESTS))
def test_the_family_digest_is_the_one_the_pinned_run_holds(name):
    """With the committed ``stored_objects.MOVED``, a family's digest is the
    one its stored fits were written with, so ``load_fit`` reads them after a
    function or class the digest names has moved."""
    family = rate_io._FAMILIES[name]
    assert rate_io.family_digest(family) == PINNED_RUN_DIGESTS[name]


def _as_written_before(settings: rate_models.VisitRateSettings):
    """``settings`` as a fit stored before the cap's settings existed holds
    them: without ``visit_time_cap_s`` and ``arrival_range_s``."""
    old = rate_models.VisitRateSettings(fit_by=settings.fit_by)
    for name in ("visit_time_cap_s", "arrival_range_s"):
        object.__delattr__(old, name)
    return old


def test_settings_stored_before_the_cap_are_refused_naming_them():
    old = _as_written_before(rate_models.VisitRateSettings())
    with pytest.raises(ValueError, match="arrival_range_s.*visit_time_cap_s"):
        pickle.loads(pickle.dumps(old))
    new = rate_models.VisitRateSettings(visit_time_cap_s=None)
    assert pickle.loads(pickle.dumps(new)) == new


def test_a_fit_stored_before_the_cap_is_refused(sessions, tmp_path):
    cohort = {s.key: _both_kinds(s)[0] for s in sessions}
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B1",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
        collinearity=False,
    )
    old = fit._replace(settings=_as_written_before(fit.settings))
    path = tmp_path / "fit.pkl"
    rate_io.save_fit(old, path)
    with pytest.raises(ValueError, match="visit_time_cap_s"):
        rate_io.load_fit(path)
