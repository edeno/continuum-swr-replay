"""A fit stored and read back whole (``rate.io``, ``series_io``). Every
fitted number is a simulation number."""

from __future__ import annotations

import json
import pickle

import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_io
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.summaries import (
    clock_curves,
    unit_estimands,
)
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.tables.io import read_table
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


def _stored_day_fit(sessions, tmp_path, model: str = "B4"):
    """A day fit and its animal fit stored at their paths of a run folder."""
    cohort = {s.key: _both_kinds(s)[0] for s in sessions}
    fit = rate_fit.fit_visit_rate(
        cohort,
        model=model,
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
    )
    path = sp.fit_path(tmp_path, "rat", "swr", model, "day")
    path.parent.mkdir(parents=True)
    rate_io.save_fit(fit.animal_fit, sp.animal_fit_path(path, "day"), cohort)
    rate_io.save_fit(fit, path, cohort)
    return cohort, fit, path


def test_a_stored_fit_reads_back_whole(sessions, tmp_path):
    cohort, fit, path = _stored_day_fit(sessions, tmp_path)
    back = rate_io.load_fit(path, cohort)
    assert back.model == fit.model and back.kind == fit.kind
    assert back.settings == series_io.settings_from_entry(
        series_io.settings_entry(fit.settings)
    )
    assert back.animal_fit is not None
    assert (
        back.family is rate_fit.RATE_FAMILY
        and back.animal_fit.family is rate_fit.RATE_FAMILY
    )
    assert [r.coef for r in back.records] == [r.coef for r in fit.records]
    pd.testing.assert_frame_equal(clock_curves(back, seed=0), clock_curves(fit, seed=0))
    pd.testing.assert_frame_equal(unit_estimands(back), unit_estimands(fit))
    lines = sp.part_path(path, "records.jsonl").read_text().splitlines()
    assert len(lines) == len(fit.records)
    first = json.loads(lines[0])
    assert "coef" not in first and "vcov" not in first
    assert first["coef_names"] == fit.records[0].coef_names
    units = read_table(sp.part_path(path, "units.parquet"))
    assert units["model"].tolist() == ["B4"] * len(fit.records)
    assert units["fit_by"].tolist() == ["day"] * len(fit.records)


def test_a_memo_checks_a_day_fits_animal_fit_once(sessions, tmp_path):
    """With a memo (``series_io.load_fit``), a day fit takes the animal fit
    checked before with the same cohort, found by its file and sha256; the
    fit read is the one read without it."""
    cohort, _, path = _stored_day_fit(sessions, tmp_path, model="B0")
    animal_path = sp.animal_fit_path(path, "day")
    memo: dict = {}
    animal = rate_io.load_checked_fit(animal_path, cohort, memo=memo)
    day = rate_io.load_checked_fit(path, cohort, memo=memo)
    assert day.animal_fit is animal
    assert len(memo) == 2
    plain = rate_io.load_checked_fit(path, cohort)
    assert [r.coef for r in day.records] == [r.coef for r in plain.records]
    assert list(day.designs) == list(plain.designs)
    # a memo entry of another sha256 is not taken
    other: dict = {(animal_path.resolve(), "0" * 64): object()}
    again = rate_io.load_checked_fit(path, cohort, memo=other)
    assert type(again.animal_fit) is type(animal)


def test_a_file_that_is_not_a_stored_fit_is_refused(tmp_path):
    path = tmp_path / "other.fit.json"
    path.write_text(json.dumps({"format": 2}))
    with pytest.raises(ValueError, match="not a stored fit"):
        rate_io.load_fit(path, {})


def test_a_fit_of_another_family_definition_is_refused(sessions, tmp_path):
    cohort, _, path = _stored_day_fit(sessions, tmp_path, model="B0")
    header = json.loads(path.read_text())
    assert header["family"] == "rate" and header["family_digest"]
    header["family_digest"] = "another"
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="defined otherwise in the code now"):
        rate_io.load_fit(path, cohort)


def test_a_fit_of_an_unknown_family_is_refused(sessions, tmp_path):
    cohort, _, path = _stored_day_fit(sessions, tmp_path, model="B0")
    header = json.loads(path.read_text())
    header["family"] = "no such family"
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="unknown family 'no such family'"):
        rate_io.load_fit(path, cohort)


#: The family digests of the code now (2026-12-07). They changed once, for
#: ``rate``, when the digest stopped reading the stored addresses of
#: ``runs.stored_objects`` (the store without pickles): a function's module
#: and name are now those of the code. A digest that changes makes every
#: stored fit of the family unreadable (``series_io.read_fit``); change a
#: value here only on purpose, with a refit.
DIGESTS = {
    "rate": "bbcf7e37b560e7c1f4f824fcbeee8860963c35eba6a96e8487146242cc5307d2",
    "event kind": "89bfde93633e6c348e4c721b13e6d2471e157d8c8518b84ff0f40f0a5508dc6e",
}


@pytest.mark.parametrize("name", sorted(DIGESTS))
def test_the_family_digest_is_pinned(name):
    """A function or class the digest names that moves changes it, and the
    stored fits of the family are refused until they are fitted again."""
    family = rate_io._FAMILIES[name]
    assert rate_io.family_digest(family) == DIGESTS[name]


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


@pytest.mark.parametrize(
    "missing", ["visit_time_cap_s", "arrival_range_s", "analysis_exclusions"]
)
def test_a_fit_stored_without_a_setting_is_refused(sessions, tmp_path, missing):
    """A stored fit whose header lacks a setting the code now has (one stored
    before the setting existed) is refused, naming it, not read with the
    class default."""
    cohort, _, path = _stored_day_fit(sessions, tmp_path, model="B0")
    header = json.loads(path.read_text())
    del header["settings"][missing]
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match=f"lack the settings \\['{missing}'\\]"):
        rate_io.load_fit(path, cohort)
