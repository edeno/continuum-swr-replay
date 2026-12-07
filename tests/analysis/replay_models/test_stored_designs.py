"""The rate and content series' designs built again for a stored fit and
checked (``stored_designs``, ``rate.fit.rebuild_designs``,
``content.fit.rebuild_designs``), on simulated fits."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.regression.sessions import replay_unit
from continuum_swr_replay.analysis.regression.stored_design import (
    RebuiltDesignMismatch,
    column_sums_of,
)
from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models import stored_designs as sd
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.readings import probe
from tests.analysis.replay_models.content.test_fit import KEY, _simulated, _strong
from tests.support._visit_rate_cohorts import planted_cohort

ADVICE = "read it with the code of its commit (its provenance), or fit it again"


def _rate_fit(fit_by: str):
    keys = [
        (f"rat{a}", f"2020010{d}", epoch)
        for a in range(2)
        for d in range(2)
        for epoch in ("02_r1", "04_r2")
    ]
    cohort = planted_cohort(keys, n_visits=25, total=150.0, seed=40, bin_s=0.1)
    settings = rate_models.VisitRateSettings(fit_by=fit_by)
    return cohort, rate_fit.fit_visit_rate(
        cohort, model="B3", kind="SWR", settings=settings
    )


def _content_fit(fit_by: str):
    settings = rate_models.VisitRateSettings(fit_by="animal")
    sessions = _simulated(
        lambda rows: _strong(rows, settings)["eta"],
        n_visits=60,
        keys=(KEY, ("a1", "20200102", "02_r1")),
    )
    fit = content_fit.fit_content_series(
        sessions,
        model="C4",
        kind="No SWR",
        settings=rate_models.VisitRateSettings(fit_by=fit_by),
    )
    return sessions, fit


@pytest.fixture(scope="module", params=["animal", "day"])
def rate_case(request):
    cohort, fit = _rate_fit(request.param)
    rebuilt = rate_fit.rebuild_designs(
        cohort,
        spec=fit.spec,
        kind=fit.kind,
        settings=fit.settings,
        records=fit.records,
        family=fit.family,
    )
    return cohort, fit, rebuilt


@pytest.fixture(scope="module", params=["animal", "day"])
def content_case(request):
    sessions, fit = _content_fit(request.param)
    rebuilt = content_fit.rebuild_designs(
        sessions, spec=fit.spec, settings=fit.settings, records=fit.records
    )
    return sessions, fit, rebuilt


def _likelihood(fit):
    if hasattr(fit, "family"):
        return fit.family.likelihood, fit.family.response, rate_fit.UNIT
    return GroupedSoftmax(), content_cohort.RESPONSE, content_cohort.UNIT


def _same_design(stored, rebuilt, sessions, record, fit) -> None:
    """Two unit designs are the same: names, bases, standardizations,
    penalties and the matrix at the fit's rows, to the bit."""
    assert rebuilt.coef_names == stored.coef_names
    assert rebuilt.basis_record() == stored.basis_record()
    assert rebuilt.standardization_record() == stored.standardization_record()
    assert rebuilt.log_penalty_record() == stored.log_penalty_record()
    np.testing.assert_array_equal(rebuilt.log_penalties, stored.log_penalties)
    lik, response, unit = _likelihood(fit)
    a, b = (
        replay_unit(d, sessions, lik, record, response=response, unit=unit)
        for d in (stored, rebuilt)
    )
    np.testing.assert_array_equal(a.kept, b.kept)
    np.testing.assert_array_equal(a.X, b.X)


def _stored_sums(fit, record, rebuilt) -> dict:
    """The column sums the fit would store: its own design at its kept rows."""
    lik, response, unit = _likelihood(fit)
    replay = replay_unit(
        fit.design_of(record),
        rebuilt.sessions,
        lik,
        record,
        response=response,
        unit=unit,
    )
    return column_sums_of(replay.design.coef_names, replay.X)


def test_the_rate_unit_builder_gives_the_fits_design(rate_case):
    """The builder pulled out of ``fit_visit_rate`` gives the design the fit
    holds, at the penalties the record says; built with the stored basis
    (``rebuild_designs``) too."""
    cohort, fit, rebuilt = rate_case
    sessions, design_sessions, counts = rate_fit._session_rows(
        cohort, fit.spec, fit.kind, fit.settings, fit.family
    )
    for record in fit.records:
        own = {key: sessions[key] for key in record.session_keys}
        given = rate_fit.build_unit_design(
            own,
            spec=fit.spec,
            settings=fit.settings,
            family=fit.family,
            counts=counts,
            design_sessions=design_sessions,
            built={},
        )
        design = given.design.with_log_penalties(sd.unit_penalties(record))
        _same_design(fit.design_of(record), design, given.sessions, record, fit)
        again = rebuilt[record.unit_key]
        _same_design(fit.design_of(record), again.design, again.sessions, record, fit)


def test_the_content_unit_builder_gives_the_fits_design(content_case):
    """The builder pulled out of ``fit_content_series`` gives the design the
    fit holds; built with the stored basis (``rebuild_designs``) too."""
    sessions, fit, rebuilt = content_case
    for record in fit.records:
        own = {key: sessions[key] for key in record.session_keys}
        given = content_fit.build_unit_design(
            own, spec=fit.spec, settings=fit.settings, built={}
        )
        design = given.design.with_log_penalties(sd.unit_penalties(record))
        _same_design(fit.design_of(record), design, given.sessions, record, fit)
        again = rebuilt[record.unit_key]
        _same_design(fit.design_of(record), again.design, again.sessions, record, fit)


def _passes_the_check(fit, rebuilt) -> None:
    lik, response, unit = _likelihood(fit)
    for record in fit.records:
        again = rebuilt[record.unit_key]
        assert record.column_sums == _stored_sums(fit, record, again)
        sd.check_unit(
            again,
            record,
            lik=lik,
            response=response,
            unit=unit,
            fit="the test fit",
        )


def test_every_rebuilt_rate_unit_passes_the_check(rate_case):
    """The round trip: each unit's rebuilt design passes the check against
    its record and the fit's column sums, and a curve read through it is the
    curve read through the fit's design, to the bit."""
    _, fit, rebuilt = rate_case
    _passes_the_check(fit, rebuilt)
    record = fit.records[0]
    design, stored = rebuilt[record.unit_key].design, fit.design_of(record)
    term = next(t.name for t in design.terms if t.kind == "smooth")
    x = np.linspace(-2.0, 3.0, 25)
    beta = np.nan_to_num(np.asarray(record.coef))
    curves = [
        np.array(
            [
                d.contrast_on(row, record.coef_names, record.left_out) @ beta
                for row in sr.curve_rows(d, term, probe)(x)
            ]
        )
        for d in (stored, design)
    ]
    np.testing.assert_array_equal(curves[0], curves[1])


def test_every_rebuilt_content_unit_passes_the_check(content_case):
    """The round trip of the content series."""
    _, fit, rebuilt = content_case
    _passes_the_check(fit, rebuilt)


def test_the_check_refuses_other_terms_left_out_and_other_unit_constants(rate_case):
    """The unit step's part of the check: the terms the design leaves out
    exactly, its constants within a relative 1e-9, each named."""
    _, fit, rebuilt = rate_case
    lik, response, unit = _likelihood(fit)
    record = fit.records[0]
    again = rebuilt[record.unit_key]
    where = f"the test fit, unit {'/'.join(record.unit_key)}"
    left = dataclasses.replace(
        record,
        model_settings={
            **record.model_settings,
            "terms_left_out": {"reward_effect": "the unit has no row with rew 1"},
        },
    )
    scale = dataclasses.replace(
        record,
        model_settings={
            **record.model_settings,
            "covariate_scale": {"value": {"visit_mean": 0.5}},
        },
    )
    for changed, what in (
        (left, "terms_left_out: stored {'reward_effect'"),
        (scale, "covariate_scale 'value': stored {'visit_mean': 0.5}, rebuilt None"),
    ):
        with pytest.raises(RebuiltDesignMismatch) as raised:
            sd.check_unit(
                again,
                changed,
                lik=lik,
                response=response,
                unit=unit,
                fit="the test fit",
            )
        message = str(raised.value)
        assert message.startswith(f"{where}: the design rebuilt from the cohort rows")
        assert what in message and message.endswith(ADVICE)


def test_a_rebuild_refuses_other_units_and_another_refusal(content_case):
    """The cohort's units must be the records' units; a unit the fit fitted
    must not be refused by the rebuilt unit step, and the other way."""
    sessions, fit, _ = content_case
    with pytest.raises(RebuiltDesignMismatch, match="the cohort's units"):
        content_fit.rebuild_designs(
            sessions, spec=fit.spec, settings=fit.settings, records=fit.records[:-1]
        )
    record = fit.records[0]
    refused = dataclasses.replace(record, coef_names=[], no_fit="no_known_value: x")
    with pytest.raises(RebuiltDesignMismatch, match=r"the fit's unit step refused it"):
        content_fit.rebuild_designs(
            sessions,
            spec=fit.spec,
            settings=fit.settings,
            records=[refused, *fit.records[1:]],
        )


def test_the_column_sums_of_a_rebuilt_unit_are_the_fits(content_case):
    """``column_sums_of`` on the rebuilt design at its kept rows gives the
    sums of the fit's own design, which the record stores: the values a
    reader compares."""
    _, fit, rebuilt = content_case
    lik, response, unit = _likelihood(fit)
    for record in fit.records:
        again = rebuilt[record.unit_key]
        replay = replay_unit(
            again.design, again.sessions, lik, record, response=response, unit=unit
        )
        sums = column_sums_of(replay.design.coef_names, replay.X)
        assert sums == _stored_sums(fit, record, again) == record.column_sums
