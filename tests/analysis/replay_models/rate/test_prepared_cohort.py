"""A prepared cohort shares each design column among the fits given it: the
fits are those of the plain cohort, to the bit, in any order, for both kinds,
and after a fit that failed. Every fitted number here is a simulation number.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression import design as regression_design
from continuum_swr_replay.analysis.regression import sessions as fitter
from continuum_swr_replay.analysis.regression.collinearity import NOT_ASKED
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._event_history_simulation import simulate_session

from .test_event_kind_model import _rate_cohort, visit_covariates

N_VISITS = 30
KINDS = ("SWR", "No SWR")


@pytest.fixture(scope="module")
def cohorts() -> dict[str, dict]:
    """Two days of one animal, one session each, both kinds (the same bins)."""
    sessions, covariates = [], {}
    for d in range(2):
        key = ("ratA", f"2020010{d + 1}", "02_r1")
        sessions.append(simulate_session(key, n_visits=N_VISITS, seed=300 + d))
        covariates[key] = visit_covariates(N_VISITS, 400 + d)
    return {k: _rate_cohort(sessions, k, covariates) for k in KINDS}


def _fit(
    cohort, model: str, kind: str
) -> tuple[rate_fit.VisitRateFit, rate_fit.VisitRateFit]:
    """The model's fit at the animal, then at its days (held)."""
    animal = rate_fit.fit_visit_rate(
        cohort,
        model=model,
        kind=kind,
        settings=rate_models.VisitRateSettings(fit_by="animal"),
    )
    day = rate_fit.fit_visit_rate(
        cohort,
        model=model,
        kind=kind,
        settings=rate_models.VisitRateSettings(fit_by="day"),
        animal_fit=animal,
    )
    return animal, day


def _bits(fits) -> bytes:
    """Every record's content and each design's constants, as bytes: equal
    bytes are equal numbers, to the bit (NaN by its bits)."""
    out = []
    for fit in fits:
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


@pytest.fixture(scope="module")
def alone(cohorts) -> dict[tuple[str, str], bytes]:
    """Each model's and kind's fits on the plain cohort."""
    return {
        (model, kind): _bits(_fit(cohorts[kind], model, kind))
        for model in ("B4", "B6")
        for kind in KINDS
    }


@pytest.mark.slow
@pytest.mark.parametrize("order", [("B4", "B6"), ("B6", "B4")])
def test_fits_on_a_prepared_cohort_are_those_of_the_plain_cohort(
    cohorts, alone, order
) -> None:
    """Both kinds on one cache, the models in either order: each fit equals
    its fit on the plain cohort, to the bit, and the cache holds the columns
    the second model shares with the first (they are not computed again)."""
    cache = rate_models.DesignCache()
    prepared = {k: rate_fit.prepare_cohort(cohorts[k], cache=cache) for k in KINDS}
    computed = []
    values = regression_design._Built._values

    def counted(self, *a, **k):
        computed.append(self.name)
        return values(self, *a, **k)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(regression_design._Built, "_values", counted)
        for model in order:
            for kind in KINDS:
                start = len(computed)
                assert _bits(_fit(prepared[kind], model, kind)) == alone[(model, kind)]
                if model == order[1] or kind == KINDS[1]:
                    # the arrival clock of each unit was computed before
                    assert "s(log_time_since_visit_start)" not in computed[start:]
    assert len(cache) and cache.nbytes > 0


@pytest.mark.slow
def test_a_failed_fit_leaves_nothing_that_changes_the_next(cohorts, alone) -> None:
    """A fit that raises after its designs were built and cached (here, in
    its penalty search) leaves the cache with columns that are right: the
    next fits on the prepared cohort equal their plain fits, to the bit."""
    cache = rate_models.DesignCache()
    prepared = rate_fit.prepare_cohort(cohorts["SWR"], cache=cache)

    def fails(*a, **k):
        raise ValueError("the search failed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fitter, "_choose_penalties", fails)
        with pytest.raises(ValueError, match="the search failed"):
            _fit(prepared, "B6", "SWR")
    assert len(cache)
    for model in ("B6", "B4"):
        assert _bits(_fit(prepared, model, "SWR")) == alone[(model, "SWR")]


def test_a_prepared_cohort_reads_as_its_cohort(cohorts) -> None:
    """A prepared cohort is a mapping of the same sessions, in order."""
    prepared = rate_fit.prepare_cohort(cohorts["SWR"])
    assert list(prepared) == list(cohorts["SWR"])
    assert len(prepared) == len(cohorts["SWR"])
    key = next(iter(prepared))
    assert prepared[key] is cohorts["SWR"][key]
    assert isinstance(prepared.cache, rate_models.DesignCache)


@pytest.mark.slow
def test_a_fit_without_collinearity_records_why_and_nothing_else_changes(
    cohorts,
) -> None:
    """``collinearity=False`` (a held-out fold fit): every active term's
    collinearity is NaN with the reason ``NOT_ASKED``; every other field of
    the record is the full fit's, to the bit."""
    settings = rate_models.VisitRateSettings(fit_by="animal")
    full = rate_fit.fit_visit_rate(
        cohorts["SWR"], model="B4", kind="SWR", settings=settings
    )
    bare = rate_fit.fit_visit_rate(
        cohorts["SWR"], model="B4", kind="SWR", settings=settings, collinearity=False
    )
    for a, b in zip(full.records, bare.records, strict=True):
        assert set(b.collinearity) == set(a.collinearity) and a.collinearity
        for name, entry in b.collinearity.items():
            assert entry["not_measured"] == NOT_ASKED
            assert set(entry) - {"not_measured"} == set(a.collinearity[name]) - {
                "not_measured"
            }
            assert all(np.isnan(v) for k, v in entry.items() if k != "not_measured")
        fields = {
            f: getattr(a, f) for f in a.__dataclass_fields__ if f != "collinearity"
        }
        other = {
            f: getattr(b, f) for f in b.__dataclass_fields__ if f != "collinearity"
        }
        assert pickle.dumps(fields) == pickle.dumps(other)
