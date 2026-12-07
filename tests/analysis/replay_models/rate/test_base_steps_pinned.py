"""The fits of the base steps B0 to B6 are pinned, to the bit.

A model that the base's later steps do not change must give the numbers it
gave before them: B0 to B6 of the rate (at the animal, and at the day holding
the animal's penalties) and the kind model's B6, on one small synthetic
cohort whose events are drawn forward. Each record's fitted numbers (the
coefficients, their covariance, the penalties, the edf, what the fitter left
out and why, the support counts, the collinearity, the standardizations, the
Newton status) are compared with the stored numbers themselves: each float
within ``rtol=1e-10, atol=1e-12`` (the fits differ by about 1e-14 between
machines and BLAS builds, so a comparison to the bit is not portable), each
integer and string exactly. Of the covariance the diagonal and the first
off-diagonal are stored (``vcov_diagonal``, ``vcov_off_diagonal``), to keep
the file small. The stored file was made with the base's well step in the
code (2026-12-01, D46), which leaves B0 to B6 unchanged:
``python tests/analysis/replay_models/rate/test_base_steps_pinned.py``
writes it again. Every fitted number here is a simulation number.
"""

from __future__ import annotations

import enum
import json
import math
from pathlib import Path

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._event_history_simulation import simulate_session

PINNED = Path(__file__).parent / "data" / "base_steps_pinned.json"
#: The models pinned: the base's steps before the well step.
MODELS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")
#: The tolerances of a float.
RTOL, ATOL = 1e-10, 1e-12
#: The record's fitted fields compared (the covariance by its diagonal and
#: first off-diagonal, :func:`_record`).
FIELDS = (
    "status",
    "no_fit",
    "n_rows",
    "n_units",
    "n_events",
    "coef_names",
    "coef",
    "vcov_diagonal",
    "vcov_off_diagonal",
    "log_penalty",
    "edf",
    "left_out",
    "support",
    "collinearity",
    "standardization",
    "newton_decrement",
    "n_iter",
)


def _plain(value):
    """``value`` in JSON types with every float exact (NaN kept)."""
    if isinstance(value, enum.Enum):
        return _plain(value.value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value


def _record(record) -> dict:
    """One record's compared fields in JSON types."""
    vcov = np.asarray(record.vcov, dtype=float)
    fields = {
        "vcov_diagonal": np.diag(vcov),
        "vcov_off_diagonal": np.diag(vcov, k=1),
    }
    return {f: _plain(fields[f] if f in fields else getattr(record, f)) for f in FIELDS}


def _cohorts() -> tuple[dict, dict]:
    """Two days of one animal, one session each: the SWR rate's rows and the
    kind model's rows (the same sessions)."""
    sessions = [
        simulate_session(
            ("ratA", f"2020010{d + 1}", "02_r1"), n_visits=30, seed=700 + d
        )
        for d in range(2)
    ]
    rate = {
        s.key: vc.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind="SWR",
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }
    kind = {
        s.key: ek.kind_cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }
    return rate, kind


def fitted() -> dict[str, list[dict]]:
    """Every pinned fit's records, by ``<family>/<model>/<unit of the fit>``."""
    rate, kind = _cohorts()
    # pinned on the arrival basis before the cap (0 to 20 s, 43 functions)
    animal = rate_models.VisitRateSettings(fit_by="animal", arrival_range_s=20.0)
    day = rate_models.VisitRateSettings(fit_by="day", arrival_range_s=20.0)
    out = {}
    for model in MODELS:
        at_animal = rate_fit.fit_visit_rate(
            rate, model=model, kind="SWR", settings=animal
        )
        at_day = rate_fit.fit_visit_rate(
            rate, model=model, kind="SWR", settings=day, animal_fit=at_animal
        )
        for fit in (at_animal, at_day):
            out[f"rate/{model}/{fit.settings.fit_by}"] = [
                _record(r) for r in fit.records
            ]
    kind_fit = ek.fit_event_kind(kind, model="B6", settings=animal)
    out["kind/B6/animal"] = [_record(r) for r in kind_fit.records]
    return out


def assert_matches(now: object, stored: object, where: str) -> None:
    """``now`` equals ``stored``: floats within :data:`RTOL` and :data:`ATOL`
    (``"NaN"`` and the infinities matched exactly), integers, strings, booleans
    and ``None`` exactly, containers key by key and item by item.

    Raises
    ------
    AssertionError
        At the first difference, naming where it is.
    """
    if isinstance(stored, dict):
        assert isinstance(now, dict) and sorted(now) == sorted(stored), where
        for key in stored:
            assert_matches(now[key], stored[key], f"{where}/{key}")
    elif isinstance(stored, list):
        assert isinstance(now, list) and len(now) == len(stored), where
        for i, (a, b) in enumerate(zip(now, stored, strict=True)):
            assert_matches(a, b, f"{where}[{i}]")
    elif isinstance(stored, float) and not isinstance(now, bool):
        assert isinstance(now, float), (where, now, stored)
        np.testing.assert_allclose(now, stored, rtol=RTOL, atol=ATOL, err_msg=where)
    else:
        assert type(now) is type(stored) and now == stored, (where, now, stored)


@pytest.mark.slow
def test_the_base_steps_before_the_well_give_their_pinned_numbers() -> None:
    stored = json.loads(PINNED.read_text())
    now = json.loads(json.dumps(fitted()))
    assert list(now) == list(stored)
    assert_matches(now, stored, "")


def test_a_difference_of_1e_6_in_one_coefficient_fails() -> None:
    """The comparison is not loose: a coefficient moved by 1e-6 fails, one
    moved by 1e-14 (a BLAS difference) passes."""
    stored = json.loads(PINNED.read_text())["rate/B6/animal"]
    for shift, fails in ((1e-6, True), (1e-14, False)):
        now = json.loads(json.dumps(stored))
        now[0]["coef"][5] += shift
        if fails:
            with pytest.raises(AssertionError):
                assert_matches(now, stored, "rate/B6/animal")
        else:
            assert_matches(now, stored, "rate/B6/animal")


if __name__ == "__main__":
    PINNED.write_text(json.dumps(fitted(), indent=1) + "\n")
