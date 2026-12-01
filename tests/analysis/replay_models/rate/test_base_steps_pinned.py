"""The fits of the base steps B0 to B6 are pinned, to the bit.

A model that the base's later steps do not change must give the numbers it
gave before them: B0 to B6 of the rate (at the animal, and at the day holding
the animal's penalties) and the kind model's B6, on one small synthetic
cohort whose events are drawn forward. Each record's fitted numbers (the
coefficients, their covariance, the penalties, the edf, what the fitter left
out and why, the support counts, the collinearity, the standardizations, the
Newton status) are compared with the stored ones as the SHA-256 of their
exact text (``repr`` of each float), so a change in the last bit fails; the
coefficients are stored as well, to show what changed. The stored file
was made before the base got its well step (2026-12-01, D46):
``python tests/analysis/replay_models/rate/test_base_steps_pinned.py``
writes it again. Every fitted number here is a simulation number.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from tests.support._event_history_simulation import simulate_session

PINNED = Path(__file__).parent / "data" / "base_steps_pinned.json"
#: The models pinned: the base's steps before the well step.
MODELS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")
#: The record's fitted fields compared.
FIELDS = (
    "status",
    "no_fit",
    "n_rows",
    "n_units",
    "n_events",
    "coef_names",
    "coef",
    "vcov",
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
        s.key: vr.cohort_rows(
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
    animal = vr.VisitRateSettings(fit_by="animal")
    day = vr.VisitRateSettings(fit_by="day")
    out = {}
    for model in MODELS:
        at_animal = vr.fit_visit_rate(rate, model=model, kind="SWR", settings=animal)
        at_day = vr.fit_visit_rate(
            rate, model=model, kind="SWR", settings=day, animal_fit=at_animal
        )
        for fit in (at_animal, at_day):
            out[f"rate/{model}/{fit.settings.fit_by}"] = [
                {f: _plain(getattr(r, f)) for f in FIELDS} for r in fit.records
            ]
    kind_fit = ek.fit_event_kind(kind, model="B6", settings=animal)
    out["kind/B6/animal"] = [
        {f: _plain(getattr(r, f)) for f in FIELDS} for r in kind_fit.records
    ]
    return out


def pinned() -> dict[str, dict]:
    """Each fit's records as the SHA-256 of their exact text, with each
    record's coefficients."""
    return {
        name: {
            "sha256": hashlib.sha256(
                json.dumps(records, sort_keys=True).encode()
            ).hexdigest(),
            "coef": [r["coef"] for r in records],
        }
        for name, records in fitted().items()
    }


@pytest.mark.slow
def test_the_base_steps_before_the_well_give_their_pinned_numbers() -> None:
    stored = json.loads(PINNED.read_text())
    now = json.loads(json.dumps(pinned()))
    assert list(now) == list(stored)
    for name in stored:
        assert now[name]["coef"] == stored[name]["coef"], name
        assert now[name]["sha256"] == stored[name]["sha256"], name


if __name__ == "__main__":
    PINNED.write_text(json.dumps(pinned(), indent=1) + "\n")
