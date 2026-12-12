"""Which fits of the series record a day whose fit ends at the Newton step limit
(``sessions.fit_units``, ``record_step_limit``): the runner's full-data fits do, the
held-out folds do not, because the held-out loop records each refusal itself."""

from __future__ import annotations

import dataclasses

import pytest

from continuum_swr_replay.analysis.replay_models.content import (
    comparison as content_comparison,
)
from continuum_swr_replay.analysis.replay_models.content import (
    family as content_family,
)
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rate_comparison,
)
from continuum_swr_replay.analysis.replay_models.rate import family as rate_family
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.series_runner import KINDS
from continuum_swr_replay.runs import series_pieces as sp
from tests.support._visit_rate_cohorts import planted_cohort

from .content.test_comparison import _drawn

DAY = rate_models.VisitRateSettings(fit_by="day")
ANIMAL = dataclasses.replace(DAY, fit_by="animal")


def _rate_rows() -> dict:
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]
    cohort = planted_cohort(
        keys, n_visits=25, total=1200.0, seed=11, covariates={}, bin_s=0.1
    )
    return {
        key: dataclasses.replace(c, rows=c.rows.drop(columns="true_value"))
        for key, c in cohort.items()
    }


def _content_rows() -> dict:
    return _drawn(seed=3)


@pytest.mark.parametrize(
    "fitting, family_fit, heldout, rows, model, kind",
    [
        (rate_fit, rate_family.rate_fit, rate_comparison.RATE, _rate_rows, "B0", "swr"),
        (
            content_fit,
            content_family.content_fit,
            content_comparison.CONTENT,
            _content_rows,
            "C0",
            "no_swr",
        ),
    ],
    ids=["rate", "content"],
)
def test_full_fits_record_the_step_limit_and_fold_fits_do_not(
    monkeypatch, fitting, family_fit, heldout, rows, model, kind
):
    asked = []
    real = fitting.fit_units

    def fit_units(*args, **options):
        asked.append((options["fit_by"], options["record_step_limit"]))
        return real(*args, **options)

    monkeypatch.setattr(fitting, "fit_units", fit_units)
    cohort = rows()
    animal_name = next(iter(cohort))[0]
    piece = sp.Piece("fit", animal_name, kind, model)
    animal = family_fit(cohort, piece, ANIMAL, {}, None)
    family_fit(cohort, piece, DAY, {}, animal)
    assert asked == [("animal", True), ("day", True)]  # the animal's has no effect

    asked.clear()
    heldout.fit(cohort, heldout.resolve(model), KINDS[kind], DAY, animal)
    assert asked == [("day", False)]
