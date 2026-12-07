"""The rate series' held-out comparison gives the same tables as before it
became one harness with the content series.

The expected tables (``data/heldout_aed5a2ea/*.parquet``) were made once by
:func:`baseline_tables` run on the code of commit aed5a2ea (before
``replay_models/series_comparison.py`` existed), with::

    PYTHONPATH=src JAX_PLATFORMS=cpu python -c "from tests.analysis.\\
    replay_models.rate.test_comparison_unchanged import \\
    write_baseline; write_baseline()"

The cohort: four synthetic sessions of one animal on two days (25 visits
each, two visits without a value), the models B0, B1, B4 and the value on
B4, at the animal and the day, under held and REML penalties, and a day of
one visit (a session-fold without training rows).

Re-pinned on 2026-12-06 by the same command, on the branch visit-time-cap,
for the clamp of a held-out row's time since arrival at its unit's training
largest (``series_comparison.clamp_arrival_to_training``): the scores gain
the columns ``n_arrival_clamped`` and ``max_arrival_clamp_s``, and only the
rows the clamp moved changed (18 of the 400 score rows, all clamped, by at
most 4.3e-4 nats; no unclamped row differed, to :data:`TOLERANCE`), with the
gains read from them. The arrival basis is that of the code before the cap
(``arrival_range_s`` 20 s), as the tables were made.

Under REML penalties the folds of the expected tables started their search
at the full-data fit's log penalties; a fold now takes nothing from the full
fit. The rows agree to :data:`TOLERANCE`, which is also the evidence that
the start did not change these gains.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._visit_rate_cohorts import planted_cohort

DATA = Path(__file__).parent / "data" / "heldout_aed5a2ea"
KEYS = [("rat", d, e) for d in ("20200101", "20200102") for e in ("02_r1", "04_r2")]
TABLES = ("scores", "gains", "gain_summary", "day_spread")
#: The largest difference allowed, by the folds' penalties. Held: the same
#: fits. REML: since 2026-12-02 a fold's search starts at the terms' own
#: start, not at the full-data fit's values (the expected tables' rule), so
#: the two agree only to the search's precision (the largest difference seen
#: was 1.6e-9, in a gain).
TOLERANCE = {"held": 1e-10, "reml": 1e-7}


def _cohort() -> dict:
    cohort = planted_cohort(
        KEYS,
        n_visits=25,
        total=2500.0,
        seed=11,
        covariates={"missing": (4, 11), "first_switch": 3},
        bin_s=0.1,
    )
    cohort = {
        key: dataclasses.replace(c, rows=c.rows.drop(columns="true_value"))
        for key, c in cohort.items()
    }
    # a session of one visit: no training rows in its fold at the day unit
    last = ("rat", "20200103", "02_r1")
    one = cohort[KEYS[0]].rows
    one = one[one[rate_models.UNIT] == 0].reset_index(drop=True)
    cohort[last] = dataclasses.replace(cohort[KEYS[0]], rows=one)
    return cohort


def baseline_tables() -> dict[str, pd.DataFrame]:
    """The four tables of the held-out comparison on the small cohort."""
    cohort = _cohort()
    q_value = rate_models.on_b4("Q-value")
    models = [
        rate_models.MODELS["B0"],
        rate_models.MODELS["B1"],
        rate_models.MODELS["B4"],
        q_value,
    ]
    scores = pd.concat(
        [
            sc.heldout_scores(
                cohort,
                family=rc.RATE,
                models=models,
                kind="SWR",
                # the arrival basis of the code before the cap
                settings=rate_models.VisitRateSettings(
                    fit_by=fit_by, arrival_range_s=20.0
                ),
                heldout=rc.HeldoutSettings(penalties=penalties),
            )
            for fit_by in ("animal", "day")
            for penalties in ("held", "reml")
        ],
        ignore_index=True,
    )
    comparisons = [
        rc.Comparison("B1 against B0", "step", "B1", "q", "B1", "B0"),
        rc.Comparison("value", "alone", q_value.name, "q", q_value.name, "B4"),
        rc.Comparison("rival", "rival", q_value.name, "q", q_value.name, "B1"),
    ]
    gains = rc.heldout_gains(scores, comparisons)
    return {
        "scores": scores,
        "gains": gains,
        "gain_summary": rc.gain_summary(gains, n_draws=50, seed=3),
        "day_spread": rc.day_spread(gains),
    }


def write_baseline() -> None:
    """Write the expected tables (run once, on the code of aed5a2ea)."""
    DATA.mkdir(parents=True, exist_ok=True)
    for name, table in baseline_tables().items():
        table.to_parquet(DATA / f"{name}.parquet")


def test_the_held_out_tables_are_those_of_the_code_before_the_shared_harness(
    tmp_path,
):
    got = baseline_tables()
    for name in TABLES:
        expected = pd.read_parquet(DATA / f"{name}.parquet")
        # the same round trip as the expected tables
        got[name].to_parquet(tmp_path / f"{name}.parquet")
        made = pd.read_parquet(tmp_path / f"{name}.parquet")
        assert made["penalties"].tolist() == expected["penalties"].tolist()
        for penalties, atol in TOLERANCE.items():
            rows = expected["penalties"] == penalties
            assert rows.any()
            pd.testing.assert_frame_equal(
                made[rows],
                expected[rows],
                check_exact=False,
                rtol=0.0,
                atol=atol,
                obj=f"{name}, {penalties}",
            )
