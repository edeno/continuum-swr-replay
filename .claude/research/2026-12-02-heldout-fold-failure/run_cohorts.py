"""Simulated content cohorts with a day of few events: which training-fold
fits fail numerically at the day (``series_comparison.heldout_scores`` at
``fit_by="day"``, held penalties; a failed fit is recorded, not fatal).

Run from the worktree root::

    PYTHONPATH=src:. JAX_PLATFORMS=cpu python \
        .claude/research/2026-12-02-heldout-fold-failure/run_cohorts.py SEED N_SMALL

Simulated data only: the synthetic sessions of the content tests, the
response drawn by ``content_series_simulation.draw_response`` (scenario
"nothing", the calibrated noise of the kind).
"""

from __future__ import annotations

import dataclasses
import sys
import time

import pandas as pd

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from tests.analysis.replay_models.content.content_tables import synthetic_sessions

KIND = "SWR"


def cohort(seed: int, n_small: int) -> dict:
    """One animal: two days of 60 visits and one day of ``n_small`` visits."""
    big = (("a1", "20200101", "02_r1"), ("a1", "20200103", "02_r1"))
    small = (("a1", "20200102", "02_r1"),)
    parts = [
        synthetic_sessions(big, n_visits=60, seed=seed, swr_share=0.5, no_overlap=True),
        synthetic_sessions(
            small, n_visits=n_small, seed=seed + 100, swr_share=0.5, no_overlap=True
        ),
    ]
    second = parts[1][0].assign(
        event_id=parts[1][0]["event_id"] + parts[0][0]["event_id"].max()
    )
    table = pd.concat([parts[0][0], second], ignore_index=True)
    pe = {**parts[0][1], **parts[1][1]}
    visits = pd.concat([p[2] for p in parts], ignore_index=True)
    rows = cs.content_rows(table, pe, visits)
    return sim.draw_response(
        rows.kind_rows(KIND),
        "nothing",
        seed=seed,
        reference_log_duration=rows.reference_log_duration,
    )


def main(seed: int, n_small: int) -> None:
    drawn = cohort(seed, n_small)
    for key, r in drawn.items():
        print(key, "events", r[cs.UNIT].nunique())
    day = vr.VisitRateSettings(fit_by="day")
    models = list(cs.MODELS)
    t0 = time.time()
    scores = sc.heldout_scores(
        drawn, family=csc.CONTENT, models=models, kind=KIND, settings=day
    )
    print(f"{time.time() - t0:.0f} s")
    failed = scores[scores["reason"].str.startswith(sc.TRAINING_FIT_FAILED)]
    print("failed fold fits:", len(failed))
    print(failed[["model", "session_date", "fold", "reason"]].to_string())
    out = f"/tmp/claude-39494/-cumulus-edeno-continuum-swr-replay/5357d840-0ffe-4014-ab01-48d9a0ab9495/scratchpad/scores_{seed}_{n_small}.parquet"
    scores.to_parquet(out)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
