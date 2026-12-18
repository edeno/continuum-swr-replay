"""A tiny made-up mPFC series run and the held-out stage of its
cross-validation, written as the run reader reads them, for the tests of the
reader, of the summary builder and of Figure 7. No real data."""

from __future__ import annotations

import functools
import json

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.mpfc import comparison as mc
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import run_reader as mrr
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

ANIMALS = ("a1", "a2")
WHOLE = {
    "partial": False,
    "animals_planned": ",".join(ANIMALS),
    "animals_read": ",".join(ANIMALS),
}
PLAN = {
    "sessions": {a: [[a, "20200101", "02_r1"]] for a in ANIMALS},
    "kinds": [],
    "models": ["B6", "Q-kinds"],
    "settings": {"choice": "per_response"},
    "fit_bys": [],
    "response": "real",
    "inputs": {"event_table": {"sha256": "e"}},
}
SETTINGS = "folds5_block5_reml_models0"


def summary_table(models=("Q-kinds", "joint"), terms=("k(E_swr)", "k(E_noswr)")):
    """A summary table: one row per model and term, read whole."""
    return pd.DataFrame(
        [{"model": m, "term": t, "estimate": 0.1} for m in models for t in terms]
    ).assign(**WHOLE)


@functools.lru_cache(maxsize=1)
def _scored_once() -> pd.DataFrame:
    """The held-out scores of one cheap model on a small synthetic day: two
    units in five folds, every one scored."""
    day = md.with_counts(
        md.day_rows(3, n_visits=26, visit_s=0.6, events_per_visit=2),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        2,
        seed=3,
    )
    scores = mc.heldout_scores(day, ["B0"])
    assert scores["scored"].all()
    return scores


def place_scores(steps: dict[str, float], whole: dict) -> pd.DataFrame:
    """A stage's stored scores of Q-place and Q-place-content, one day of two
    units per animal of ``steps``: real scores of a cheap model relabeled, so
    that only the reading of the pair is tested. Q-place-content's held-out
    log likelihood is Q-place's plus the animal's step in every unit and
    fold, all of it on the rows of the event window."""
    parts = []
    for animal, step in steps.items():
        for name, add in ((mpfc_models.PLACE, 0.0), (mpfc_models.PLACE_CONTENT, step)):
            part = _scored_once().assign(
                animal=animal,
                model=name,
                model_terms=json.dumps(list(mpfc_models.model_of(name).terms)),
            )
            for column in ("log_likelihood", "log_likelihood_event_window"):
                part[column] += add
            parts.append(part)
    return pd.concat(parts, ignore_index=True).assign(**whole)


def place_gains(steps: dict[str, float], region: str = "") -> dict[str, float]:
    """Each animal's gain per held-out spike of Q-place-content against
    Q-place in :func:`place_scores`, by hand: its step in each of the scored
    units and folds over its held-out spikes (``region``: of the event
    window, where all of the gain is; outside it the gain is 0)."""
    scores = _scored_once()
    spikes = scores[f"n_spikes{region}"].sum()
    return {animal: step * len(scores) / spikes for animal, step in steps.items()}


def heldout_tables() -> dict[str, pd.DataFrame]:
    row = {"model": "Q-kinds", "against": "Q-event", "base": "B6"}
    return {
        "gain_summary": pd.DataFrame(
            [{**row, "estimate": 0.001, "n_draws": 2000, "seed": 0}]
        ).assign(**WHOLE),
        "animal_gains": pd.DataFrame(
            [{**row, "animal": a, "gain_per_spike": 0.001} for a in ANIMALS]
        ).assign(**WHOLE),
    }


def write_runs(
    root, found=None, heldout=None, heldout_plan=None, summary=True, scores=None
):
    """The fit's run and the cross-validation run under ``root``; the run's
    folder and the held-out stage's settings folder. ``scores``: the stage's
    stored scores (:func:`place_scores`), written beside its summary."""
    run_dir, cv = root / "fit__response-real", root / "cv__response-real"
    (run_dir / "summaries").mkdir(parents=True)
    tables = (
        {name: summary_table() for name in (mrr.CELLS, mrr.KERNEL_CURVES)}
        if found is None
        else found
    )
    for name, table in tables.items():
        table.to_parquet(run_dir / "summaries" / f"{name}.parquet")
    (run_dir / "run.json").write_text(json.dumps(PLAN))
    stage = cv / "heldout" / SETTINGS
    (stage / "summary").mkdir(parents=True)
    (cv / "run.json").write_text(json.dumps(heldout_plan or PLAN))
    if summary:
        for name, table in (heldout or heldout_tables()).items():
            table.to_parquet(stage / "summary" / f"{name}.parquet")
    if scores is not None:
        scores.to_parquet(stage / "summary" / "scores.parquet")
    return run_dir, stage
