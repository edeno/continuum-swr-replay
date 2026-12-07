"""A tiny made-up mPFC series run and the held-out stage of its
cross-validation, written as the run reader reads them, for the tests of the
reader, of the summary builder and of Figure 7. No real data."""

from __future__ import annotations

import json

import pandas as pd

from continuum_swr_replay.analysis.replay_models.mpfc import run_reader as mrr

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


def heldout_tables() -> dict[str, pd.DataFrame]:
    row = {"model": "Q-kinds", "against": "Q-event", "base": "B6"}
    return {
        "gain_summary": pd.DataFrame([{**row, "estimate": 0.001}]).assign(**WHOLE),
        "animal_gains": pd.DataFrame(
            [{**row, "animal": a, "gain_per_spike": 0.001} for a in ANIMALS]
        ).assign(**WHOLE),
    }


def write_runs(root, found=None, heldout=None, heldout_plan=None, summary=True):
    """The fit's run and the cross-validation run under ``root``; the run's
    folder and the held-out stage's settings folder."""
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
    return run_dir, stage
