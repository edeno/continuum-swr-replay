"""Shared helpers of the content-series validation diagnosis (SIMULATION only).

The rows are built exactly as the validation run's cohort stage builds them
(``scripts/replay_models/content/fit_content_series.py cohort_piece``), with
the plan's sessions of ``validation-core__response-simulated-nothing-1``; the
real shares are read ONLY by the simulator for its session baselines. No real
response is fitted anywhere in this folder.

``rows(animal)`` caches ``out/rows_<animal>.pkl``: {kind: {session key: rows}}
and the cohort's reference log duration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = HERE / "out"
sys.path.insert(0, str(REPO))

RUNS = REPO / "Processed-Data/replay_content/models_content_series"
PLAN_RUN = RUNS / "validation-core__response-simulated-nothing-1"
KINDS = {"swr": "SWR", "no_swr": "No SWR"}


def plan() -> dict:
    return json.loads((PLAN_RUN / "run.json").read_text())


_TABLES: list = []


def rows(animal: str) -> dict:
    """{"SWR": sessions, "No SWR": sessions, "reference": L0} for one animal."""
    path = OUT / f"rows_{animal}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from scripts.replay_models.content import fit_content_series as fcs

    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    p = plan()
    if not _TABLES:
        _TABLES.append(fcs.load_tables())
    tables = _TABLES[0]
    planned = [tuple(k) for keys in p["sessions"].values() for k in keys]
    present = [k for k in planned if k in tables.event_arms]
    reference = cs.reference_log_duration(
        pd.concat([tables.event_arms[k] for k in present], ignore_index=True)
    )
    keys = [tuple(k) for k in p["sessions"][animal] if tuple(k) in tables.event_arms]
    cohort = cs.content_rows(
        pd.concat([tables.event_arms[k] for k in keys], ignore_index=True),
        {k: tables.experiences_of(k) for k in keys},
        pd.concat([tables.visits_of(k) for k in keys], ignore_index=True),
        reference_log_duration=reference,
    )
    out = {kind: cohort.kind_rows(kind) for kind in KINDS.values()}
    out["reference"] = reference
    OUT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    return out


def settings(fit_by: str = "animal", **extra):
    from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr

    return vr.VisitRateSettings(fit_by=fit_by, **plan()["settings"], **extra)


def with_response(sessions: dict, shares: dict) -> dict:
    """Copies of the rows with ``arm_fraction`` set from ``shares`` (key ->
    array of n_rows)."""
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return {k: r.assign(**{cs.RESPONSE: np.asarray(shares[k])}) for k, r in sessions.items()}
