"""Shared paths and the cohort for the tracking-quality diagnostic (read-only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
from continuum_swr_replay.paths import processed_data_dir, replay_content_dir

OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
PLOTS = OUT / "plots"
PER_EPOCH = OUT / "per_epoch"  # untracked per-epoch intermediates
SHEETS = OUT / "sheets"
FRAMES = OUT / "frames"  # untracked JPEG cache
for _d in (TABLES, PLOTS, PER_EPOCH, SHEETS, FRAMES):
    _d.mkdir(exist_ok=True)

REGISTER = Path(__file__).resolve().parents[3] / "src/continuum_swr_replay/data_loaders/epoch_register.csv"
SPEED_THRESHOLD = 4.0  # cm/s, the project's immobility threshold


def cohort() -> pd.DataFrame:
    """The 242 epochs the canonical event table holds (238 analyzed + 4 first exposure)."""
    reg = pd.read_csv(REGISTER)
    keep = reg[(reg.status == "analyzed") | (reg.reason == "FIRST_EXPOSURE")].copy()
    keep["epoch_id"] = [format_epoch_identifier(n, e, "HPC") for n, e in zip(keep.nwb_file_name, keep.epoch)]
    stem = keep.nwb_file_name.str.replace("_.nwb", "", regex=False)
    keep["animal"] = stem.str.extract(r"^([a-z]+\d*?)(?=\d{8}$)")[0]
    keep["date"] = stem.str[-8:].astype(int)
    keep["analyzed"] = keep.status.eq("analyzed")
    keep["first_exposure"] = keep.reason.eq("FIRST_EXPOSURE")
    keep = keep[keep.epoch_id.map(lambda e: dot_path(e).exists())]
    return keep[["epoch_id", "nwb_file_name", "animal", "date", "epoch", "analyzed", "first_exposure"]].reset_index(drop=True)


def dot_path(epoch_id: str) -> Path:
    return processed_data_dir() / f"{epoch_id}_80_data_over_time.pkl"


def event_table() -> pd.DataFrame:
    return pd.read_parquet(
        replay_content_dir() / "event_table.parquet",
        columns=["animal", "session_date", "epoch", "event_id", "is_swr", "overlap_class",
                 "visit_context", "event_start_s", "event_end_s"],
    )
