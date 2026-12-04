"""DLC epochs: the stretches the DeepLabCut pipeline filled in (READ-ONLY Spyglass fetches).

For each of the 17 epochs whose position is DLCPosV1 (project fix_tracking_ELD; tables/dlc_epochs.csv):
- DLCPoseEstimation.BodyPart for greenLED and redLED: x, y, likelihood per video frame;
- the PositionOutput DLCPosV1 position (what data_loaders/position.py:291-299 reads, before its dropna).
A frame is "filled in" when either LED's likelihood < 0.95 (DLCSmoothInterpParams 'default':
NaNed, then interpolated across when the ends are <= 15 cm apart) or the final position is NaN
(the loader drops it and get_interpolated_position_info fills a straight line with no limit).
Runs of filled-in frames: start, end, duration, ends' distance (final position just before and after),
fraction NaN in the final position. Writes per_epoch/<epoch_id>_dlc_runs.parquet and
tables/dlc_frames_summary.csv. Usage: python dlc_stretches.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES
from per_epoch import runs

from continuum_swr_replay.decoding.identifiers import parse_epoch_name

LIKELIHOOD = 0.95


def main() -> None:
    from spyglass.position import PositionOutput
    from spyglass.position.v1 import DLCPoseEstimation

    dlc = pd.read_csv(TABLES / "dlc_epochs.csv").query("n_dlc_fetch > 0").epoch_id
    src = pd.read_csv(TABLES / "position_sources.csv").set_index("epoch_id")
    summ = []
    for e in dlc:
        r = src.loc[e]
        mid = (PositionOutput().merge_restrict() & {"nwb_file_name": r.nwb_file_name, "source": "DLCPosV1",
                                                      "epoch": parse_epoch_name(r.epoch)[0]}).fetch("merge_id")
        assert len(mid) == 1
        key = (PositionOutput.DLCPosV1 & {"merge_id": mid[0]}).fetch1()
        pos = (PositionOutput & {"merge_id": mid[0]}).fetch1_dataframe()
        t = pos.index.to_numpy(float)
        xy = pos[["position_x", "position_y"]].to_numpy(float)
        pk = {k: key[k] for k in ("nwb_file_name", "epoch", "video_file_num", "project_name", "dlc_model_name",
                                   "dlc_model_params_name")}
        low = np.zeros(len(t), bool)
        for bp in ("greenLED", "redLED"):
            df = (DLCPoseEstimation.BodyPart & pk & {"bodypart": bp}).fetch1_dataframe()
            assert len(df) == len(t), (e, bp, len(df), len(t))
            low |= df.likelihood.to_numpy() < LIKELIHOOD
        nan = ~np.isfinite(xy).all(1)
        fill = low | nan
        rows = []
        for a, b in runs(fill):
            pre, post = a - 1, b
            disp = (float(np.hypot(*(xy[post] - xy[pre]))) if pre >= 0 and post < len(t)
                    and np.isfinite(xy[[pre, post]]).all() else np.nan)
            rows.append(dict(epoch_id=e, kind="dlc_filled", start_s=t[a], end_s=t[b - 1] + np.median(np.diff(t)),
                             duration_s=t[b - 1] - t[a] + np.median(np.diff(t)), displacement_cm=disp,
                             frac_nan=float(nan[a:b].mean())))
        pd.DataFrame(rows).to_parquet(PER_EPOCH / f"{e}_dlc_runs.parquet")
        summ.append(dict(epoch_id=e, n_frames=len(t), frac_low=low.mean(), frac_nan=nan.mean(), n_runs=len(rows),
                         s_runs_ge2=sum(x["duration_s"] for x in rows if x["duration_s"] >= 2)))
        print(summ[-1], flush=True)
    pd.DataFrame(summ).to_csv(TABLES / "dlc_frames_summary.csv", index=False)


if __name__ == "__main__":
    main()
