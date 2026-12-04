"""Build the cohort's tracking-quality interval table from the per-epoch pass.

One row per flagged interval: epoch_id, animal, date, epoch, signature, start_s,
end_s, duration_s, severity (and its unit), detail. Signatures (see REPORT.md):

- interpolated_gap: raw frames the upstream rule rejected (LEDs >= 9 cm apart or LED
  speed > 300 cm/s) and replaced by a straight line, runs >= 0.5 s. Severity: seconds.
- interpolated_gap_long: an interpolated_gap of >= 2 s whose ends are >= 10 cm apart
  (the refined rule after the video check).
- first_poke_far: a visit's first poke-in while the analysis head is > 10 cm from
  that well; from 2 s before the poke to the first time the head comes within 10 cm
  (at most 5 s after the poke; the video showed wrong tracking from before the poke to a
  few seconds after it). Severity: head distance at the poke (cm).
- raw_step: a single-frame step > 15 cm of the accepted LED midpoint, +-0.5 s.
- fast: analysis head speed > 150 cm/s, padded +-0.5 s. Severity: max speed.
- off_track: head > 20 cm from its projection on the track graph (the run where it
  is > 10 cm). Severity: max distance (cm).
- source_mismatch: stored analysis position > 5 cm from the reproduction from the
  raw LEDs, runs merged across gaps < 0.5 s. Severity: max distance (cm).
- frozen_accepted: both raw LEDs pixel-identical >= 1 s and not rejected (the
  analysis position is frozen too). Severity: seconds.
- camera_gap: camera timestamps missing >= 0.5 s. Severity: seconds.
- later_poke_far: a poke bout that is not a visit's first poke while the analysis head
  stays > 25 cm from that well for the whole bout (a rump or tail poke reaches less far),
  from 1 s before to 1 s after the bout, merged across gaps < 0.5 s. Severity: the
  bout's minimum head distance (cm).
- led_flip (orientation only, not in the union): head direction changes > 150 deg in
  one frame; the LED centroid, hence the position, is unaffected.

Column in_source_mismatch_epoch: the epoch is one of the 17 whose stored position does
not come from the NWB's raw LEDs (per_epoch check: median distance between stored and
reproduced position > 0.01 cm); raw-LED signatures there describe the NWB file, not
the analysis position. Column raw_based: the signature is computed from the raw LEDs.

Writes tables/intervals.parquet and tables/intervals.csv.
Usage: python intervals.py
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES, cohort

GAP_MIN_S = 0.5
POKE_FAR_CM = 10.0
STEP_CM = 15.0
FAST_CMS = 150.0
OFF_TRACK_CM = 20.0
FROZEN_MIN_S = 1.0
PAD_S = 0.5
LATER_POKE_FAR_CM = 25.0


def load(kind: str) -> pd.DataFrame:
    fs = [f for f in glob.glob(str(PER_EPOCH / f"*_{kind}.parquet"))]
    dfs = [pd.read_parquet(f) for f in fs]
    return pd.concat([d for d in dfs if len(d)], ignore_index=True)


def merge_close(df: pd.DataFrame, gap: float) -> pd.DataFrame:
    """Merge intervals of one epoch closer than `gap` s; severity = max."""
    out = []
    for e, g in df.sort_values("start_s").groupby("epoch_id"):
        cur = None
        for r in g.itertuples():
            if cur is not None and r.start_s - cur["end_s"] < gap:
                cur["end_s"] = max(cur["end_s"], r.end_s)
                cur["severity"] = max(cur["severity"], r.severity)
            else:
                if cur is not None:
                    out.append(cur)
                cur = dict(epoch_id=e, start_s=r.start_s, end_s=r.end_s, severity=r.severity)
        out.append(cur)
    return pd.DataFrame(out)


def main() -> None:
    rr, st, fr, vi = load("raw_runs"), load("raw_steps"), load("frame_runs"), load("visits")
    parts = []

    g = rr[(rr.kind == "rejected") & (rr.duration_s >= GAP_MIN_S)]
    parts.append(g.assign(signature="interpolated_gap", severity=g.duration_s, severity_unit="s",
                          detail=[f"displacement {d:.1f} cm; too_sep {s:.2f}" for d, s in
                                  zip(g.displacement_cm, g.frac_too_sep)]))

    g = g[(g.duration_s >= 2.0) & (g.displacement_cm >= 10.0)]
    parts.append(g.assign(signature="interpolated_gap_long", severity=g.duration_s, severity_unit="s",
                          detail=[f"displacement {d:.1f} cm" for d in g.displacement_cm]))

    g = vi[vi.in_frame & (vi.head_dist_at_poke > POKE_FAR_CM)].copy()
    # end: the first time the head comes within 10 cm after the poke (far_end_s), at most 60 s after
    end = np.minimum(np.where(g.far_end_s > g.arrival_time, g.far_end_s, g.arrival_time + PAD_S),
                     g.arrival_time + 5.0)
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.arrival_time - 2.0, end_s=end,
                                   signature="first_poke_far", severity=g.head_dist_at_poke, severity_unit="cm",
                                   detail=[f"visit {v} port {p}" for v, p in zip(g.visit, g.port)])))

    g = st[(st.kind == "step") & (st.step_cm > STEP_CM)]
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.t_s - PAD_S, end_s=g.t_s + PAD_S,
                                   signature="raw_step", severity=g.step_cm, severity_unit="cm", detail="")))

    g = fr[(fr.kind == "fast") & (fr.max_value > FAST_CMS)]
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.start_s - PAD_S, end_s=g.end_s + PAD_S,
                                   signature="fast", severity=g.max_value, severity_unit="cm/s", detail="")))

    g = fr[(fr.kind == "off_track") & (fr.max_value > OFF_TRACK_CM)]
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.start_s, end_s=g.end_s,
                                   signature="off_track", severity=g.max_value, severity_unit="cm", detail="")))

    g = merge_close(fr[fr.kind == "source_mismatch"].assign(severity=lambda d: d.max_value), GAP_MIN_S)
    parts.append(g.assign(signature="source_mismatch", severity_unit="cm", detail=""))

    g = rr[(rr.kind == "frozen") & (rr.duration_s >= FROZEN_MIN_S) & (rr.frac_rejected < 0.5)]
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.start_s, end_s=g.end_s,
                                   signature="frozen_accepted", severity=g.duration_s, severity_unit="s",
                                   detail=[f"release step {x:.1f} cm" for x in g.release_step_cm])))

    g = rr[(rr.kind == "ts_gap") & (rr.duration_s >= GAP_MIN_S)]
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.start_s, end_s=g.end_s,
                                   signature="camera_gap", severity=g.duration_s, severity_unit="s", detail="")))

    bo = load("bouts")
    g = bo[~bo.is_first_poke & (bo.head_dist_min > LATER_POKE_FAR_CM)]
    g = merge_close(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.start_time - 1.0, end_s=g.end_time + 1.0,
                                      severity=g.head_dist_min)), GAP_MIN_S)
    parts.append(g.assign(signature="later_poke_far", severity_unit="cm", detail=""))

    g = st[st.kind == "flip"]
    parts.append(pd.DataFrame(dict(epoch_id=g.epoch_id, start_s=g.t_s - 0.1, end_s=g.t_s + 0.1,
                                   signature="led_flip", severity=g.flip_deg, severity_unit="deg", detail="")))

    cols = ["epoch_id", "signature", "start_s", "end_s", "severity", "severity_unit", "detail"]
    iv = pd.concat([p[cols] for p in parts], ignore_index=True)
    iv["duration_s"] = iv.end_s - iv.start_s
    ck = pd.concat([pd.read_json(f, typ="series").to_frame().T for f in glob.glob(str(PER_EPOCH / "*_check.json"))])
    mismatch = set(ck.epoch_id[ck.resid_median_cm.astype(float) > 0.01])
    assert len(mismatch) == 17, len(mismatch)
    iv["in_source_mismatch_epoch"] = iv.epoch_id.isin(mismatch)
    iv["raw_based"] = iv.signature.isin(["interpolated_gap", "interpolated_gap_long", "raw_step", "frozen_accepted",
                                         "camera_gap", "led_flip", "source_mismatch"])
    c = cohort().set_index("epoch_id")
    iv = iv.join(c[["animal", "date", "epoch"]], on="epoch_id")
    assert iv.animal.notna().all()
    iv = iv.sort_values(["epoch_id", "start_s"]).reset_index(drop=True)
    iv.to_parquet(TABLES / "intervals.parquet")
    iv.to_csv(TABLES / "intervals.csv", index=False, float_format="%.3f")
    print(iv.groupby("signature").agg(n=("epoch_id", "size"), seconds=("duration_s", "sum"),
                                      epochs=("epoch_id", "nunique")).round(1))


if __name__ == "__main__":
    main()
