"""Real-poke geometry and the turned-around rule (diagnostic, read-only).

Reads per_epoch/*_bouts.parquet and *_samples.parquet (bout_geometry.py).

Port point: for each (epoch, port), the median head position over the epoch's
reference bouts (the first bout of each rewarded visit; if fewer than 5, the first
bout of every visit), so a misplaced well node or a camera shift does not move the
reference. ``dist_port`` is the head's distance from that point; ``angle`` is the head
direction relative to the leaf arm's junction->well direction (0 = pointing into the
port, 180 deg = pointing back along the arm).

Writes tables/bouts_all.parquet (every bout with its geometry and flag),
tables/samples_all.parquet, tables/port_points.csv, tables/reference_quantiles.csv,
and the distribution plots plots/G*_*.png.
"""

from __future__ import annotations

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T, P = HERE / "tables", HERE / "plots"
T.mkdir(exist_ok=True)
P.mkdir(exist_ok=True)

# The rule (thresholds justified in REPORT.md from plots G1-G3)
DIST_THR = 12.0  # cm from the port point
ANGLE_THR = 90.0  # deg away from "into the port"


def load():
    b = pd.concat([pd.read_parquet(p).rename_axis("bout_idx").reset_index()
                   for p in sorted(glob.glob(str(HERE / "per_epoch/*_bouts.parquet")))],
                  ignore_index=True)
    s = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(HERE / "per_epoch/*_samples.parquet")))],
                  ignore_index=True)
    b["animal"] = b.epoch_id.str.extract(r"^([a-z]+(?:16)?)")[0]
    b["dur"] = b.end_time - b.start_time
    return b, s


def port_points(b):
    rows = []
    for (e, w), g in b.groupby(["epoch_id", "port"]):
        ref = g[(g.bout_in_visit == 0) & g.is_reward]
        src = "first_bout_rewarded"
        if len(ref) < 5:
            ref, src = g[g.bout_in_visit == 0], "first_bout_any"
        if len(ref) < 3:
            rows.append(dict(epoch_id=e, port=w, px=g.well_x.iloc[0], py=g.well_y.iloc[0], n_ref=len(ref),
                             source="well_node"))
            continue
        rows.append(dict(epoch_id=e, port=w, px=ref.head_x_median.median(), py=ref.head_y_median.median(),
                         n_ref=len(ref), source=src))
    pp = pd.DataFrame(rows)
    pp = pp.merge(b.groupby(["epoch_id", "port"])[["well_x", "well_y"]].first().reset_index())
    pp["node_offset_cm"] = np.hypot(pp.px - pp.well_x, pp.py - pp.well_y)
    return pp


def main():
    b, s = load()
    pp = port_points(b)
    pp.to_csv(T / "port_points.csv", index=False)
    b = b.merge(pp[["epoch_id", "port", "px", "py"]], on=["epoch_id", "port"], how="left")
    b["dist_port_median"] = np.hypot(b.head_x_median - b.px, b.head_y_median - b.py)
    b["abs_angle_deg"] = np.degrees(np.abs(b.angle_mean))
    b["is_ref"] = (b.bout_in_visit == 0) & b.is_reward
    b["ta_candidate"] = (b.dist_port_median > DIST_THR) & (b.abs_angle_deg > ANGLE_THR)
    b["far_not_reversed"] = (b.dist_port_median > DIST_THR) & ~b.ta_candidate
    # per-sample geometry
    key = b[["epoch_id", "bout_idx", "port", "px", "py", "animal", "ta_candidate", "is_ref"]]
    s = s.merge(key, on=["epoch_id", "bout_idx"], how="left", validate="many_to_one")
    s["dist_port"] = np.hypot(s.x - s.px, s.y - s.py)
    s["abs_angle_deg"] = np.degrees(np.abs(s.angle))
    b.to_parquet(T / "bouts_all.parquet")
    s.to_parquet(T / "samples_all.parquet")

    qs = [0.5, 0.9, 0.99, 0.999, 1.0]
    ref = b[b.is_ref]
    rq = pd.concat({"dist_port_cm": ref.groupby("animal").dist_port_median.quantile(qs).unstack(),
                    "dist_node_cm": ref.groupby("animal").dist_median.quantile(qs).unstack(),
                    "abs_angle_deg": ref.groupby("animal").abs_angle_deg.quantile(qs).unstack()}, axis=1)
    rq["n_ref_bouts"] = ref.groupby("animal").size()
    rq.round(1).to_csv(T / "reference_quantiles.csv")
    print(rq.round(1).to_string())

    animals = sorted(b.animal.unique())
    # G1: distance histograms (log counts), reference vs all bouts, per animal
    fig, ax = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True)
    bins = np.arange(0, 80.5, 1)
    for j, a in enumerate(animals):
        g = b[b.animal == a]
        for i, (col, lab) in enumerate([("dist_port_median", "from port point"), ("dist_median", "from well node")]):
            ax[i, j].hist(g[col], bins, color="0.6", label="all bouts")
            ax[i, j].hist(g[g.is_ref][col], bins, color="C0", alpha=0.8, label="first bout, rewarded")
            ax[i, j].hist(g[g.ta_candidate][col], bins, histtype="step", color="C3", lw=1.5, label="geometric candidate")
            ax[i, j].set_yscale("log")
            ax[i, j].axvline(DIST_THR, color="k", lw=0.8, ls="--")
            ax[i, j].set_title(f"{a}: head {lab}")
            ax[i, j].set_xlabel("bout median head distance (cm)")
    ax[0, 0].legend(fontsize=7)
    ax[0, 0].set_ylabel("bouts")
    ax[1, 0].set_ylabel("bouts")
    fig.tight_layout()
    fig.savefig(P / "G1_distance_hist.png", dpi=110)
    plt.close(fig)

    # G2: distance vs head angle, every bout, per animal
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
    for j, a in enumerate(animals):
        g = b[b.animal == a]
        h = ax[j].hist2d(g.dist_port_median.clip(upper=79), g.abs_angle_deg, bins=[np.arange(0, 80, 1), np.arange(0, 181, 5)],
                         cmap="viridis", norm=matplotlib.colors.LogNorm())
        ax[j].axvline(DIST_THR, color="w", lw=0.8, ls="--")
        ax[j].axhline(ANGLE_THR, color="w", lw=0.8, ls="--")
        ax[j].set_title(f"{a}: {len(g)} bouts, {int(g.ta_candidate.sum())} candidates")
        ax[j].set_xlabel("head distance from port point (cm), bout median")
    ax[0].set_ylabel("|head direction - into port| (deg), bout circular mean")
    fig.colorbar(h[3], ax=ax[-1], label="bouts")
    fig.tight_layout()
    fig.savefig(P / "G2_distance_vs_angle.png", dpi=110)
    plt.close(fig)

    # G3: per-sample (20 ms) distance vs angle, beam-broken time, per animal
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
    for j, a in enumerate(animals):
        g = s[s.animal == a]
        h = ax[j].hist2d(g.dist_port.clip(upper=79), g.abs_angle_deg, bins=[np.arange(0, 80, 1), np.arange(0, 181, 5)],
                         cmap="magma", norm=matplotlib.colors.LogNorm())
        ax[j].axvline(DIST_THR, color="w", lw=0.8, ls="--")
        ax[j].axhline(ANGLE_THR, color="w", lw=0.8, ls="--")
        ax[j].set_title(f"{a}: beam-broken samples (20 ms)")
        ax[j].set_xlabel("head distance from port point (cm)")
    ax[0].set_ylabel("|head direction - into port| (deg)")
    fig.colorbar(h[3], ax=ax[-1], label="samples")
    fig.tight_layout()
    fig.savefig(P / "G3_samples_distance_vs_angle.png", dpi=110)
    plt.close(fig)

    # G4: per well distance histogram (reference bouts vs all), pooled over animals
    fig, ax = plt.subplots(5, 6, figsize=(18, 11), sharex=True)
    for i, a in enumerate(animals):
        for w in range(6):
            g = b[(b.animal == a) & (b.port == w)]
            ax[i, w].hist(g.dist_port_median, bins, color="0.6")
            ax[i, w].hist(g[g.is_ref].dist_port_median, bins, color="C0", alpha=0.8)
            ax[i, w].set_yscale("log")
            ax[i, w].axvline(DIST_THR, color="k", lw=0.8, ls="--")
            ax[i, w].set_title(f"{a} well {w}", fontsize=8)
    fig.supxlabel("bout median head distance from port point (cm)")
    fig.tight_layout()
    fig.savefig(P / "G4_distance_per_well.png", dpi=100)
    plt.close(fig)

    print("node offset (cm) of port points:", pp.node_offset_cm.describe().round(1).to_dict())
    print(pp.sort_values("node_offset_cm").tail(8).to_string())
    print("flagged bouts", int(b.ta_candidate.sum()), "far but not reversed", int(b.far_not_reversed.sum()))


if __name__ == "__main__":
    main()
