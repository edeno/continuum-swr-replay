"""Diagnostic figures of one epoch's spike-evidence metrics.

:func:`render_session_figures` draws, from what
``analysis.event_evidence.spike_evidence_epoch.analyze_session`` returns, three
PNGs per epoch: example likelihood heatmaps of each event group, the metrics'
distributions beside the quiet-window baseline, and the ground process
intensity against the events' MAP positions. Not a paper figure:
``scripts/event_evidence/analyze_event_spike_evidence.py --make-figures`` draws
them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    event_likelihood,
)

GROUP_ORDER = ["nonSWR-remote", "nonSWR-close", "SWR-remote", "baseline"]
GROUP_COLORS = {
    "nonSWR-remote": "#0072B2",
    "nonSWR-close": "#E69F00",
    "SWR-remote": "#009E73",
    "baseline": "#999999",
}


def render_session_figures(
    metrics_df: pd.DataFrame, context: dict, output_dir: Path
) -> None:
    """Heatmaps, metric distributions (with baseline) and the GPI-position panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    pos, gpi = context["pos"], context["gpi"]
    t, mape, lin = context["t"], context["mape"], context["lin"]
    events, epoch_id = context["events"], context["epoch_id"]
    order = np.argsort(pos)
    pos_sorted = pos[order]
    groups = [g for g in GROUP_ORDER if g in set(metrics_df["group"])]

    # 1. example likelihood heatmaps (per-timebin normalized)
    ex_groups = [
        g
        for g in ["nonSWR-remote", "nonSWR-close", "SWR-remote"]
        if g in set(events["group"])
    ]
    fig, axes = plt.subplots(
        1, len(ex_groups), figsize=(5.3 * len(ex_groups), 4.2), squeeze=False
    )
    for ax, name in zip(axes[0], ex_groups, strict=True):
        row = events[events.group == name].nlargest(1, "n_bins").iloc[0]
        s, e = int(row.s), int(row.e)
        L, n_spk, n_tet = event_likelihood(
            s,
            e,
            t,
            lin,
            context["spike_times"],
            context["waveform_features"],
            context["encargs"],
        )
        ln = np.exp(L - L.max(1, keepdims=True))
        ln = ln / ln.sum(1, keepdims=True)
        tr = (t[s : e + 1] - t[s]) * 1000
        ax.pcolormesh(tr, pos_sorted, ln[:, order].T, cmap="magma", shading="auto")
        ax.plot(tr, mape[s : e + 1], color="cyan", lw=1.5, label="MAP")
        ax.plot(tr, lin[s : e + 1], color="lime", lw=1.3, label="animal")
        ax.set_title(f"{name}  nspk={n_spk} ntet={n_tet}", fontsize=9)
        ax.set_xlabel("ms")
    axes[0][0].legend(fontsize=8, loc="upper right")
    axes[0][0].set_ylabel("linear position (cm)")
    fig.suptitle(f"{epoch_id}: per-timebin-normalized spike likelihood", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output_dir / f"{epoch_id}_01_likelihood_heatmaps.png", dpi=140)
    plt.close(fig)

    # 2. metric distributions (with baseline)
    rng = np.random.RandomState(1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (metric, lab) in zip(
        axs,
        [("dll_animal", "dLL: MAP vs animal"), ("dll_per_spike", "dLL per spike")],
        strict=True,
    ):
        for i, name in enumerate(groups):
            v = metrics_df.loc[metrics_df.group == name, metric].dropna().to_numpy()
            ax.scatter(
                np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)),
                v,
                s=13,
                alpha=0.6,
                color=GROUP_COLORS[name],
            )
            ax.hlines(np.median(v), i - 0.22, i + 0.22, color="k", lw=2)
        ax.axhline(0, color="r", ls="--", lw=0.8)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, fontsize=7, rotation=15)
        ax.set_title(lab, fontsize=10)
    fig.suptitle(
        f"{epoch_id}: spike-evidence reality metrics (baseline = null)", fontsize=11
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_dir / f"{epoch_id}_02_reality_metrics.png", dpi=140)
    plt.close(fig)

    # 3. GPI position panel
    gpi_peak, gpi_min = pos[np.argmax(gpi)], pos[np.argmin(gpi)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    a1.plot(pos_sorted, gpi[order], color="purple")
    a1.axvline(gpi_peak, color="k", ls="--", label=f"GPI peak {gpi_peak:.0f}")
    a1.axvline(gpi_min, color="gray", ls=":", label=f"GPI min {gpi_min:.0f}")
    a1.set_xlabel("linear position (cm)")
    a1.set_ylabel("ground process intensity")
    a1.legend(fontsize=8)
    a1.set_title("GPI(x)")
    for name in ex_groups:
        v = metrics_df.loc[metrics_df.group == name, "map_mean"].dropna()
        a2.hist(
            v,
            bins=25,
            histtype="step",
            color=GROUP_COLORS[name],
            label=name,
            density=True,
        )
    a2.axvline(gpi_peak, color="k", ls="--")
    a2.axvline(gpi_min, color="gray", ls=":")
    a2.set_xlabel("event MAP position (cm)")
    a2.set_ylabel("density")
    a2.legend(fontsize=8)
    a2.set_title("Do event MAPs pile up at the GPI peak?")
    fig.tight_layout()
    fig.savefig(output_dir / f"{epoch_id}_03_gpi_position.png", dpi=140)
    plt.close(fig)
