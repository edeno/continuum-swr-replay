"""The state-evidence run's diagnostic figures, drawn into its output folder.

Bouts against matched windows (:func:`figure_bouts`), calibration curves
(:func:`figure_calibration`) and coordinated silence (:func:`figure_silence`),
from the pooled tables of ``state_evidence.summarize_state_evidence``;
``scripts/event_evidence/run_state_evidence.py`` saves them beside its summary
CSVs (:func:`draw_summary_figures`, the three into its output folder). They are
not paper figures.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    ENCODING_LABELS,
    MIN_BIN_WINDOWS,
    PROBABILITY_BIN_LABELS,
    bout_animal_summaries,
    paired_bouts,
)

OKABE_ITO = {
    "bout": "#0072B2",
    "baseline": "#999999",
    "runcv": "#009E73",
    "run": "#000000",
    "can": "#D55E00",
}
BOUT_FIGURE = [
    ("Local", "runcv_loc_mark", "Local\nanimal vs mismatched position"),
    ("Non-Local Continuous", "runcv_nl_anim_mark", "NL-Continuous\nMAP_S vs animal"),
    (
        "Non-Local Continuous",
        "runcv_nl_null_mark",
        "NL-Continuous\nMAP_S vs mismatched MAP",
    ),
    ("Non-Local Fragmented", "runcv_nl_anim_mark", "NL-Fragmented\nMAP_S vs animal"),
    (
        "Non-Local Fragmented",
        "runcv_nl_null_mark",
        "NL-Fragmented\nMAP_S vs mismatched MAP",
    ),
    ("No-Spike", "runcv_ns_logratio", "No-Spike\nsilence vs local coding"),
]
CALIBRATION_FIGURE = [
    ("Local", "runcv_loc_mark", "Local\nanimal vs mismatched"),
    ("Local", "runcv_loc_vs_Sremote_mark", "Local\nanimal vs S's best remote bin"),
    ("Non-Local Continuous", "runcv_nl_anim_mark", "NL-Continuous\nMAP_S vs animal"),
    (
        "Non-Local Continuous",
        "runcv_nl_null_mark",
        "NL-Continuous\nMAP_S vs mismatched",
    ),
    ("Non-Local Fragmented", "runcv_nl_anim_mark", "NL-Fragmented\nMAP_S vs animal"),
    (
        "Non-Local Fragmented",
        "runcv_nl_null_mark",
        "NL-Fragmented\nMAP_S vs mismatched",
    ),
    ("No-Spike", "runcv_ns_logratio", "No-Spike\nsilence vs local coding"),
    ("No-Spike", "runcv_ns_silent_frac", "No-Spike\nheld-out half silent"),
]
BIN_CENTERS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])


def figure_bouts(windows: pd.DataFrame, bouts: pd.DataFrame, path: Path) -> None:
    """Each state's primary evidence in its confident bouts, animal by animal.

    Per state x regime, two columns: the bouts' values and their paired
    differences from their matched windows. A dot is one animal's summary
    (the median of its epochs' medians for a log-likelihood ratio, the mean of
    its epochs' means for a count, share or distance:
    ``state_evidence.summary.animal_step``); the diamond is the
    mean over animals with its 95 % interval, hollow with no bar when there
    is none; the faint bars are the windows' 5-95 % and 25-75 % ranges.

    Parameters
    ----------
    windows : pd.DataFrame
        The per-window table.
    bouts : pd.DataFrame
        :func:`bout_statistics` of it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paired = paired_bouts(windows)
    metrics: dict[str, list[str]] = {}
    for state, metric, _ in BOUT_FIGURE:
        metrics.setdefault(state, []).append(metric)
    animals = bout_animal_summaries(windows, metrics=metrics)
    fig, axes = plt.subplots(
        2, len(BOUT_FIGURE), figsize=(2.4 * len(BOUT_FIGURE), 6.2), layout="constrained"
    )
    for i, regime in enumerate(("immobile", "running")):
        for j, (state, metric, title) in enumerate(BOUT_FIGURE):
            ax = axes[i, j]
            cell = paired[(paired.state == state) & (paired.regime == regime)]
            value = cell[metric].to_numpy(dtype=float)
            for x, values in ((0, value), (1, value - cell[f"{metric}_base"])):
                finite = np.asarray(values, dtype=float)
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    q05, q25, q75, q95 = np.percentile(finite, [5, 25, 75, 95])
                    ax.vlines(x, q05, q95, color="0.88", lw=1.5, zorder=0)
                    ax.vlines(x, q25, q75, color="0.78", lw=7, zorder=0)
            mine = animals[
                (animals.state == state)
                & (animals.regime == regime)
                & (animals.metric == metric)
            ]
            for x, column in ((0, "value"), (1, "diff")):
                ax.scatter(np.full(len(mine), x - 0.15), mine[column], s=12,
                           color="k", zorder=2)  # fmt: skip
            row = bouts[
                (bouts.state == state)
                & (bouts.regime == regime)
                & (bouts.metric == metric)
            ]
            if len(row) and row.n.iloc[0] > 0:
                r = row.iloc[0]
                _plot_estimates(
                    ax, np.array([0.15, 1.15]),
                    np.array([r.animal_estimate, r.diff_animal_estimate], float),
                    np.array([r.animal_ci_lo, r.diff_animal_ci_lo], float),
                    np.array([r.animal_ci_hi, r.diff_animal_ci_hi], float),
                    color=OKABE_ITO["bout"], line=False, marker="D", ms=5,
                )  # fmt: skip
            ax.axhline(0, color="k", lw=0.6, ls="--")
            if state == "No-Spike":
                ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xticks([0, 1], ["bouts", "bout -\nmatched"], fontsize=7)
            ax.set_xlim(-0.6, 1.6)
            ax.tick_params(labelsize=7)
            ax.set_title(
                (f"{title}\n" if i == 0 else "")
                + f"{len(mine)} animals, {len(cell)} bouts",
                fontsize=7,
            )
            if j == 0:
                ax.set_ylabel(f"{regime}\nheld-out evidence (nats)", fontsize=8)
    fig.suptitle(
        "Held-out spike evidence in confident bouts (P > 0.8), against matched "
        "random windows (same regime, same length)\nTime-held-out running-only "
        "encoding, spike-mark part; dot = an animal, diamond = mean over animals "
        "with its 95 % interval; gray = the windows' 5-95 % and 25-75 %",
        fontsize=9,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _error_bars(
    estimate: NDArray, lo: NDArray, hi: NDArray
) -> tuple[NDArray[np.bool_], list[NDArray]]:
    """Which points have an interval, and the bar lengths of those that do.

    A point whose interval is NaN gets no bar, rather than a zero-length one
    that would read as certainty.
    """
    has = np.isfinite(lo) & np.isfinite(hi)
    return has, [(estimate - lo)[has], (hi - estimate)[has]]


def _plot_estimates(
    ax: Any,
    x: NDArray,
    estimate: NDArray,
    lo: NDArray,
    hi: NDArray,
    *,
    color: str,
    label: str | None = None,
    line: bool = True,
    marker: str = "o",
    ms: float = 3.0,
) -> None:
    """Estimates with their intervals; one without an interval is hollow, with no bar."""
    if line:
        ax.plot(x, estimate, color=color, lw=1.2)
    has, yerr = _error_bars(estimate, lo, hi)
    ax.errorbar(
        x[has], estimate[has], yerr=yerr, color=color, ls="none", marker=marker,
        ms=ms, capsize=2, label=label, zorder=3,
    )  # fmt: skip
    ax.plot(x[~has], estimate[~has], ls="none", marker=marker, ms=ms, mfc="none",
            mec=color, zorder=3)  # fmt: skip


def figure_calibration(bins: pd.DataFrame, path: Path) -> None:
    """Epoch-level evidence by the state's probability, with 95 % intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(CALIBRATION_FIGURE)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.8), layout="constrained")
    for i, regime in enumerate(("immobile", "running")):
        for j, (state, metric, title) in enumerate(CALIBRATION_FIGURE):
            ax = axes[i, j]
            curve = (
                bins[
                    (bins.regime == regime)
                    & (bins.state == state)
                    & (bins.metric == metric)
                ]
                .set_index("pbin")
                .reindex(list(PROBABILITY_BIN_LABELS))
            )
            ok = (curve.n >= MIN_BIN_WINDOWS).to_numpy()
            estimate = curve.animal_estimate.to_numpy(dtype=float)[ok]
            lo = curve.animal_ci_lo.to_numpy(dtype=float)[ok]
            hi = curve.animal_ci_hi.to_numpy(dtype=float)[ok]
            _plot_estimates(
                ax, BIN_CENTERS[ok], estimate, lo, hi, color=OKABE_ITO["bout"]
            )
            ax.axhline(0, color="k", lw=0.6, ls="--")
            if metric.endswith("ns_logratio"):
                ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xticks(BIN_CENTERS, PROBABILITY_BIN_LABELS, fontsize=6)
            ax.tick_params(labelsize=7)
            ax.set_xlabel(f"mean P({state})", fontsize=7)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{regime}\nheld-out evidence", fontsize=8)
    fig.suptitle(
        "Calibration: held-out evidence in random 20 ms windows against the state's "
        "mean posterior\nMean over animals of each animal's median epoch bin median "
        "(log-likelihood ratios) or mean epoch bin mean (shares); 95 % "
        "nested-bootstrap interval; "
        f"bins with < {MIN_BIN_WINDOWS} windows omitted",
        fontsize=9,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_silence(silence: pd.DataFrame, path: Path) -> None:
    """P(held-out half silent | selecting half silent) against local coding."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
    for ax, regime in zip(axes, ("immobile", "running"), strict=True):
        by_bin = silence[
            (silence.regime == regime) & (silence.state == "P(No-Spike) bin")
        ]
        by_bin = by_bin.set_index("pbin").reindex(list(PROBABILITY_BIN_LABELS))
        ok = (by_bin.runs_S_silent >= 20).to_numpy()
        y = by_bin.obs_animal_estimate.to_numpy(dtype=float)[ok]
        lo = by_bin.obs_animal_ci_lo.to_numpy(dtype=float)[ok]
        hi = by_bin.obs_animal_ci_hi.to_numpy(dtype=float)[ok]
        _plot_estimates(
            ax, BIN_CENTERS[ok], y, lo, hi, color=OKABE_ITO["bout"],
            label="observed", ms=3.5,
        )  # fmt: skip
        for prefix, label in ENCODING_LABELS.items():
            ax.plot(
                BIN_CENTERS[ok], by_bin[f"pred_{prefix}_animal_estimate"].to_numpy()[ok],
                color=OKABE_ITO[prefix], ls=":", lw=1.2,
                label=f"local coding, {label}",
            )  # fmt: skip
        every = silence[(silence.regime == regime) & (silence.state == "all windows")]
        if len(every):
            ax.axhline(every.obs_animal_estimate.iloc[0], color="k", lw=0.8,
                       ls="--", label="all windows, observed")  # fmt: skip
            ax.axhline(every.obs_C_silent.iloc[0], color="0.5", lw=0.8, ls="-.",
                       label="all windows, P(C silent)")  # fmt: skip
        ax.set_xticks(BIN_CENTERS, by_bin.index, fontsize=7)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("mean P(No-Spike) in the 20 ms window", fontsize=8)
        ax.set_title(regime, fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("P(held-out half C silent | S silent)", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.suptitle(
        "Held-out coordinated silence (random 20 ms windows): mean over animals, "
        "95 % nested-bootstrap interval",
        fontsize=9,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_summary_figures(
    windows: pd.DataFrame, summary: dict[str, pd.DataFrame], output_dir: Path
) -> None:
    """Draw the three figures into ``output_dir``, from the pooled windows and the
    tables of ``summarize_state_evidence``."""
    figure_bouts(windows, summary["bouts"], output_dir / "fig_bouts_vs_matched.png")
    figure_calibration(summary["calibration"], output_dir / "fig_calibration.png")
    figure_silence(summary["silence"], output_dir / "fig_coordinated_silence.png")
