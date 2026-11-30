#!/usr/bin/env python
"""One figure per model of the rate series' validation (SIMULATION numbers).

For each model, scenario and unit of the fit: one panel per term the model
reads and kind. A curve: the planted truth (black), each data set's fitted
curve in each unit (thin), and the mean over the data sets of the
simultaneous band (shaded). A value: each data set's estimate with its 95 %
interval, and the truth (black line). Read from the stored readings and truth
(``measures.py``), no fit.

Usage::

    python plot_measures.py --runs <run folder> [...] --out <folder> [--fit-by animal]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "measures", Path(__file__).with_name("measures.py")
)
measures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measures)


def _panels(part: pd.DataFrame) -> list[tuple]:
    keys = part[["reading", "name", "past_kind", "kind"]].drop_duplicates()
    return sorted(map(tuple, keys.itertuples(index=False)))


def plot_model(part: pd.DataFrame, title: str, path: Path) -> None:
    """One figure: the panels of one model, scenario and unit."""
    panels = _panels(part)
    n_col = 4
    n_row = -(-len(panels) // n_col)
    fig, axes = plt.subplots(
        n_row, n_col, figsize=(3.2 * n_col, 2.6 * n_row), squeeze=False
    )
    for ax, (reading, name, past_kind, kind) in zip(axes.flat, panels, strict=False):
        p = part[
            (part["reading"] == reading)
            & (part["name"] == name)
            & (part["past_kind"] == past_kind)
            & (part["kind"] == kind)
            & (part["why_no_value"] == "")
        ]
        label = f"{reading} {name} {past_kind} {kind}".replace("_curves", "")
        if reading == "values":
            ordered = p.reset_index(drop=True)
            ax.errorbar(
                ordered.index,
                ordered["estimate"],
                yerr=[
                    ordered["estimate"] - ordered["low"],
                    ordered["high"] - ordered["estimate"],
                ],
                fmt="o",
                ms=3,
                color="tab:blue",
            )
            ax.axhline(ordered["truth"].mean(), color="black")
            ax.axhline(0.0, color="grey", lw=0.5, ls=":")
            ax.set_xlabel("data set x unit")
        else:
            for _, curve in p.groupby(["seed", "animal", "session_date"]):
                ax.plot(curve["point"], curve["estimate"], color="tab:blue", lw=0.6)
            mean = p.groupby("point")[["low", "high", "truth"]].mean().reset_index()
            ax.fill_between(
                mean["point"], mean["low"], mean["high"], color="tab:blue", alpha=0.15
            )
            ax.plot(mean["point"], mean["truth"], color="black", lw=1.5)
            ax.axhline(0.0, color="grey", lw=0.5, ls=":")
            if reading in ("reward_effect_curves", "history_curves"):
                ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xlabel(reading.replace("_curves", "") + " axis")
        ax.set_title(label, fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(panels) :]:
        ax.axis("off")
    fig.suptitle(title + " (SIMULATION)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-by", default="animal")
    args = parser.parse_args()
    joined = []
    for run in args.runs:
        truth = pd.concat(
            [pd.read_parquet(p) for p in sorted((run / "truth").glob("*.parquet"))]
        )
        truth = truth[
            [*measures.UNIT, "kind", "reading", "name", "past_kind", "point", "truth"]
        ]
        joined.append(
            measures.with_truth(measures.unit_readings(run), truth).assign(
                **measures.run_record(run)
            )
        )
    joined = pd.concat(joined, ignore_index=True)
    joined = joined[joined["fit_by"] == args.fit_by]
    for (scenario, model), part in joined.groupby(["scenario", "model"]):
        name = f"{model}__{scenario}__{args.fit_by}.png"
        plot_model(part, f"{model}, {scenario}, unit {args.fit_by}", args.out / name)
        print(args.out / name)


if __name__ == "__main__":
    main()
