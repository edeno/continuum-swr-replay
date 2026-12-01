#!/usr/bin/env python
"""The figures of the rate series' validation (SIMULATION numbers), drawn from
the tables ``measures.py`` writes, and from nothing else.

1. ``false_positives.png``: nothing planted; for each model and term, the
   share of readings whose band (a curve: the simultaneous band anywhere)
   or 95 % interval (a value) excludes zero, with its Wilson interval and the
   nominal 5 %.
2. ``bias_coverage.png``: each planted effect alone (the model that adds it,
   and the model with every term) and all effects planted (the model with
   every term): the bias and the share of readings whose band holds the
   whole true curve (or whose interval holds the value).
3. ``detection.png``: the same readings: the share whose band or interval
   excludes zero when the effect is planted (power at the planted size).
4. ``history_curves.png``: nothing planted; for each kind and past event's
   kind, the mean estimate of the history curve against the truth along the
   lag, the pointwise coverage, and the share of whole-curve (simultaneous)
   coverage in the title.
5. ``event_rule.png``: the estimate with the event rule on less off on the
   same draws: ``rew`` per model and kind, and the history curves along the
   lag.
6. ``kind_model.png``: every effect planted for SWR only: the model of an
   event's kind (SWR or not) and the difference between the kinds' values
   over the animals: bias, coverage and detection per term.

Every panel names its counts (data sets, units). Usage::

    python plot_measures.py --tables <measures out> --out <folder> [--fit-by animal]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

#: What each model adds, in plain words.
MODEL_LABELS = {
    "B6": "base (visit clocks, reward, event history)",
    "Q-history": "adds reward history",
    "Q-value": "adds value",
    "Q-surprise": "adds value and reward x value",
    "Q-drift": "adds drift over the session",
    "Q-uncertainty": "adds uncertainty",
    "Q-uncertainty-drift": "adds drift and uncertainty",
    "Q-rule-change": "adds trials since the rule changed",
    "Q-patch-switch": "adds visits since the patch switch",
    "joint": "adds every question term",
}
#: Each term's reading and plain name.
TERMS = {
    ("values", "rew"): "reward (log ratio)",
    ("values", "reward_belief_mean_chosen_arm_preoutcome"): "value (per unit)",
    (
        "values",
        "reward_belief_variance_chosen_arm_preoutcome",
    ): "uncertainty (per unit)",
    ("values", "reward_this_visit_x_value_centered"): "reward x value (per unit)",
    ("values", "rule_change_curve_applies"): "level after rule change",
    ("values", "patch_switch_curve_applies"): "level after patch switch",
    ("lag_curves", ""): "reward-history curve",
    ("drift_curves", ""): "drift curve",
    ("count_effect_curves_trials_since_block_change", ""): "rule-change curve",
    ("count_effect_curves_visits_since_patch_entry", ""): "patch-switch curve",
    ("reward_effect_curves", ""): "reward-effect curve",
    ("history_curves", ""): "event-history curve",
}
#: Each planted effect: its scenario, the models that add it, its readings.
EFFECTS = {
    "reward history": ("alone_reward_history", ["Q-history"], [("lag_curves", "")]),
    "value": (
        "alone_value",
        ["Q-value"],
        [("values", "reward_belief_mean_chosen_arm_preoutcome")],
    ),
    "reward x value": (
        "alone_surprise",
        ["Q-surprise"],
        [("values", "reward_this_visit_x_value_centered")],
    ),
    "drift": ("alone_drift", ["Q-drift"], [("drift_curves", "")]),
    "uncertainty": (
        "alone_uncertainty",
        ["Q-uncertainty", "Q-uncertainty-drift"],
        [("values", "reward_belief_variance_chosen_arm_preoutcome")],
    ),
    "rule change": (
        "alone_rule_change",
        ["Q-rule-change"],
        [("count_effect_curves_trials_since_block_change", "")],
    ),
    "patch switch": (
        "alone_patch_switch",
        ["Q-patch-switch"],
        [("count_effect_curves_visits_since_patch_entry", "")],
    ),
}
KIND_MODEL = "SWR given an event"


def _read(tables: Path, scenario: str, name: str) -> pd.DataFrame:
    path = tables / scenario / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    out = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for column in ("name", "past_kind"):
        if column in out:
            out[column] = out[column].fillna("")
    return out


def _term(row) -> str:
    return TERMS.get((row["reading"], row["name"]), f"{row['reading']} {row['name']}")


def _share(ax, y, share, low, high, color, label=None, marker="o"):
    """One share with its interval at height ``y`` (nothing when NaN)."""
    if not np.isfinite(share):
        return
    err = [[max(share - low, 0.0)], [max(high - share, 0.0)]]
    ax.errorbar([share], [y], xerr=err, fmt=marker, color=color, ms=4, label=label)


def false_positives(tables: Path, out: Path, fit_by: str) -> None:
    table = _read(tables, "nothing_planted", "exclusion")
    if table.empty:
        return
    table = table[table["fit_by"] == fit_by]
    kinds = list(dict.fromkeys(table["kind"]))
    fig, axes = plt.subplots(
        1,
        len(kinds),
        figsize=(6 * len(kinds), 0.28 * len(table) / len(kinds) + 2),
        squeeze=False,
        sharey=True,
    )
    labels = sorted(
        {
            (MODEL_LABELS.get(r.model, r.model), _term(r._asdict()))
            for r in table.itertuples()
        }
    )
    index = {lab: i for i, lab in enumerate(labels)}
    for ax, kind in zip(axes[0], kinds, strict=True):
        part = table[table["kind"] == kind]
        for row in part.itertuples():
            y = index[(MODEL_LABELS.get(row.model, row.model), _term(row._asdict()))]
            _share(
                ax,
                y,
                row.share_excl_sim,
                row.share_excl_sim_low,
                row.share_excl_sim_high,
                "tab:red",
            )
        ax.axvline(0.05, color="gray", ls="--", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of readings excluding zero (Wilson 95 %)")
        n = part["n"].max()
        ax.set_title(
            f"{kind}: n = {n} readings (data sets x units of {fit_by}) per row",
            fontsize=8,
        )
    axes[0][0].set_yticks(range(len(labels)))
    axes[0][0].set_yticklabels([f"{m}: {t}" for m, t in labels], fontsize=6)
    fig.suptitle(
        "Nothing planted: how often a band or interval excludes zero "
        "(nominal 5 %, dashed; SIMULATION)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"false_positives__{fit_by}.png", dpi=150)
    plt.close(fig)


def _planted_rows(tables: Path, fit_by: str) -> pd.DataFrame:
    rows = []
    for effect, (scenario, models, readings) in EFFECTS.items():
        for source, model_list in (
            (scenario, [*models, "joint"]),
            ("all_planted", ["joint"]),
        ):
            rec = _read(tables, source, "recovery")
            if rec.empty:
                continue
            for reading, name in readings:
                part = rec[
                    (rec["fit_by"] == fit_by)
                    & rec["model"].isin(model_list)
                    & (rec["reading"] == reading)
                    & (rec["name"] == name)
                    & rec["kind"].isin(["SWR", "No SWR"])
                ]
                rows.append(part.assign(effect=effect, source=source))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def bias_coverage_detection(tables: Path, out: Path, fit_by: str) -> None:
    rows = _planted_rows(tables, fit_by)
    if rows.empty:
        return
    rows["label"] = [
        f"{r.effect} | {'alone' if r.source.startswith('alone') else 'all planted'} | "
        f"{MODEL_LABELS.get(r.model, r.model)} | {r.kind} (n={r.n})"
        for r in rows.itertuples()
    ]
    rows = rows.reset_index(drop=True)
    height = 0.25 * len(rows) + 2
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, height), sharey=True)
    y = np.arange(len(rows))
    a.plot(rows["bias"], y, "o", ms=4, color="tab:blue")
    a.axvline(0, color="gray", lw=0.8)
    a.set_xlabel(
        "bias (estimate less truth; log rate ratio, or per unit of the covariate)"
    )
    for row, yy in zip(rows.itertuples(), y, strict=True):
        _share(
            b,
            yy,
            row.coverage_whole,
            row.coverage_whole_low,
            row.coverage_whole_high,
            "tab:green",
        )
    b.axvline(0.95, color="gray", ls="--", lw=0.8)
    b.set_xlim(0, 1)
    b.set_xlabel("share of readings whose band holds the whole truth (Wilson 95 %)")
    a.set_yticks(y)
    a.set_yticklabels(rows["label"], fontsize=6)
    fig.suptitle(
        f"Planted effects, unit {fit_by}: bias and coverage (n = data sets x units; SIMULATION)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"bias_coverage__{fit_by}.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, height))
    for row, yy in zip(rows.itertuples(), y, strict=True):
        _share(
            ax, yy, row.detection, row.detection_low, row.detection_high, "tab:purple"
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "share of readings whose band or interval excludes zero (power; Wilson 95 %)"
    )
    ax.set_yticks(y)
    ax.set_yticklabels(rows["label"], fontsize=6)
    ax.set_title(
        f"Planted effects (rate ratio 1.25), unit {fit_by}: detection (SIMULATION)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"detection__{fit_by}.png", dpi=150)
    plt.close(fig)


def history_curves(tables: Path, out: Path, fit_by: str, model: str = "joint") -> None:
    axis = _read(tables, "nothing_planted", "along_axis")
    rec = _read(tables, "nothing_planted", "recovery")
    if axis.empty:
        return
    axis = axis[
        (axis["reading"] == "history_curves")
        & (axis["fit_by"] == fit_by)
        & (axis["model"] == model)
    ]
    panels = list(axis.groupby(["kind", "past_kind"]))
    fig, axes = plt.subplots(
        2, len(panels), figsize=(3.6 * len(panels), 5.5), squeeze=False, sharex=True
    )
    for col, ((kind, past), part) in enumerate(panels):
        part = part.sort_values("point")
        ax, cov = axes[0][col], axes[1][col]
        ax.plot(part["point"], part["truth"], color="black", label="truth")
        ax.plot(
            part["point"], part["estimate"], color="tab:blue", label="mean estimate"
        )
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xscale("log")
        r = rec[
            (rec["reading"] == "history_curves")
            & (rec["fit_by"] == fit_by)
            & (rec["model"] == model)
            & (rec["kind"] == kind)
            & (rec["past_kind"] == past)
        ]
        whole = (
            f"{r['coverage_whole'].iloc[0]:.2f} of {int(r['n'].iloc[0])}"
            if len(r)
            else "n/a"
        )
        ax.set_title(f"{kind}, past {past}\nwhole-curve coverage {whole}", fontsize=8)
        ax.set_ylabel("log rate ratio of one past event")
        cov.plot(part["point"], part["coverage_pointwise"], color="tab:green")
        cov.axhline(0.95, color="gray", ls="--", lw=0.8)
        cov.set_ylim(0, 1.05)
        cov.set_xlabel("lag from the past event's end (s)")
        cov.set_ylabel("pointwise coverage")
        cov.set_title(f"n = {int(part['n'].max())} readings per point", fontsize=7)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(
        f"Event history, nothing planted, model: {MODEL_LABELS[model]}, unit {fit_by} (SIMULATION)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"history_curves__{fit_by}.png", dpi=150)
    plt.close(fig)


def event_rule(tables: Path, out: Path, fit_by: str) -> None:
    path = tables / "event_rule_paired.csv"
    if not path.exists() or path.stat().st_size < 10:
        return
    paired = pd.read_csv(path, keep_default_na=False, na_values=[""])
    paired = paired[paired["fit_by"] == fit_by]
    rew = paired[paired["reading"] == "values"]
    hist = paired[paired["reading"] == "history_curves"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    for i, row in enumerate(rew.itertuples()):
        a.errorbar(
            [row.mean_on_minus_off],
            [i],
            xerr=[[np.nan_to_num(row.sd_over_data_sets)]] * 2,
            fmt="o",
            color="tab:orange",
        )
    a.set_yticks(range(len(rew)))
    a.set_yticklabels(
        [
            f"{MODEL_LABELS.get(r.model, r.model)} | {r.kind} (data sets {r.n_data_sets}, units {r.n_units})"
            for r in rew.itertuples()
        ],
        fontsize=6,
    )
    a.axvline(0, color="gray", lw=0.8)
    a.set_xlabel("reward log ratio: rule on less off (mean +/- SD over data sets)")
    for (model, kind, past), part in hist.groupby(["model", "kind", "past_kind"]):
        part = part.sort_values("point")
        b.plot(
            part["point"],
            part["mean_on_minus_off"],
            label=f"{model} {kind} past {past}",
        )
    b.set_xscale("log")
    b.axhline(0, color="gray", lw=0.5)
    b.set_xlabel("lag from the past event's end (s)")
    b.set_ylabel("history curve: rule on less off")
    b.legend(fontsize=5)
    fig.suptitle(
        f"The event rule's effect on the same draws, nothing planted, unit {fit_by} (SIMULATION)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"event_rule__{fit_by}.png", dpi=150)
    plt.close(fig)


def kind_model(tables: Path, out: Path, fit_by: str) -> None:
    rec = _read(tables, "kind_difference", "recovery")
    over = _read(tables, "kind_difference", "over_animals_recovery")
    if rec.empty:
        return
    rows = rec[(rec["kind"] == KIND_MODEL) & (rec["fit_by"] == fit_by)].copy()
    rows["label"] = [
        f"kind model: {_term(r._asdict())} | {r.past_kind} (n={r.n})"
        for r in rows.itertuples()
    ]
    if not over.empty and "kind" in over:
        diff = over[
            (over["kind"] == "SWR minus No SWR") & (over["fit_by"] == fit_by)
        ].copy()
        diff["label"] = [
            f"SWR minus No SWR over animals: {_term(r._asdict())} (n={r.n} data sets)"
            for r in diff.itertuples()
        ]
        diff = diff.rename(
            columns={
                "coverage": "coverage_whole",
                "coverage_low": "coverage_whole_low",
                "coverage_high": "coverage_whole_high",
            }
        )
        rows = pd.concat([rows, diff], ignore_index=True)
    rows = rows.reset_index(drop=True)
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.3 * len(rows) + 2), sharey=True)
    axes[0].plot(rows["bias"], y, "o", ms=4)
    axes[0].axvline(0, color="gray", lw=0.8)
    axes[0].set_xlabel("bias (log odds of SWR, or log rate ratio)")
    for row, yy in zip(rows.itertuples(), y, strict=True):
        _share(
            axes[1],
            yy,
            row.coverage_whole,
            row.coverage_whole_low,
            row.coverage_whole_high,
            "tab:green",
        )
        if not np.isnan(row.detection):
            _share(
                axes[2],
                yy,
                row.detection,
                row.detection_low,
                row.detection_high,
                "tab:purple",
            )
    axes[1].set_xlabel("coverage (Wilson 95 %)")
    axes[2].set_xlabel("detection (Wilson 95 %)")
    for ax in axes[1:]:
        ax.set_xlim(0, 1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(rows["label"], fontsize=6)
    fig.suptitle(
        f"Every effect planted for SWR only: the kind model and the kinds' difference, unit {fit_by} (SIMULATION)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"kind_model__{fit_by}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-by", nargs="+", default=["animal", "day"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fit_by in args.fit_by:
        for draw in (
            false_positives,
            bias_coverage_detection,
            history_curves,
            event_rule,
            kind_model,
        ):
            draw(args.tables, args.out, fit_by)
    print(sorted(p.name for p in args.out.glob("*.png")))


if __name__ == "__main__":
    main()
