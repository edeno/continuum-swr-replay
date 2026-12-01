#!/usr/bin/env python
"""The figures of the rate series' validation (SIMULATION numbers), drawn from
the tables ``measures.py`` writes, and from nothing else. Every missing input
is printed and shown on the figure ("no run yet", "no value"), and listed in
``missing.txt``; a figure whose input is missing is still written, with the
reason.

1. ``nothing_planted__<unit>.png``: nothing planted; per kind, for every
   model and term: the share of readings whose band (a curve: the
   simultaneous band anywhere) or 95 % interval (a value) excludes zero,
   with its Wilson interval and the nominal 5 %; and the bias of every term
   and of the reward in the base model and the model with every term.
2. ``bias_coverage__<unit>.png``: each planted effect alone (the model that
   adds it, and the model with every term) and all effects planted (the
   model with every term): for a value the estimate over the truth (1 =
   exact; the truth and its unit on the row), for a curve the bias in log
   rate ratio; and the share of readings whose band holds the whole truth.
3. ``detection__<unit>.png``: the same rows: the share whose band or
   interval excludes zero when the effect is planted (power at the planted
   size).
4. ``history_curves__<unit>.png``: nothing planted; per kind and past
   event's kind, the mean estimate of the history curve against the truth,
   the pointwise coverage, the whole-curve coverage in the title.
5. ``event_rule__<unit>.png``: the estimate with the event rule on less off
   on the same draws: the reward per model and kind, and the history curves.
6. ``kind_model__<unit>.png``: every effect planted for SWR only: the model
   of an event's kind (SWR or not) and the difference between the kinds'
   values over the animals.
7. ``history_gap.png``: nothing planted, animal units: the fitted history
   curve over the truth, as a rate ratio, same-kind beside other-kind, per
   kind, the base model and the model with every term.

Usage::

    python plot_measures.py --tables <measures out> --out <folder> [--fit-by animal day]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SMALL = 7
plt.rcParams.update({"font.size": SMALL})

#: What each model adds, in plain words.
MODEL_LABELS = {
    "B6": "base model (time in visit, reward, event history)",
    "Q-history": "base + reward history",
    "Q-value": "base + value",
    "Q-surprise": "base + value and reward x value",
    "Q-drift": "base + drift over the session",
    "Q-uncertainty": "base + uncertainty",
    "Q-uncertainty-drift": "base + drift and uncertainty",
    "Q-rule-change": "base + trials since the rule changed",
    "Q-patch-switch": "base + visits since the patch switch",
    "joint": "base + every question term",
}
#: Each term's reading, plain name and unit.
TERMS = {
    ("values", "rew"): ("reward", "log rate ratio"),
    ("values", "reward_belief_mean_chosen_arm_preoutcome"): (
        "value",
        "log ratio per unit of probability",
    ),
    ("values", "reward_belief_variance_chosen_arm_preoutcome"): (
        "uncertainty",
        "log ratio per unit of variance",
    ),
    ("values", "reward_this_visit_x_value_centered"): (
        "reward x value",
        "log ratio per unit of probability",
    ),
    ("values", "rule_change_curve_applies"): (
        "level after rule change",
        "log rate ratio",
    ),
    ("values", "patch_switch_curve_applies"): (
        "level after patch switch",
        "log rate ratio",
    ),
    ("lag_curves", ""): ("reward-history curve", "log rate ratio"),
    ("drift_curves", ""): ("drift curve", "log rate ratio"),
    ("count_effect_curves_trials_since_block_change", ""): (
        "rule-change curve",
        "log rate ratio",
    ),
    ("count_effect_curves_visits_since_patch_entry", ""): (
        "patch-switch curve",
        "log rate ratio",
    ),
    ("reward_effect_curves", ""): ("reward-effect curve", "log rate ratio"),
    ("history_curves", ""): ("event-history curve", "log rate ratio"),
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
        [
            ("count_effect_curves_trials_since_block_change", ""),
            ("values", "rule_change_curve_applies"),
        ],
    ),
    "patch switch": (
        "alone_patch_switch",
        ["Q-patch-switch"],
        [
            ("count_effect_curves_visits_since_patch_entry", ""),
            ("values", "patch_switch_curve_applies"),
        ],
    ),
}
KIND_MODEL = "SWR given an event"
MISSING: list[str] = []


def _missing(what: str) -> None:
    if what not in MISSING:
        MISSING.append(what)
        print(f"missing: {what}", flush=True)


def _read(tables: Path, scenario: str, name: str) -> pd.DataFrame:
    path = tables / scenario / f"{name}.csv" if scenario else tables / f"{name}.csv"
    if not path.exists() or path.stat().st_size < 10:
        _missing(f"{path} (no run yet)")
        return pd.DataFrame()
    out = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for column in ("name", "past_kind"):
        if column in out:
            out[column] = out[column].fillna("")
    return out


def _term(row, unit: bool = True) -> str:
    name, its_unit = TERMS.get(
        (row["reading"], row["name"]), (f"{row['reading']} {row['name']}", "")
    )
    if row.get("past_kind", ""):
        name += f", past {row['past_kind']}"
    return f"{name} ({its_unit})" if unit and its_unit else name


def _unit_of(row) -> str:
    return TERMS.get((row["reading"], row["name"]), ("", ""))[1]


def _counts(row) -> str:
    text = f"n={int(row['n'])}"
    no_value = row.get("n_no_value", 0)
    if no_value and np.isfinite(no_value):
        text += f", no value {int(no_value)}"
    return text


def _note(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def _share(ax, y, share, low, high, color) -> None:
    """One share with its interval at height ``y``; "no value" when NaN."""
    if not np.isfinite(share):
        ax.text(0.02, y, "no value", va="center", color="gray")
        return
    err = [[max(share - low, 0.0)], [max(high - share, 0.0)]]
    ax.errorbar([share], [y], xerr=err, fmt="o", color=color, ms=3)


def _empty(path: Path, title: str, reason: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.axis("off")
    ax.set_title(title)
    _note(ax, reason)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"{path.name}: {reason}", flush=True)


def _model(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def nothing_planted(tables: Path, out: Path, fit_by: str) -> None:
    path = out / f"nothing_planted__{fit_by}.png"
    excl = _read(tables, "nothing_planted", "exclusion")
    rec = _read(tables, "nothing_planted", "recovery")
    if excl.empty or rec.empty:
        _empty(path, "Nothing planted", "no run yet")
        return
    excl = excl[excl["fit_by"] == fit_by]
    rec = rec[(rec["fit_by"] == fit_by) & rec["model"].isin(["B6", "joint"])]
    rec = rec[
        rec["truth_zero"].astype(bool)
        | ((rec["reading"] == "values") & (rec["name"] == "rew"))
    ]
    kinds = list(dict.fromkeys([*excl["kind"], *rec["kind"]]))
    rows = max(len(excl[excl["kind"] == k]) + len(rec[rec["kind"] == k]) for k in kinds)
    fig, axes = plt.subplots(
        len(kinds), 2, figsize=(16, (0.17 * rows + 1.3) * len(kinds)), squeeze=False
    )
    for (a, b), kind in zip(axes, kinds, strict=True):
        part = excl[excl["kind"] == kind].reset_index(drop=True)
        for i, row in part.iterrows():
            _share(
                a,
                i,
                row["share_excl_sim"],
                row["share_excl_sim_low"],
                row["share_excl_sim_high"],
                "tab:red",
            )
        a.set_yticks(range(len(part)))
        a.set_yticklabels(
            [
                f"{_model(r['model'])}: {_term(r, False)} ({_counts(r)})"
                for _, r in part.iterrows()
            ]
        )
        a.axvline(0.05, color="gray", ls="--", lw=0.8)
        a.set_xlim(0, 1)
        a.set_xlabel(
            "share of readings excluding zero (Wilson 95 %; nominal 5 % dashed)"
        )
        a.set_title(f"{kind}: false positives (n = data sets x units of {fit_by})")
        r = rec[rec["kind"] == kind].reset_index(drop=True)
        b.plot(r["bias"], range(len(r)), "o", ms=3)
        b.axvline(0, color="gray", lw=0.8)
        b.set_yticks(range(len(r)))
        b.set_yticklabels(
            [
                f"{_model(x['model'])}: {_term(x)} ({_counts(x)})"
                for _, x in r.iterrows()
            ]
        )
        b.set_xlabel("bias (estimate less truth, in the term's unit)")
        b.set_title(
            f"{kind}: bias with nothing planted (the reward is planted at log 1.5)"
        )
    fig.suptitle(
        "Nothing planted: how often a question term looks real, and how far its "
        "estimate is off (SIMULATION)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _planted_rows(tables: Path, fit_by: str) -> pd.DataFrame:
    rows = []
    for effect, (scenario, models, readings) in EFFECTS.items():
        for source, model_list in (
            (scenario, [*models, "joint"]),
            ("all_planted", ["joint"]),
        ):
            rec = _read(tables, source, "recovery")
            for reading, name in readings:
                for model in model_list:
                    for kind in ("SWR", "No SWR"):
                        base = {
                            "effect": effect,
                            "source": source,
                            "model": model,
                            "kind": kind,
                            "reading": reading,
                            "name": name,
                            "past_kind": "",
                        }
                        part = rec
                        if not rec.empty:
                            part = rec[
                                (rec["fit_by"] == fit_by)
                                & (rec["model"] == model)
                                & (rec["kind"] == kind)
                                & (rec["reading"] == reading)
                                & (rec["name"] == name)
                            ]
                        if part.empty or part.iloc[0]["n"] == 0:
                            missing = "no run yet" if rec.empty else "no value"
                            rows.append({**base, "missing": missing, "n": 0})
                        else:
                            rows.append(
                                {**part.iloc[0].to_dict(), **base, "missing": ""}
                            )
    return pd.DataFrame(rows)


def _label(row) -> str:
    where = "alone" if row["source"].startswith("alone") else "all planted"
    text = f"{row['effect']} | {where} | {_model(row['model'])} | {row['kind']}"
    if row["missing"]:
        return f"{text} ({row['missing']})"
    if row["reading"] == "values":
        text += f" | truth {row['truth_mean']:.3g} {_unit_of(row)}"
    return f"{text} ({_counts(row)})"


def bias_coverage_detection(tables: Path, out: Path, fit_by: str) -> None:
    rows = _planted_rows(tables, fit_by)
    rows["label"] = [_label(r) for _, r in rows.iterrows()]
    values = rows[rows["reading"] == "values"].reset_index(drop=True)
    curves = rows[rows["reading"] != "values"].reset_index(drop=True)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17, 0.17 * (len(values) + len(curves)) + 3),
        gridspec_kw={"height_ratios": [max(len(values), 1), max(len(curves), 1)]},
    )
    for (a, b), part, kind in ((axes[0], values, "value"), (axes[1], curves, "curve")):
        for i, row in part.iterrows():
            if row["missing"]:
                a.text(
                    0.02,
                    i,
                    row["missing"],
                    va="center",
                    color="gray",
                    transform=a.get_yaxis_transform(),
                )
                b.text(0.02, i, row["missing"], va="center", color="gray")
                continue
            x = 1 + row["bias"] / row["truth_mean"] if kind == "value" else row["bias"]
            a.plot([x], [i], "o", ms=3, color="tab:blue")
            _share(
                b,
                i,
                row["coverage_whole"],
                row["coverage_whole_low"],
                row["coverage_whole_high"],
                "tab:green",
            )
        a.axvline(1.0 if kind == "value" else 0.0, color="gray", lw=0.8)
        a.set_xlabel(
            "estimate over truth (1 = exact)"
            if kind == "value"
            else "bias of the curve (log rate ratio, mean over its points)"
        )
        a.set_yticks(range(len(part)))
        a.set_yticklabels(part["label"])
        b.set_yticks(range(len(part)))
        b.set_yticklabels([])
        b.axvline(0.95, color="gray", ls="--", lw=0.8)
        b.set_xlim(0, 1)
        b.set_xlabel("share of readings whose band holds the whole truth (Wilson 95 %)")
    fig.suptitle(
        f"Planted effects (rate ratio 1.25), unit {fit_by}: bias and coverage "
        "(n = data sets x units; SIMULATION)"
    )
    fig.tight_layout()
    fig.savefig(out / f"bias_coverage__{fit_by}.png", dpi=150)
    plt.close(fig)
    rows = rows.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 0.17 * len(rows) + 2))
    for i, row in rows.iterrows():
        if row["missing"]:
            ax.text(0.02, i, row["missing"], va="center", color="gray")
            continue
        _share(
            ax,
            i,
            row["detection"],
            row["detection_low"],
            row["detection_high"],
            "tab:purple",
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "share of readings whose band or interval excludes zero (power; Wilson 95 %)"
    )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows["label"])
    ax.set_title(
        f"Planted effects (rate ratio 1.25), unit {fit_by}: detection (SIMULATION)"
    )
    fig.tight_layout()
    fig.savefig(out / f"detection__{fit_by}.png", dpi=150)
    plt.close(fig)


def history_curves(tables: Path, out: Path, fit_by: str, model: str = "joint") -> None:
    path = out / f"history_curves__{fit_by}.png"
    title = "History curves, nothing planted"
    axis = _read(tables, "nothing_planted", "along_axis")
    rec = _read(tables, "nothing_planted", "recovery")
    if axis.empty or rec.empty:
        _empty(path, title, "no run yet")
        return
    axis = axis[
        (axis["reading"] == "history_curves")
        & (axis["fit_by"] == fit_by)
        & (axis["model"] == model)
    ]
    panels = list(axis.groupby(["kind", "past_kind"]))
    if not panels:
        _empty(path, title, f"no value for {model} at {fit_by}")
        return
    fig, axes = plt.subplots(
        2, len(panels), figsize=(3.8 * len(panels), 5.5), squeeze=False, sharex=True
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
            f"{int(r['n_cover_whole'].iloc[0])} of {int(r['n'].iloc[0])}"
            if len(r)
            else "no value"
        )
        ax.set_title(f"{kind}, past {past}\nwhole curve inside the band: {whole}")
        ax.set_ylabel("log rate ratio of one past event")
        cov.plot(part["point"], part["coverage_pointwise"], color="tab:green")
        cov.axhline(0.95, color="gray", ls="--", lw=0.8)
        cov.set_ylim(0, 1.05)
        cov.set_xlabel("lag from the past event's end (s)")
        cov.set_ylabel("pointwise coverage")
        cov.set_title(f"n = {int(part['n'].max())} readings per point")
    axes[0][0].legend()
    fig.suptitle(
        f"Event history, nothing planted, {_model(model)}, unit {fit_by} (SIMULATION)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def event_rule(tables: Path, out: Path, fit_by: str) -> None:
    path = out / f"event_rule__{fit_by}.png"
    title = "The event rule's effect on the same draws"
    paired = _read(tables, "", "event_rule_paired")
    if paired.empty:
        _empty(
            path,
            title,
            "no paired runs yet (nothing planted with the rule on and off, same seeds)",
        )
        return
    paired = paired[paired["fit_by"] == fit_by]
    rew = paired[paired["reading"] == "values"].reset_index(drop=True)
    hist = paired[paired["reading"] == "history_curves"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5))
    for i, row in rew.iterrows():
        a.errorbar(
            [row["mean_on_minus_off"]],
            [i],
            xerr=[[np.nan_to_num(row["sd_over_data_sets"])]] * 2,
            fmt="o",
            color="tab:orange",
        )
    a.set_yticks(range(len(rew)))
    a.set_yticklabels(
        [
            f"{_model(r['model'])} | {r['kind']} (data sets {r['n_data_sets']}, "
            f"units {r['n_units']})"
            for _, r in rew.iterrows()
        ]
    )
    a.axvline(0, color="gray", lw=0.8)
    a.set_xlabel("reward log rate ratio: rule on less off (mean +/- SD over data sets)")
    for (model, kind, past), part in hist.groupby(["model", "kind", "past_kind"]):
        part = part.sort_values("point")
        sd = np.nan_to_num(part["sd_over_data_sets"].to_numpy())
        mean = part["mean_on_minus_off"].to_numpy()
        line = b.plot(
            part["point"],
            mean,
            label=f"{_model(model)}, {kind}, past {past} "
            f"(data sets {int(part['n_data_sets'].max())}, units {int(part['n_units'].max())})",
        )[0]
        b.fill_between(
            part["point"], mean - sd, mean + sd, color=line.get_color(), alpha=0.15
        )
    b.set_xscale("log")
    b.axhline(0, color="gray", lw=0.5)
    b.set_xlabel("lag from the past event's end (s)")
    b.set_ylabel(
        "history curve: rule on less off (log rate ratio; +/- SD over data sets)"
    )
    b.legend()
    fig.suptitle(f"{title}, nothing planted, unit {fit_by} (SIMULATION)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def kind_model(tables: Path, out: Path, fit_by: str) -> None:
    path = out / f"kind_model__{fit_by}.png"
    title = (
        "Every effect planted for SWR only: the kind model and the kinds' difference"
    )
    rec = _read(tables, "kind_difference", "recovery")
    over = _read(tables, "kind_difference", "over_animals_recovery")
    if rec.empty:
        _empty(path, title, "no run yet")
        return
    rows = rec[(rec["kind"] == KIND_MODEL) & (rec["fit_by"] == fit_by)].copy()
    rows["label"] = [
        f"kind model: {_term(r)} ({_counts(r)})" for _, r in rows.iterrows()
    ]
    if not over.empty and "kind" in over:
        diff = over[
            (over["kind"] == "SWR minus No SWR") & (over["fit_by"] == fit_by)
        ].copy()
        diff["label"] = [
            f"SWR minus No SWR over animals: {_term(r)} (n={int(r['n'])} data sets)"
            for _, r in diff.iterrows()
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
    fig, axes = plt.subplots(1, 3, figsize=(17, 0.2 * len(rows) + 2), sharey=True)
    for i, row in rows.iterrows():
        axes[0].plot([row["bias"]], [i], "o", ms=3, color="tab:blue")
        _share(
            axes[1],
            i,
            row["coverage_whole"],
            row["coverage_whole_low"],
            row["coverage_whole_high"],
            "tab:green",
        )
        _share(
            axes[2],
            i,
            row.get("detection", np.nan),
            row.get("detection_low", np.nan),
            row.get("detection_high", np.nan),
            "tab:purple",
        )
    axes[0].axvline(0, color="gray", lw=0.8)
    axes[0].set_xlabel("bias (log odds of SWR, or the term's unit)")
    axes[1].set_xlabel("coverage (Wilson 95 %)")
    axes[2].set_xlabel("detection (Wilson 95 %; no value where the truth is 0)")
    for ax in axes[1:]:
        ax.set_xlim(0, 1)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows["label"])
    fig.suptitle(f"{title}, unit {fit_by} (SIMULATION)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def history_gap(tables: Path, out: Path) -> None:
    path = out / "history_gap.png"
    title = (
        "Clustering of events within a visit is read as an event raising the rate "
        "of the next one"
    )
    gap = _read(tables, "", "history_gap")
    if gap.empty:
        _empty(path, title, "no run yet")
        return
    gap = gap[(gap["scenario"] == "nothing_planted") & (gap["fit_by"] == "animal")]
    gap = gap[gap["model"].isin(["B6", "joint"])]
    if gap.empty:
        _empty(path, title, "no nothing-planted run yet")
        return
    kinds = list(dict.fromkeys(gap["kind"]))
    fig, axes = plt.subplots(
        1, len(kinds), figsize=(5.5 * len(kinds), 4.2), squeeze=False, sharey=True
    )
    for ax, kind in zip(axes[0], kinds, strict=True):
        mine = gap[gap["kind"] == kind]
        for (model, past), part in mine.groupby(["model", "past_kind"]):
            part = part.sort_values("point")
            sd = part["sd_gap_over_data_sets"].fillna(0.0).to_numpy()
            mean = part["mean_gap"].to_numpy()
            line = ax.plot(
                part["point"],
                np.exp(mean),
                ls="-" if model == "B6" else "--",
                label=f"{_model(model)}; past event of the {past} kind",
            )[0]
            ax.fill_between(
                part["point"],
                np.exp(mean - sd),
                np.exp(mean + sd),
                color=line.get_color(),
                alpha=0.15,
            )
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("time since the past event ended (s)")
        ax.set_ylabel(
            "fitted effect of one past event over its true effect (rate ratio)"
        )
        ax.set_title(
            f"{kind}: {int(mine['n_data_sets'].max())} data sets, "
            f"{int(mine['n_units'].max())} animal fits"
        )
        ax.legend()
    fig.suptitle(
        f"{title}\nNothing planted; each visit has its own random rate level, the "
        "model has no visit term; band: +/- SD over data sets (SIMULATION)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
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
            nothing_planted,
            bias_coverage_detection,
            history_curves,
            event_rule,
            kind_model,
        ):
            draw(args.tables, args.out, fit_by)
    history_gap(args.tables, args.out)
    (args.out / "missing.txt").write_text("\n".join(MISSING) + "\n")
    print(sorted(p.name for p in args.out.glob("*.png")))


if __name__ == "__main__":
    main()
