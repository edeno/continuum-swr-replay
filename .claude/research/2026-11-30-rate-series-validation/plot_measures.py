#!/usr/bin/env python
"""The figures of the rate series' validation (SIMULATION numbers), drawn from
the tables ``measures.py`` writes, and from nothing else. Every missing input
is printed and shown on the figure ("no run yet", "no value"), and listed in
``missing.txt``; a figure whose input is missing is still written, with the
reason.

Rows are grouped: a bold heading (a model, or a planted effect) and its rows
below; the kinds (SWR, No SWR, the kind model) are colors, named in the
legend below the panels. Every bias point carries +/- 2 SE over data sets
(none with one data set); every share its Wilson 95 % interval.

1. ``nothing_planted__<unit>.png``: nothing planted. Left: per model and null
   term, the share of fits whose band (a curve: the simultaneous band
   anywhere) or 95 % interval excludes zero, nominal 5 % dashed. Right: the
   base model and the model with every term, the bias in standard errors
   (mean bias over the mean SE of the readings; grey ticks at +/- 2/sqrt(n),
   n readings). The raw bias is in the report's tables.
2. ``bias_coverage__<unit>.png``: each planted effect: alone (the model that
   adds only it, and the model with every term) and all planted (every
   term): the estimate over the truth (1 = exact) for a value planted at
   0.1 log rate ratio or more; the estimate less the truth otherwise (a
   curve: the mean over its points); the share whose band holds the whole
   truth.
3. ``detection__<unit>.png``: the same rows: the share whose band or
   interval excludes zero (power at the planted size).
4. ``history_curves__<unit>.png``: nothing planted, the model with every
   term; per kind and past event's kind, the mean estimate of the history
   curve against the truth and the pointwise coverage.
5. ``event_rule__<unit>.png``: rule on less off on the same draws: the reward
   per model and kind, and the history curves.
6. ``kind_model__<unit>.png``: every effect planted for SWR only: the kind
   model at the animal or day fits, and the two rate models' difference over
   the animals.
7. ``history_gap.png``: nothing planted, animal fits: the fitted history
   curve over the truth, as a rate ratio.
8. ``reward_bias_by_animal.png``: nothing planted, animal fits: the reward's
   bias per animal, kind and model, +/- 2 SE over data sets, the mean SE of
   one fit shaded; with the drop-off runs, the paired seeds with the event
   rule on, off, and on less off.

Usage::

    python plot_measures.py --tables <measures out> --out <folder> [--fit-by animal day]

(``measures.py --figures`` calls :func:`draw_all`.)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import measures as ms  # noqa: E402

SMALL = 7
plt.rcParams.update({"font.size": SMALL, "axes.titlesize": SMALL + 1})
DPI = 200
ROW_IN = 0.19  # inches per row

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
MODEL_ORDER = list(MODEL_LABELS)
KIND_MODEL = ms.KIND_MODEL
KIND_COLORS = {"SWR": "#0072B2", "No SWR": "#D55E00", KIND_MODEL: "#009E73"}
KIND_LABELS = {
    "SWR": "SWR",
    "No SWR": "No SWR",
    KIND_MODEL: "kind model (SWR given an event)",
}
MISSING: list[str] = []


def _missing(what: str) -> None:
    if what not in MISSING:
        MISSING.append(what)
        print(f"missing: {what}", flush=True)


def _read(tables: Path, scenario: str, name: str) -> pd.DataFrame:
    path = tables / scenario / name if scenario else tables / name
    if not path.exists() or path.stat().st_size < 10:
        _missing(f"{path} (no run yet)")
        return pd.DataFrame()
    return ms._scenario_table(tables, scenario, name)


def _term(reading: str, name: str, past: str = "", unit: bool = False) -> str:
    text = ms.term_name(reading, name, unit)
    return f"{text}, past {past}" if past else text


def _model(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def _note(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def _empty(path: Path, title: str, reason: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 1.5), layout="constrained")
    ax.axis("off")
    ax.set_title(title)
    _note(ax, reason)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"{path.name}: {reason}", flush=True)


def _offsets(kinds: list[str]) -> dict[str, float]:
    step = 0.6 / max(len(kinds), 1)
    return {k: (i - (len(kinds) - 1) / 2) * step for i, k in enumerate(kinds)}


def _grouped_axis(axes, groups: list[tuple[str, list[str]]]) -> dict:
    """Lay out ``groups`` (heading, row labels) top to bottom on ``axes``
    (shared y): bold headings, the rows indented below. Returns
    ``{(heading, label): y}``."""
    y, ticks, labels, bold, where = 0, [], [], [], {}
    for heading, rows in groups:
        ticks.append(y)
        labels.append(heading)
        bold.append(True)
        y += 1
        for row in rows:
            where[(heading, row)] = y
            ticks.append(y)
            labels.append(f"   {row}")
            bold.append(False)
            y += 1
        y += 0.4
    for ax in axes:
        ax.set_ylim(y - 0.4, -0.8)
        ax.set_yticks(ticks)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        for t in ticks:
            ax.axhline(t, color="0.93", lw=0.5, zorder=0)
    axes[0].set_yticklabels(labels)
    for text, is_bold in zip(axes[0].get_yticklabels(), bold, strict=True):
        if is_bold:
            text.set_fontweight("bold")
    return where


def _kind_legend(fig, kinds: list[str], extra: list | None = None) -> None:
    handles = [
        Line2D([], [], marker="o", ls="", color=KIND_COLORS[k], label=KIND_LABELS[k])
        for k in kinds
    ] + (extra or [])
    fig.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), frameon=False
    )


def _share(ax, y, share, low, high, color, text: str = "") -> None:
    """One share with its interval at height ``y``; "no value" when NaN."""
    if not np.isfinite(share):
        ax.text(0.01, y, "no value", va="center", color="gray", fontsize=SMALL - 1)
        return
    err = [[max(share - low, 0.0)], [max(high - share, 0.0)]]
    ax.errorbar([share], [y], xerr=err, fmt="o", color=color, ms=2.5, lw=0.8)
    if text:
        ax.text(
            1.01,
            y,
            text,
            va="center",
            color=color,
            fontsize=SMALL - 1.5,
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        )


def _point(ax, y, values: pd.Series, color) -> None:
    """The mean of per-data-set ``values`` at ``y``, +/- 2 SE over them."""
    values = values.dropna()
    if values.empty:
        return
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
    ax.errorbar(
        [values.mean()],
        [y],
        xerr=None if not np.isfinite(se) else [[2 * se], [2 * se]],
        fmt="o" if np.isfinite(se) else "x",
        color=color,
        ms=2.5,
        lw=0.8,
    )


def _kn(k, n) -> str:
    return f"{int(k)}/{int(n)}" if np.isfinite(k) and np.isfinite(n) else ""


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- 1. Nothing planted ---------------------------------------------------------------


def nothing_planted(tables: Path, out: Path, fit_by: str) -> None:
    path = out / f"nothing_planted__{fit_by}.png"
    excl = _read(tables, "nothing_planted", "exclusion.csv")
    readings = _read(tables, "nothing_planted", "readings.parquet")
    if excl.empty or readings.empty:
        _empty(path, "Nothing planted", "no run yet")
        return
    keys = ["model", "kind", "reading", "name", "past_kind"]
    r = readings[(readings["fit_by"] == fit_by) & readings["n_points"].notna()]
    null = r.groupby(keys)["truth_zero"].all()
    null = set(null[null].index)
    excl = excl[(excl["fit_by"] == fit_by)]
    excl = excl[[tuple(x) in null for x in excl[keys].itertuples(index=False)]]
    kinds = [k for k in KIND_COLORS if k in set(excl["kind"]) | set(r["kind"])]
    off = _offsets(kinds)

    def terms_of(table):
        return list(
            dict.fromkeys(
                _term(a, b, c)
                for a, b, c in table[["reading", "name", "past_kind"]].itertuples(
                    index=False
                )
            )
        )

    left = [
        (_model(m), terms_of(excl[excl["model"] == m]))
        for m in MODEL_ORDER
        if (excl["model"] == m).any()
    ]
    bias_rows = r[r["model"].isin(["B6", "joint"])]
    right = [
        (_model(m), terms_of(bias_rows[bias_rows["model"] == m]))
        for m in ("B6", "joint")
        if (bias_rows["model"] == m).any()
    ]
    n_rows = max(
        sum(len(g[1]) + 1.4 for g in left), sum(len(g[1]) + 1.4 for g in right)
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11, ROW_IN * n_rows + 1.6), layout="constrained"
    )
    where = _grouped_axis([a], left)
    for x in excl.itertuples():
        y = (
            where[(_model(x.model), _term(x.reading, x.name, x.past_kind))]
            + off[x.kind]
        )
        _share(
            a,
            y,
            x.share_excl_sim,
            x.share_excl_sim_low,
            x.share_excl_sim_high,
            KIND_COLORS[x.kind],
        )
    a.axvline(0.05, color="gray", ls="--", lw=0.8)
    a.set_xlim(0, 1)
    a.set_xlabel("share of fits excluding zero\n(Wilson 95 %; nominal 5 % dashed)")
    a.set_title("False positives, every model\n")
    where = _grouped_axis([b], right)
    for (model, kind, reading, name, past), part in bias_rows.groupby(keys):
        y = where[(_model(model), _term(reading, name, past))] + off[kind]
        z = part["bias"].mean() / part["se_mean"].mean()
        per = part.groupby("seed").apply(
            lambda p: p["bias"].mean() / p["se_mean"].mean(), include_groups=False
        )
        se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.nan
        b.errorbar(
            [z],
            [y],
            xerr=None if not np.isfinite(se) else [[2 * se], [2 * se]],
            fmt="o",
            color=KIND_COLORS[kind],
            ms=2.5,
            lw=0.8,
        )
        lim = 2 / np.sqrt(len(part))
        b.plot([-lim, lim], [y, y], "|", color="0.5", ms=4)
    b.axvline(0, color="gray", lw=0.8)
    b.set_xlabel(
        "bias / mean SE of the readings\n(+/- 2 SE over data sets;\ngrey ticks +/- 2/sqrt(n readings))"
    )
    b.set_title("Bias in standard errors\n(reward planted at log 1.5)")
    fig.suptitle(f"Nothing planted, {fit_by} fits (SIMULATION)", fontweight="bold")
    _kind_legend(
        fig,
        kinds,
        [Line2D([], [], marker="|", ls="", color="0.5", label="+/- 2/sqrt(n)")],
    )
    _save(fig, path)


# --- 2-3. Planted effects ----------------------------------------------------------------


def _planted_rows(tables: Path, fit_by: str) -> pd.DataFrame:
    """One row per effect, term, design, model and kind, with the per-data-set
    estimate-vs-truth values and the recovery shares."""
    rows = []
    all_r = _read(tables, "all_planted", "readings.parquet")
    all_rec = _read(tables, "all_planted", "recovery.csv")
    for effect, (scenario, readings_of) in ms.EFFECTS.items():
        alone_r = _read(tables, scenario, "readings.parquet")
        alone_rec = _read(tables, scenario, "recovery.csv")
        for reading, name in readings_of:
            only = ms.ONLY_MODEL[(reading, name)]
            designs = [("alone, adds only it", alone_r, alone_rec, only)]
            if only == "Q-uncertainty":
                designs.append(
                    (
                        "alone, adds drift and it",
                        alone_r,
                        alone_rec,
                        "Q-uncertainty-drift",
                    )
                )
            designs += [
                ("alone, every term", alone_r, alone_rec, "joint"),
                ("all planted, every term", all_r, all_rec, "joint"),
            ]
            heading = (
                effect
                if len(readings_of) == 1
                else f"{effect}: {ms.term_name(reading, name)}"
            )
            for design, table, rec, model in designs:
                for kind in ("SWR", "No SWR"):
                    row = {
                        "heading": heading,
                        "design": design,
                        "kind": kind,
                        "reading": reading,
                    }
                    r = ms._with_value(
                        ms._select(table, model, kind, reading, name, fit_by)
                    )
                    if r.empty:
                        rows.append(
                            {
                                **row,
                                "missing": "no run yet" if table.empty else "no value",
                            }
                        )
                        continue
                    size = r["truth_mean"].mean()
                    ratio = reading == "values" and abs(size) >= ms.SMALL_SIZE
                    per = (
                        ((1 + r["bias"] / r["truth_mean"]) if ratio else r["bias"])
                        .groupby(r["seed"])
                        .mean()
                    )
                    c = ms._select(rec, model, kind, reading, name, fit_by).iloc[0]
                    rows.append(
                        {
                            **row,
                            "missing": "",
                            "ratio": ratio,
                            "per": per,
                            "size": size,
                            **{
                                k: c[k]
                                for k in (
                                    "n",
                                    "n_cover_whole",
                                    "coverage_whole",
                                    "coverage_whole_low",
                                    "coverage_whole_high",
                                    "n_detect",
                                    "detection",
                                    "detection_low",
                                    "detection_high",
                                )
                            },
                        }
                    )
    return pd.DataFrame(rows)


def _heading_with_size(rows: pd.DataFrame, heading: str) -> str:
    part = rows[(rows["heading"] == heading) & (rows["missing"] == "")]
    if part.empty or part["reading"].iloc[0] != "values":
        return heading if heading.endswith("(curve)") else f"{heading} (curve)"
    reading, name = next(
        (r, n)
        for _, (_, rs) in ms.EFFECTS.items()
        for r, n in rs
        if heading.endswith(ms.term_name(r, n)) or heading == ms.term_name(r, n)
    )
    return (
        f"{heading} (planted {part['size'].mean():.3g} {ms.TERMS[(reading, name)][1]})"
    )


def bias_coverage_detection(tables: Path, out: Path, fit_by: str) -> None:
    rows = _planted_rows(tables, fit_by)
    rows["group"] = [_heading_with_size(rows, h) for h in rows["heading"]]
    groups = [
        (g, list(dict.fromkeys(rows.loc[rows["group"] == g, "design"])))
        for g in dict.fromkeys(rows["group"])
    ]
    n_rows = sum(len(g[1]) + 1.4 for g in groups)
    off = _offsets(["SWR", "No SWR"])
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, ROW_IN * n_rows + 1.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1.1]},
    )
    where = _grouped_axis(axes, groups)
    for x in rows.itertuples():
        y = where[(x.group, x.design)] + off[x.kind]
        color = KIND_COLORS[x.kind]
        if x.missing:
            axes[2].text(
                0.01, y, x.missing, va="center", color="gray", fontsize=SMALL - 1
            )
            continue
        _point(axes[0] if x.ratio else axes[1], y, x.per, color)
        _share(
            axes[2],
            y,
            x.coverage_whole,
            x.coverage_whole_low,
            x.coverage_whole_high,
            color,
            _kn(x.n_cover_whole, x.n),
        )
    axes[0].axvline(1, color="gray", lw=0.8)
    axes[0].set_xlabel("estimate over truth (1 = exact)\nvalues planted at 0.1 or more")
    axes[1].axvline(0, color="gray", lw=0.8)
    axes[1].set_xlabel(
        "estimate less truth (log rate ratio)\ncurves (mean over the curve) and small values"
    )
    axes[2].axvline(0.95, color="gray", ls="--", lw=0.8)
    axes[2].set_xlim(0, 1)
    axes[2].set_xlabel(
        "whole truth inside the band\n(Wilson 95 %; 95 % dashed; k/n fits at right)"
    )
    fig.suptitle(
        f"Planted effects, {fit_by} fits: bias (+/- 2 SE over data sets) and coverage (SIMULATION)",
        fontweight="bold",
    )
    _kind_legend(
        fig,
        ["SWR", "No SWR"],
        [Line2D([], [], marker="x", ls="", color="0.3", label="one data set (no SE)")],
    )
    _save(fig, out / f"bias_coverage__{fit_by}.png")

    fig, ax = plt.subplots(figsize=(7.5, ROW_IN * n_rows + 1.6), layout="constrained")
    where = _grouped_axis([ax], groups)
    for x in rows.itertuples():
        y = where[(x.group, x.design)] + off[x.kind]
        if x.missing:
            ax.text(0.01, y, x.missing, va="center", color="gray", fontsize=SMALL - 1)
            continue
        _share(
            ax,
            y,
            x.detection,
            x.detection_low,
            x.detection_high,
            KIND_COLORS[x.kind],
            _kn(x.n_detect, x.n),
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "share of fits whose band or interval excludes zero\n(power at the planted size; Wilson 95 %)"
    )
    fig.suptitle(
        f"Planted effects, {fit_by} fits: detection (SIMULATION)", fontweight="bold"
    )
    _kind_legend(fig, ["SWR", "No SWR"])
    _save(fig, out / f"detection__{fit_by}.png")


# --- 4. History curves -------------------------------------------------------------------


def history_curves(tables: Path, out: Path, fit_by: str, model: str = "joint") -> None:
    path = out / f"history_curves__{fit_by}.png"
    title = "History curves, nothing planted"
    axis = _read(tables, "nothing_planted", "along_axis.csv")
    rec = _read(tables, "nothing_planted", "recovery.csv")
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
        2,
        len(panels),
        figsize=(2.3 * len(panels), 4.2),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for col, ((kind, past), part) in enumerate(panels):
        part = part.sort_values("point")
        ax, cov = axes[0][col], axes[1][col]
        ax.plot(part["point"], part["truth"], color="black")
        ax.plot(part["point"], part["estimate"], color="tab:blue")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xscale("log")
        r = ms._select(rec, model, kind, "history_curves", "", fit_by, past)
        whole = (
            f"{int(r['n_cover_whole'].iloc[0])}/{int(r['n'].iloc[0])}"
            if len(r)
            else "no value"
        )
        ax.set_title(
            f"{KIND_LABELS[kind] if kind != KIND_MODEL else 'kind model'}\npast {past}; whole curve {whole}",
            fontsize=SMALL,
        )
        cov.plot(part["point"], part["coverage_pointwise"], color="tab:green")
        cov.axhline(0.95, color="gray", ls="--", lw=0.8)
        cov.set_ylim(0, 1.05)
        cov.set_xlabel("lag from the past\nevent's end (s)")
        cov.text(
            0.03,
            0.05,
            f"n = {int(part['n'].max())}",
            transform=cov.transAxes,
            fontsize=SMALL - 1,
        )
    axes[0][0].set_ylabel("log rate ratio of\none past event")
    axes[1][0].set_ylabel("pointwise coverage")
    fig.suptitle(
        f"Event history, nothing planted, {_model(model)}, {fit_by} fits (SIMULATION)",
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D([], [], color="black", label="truth"),
            Line2D([], [], color="tab:blue", label="mean estimate"),
            Line2D([], [], color="tab:green", label="pointwise coverage"),
            Line2D([], [], color="gray", ls="--", label="95 %"),
        ],
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )
    _save(fig, path)


# --- 5. The event rule -------------------------------------------------------------------


def event_rule(tables: Path, out: Path, fit_by: str) -> None:
    path = out / f"event_rule__{fit_by}.png"
    title = "The event rule's effect on the same draws"
    paired = _read(tables, "", "event_rule_paired.csv")
    if paired.empty:
        _empty(
            path,
            title,
            "no paired runs yet (nothing planted with the rule on and off, same seeds)",
        )
        return
    paired = paired[paired["fit_by"] == fit_by]
    rew = paired[paired["reading"] == "values"]
    hist = paired[paired["reading"] == "history_curves"]
    kinds = [k for k in KIND_COLORS if k in set(paired["kind"])]
    off = _offsets(kinds)
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(10, 3.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.3]},
    )
    models = [m for m in ("B6", "joint") if (rew["model"] == m).any()]
    where = _grouped_axis(
        [a], [("reward (log rate ratio)", [_model(m) for m in models])]
    )
    for x in rew.itertuples():
        y = where[("reward (log rate ratio)", _model(x.model))] + off[x.kind]
        se = (
            x.sd_over_data_sets / np.sqrt(x.n_data_sets)
            if x.n_data_sets > 1
            else np.nan
        )
        a.errorbar(
            [x.mean_on_minus_off],
            [y],
            xerr=None if not np.isfinite(se) else [[2 * se], [2 * se]],
            fmt="o",
            color=KIND_COLORS[x.kind],
            ms=2.5,
            lw=0.8,
        )
        a.text(
            1.01,
            y,
            f"{x.n_data_sets} data sets",
            transform=a.get_yaxis_transform(),
            fontsize=SMALL - 1.5,
            va="center",
            color=KIND_COLORS[x.kind],
            clip_on=False,
        )
    a.axvline(0, color="gray", lw=0.8)
    a.set_xlabel("rule on less off (+/- 2 SE over data sets)")
    a.set_title("Reward")
    for (model, kind, past), part in hist.groupby(["model", "kind", "past_kind"]):
        part = part.sort_values("point")
        se = np.nan_to_num(part["sd_over_data_sets"].to_numpy()) / np.sqrt(
            part["n_data_sets"].to_numpy()
        )
        mean = part["mean_on_minus_off"].to_numpy()
        ls = "-" if past in ("same", "SWR") else ":"
        ls = ls if model == "B6" else ("--" if ls == "-" else "-.")
        b.plot(part["point"], mean, color=KIND_COLORS[kind], ls=ls, lw=1)
        b.fill_between(
            part["point"],
            mean - 2 * se,
            mean + 2 * se,
            color=KIND_COLORS[kind],
            alpha=0.08,
        )
    b.set_xscale("log")
    b.axhline(0, color="gray", lw=0.5)
    b.set_xlabel("lag from the past event's end (s)")
    b.set_ylabel("rule on less off (log rate ratio)")
    b.set_title("History curves (+/- 2 SE over data sets)")
    styles = [
        Line2D([], [], color="0.3", ls=s, label=text)
        for s, text in (
            ("-", "base model, past same kind (kind model: past SWR)"),
            (":", "base model, past other kind"),
            ("--", "every term, past same kind"),
            ("-.", "every term, past other kind"),
        )
    ]
    fig.suptitle(
        f"{title}, nothing planted, {fit_by} fits (SIMULATION)", fontweight="bold"
    )
    _kind_legend(fig, kinds, styles)
    _save(fig, path)


# --- 6. The kind model -------------------------------------------------------------------


def kind_model(tables: Path, out: Path, fit_by: str) -> None:
    path = out / f"kind_model__{fit_by}.png"
    title = "Every effect planted for SWR only"
    readings = _read(tables, "kind_difference", "readings.parquet")
    rows_over = _read(tables, "kind_difference", "over_animals_rows.parquet")
    if readings.empty:
        _empty(path, title, "no run yet")
        return
    over = ms._over_per_data_set(rows_over.copy()) if len(rows_over) else rows_over
    rec = _read(tables, "kind_difference", "recovery.csv")
    rec_over = _read(tables, "kind_difference", "over_animals_recovery.csv")
    sources = {
        "kind model": KIND_COLORS[KIND_MODEL],
        "two rate models' difference, over animals": "#CC79A7",
    }
    k = readings[
        (readings["kind"] == KIND_MODEL)
        & (readings["model"] == "joint")
        & (readings["fit_by"] == fit_by)
    ]
    k = k[(k["reading"] != "history_curves") & k["n_points"].notna()]
    terms = list(dict.fromkeys(zip(k["reading"], k["name"], strict=True)))
    labels = {t: _term(*t) for t in terms}
    fig, axes = plt.subplots(
        1, 4, figsize=(13, ROW_IN * (len(terms) * 2 + 3) + 1.6), layout="constrained"
    )
    groups = [
        ("kind model, " + fit_by + " fits", [labels[t] for t in terms]),
        ("two rate models' difference, over animals", [labels[t] for t in terms]),
    ]
    where = _grouped_axis(axes, groups)
    for reading, name in terms:
        a = ms._select(k, "joint", KIND_MODEL, reading, name, fit_by)
        size = a["truth_mean"].mean()
        ratio = reading == "values" and abs(size) >= ms.SMALL_SIZE
        y = where[(groups[0][0], labels[(reading, name)])]
        color = sources["kind model"]
        per = (
            ((1 + a["bias"] / a["truth_mean"]) if ratio else a["bias"])
            .groupby(a["seed"])
            .mean()
        )
        _point(axes[0] if ratio else axes[1], y, per, color)
        c = ms._select(rec, "joint", KIND_MODEL, reading, name, fit_by)
        if len(c):
            c = c.iloc[0]
            _share(
                axes[2],
                y,
                c["coverage_whole"],
                c["coverage_whole_low"],
                c["coverage_whole_high"],
                color,
                _kn(c["n_cover_whole"], c["n"]),
            )
            if abs(size) > 1e-12:
                _share(
                    axes[3],
                    y,
                    c["detection"],
                    c["detection_low"],
                    c["detection_high"],
                    color,
                    _kn(c["n_detect"], c["n"]),
                )
            else:
                axes[3].text(
                    0.01, y, "truth 0", va="center", color="gray", fontsize=SMALL - 1
                )
        y = where[(groups[1][0], labels[(reading, name)])]
        color = sources["two rate models' difference, over animals"]
        d = (
            ms._select(over, "joint", "SWR minus No SWR", reading, name, "animal")
            if len(over)
            else over
        )
        if d is None or len(d) == 0:
            axes[2].text(
                0.01,
                y,
                "no value over animals",
                va="center",
                color="gray",
                fontsize=SMALL - 1,
            )
            continue
        _point(
            axes[0] if ratio else axes[1], y, d["ratio"] if ratio else d["diff"], color
        )
        c = ms._select(rec_over, "joint", "SWR minus No SWR", reading, name, "animal")
        if len(c):
            c = c.iloc[0]
            _share(
                axes[2],
                y,
                c["coverage"],
                c["coverage_low"],
                c["coverage_high"],
                color,
                _kn(c["n_cover"], c["n"]),
            )
            _share(
                axes[3],
                y,
                c["detection"],
                c["detection_low"],
                c["detection_high"],
                color,
                _kn(c["n_detect"], c["n"]),
            )
    axes[0].axvline(1, color="gray", lw=0.8)
    axes[0].set_xlabel("estimate over truth (1 = exact)\nvalues planted at 0.1 or more")
    axes[1].axvline(0, color="gray", lw=0.8)
    axes[1].set_xlabel("estimate less truth\n(log odds of SWR, or log rate ratio)")
    for ax, label in (
        (axes[2], "whole truth inside the band\n(Wilson 95 %; k/n at right)"),
        (axes[3], "excludes zero (detection)\n(Wilson 95 %; k/n at right)"),
    ):
        ax.set_xlim(0, 1)
        ax.set_xlabel(label)
    axes[2].axvline(0.95, color="gray", ls="--", lw=0.8)
    fig.suptitle(
        f"{title}: the kind model and the two rate models' difference, {fit_by} fits "
        "(+/- 2 SE over data sets; SIMULATION)",
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=c, label=s)
            for s, c in sources.items()
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    _save(fig, path)


# --- 7. The history gap ------------------------------------------------------------------


def history_gap(tables: Path, out: Path) -> None:
    path = out / "history_gap.png"
    title = "Clustering of events within a visit is read as an event raising the next one's rate"
    gap = _read(tables, "", "history_gap.csv")
    if gap.empty:
        _empty(path, title, "no run yet")
        return
    gap = gap[
        (gap["scenario"] == "nothing_planted")
        & (gap["fit_by"] == "animal")
        & gap["model"].isin(["B6", "joint"])
    ]
    if gap.empty:
        _empty(path, title, "no nothing-planted run yet")
        return
    kinds = [k for k in KIND_COLORS if k in set(gap["kind"])]
    fig, axes = plt.subplots(
        1,
        len(kinds),
        figsize=(3.4 * len(kinds), 3.4),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    pasts = {
        "same": "#332288",
        "SWR": "#332288",
        "other": "#DDAA33",
        "No SWR": "#DDAA33",
    }
    for ax, kind in zip(axes[0], kinds, strict=True):
        mine = gap[gap["kind"] == kind]
        for (model, past), part in mine.groupby(["model", "past_kind"]):
            part = part.sort_values("point")
            se = part["sd_gap_over_data_sets"].fillna(0.0).to_numpy() / np.sqrt(
                part["n_data_sets"].to_numpy()
            )
            mean = part["mean_gap"].to_numpy()
            ax.plot(
                part["point"],
                np.exp(mean),
                ls="-" if model == "B6" else "--",
                color=pasts[past],
                lw=1,
            )
            ax.fill_between(
                part["point"],
                np.exp(mean - 2 * se),
                np.exp(mean + 2 * se),
                color=pasts[past],
                alpha=0.12,
            )
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("time since the past event ended (s)")
        ax.set_title(
            f"{KIND_LABELS[kind]}\n{int(mine['n_data_sets'].max())} data sets, "
            f"{int(mine['n_units'].max())} animal fits",
            fontsize=SMALL,
        )
    axes[0][0].set_ylabel("fitted over true effect of one past event\n(rate ratio)")
    fig.suptitle(
        f"{title}\nNothing planted; each visit has its own random rate level and the model has no "
        "visit term; band +/- 2 SE over data sets (SIMULATION)",
        fontsize=SMALL + 1,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=pasts["same"],
                label="past event of the same kind (kind model: SWR)",
            ),
            Line2D(
                [],
                [],
                color=pasts["other"],
                label="past event of the other kind (kind model: No SWR)",
            ),
            Line2D([], [], color="0.3", ls="-", label="base model"),
            Line2D([], [], color="0.3", ls="--", label="every term"),
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    _save(fig, path)


# --- 8. The reward's bias per animal --------------------------------------------------------

DESIGN_COLORS = {
    "rule on, every data set": "black",
    "rule on, paired seeds": "#0072B2",
    "rule off, paired seeds": "#E69F00",
    "rule on less off, paired seeds": "#009E73",
}


def reward_bias_by_animal(tables: Path, out: Path) -> None:
    path = out / "reward_bias_by_animal.png"
    title = "Each animal has its own fixed error in the reward effect"
    t = _read(tables, "report", "reward_bias_by_animal.csv")
    if t.empty or "design" not in t:
        _empty(path, title, "no nothing-planted run yet")
        return
    kinds = [k for k in KIND_COLORS if k in set(t["kind"])]
    designs = [d for d in DESIGN_COLORS if d in set(t["design"])]
    off = _offsets(designs)
    animals = sorted(set(t["animal"]))
    groups = [
        (m, animals) for m in ("base model", "every term") if (t["model"] == m).any()
    ]
    n_rows = sum(len(g[1]) + 1.4 for g in groups)
    fig, axes = plt.subplots(
        1,
        len(kinds),
        figsize=(3.6 * len(kinds) + 1, ROW_IN * n_rows * 1.6 + 1.6),
        layout="constrained",
        sharex=False,
    )
    axes = np.atleast_1d(axes)
    for ax, kind in zip(axes, kinds, strict=True):
        where = _grouped_axis([ax], groups)
        if ax is not axes[0]:
            ax.set_yticklabels([])
        part = t[t["kind"] == kind]
        for _, x in part.iterrows():
            y = where[(x["model"], x["animal"])]
            one_fit = x["mean SE of one fit"]
            if x["design"] == "rule on, every data set" and np.isfinite(one_fit):
                ax.add_patch(
                    plt.Rectangle(
                        (-one_fit, y - 0.4),
                        2 * one_fit,
                        0.8,
                        color="0.88",
                        lw=0,
                        zorder=0,
                    )
                )
            se = x["SE of the mean"]
            ax.errorbar(
                [x["mean bias"]],
                [y + off[x["design"]]],
                xerr=None if not np.isfinite(se) else [[2 * se], [2 * se]],
                fmt="o",
                ms=2.5,
                lw=0.8,
                color=DESIGN_COLORS[x["design"]],
            )
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_title(KIND_LABELS[kind])
        ax.set_xlabel(
            "estimate less truth\n("
            + ("log odds" if kind == KIND_MODEL else "log rate ratio")
            + ")"
        )
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=d)
        for d, c in DESIGN_COLORS.items()
        if d in designs
    ]
    handles.append(
        plt.Rectangle((0, 0), 1, 1, color="0.88", label="+/- mean SE of one fit")
    )
    fig.suptitle(
        f"{title}\nNothing planted, animal fits; +/- 2 SE over data sets (SIMULATION)",
        fontweight="bold",
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=min(len(handles), 3),
        frameon=False,
    )
    _save(fig, path)


def draw_all(tables: Path, out: Path, fit_bys=("animal", "day")) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for fit_by in fit_bys:
        for draw in (
            nothing_planted,
            bias_coverage_detection,
            history_curves,
            event_rule,
            kind_model,
        ):
            draw(tables, out, fit_by)
    history_gap(tables, out)
    reward_bias_by_animal(tables, out)
    (out / "missing.txt").write_text("\n".join(MISSING) + "\n")
    print(sorted(p.name for p in out.glob("*.png")), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-by", nargs="+", default=["animal", "day"])
    args = parser.parse_args()
    draw_all(args.tables, args.out, args.fit_by)


if __name__ == "__main__":
    main()
