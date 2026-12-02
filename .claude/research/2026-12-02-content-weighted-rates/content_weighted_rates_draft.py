"""Draft, model-free: content-weighted rates on the real data.

Reads the rate run ``paths.RATE_SERIES_RUN`` (its cohorts) and the content
run ``real-draft3__response-real`` (its cohorts), both READ ONLY, and writes
under this folder's ``out/``: the content-weighted rates of every animal and
both kinds on the arrival and the leaving clocks, their summary over the
animals, the event-set comparison of the two runs, and one draft figure
(2 x 2: rows the kinds, columns current-arm and remote content, over the time
since arrival, rewarded solid and unrewarded dashed).

Before drawing it asserts that, per animal and kind, the two-way rates add up
to Figure 4 a, b's observed rates (``plain_rates.observed_rates`` of the run's
``reward_effect_curves``) in every cell, with the same events and at-risk
seconds.

Run from the worktree root:
    taskset -c 60-63 env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src \
        JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python <this file>
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content.plain_shares import (  # noqa: E402
    ARM_CLASSES,
    event_class_shares,
)
from continuum_swr_replay.analysis.replay_models.rate.content_weighted_rates import (  # noqa: E402
    REMOTE,
    content_weighted_rates,
    match_events_to_bins,
    summarize_content_weighted_rates,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (  # noqa: E402
    observed_rates,
)
from continuum_swr_replay.visualization.palettes import COLORS  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    ANIMAL_ALPHA,
    ANIMAL_LW,
    MEAN_LW,
    log_time_axis,
    set_title,
)

CONTENT_RUN = "real-draft3__response-real"
ANIMALS = ("chimi", "j16", "peanut", "senor", "wilbur")
KINDS = {"No SWR": "no_swr", "SWR": "swr"}
STATE_STYLES = {"rewarded": "-", "unrewarded": "--"}
OUT = Path(__file__).resolve().parent / "out"


def _load(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle)


def event_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """One session's events: ``event_id``, ``event_start_s`` and the shares on
    the six classes (``plain_shares.event_class_shares``)."""
    shares = event_class_shares(rows)
    start = rows.groupby(cs.UNIT)[cs.EVENT_START].first()
    shares["event_start_s"] = start.reindex(shares[cs.UNIT]).to_numpy()
    return shares


def compare_event_sets(rate_cohort: dict, content: dict) -> dict:
    """The counted starts of the rate run and the content run's events, per
    session, and whether every event matches one counted start."""
    n_rate = sum(int(r.rows["count"].sum()) for r in rate_cohort.values())
    n_content = sum(int(rows[cs.UNIT].nunique()) for rows in content.values())
    only_one_side = sorted(set(rate_cohort) ^ set(content))
    problems = []
    for key in sorted(set(rate_cohort) & set(content)):
        try:
            match_events_to_bins(
                rate_cohort[key].rows, event_shares(content[key]), where=str(key)
            )
        except ValueError as error:
            problems.append(str(error))
    return {
        "rate_events": n_rate,
        "content_events": n_content,
        "sessions_rate": len(rate_cohort),
        "sessions_content": len(content),
        "sessions_on_one_side_only": len(only_one_side),
        "sessions_not_matched": len(problems),
        "first_problem": problems[0] if problems else "",
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rate_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    content_dir = paths.content_series_root() / CONTENT_RUN
    tables, comparison = {"arrival": [], "leaving": []}, []
    for animal in ANIMALS:
        for kind, stem in KINDS.items():
            rate_cohort = _load(rate_dir / "cohorts" / f"{animal}__{stem}.pkl")
            rate_cohort = rate_cohort["cohort"]
            content = _load(content_dir / "cohorts" / f"{animal}__{stem}.pkl")
            content = content["cohort"]
            comparison.append(
                {"animal": animal, "kind": kind}
                | compare_event_sets(rate_cohort, content)
            )
            shares = {key: event_shares(rows) for key, rows in content.items()}
            for axis in tables:
                tables[axis].append(
                    content_weighted_rates(rate_cohort, shares, ARM_CLASSES, axis=axis)
                )
    comparison = pd.DataFrame(comparison)
    comparison.to_parquet(OUT / "event_set_comparison.parquet")
    print(comparison.drop(columns="first_problem").to_string())
    for axis, parts in tables.items():
        rates = pd.concat(parts, ignore_index=True)
        rates.to_parquet(OUT / f"content_weighted_rates_{axis}.parquet")
        summarize_content_weighted_rates(rates).to_parquet(
            OUT / f"content_weighted_rates_{axis}_over_animals.parquet"
        )
    rates = pd.read_parquet(OUT / "content_weighted_rates_arrival.parquet")
    check_against_figure04(rates, rate_dir)
    summary = summarize_content_weighted_rates(rates)
    draw(rates, summary)
    print_cells(summary)


def check_against_figure04(rates: pd.DataFrame, rate_dir: Path) -> None:
    """Per animal, kind, state and cell: the two-way rates add up to the
    observed rate of Figure 4 a, b, with its events and at-risk seconds."""
    curves = pd.read_parquet(rate_dir / "summaries" / "reward_effect_curves.parquet")
    observed = observed_rates(curves)
    two_way = rates[rates["grouping"] == "two_way"]
    keys = ["animal", "kind", "state", "cell"]
    summed = two_way.groupby(keys).agg(
        rate=("rate", lambda r: r.sum(min_count=1)),
        events=("events", "first"),
        at_risk_s=("at_risk_s", "first"),
        content_events=("content_events", "sum"),
        why=("why_no_rate", "first"),
    )
    joined = observed.set_index(keys).join(summed, rsuffix="_weighted", how="outer")
    assert len(joined) == len(observed) == len(summed), "the cells differ"
    assert np.array_equal(joined["events"], joined["events_weighted"])
    assert np.allclose(joined["at_risk_s"], joined["at_risk_s_weighted"], atol=1e-9)
    assert (joined["why_no_rate"] == joined["why"]).all()
    assert np.allclose(
        joined["rate"], joined["rate_weighted"], rtol=0, atol=1e-12, equal_nan=True
    )
    assert np.allclose(joined["content_events"], joined["events"], atol=1e-8)
    with_rate = np.isfinite(joined["rate"]).sum()
    print(
        f"identity with Figure 4 a, b: {len(joined)} cells (animal x kind x state "
        f"x cell), {with_rate} with a rate; max |rate difference| "
        f"{np.nanmax(np.abs(joined['rate'] - joined['rate_weighted'])):.2e}; "
        f"events equal, at-risk seconds equal"
    )


def draw(rates: pd.DataFrame, summary: pd.DataFrame) -> None:
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.0), sharex=True, sharey=True)
    contents = {"current": "Current-arm content", REMOTE: "Remote content"}
    for i, kind in enumerate(KINDS):
        color = COLORS[kind]
        for j, (content, label) in enumerate(contents.items()):
            ax = axes[i, j]
            for state, style in STATE_STYLES.items():
                pick = (
                    (summary["kind"] == kind)
                    & (summary["state"] == state)
                    & (summary["grouping"] == "two_way")
                    & (summary["content"] == content)
                )
                over = summary[pick & np.isfinite(summary["estimate"])]
                over = over.sort_values("cell")
                drawn = rates[
                    (rates["kind"] == kind)
                    & (rates["state"] == state)
                    & (rates["grouping"] == "two_way")
                    & (rates["content"] == content)
                    & rates["cell"].isin(over["cell"])
                ]
                for _, rows in drawn.groupby("animal"):
                    rows = rows.sort_values("cell")
                    ax.plot(
                        rows["point"],
                        rows["rate"],
                        ls=style,
                        color=color,
                        lw=ANIMAL_LW,
                        alpha=ANIMAL_ALPHA,
                    )
                ax.plot(
                    over["point"], over["estimate"], ls=style, color=color, lw=MEAN_LW
                )
            log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "Time since arrival (s)")
            if j == 0:
                ax.set_ylabel(f"{kind}: content per\nat-risk second")
            set_title(ax, f"{kind} events, {label.lower()}")
            if i == 0:
                ax.set_xlabel("")
    top = max(max(line.get_ydata(), default=0) for ax in axes.flat for line in ax.lines)
    axes[0, 0].set_ylim(0, 1.05 * top)
    axes[0, 1].plot([], [], "k-", label="Rewarded")
    axes[0, 1].plot([], [], "k--", label="Unrewarded")
    axes[0, 1].legend(frameon=False, loc="upper right")
    fig.suptitle("DRAFT, model-free: content-weighted event rates", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "content_weighted_rates_draft.png", dpi=200)


def print_cells(summary: pd.DataFrame) -> None:
    pick = summary[summary["grouping"] == "two_way"]
    points = np.sort(pick["point"].unique())
    chosen = [points[np.abs(points - t).argmin()] for t in (2.0, 3.0, 5.0)]
    rows = pick[pick["point"].isin(chosen) & pick["state"].isin(STATE_STYLES)]
    table = rows.pivot_table(
        index=["kind", "content", "point"], columns="state", values="estimate"
    )
    table["ratio"] = table["rewarded"] / table["unrewarded"]
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
