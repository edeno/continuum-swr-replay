#!/usr/bin/env python
"""Point-process model checking for the per-bin ladder (Family B).

Treats the replay event train as a point process and checks it as one. The
scalar goodness-of-fit (``ks_statistic``, ``ks_within_band``, ``dispersion``,
``cv_bits_per_event``) for every fit already lives in
``models_per_bin_rate/all_models.pkl`` (emitted per fit by
``model_checks.time_rescaling_check``);
this script *reads* those to tell the model-checking story up the ladder, and
re-fits a couple of example sessions inline to render the diagnostic quartet
(KS, Q-Q, rescaled-ISI autocorrelation, cumulative point-process residuals).

The checks and their plots come from ``analysis/replay_models/rate/model_checks.py``
and ``visualization/model_check_plots.py`` (the time-rescaling math itself from
``non_local_detector.model_checking.sorted_spikes``).

Usage:
    uv run python scripts/replay_models/rate/plot_model_checking.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from continuum_swr_replay.analysis.event_definition.analyzed_time import (  # noqa: E402
    require_swr_source,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (  # noqa: E402
    select_stop_cohort,
)
from continuum_swr_replay.analysis.replay_models.model_specs import (  # noqa: E402
    MODEL_PER_BIN_RATE,
    STOP_COVARIATES,
)
from continuum_swr_replay.analysis.replay_models.per_bin_design import (  # noqa: E402
    attach_is_swr_to_onsets,
)
from continuum_swr_replay.analysis.replay_models.rate.duration_aware_history import (  # noqa: E402
    attach_event_ends,
)
from continuum_swr_replay.analysis.replay_models.rate.per_bin_rate_ladder import (  # noqa: E402
    ladder_design,
)
from continuum_swr_replay.analysis.replay_models.rate.per_bin_rate_model import (  # noqa: E402
    fit_per_bin_rate_model,
    freeze_per_bin_cohort,
)
from continuum_swr_replay.analysis.replay_models.rate.rate_fit_statistics import (  # noqa: E402
    arrival_window_statistics,
    ladder_fit_statistics,
    model_checking_examples,
)
from continuum_swr_replay.paths import (
    figure_dir,
    model_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.cli import fit_figure_parser  # noqa: E402
from continuum_swr_replay.runs.fit_provenance import (  # noqa: E402
    require_fresh_inputs,
)
from continuum_swr_replay.tables.covariate_registry import (  # noqa: E402
    require_covariate_schema,
)
from continuum_swr_replay.tables.io import read_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization.figure_utilities import (
    save_figure,  # noqa: E402
)
from continuum_swr_replay.visualization.model_check_plots import (  # noqa: E402
    plot_model_check_quartet,
)


def all_models_path() -> Path:
    """The per-bin ladder's fitted bundle, ``all_models.pkl``."""
    return model_dir("per_bin_rate") / "all_models.pkl"


def all_models_input_paths() -> dict[str, Path]:
    """The tables fit_per_bin_rate_models.py fit all_models.pkl on; checked against
    the artifact's provenance sidecar before the fitted GOF columns are read. Under
    ``paths.replay_content_dir()``, read when called.
    """
    rc = replay_content_dir()
    return {
        "stop_table": table_path("stop_table", rc),
        "event_onset_table": table_path("event_onset_table", rc),
        "event_table": table_path("event_table", rc),
    }


SC = list(SESSION_COLUMNS)
# The two clocks are two ladders, not one. An arrival rung is fit to the
# arrival window — a strict subset of the frozen cohort's rows — so its AIC,
# deviance, dispersion and held-out likelihood are on a different row set from
# every stop-clock rung's. Drawn on one continuous axis they read as further
# steps of the same ladder, which is exactly the comparison that is invalid, so
# they are plotted after a marked gap with the two groups labeled.
STOP_LADDER = [n for n, s in MODEL_PER_BIN_RATE.items() if s.time_clock == "stop"]
ARRIVAL_LADDER = [n for n, s in MODEL_PER_BIN_RATE.items() if s.time_clock == "arrival"]
# Gap in x units between the last stop rung and the first arrival rung.
CLOCK_GAP = 1.0
FULL = "M7r_time_histcos_rew"
# The arrival rungs are fit on the arrival window, which is not a neutral
# subset: it need not keep the same share of each population's event bins, so a
# BETWEEN-population arrival comparison is confounded by retention. The order
# differs between fits (the in-transit cohort keeps more non-SWR bins).
# The shares are the runner's own tallies, ``fits.attrs["arrival_clock_cohort"]``:
# per population, the event bins (bins with ``count > 0``) of the frozen cohort
# that the window kept. ``per_bin_rate_cohort_audit.csv`` cannot give them: it
# counts stops. A fit without the tallies gets the warning in words only.
_ARRIVAL_RETENTION_TEMPLATE = (
    "arrival rungs are read on a different row set — the arrival window keeps "
    "{shares}, so between-population arrival differences are partly retention"
)
ARRIVAL_RETENTION_NOTE = (
    "arrival rungs are read on a different row set — the arrival window can keep "
    "different shares of SWR and of non-SWR non-local event bins, so "
    "between-population arrival differences can be partly retention"
)


def arrival_retention_note(fits: pd.DataFrame) -> str:
    """The arrival-window retention warning, with the SWR and non-SWR shares.

    Parameters
    ----------
    fits : pd.DataFrame
        ``all_models.pkl``; ``attrs["arrival_clock_cohort"]`` holds, per
        population, the arrival-clock tallies
        ``rate_fit_statistics.arrival_window_statistics`` reads.

    Returns
    -------
    str
        "... keeps 95 % of SWR event bins vs 88 % of non-SWR non-local event
        bins ...", the
        shares of the ``swr`` and ``non_local_no_swr`` populations in whole
        percent; the words-only :data:`ARRIVAL_RETENTION_NOTE` when the fit
        carries no tallies.
    """
    cohort = fits.attrs.get("arrival_clock_cohort")
    if not cohort:
        return ARRIVAL_RETENTION_NOTE
    share = {
        population: 100 * arrival_window_statistics(cohort[population])["event_share"]
        for population in ("swr", "non_local_no_swr")
    }
    return _ARRIVAL_RETENTION_TEMPLATE.format(
        shares=(
            f"{share['swr']:.0f} % of SWR event bins vs "
            f"{share['non_local_no_swr']:.0f} % of non-SWR non-local event bins"
        )
    )


def _ladder_positions() -> tuple[np.ndarray, np.ndarray, float]:
    """x positions for the stop rungs, the arrival rungs, and the gap between."""
    stop_x = np.arange(len(STOP_LADDER), dtype=float)
    boundary = len(STOP_LADDER) - 1 + CLOCK_GAP / 2
    arrival_x = (
        len(STOP_LADDER) - 1 + CLOCK_GAP + np.arange(len(ARRIVAL_LADDER), dtype=float)
    )
    return stop_x, arrival_x, boundary


def plot_gof_ladder(df: pd.DataFrame) -> None:
    """GOF metrics up the ladder, one line per population.

    The stop-clock and arrival-clock rungs are drawn as two SEPARATE line
    segments either side of a labeled gap: they are fit to different rows, so a
    line joining them would assert a ladder step that does not exist. Each
    point is ``rate_fit_statistics.ladder_fit_statistics``' summary of the
    rung's fits.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    stop_x, arrival_x, boundary = _ladder_positions()
    ladder = ladder_fit_statistics(df)
    metrics = [
        ("ks_band_fraction", "fraction KS within band"),
        ("ks_statistic_median", "median KS statistic"),
        ("dispersion_median", "median dispersion (Poisson=1)"),
        ("cv_bits_median", "median CV bits/event vs M0 (finite scores)"),
    ]
    for ax, (col, label) in zip(axes.flat, metrics, strict=True):
        for i, oc in enumerate(
            ["swr", "non_local", "non_local_swr", "non_local_no_swr"]
        ):
            for rungs, xs in ((STOP_LADDER, stop_x), (ARRIVAL_LADDER, arrival_x)):
                vals = [
                    ladder.loc[(m, oc), col] if (m, oc) in ladder.index else np.nan
                    for m in rungs
                ]
                ax.plot(
                    xs,
                    vals,
                    marker="o",
                    color=f"C{i}",
                    label=oc if rungs is STOP_LADDER else None,
                )
        ax.axvline(boundary, color="0.4", ls="--", lw=1.0)
        ax.set_xticks([*stop_x, *arrival_x])
        ax.set_xticklabels(
            [*STOP_LADDER, *ARRIVAL_LADDER], rotation=60, ha="right", fontsize=7
        )
        ax.set_ylabel(label)
        # Above the axes frame (x in data units, y in axes units) so the labels
        # cannot land on top of a line: the dispersion panel is nearly flat and
        # its data reach the top of the axes.
        for xpos, text in (
            (stop_x[0], "stop clock"),
            (
                arrival_x[0],
                "arrival clock (different rows — not a further ladder step)",
            ),
        ):
            ax.text(
                xpos,
                1.01,
                text,
                transform=ax.get_xaxis_transform(),
                fontsize=7,
                va="bottom",
                color="0.4",
                clip_on=False,
            )
        if col == "dispersion_median":
            ax.axhline(1, color="0.5", ls=":")
        if col == "cv_bits_median":
            ax.axhline(0, color="0.5", ls=":")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Point-process GOF up the per-bin ladder\n" + arrival_retention_note(df),
        y=1.06,
        fontsize=10,
    )
    fig.tight_layout()
    out = figure_dir("rate") / "model_checking_ladder.png"
    save_figure(
        fig, out.stem, base_dir=out.parent, dpi=150, formats=["png"], transparent=False
    )
    plt.close(fig)
    print(f"saved {out}")


def _refit_session(
    stop: pd.DataFrame,
    onsets: pd.DataFrame,
    keys: tuple,
    outcome: str,
    stop_cohort: str,
) -> tuple[pd.DataFrame, dict | None]:
    """Rebuild one session's design and full-model fit for the diagnostic plots.

    The fit is the published one: the stops of the fit's ``stop_cohort``
    (``select_stop_cohort``), and the cohort frozen over the whole ladder's
    columns, as ``per_bin_rate_ladder.fit_ladder_session`` freezes it.

    Carries ``stop_start`` as an extra covariate (ignored by the fit) so the
    drift panel can order bins by true within-session time -- ``stop_id`` is a
    hash, not a temporal key.
    """
    stop, _ = select_stop_cohort(stop, cohort=stop_cohort)
    mask = pd.Series(True, index=stop.index)
    for c, v in zip(SC, keys, strict=True):
        mask &= stop[c] == v
    stops_g = stop[mask]
    om = pd.Series(True, index=onsets.index)
    for c, v in zip(SC, keys, strict=True):
        om &= onsets[c] == v
    # the bins the published fits used: the runner's own design (excluded
    # time, the ladder's history window, the at-risk bins)
    design = ladder_design(
        stops_g,
        onsets[om],
        outcome,
        stop_covariates=(*STOP_COVARIATES, "stop_start"),
    )
    # ONE cohort for the whole ladder, as the runner freezes it: a stop missing
    # another rung's column (the arrival clock) is not in the published fit.
    design, _ = freeze_per_bin_cohort(design, MODEL_PER_BIN_RATE.values())
    fit = fit_per_bin_rate_model(design, MODEL_PER_BIN_RATE[FULL])
    return design, fit


def plot_example_quartet(
    design: pd.DataFrame, fit: dict, title: str, fname: str
) -> None:
    """KS / Q-Q / rescaled-ISI autocorr / cumulative-residual diagnostic quartet."""
    predicted = fit["predicted"]
    bins = design.loc[predicted.index].assign(expected_count=predicted)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    # Order by true within-session time (stop_start, then bin): stop_id is a
    # hash, so sorting by it would scramble the cross-stop residual drift. Each
    # stop_start is unique, so same-stop bins stay contiguous.
    plot_model_check_quartet(
        axes, bins, order=("stop_start", "binj"), piece="stop_id", lag_max=50
    )

    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    out = figure_dir("rate") / fname
    save_figure(
        fig, out.stem, base_dir=out.parent, dpi=150, formats=["png"], transparent=False
    )
    plt.close(fig)
    print(f"saved {out}")


def _print_ladder_table(ladder: pd.DataFrame) -> None:
    print("\n=== GOF up the ladder (outcome=non_local) ===")
    for header, rungs in (
        ("stop clock", STOP_LADDER),
        (
            "arrival clock (fit on the arrival window — not comparable with "
            "the rows above)",
            ARRIVAL_LADDER,
        ),
    ):
        print(f"-- {header}")
        print(
            f"{'model':30s} {'ks_band':>8s} {'ks_med':>8s} "
            f"{'disp_med':>9s} {'bits_med':>9s}"
        )
        for m in rungs:
            if (m, "non_local") in ladder.index:
                row = ladder.loc[(m, "non_local")]
                print(
                    f"{m:30s} {row.ks_band_fraction:8.2f} "
                    f"{row.ks_statistic_median:8.3f} "
                    f"{row.dispersion_median:9.3f} "
                    f"{row.cv_bits_median:9.3f}"
                )


def build_parser() -> argparse.ArgumentParser:
    """Command-line parser (also the provenance gate's opt-out)."""
    return fit_figure_parser(__doc__)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    all_models, inputs = all_models_path(), all_models_input_paths()
    require_fresh_inputs(all_models, inputs, allow_stale=args.allow_stale)
    df = pd.read_pickle(all_models)
    figure_dir("rate").mkdir(parents=True, exist_ok=True)

    plot_gof_ladder(df)
    ladder = ladder_fit_statistics(df)
    _print_ladder_table(ladder)

    # --- GOF sanity: assert only what the data actually supports ---
    ks0 = ladder.loc[("M0_const", "non_local"), "ks_band_fraction"]
    ksf = ladder.loc[(FULL, "non_local"), "ks_band_fraction"]
    assert ks0 < ksf, f"expected M0 KS-band frac < {FULL} ({ks0:.2f} !< {ksf:.2f})"
    print(
        f"\nKS calibration improves up the ladder: M0_const={ks0:.2f} -> {FULL}={ksf:.2f}"
    )

    # Honest reporting of where the textbook narrative does NOT hold:
    bits = ladder.xs("non_local", level="outcome")["cv_bits_median"]
    print(
        "CV bits/event: time block helps (M5_time={:.3f}); the raised-cosine "
        "self-history block costs held-out likelihood (M3r_histcos={:.3f}) -- "
        "in-sample KS improves but cv_bits drops. Dispersion stays ~{:.2f} "
        "(underdispersed at sparse 15 ms bins), so the dispersion->1 "
        "expectation does not apply here.".format(
            bits["M5_time"],
            bits["M3r_histcos"],
            ladder.loc[(FULL, "non_local"), "dispersion_median"],
        )
    )

    # --- per-event-type model-checking face of the dissociation ---
    print(f"\n=== fit quality by population (model={FULL}) ===")
    for oc in ["swr", "non_local_swr", "non_local_no_swr"]:
        row = ladder.loc[(FULL, oc)]
        print(
            f"  {oc:18s}: ks_band={row.ks_band_fraction:.2f} "
            f"bits/event_med={row.cv_bits_median:.3f} n={int(row.n_fitted)}"
        )

    # --- example-session diagnostic quartets (inline refit) ---
    stop = read_table(inputs["stop_table"])
    onset_table = read_table(inputs["event_onset_table"])
    event_table = read_table(inputs["event_table"])
    require_covariate_schema(stop, table="stop")
    require_covariate_schema(onset_table, table="event_onset")
    require_covariate_schema(event_table, table="event")
    require_swr_source(stop, what=str(inputs["stop_table"]))
    require_swr_source(onset_table, what=str(inputs["event_onset_table"]))
    require_swr_source(event_table, what=str(inputs["event_table"]))
    onsets = attach_event_ends(
        attach_is_swr_to_onsets(onset_table, event_table), event_table
    )
    examples = model_checking_examples(
        df[(df.outcome == "non_local") & (df.model == FULL)]
    )
    if not examples:
        print("No fitted non_local M7 sessions; skipping example quartets.")
        return
    (stop_cohort,) = df["stop_cohort"].unique()
    for tag, keys in examples.items():
        design, fit = _refit_session(stop, onsets, keys, "non_local", stop_cohort)
        if fit is None:
            print(f"  ({tag} example {keys} did not fit; skipped)")
            continue
        label = "_".join(map(str, keys))
        plot_example_quartet(
            design,
            fit,
            f"{FULL} GOF — non_local — {label} ({tag})",
            f"model_checking_example_{tag}.png",
        )


if __name__ == "__main__":
    main()
