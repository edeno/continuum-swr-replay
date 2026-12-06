#!/usr/bin/env python
"""Report one event features run: its features per session and per animal.

Reads the per-epoch tables ``scripts/detector_comparison/run_event_features.py`` wrote for the
run's ``ok`` epochs (``features``, ``pair_membership``, ``rejection``) and its
``manifest.json``, the stored ``cells`` and ``directional`` tables of the
inventory comparison run it read, and the memoryless run's candidates.
Writes plain tables, one CSV each, to ``<features run>/report/`` with a
``report.md`` that captions them, and a few figures to
``paper/figures/event_features/<run id>/`` with a ``captions.md``. Design:
``docs/design/replay_detection_comparison/04-event-features.md`` (Initial
report).

The tables, their populations and captions are
``analysis/detector_comparison/feature_report.py``'s; the figures are drawn by
``visualization/feature_report_figures.py``. There are no baseline windows: the
lead dropped the baseline comparison from this stage (2026-10-18), since windows
matched on duration and location but not on spike count measured engagement more
than evidence. The evidence is reported beside the spikes per row.

Every table comes per session (one analyzed epoch, nested in its animal) and
per animal. Counts are summed over each animal's sessions and proportions are
taken from those sums, never averaged over sessions. Every row with a
memoryless or memoryless_criteria inventory and every ``ms_*`` feature carry
``pending`` = "pending the Phase 2 pilot checks", and every caption says so.
The report states counts only.

Usage:
    python scripts/detector_comparison/report_event_features.py --run-id <event features run id>
"""

import argparse
import sys
from collections.abc import Collection
from pathlib import Path

import matplotlib

from continuum_swr_replay.analysis.detector_comparison import feature_run
from continuum_swr_replay.analysis.detector_comparison.feature_report import (
    FIGURE_CAPTIONS,
    TABLE_CAPTIONS,
    never_missing,
    report_tables,
)
from continuum_swr_replay.analysis.detector_comparison.feature_run import (
    read_inputs,
)
from continuum_swr_replay.analysis.detector_comparison.report_inputs import (
    PENDING_SENTENCE,
    read_run,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
)
from continuum_swr_replay.paths import (
    event_features_root,
    figure_dir,
    inventory_comparison_root,
)
from continuum_swr_replay.paths import (
    memoryless_root as memoryless_runs_root,
)
from continuum_swr_replay.runs.cli import add_run_id_argument
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.feature_report_figures import draw_figures

PRODUCED_BY = produced_by(__file__)


def report_figure_root() -> Path:
    """Where the report's figures go, one folder per run id."""
    return figure_dir() / "event_features"


REPORT_DIR = "report"
"""The report's folder inside the run's."""
BOUNDARY_TABLES = ("boundary_offsets", "match_strength", "recount")
"""The inventory comparison report's tables for the boundaries, linked from
``report.md``."""


def write_report(
    run_dir: Path,
    figure_root: Path,
    *,
    inventory_root: Path | None = None,
    memoryless_root: Path | None = None,
    analyzed: Collection[str] | None = None,
) -> dict[str, list[Path]]:
    """Write the run's report tables, figures and captions.

    Tables go to ``run_dir/report/``; figures and ``captions.md`` to
    ``figure_root/<run id>/``, so runs do not overwrite each other.

    Parameters
    ----------
    run_dir : Path
        The event features run's folder.
    figure_root : Path
    inventory_root, memoryless_root : Path, optional
        Where the comparison and memoryless runs are;
        ``paths.inventory_comparison_root()`` and ``paths.memoryless_root()``
        by default.
    analyzed : collection of str, optional
        The analyzed epochs; the epoch register's by default.

    Returns
    -------
    dict
        ``tables`` and ``figures``: the paths written.
    """
    if inventory_root is None:
        inventory_root = inventory_comparison_root()
    if memoryless_root is None:
        memoryless_root = memoryless_runs_root()
    analyzed = analyzed_epoch_ids() if analyzed is None else analyzed
    manifest, tables = read_run(run_dir, feature_run.TABLE_DTYPES)
    tables |= read_inputs(manifest, inventory_root, memoryless_root)
    out = report_tables(manifest, tables)
    run_id = run_dir.name
    figure_dir = figure_root / run_id
    report_dir = run_dir / REPORT_DIR
    report_dir.mkdir(exist_ok=True)
    # a table or figure an earlier version of the report wrote, and this one
    # does not, must not stand beside it
    for stale in report_dir.glob("*.csv"):
        if stale.stem not in out:
            stale.unlink()
    table_paths = []
    for name, frame in out.items():
        path = report_dir / f"{name}.csv"
        frame.to_csv(path, index=False, float_format="%.10g")
        table_paths.append(path)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for stale in figure_dir.glob("*.png"):
        if stale.name not in FIGURE_CAPTIONS:
            stale.unlink()
    figure_paths = draw_figures(out, figure_dir, run_id)

    settings = manifest["settings"]
    inventory_run = settings["input_runs"]["inventory"]
    boundary_dir = inventory_root / inventory_run / "report"
    status = out["epochs"].status.value_counts()
    outside = len(set(analyzed) - set(manifest["epochs"]))
    lines = [
        f"# Event features report: run {run_id}",
        "",
        f"Written by `{PRODUCED_BY}` from the per-epoch tables of `{run_dir}` "
        f"({status.get('ok', 0)} ok epochs, {status.get('failed', 0)} failed, "
        f"and {outside} analyzed epochs of the epoch register outside the run), "
        f"the cells and directional tables of inventory comparison run "
        f"{inventory_run} and the candidates of memoryless run "
        f"{settings['input_runs']['memoryless']}, read through SWR source "
        f"{settings['swr_source']}. It states counts and makes no claim.",
        "",
        PENDING_SENTENCE,
        "",
        "## What is unknown",
        "",
        f"- **Tracking confidence**: {settings['tracking_confidence']}.",
        "- **The Widloski columns** are pending the Phase 2 pilot checks: the "
        "memoryless and memoryless_criteria inventories (the Widloski-style "
        "detector), the populations tested against them, and every ms_* "
        "feature, which reads that detector's window posteriors. No claim is "
        "made from them.",
        "- **No baseline**: the lead dropped the baseline windows (2026-10-18), "
        "pending a design matched on spike count, so the evidence score is read "
        "beside the spikes per row and against nothing.",
        "- **Unknown memberships** are their own populations (unknown_by:<B>, "
        "<cell>:unknown) with their reasons, never counted as unmatched.",
        "",
        "## Boundaries",
        "",
        "Signed onset and offset differences, agreement under stricter match "
        "rules, one-to-many matches and the fragment-merge recount are not "
        f"recomputed here; inventory comparison run {inventory_run} reports them:",
        "",
        *(
            f"- `{boundary_dir / f'{name}_{level}.csv'}`"
            + (
                ""
                if (boundary_dir / f"{name}_{level}.csv").exists()
                else " (not found)"
            )
            for name in BOUNDARY_TABLES
            for level in ("by_session", "by_animal")
        ),
        "",
        "## Tables",
        "",
    ]
    dropped = never_missing(out["missing_by_animal"])
    for name, caption in TABLE_CAPTIONS.items():
        if name == "missing_by_session":
            caption += (
                " Left out here, missing in no session: "
                f"{', '.join(dropped) or 'none'}."
            )
        lines += [f"### `{name}.csv` ({len(out[name])} rows)", "", caption, ""]
    lines += ["## Figures", ""]
    for name, caption in FIGURE_CAPTIONS.items():
        lines += [f"### `{figure_dir / name}`", "", caption, ""]
    (report_dir / "report.md").write_text("\n".join(lines))
    captions = [f"# Event features figures: run {run_id}", ""]
    for name, caption in FIGURE_CAPTIONS.items():
        captions += [f"## `{name}`", "", caption, ""]
    (figure_dir / "captions.md").write_text("\n".join(captions))
    return {"tables": table_paths, "figures": figure_paths}


def main(argv: list[str] | None = None) -> None:
    # CPU only: the package imports JAX, which the report never needs
    matplotlib.use("Agg")
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_id_argument(
        parser,
        required=True,
        help="The event features run's folder name, under "
        "replay_detection_comparison/event_features/.",
    )
    args = parser.parse_args(argv)
    # where the event features runs are
    run_dir = event_features_root() / args.run_id
    if not (run_dir / "manifest.json").exists():
        sys.exit(f"No event features run manifest at {run_dir}.")
    written = write_report(
        run_dir,
        report_figure_root(),
        inventory_root=inventory_comparison_root(),
        memoryless_root=memoryless_runs_root(),
        analyzed=analyzed_epoch_ids(),
    )
    print(
        f"{len(written['tables'])} tables -> {run_dir / REPORT_DIR}; "
        f"{len(written['figures'])} figures -> {report_figure_root() / args.run_id}",
        flush=True,
    )


if __name__ == "__main__":
    main()
