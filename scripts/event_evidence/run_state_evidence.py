#!/usr/bin/env python
"""Held-out spike evidence for each decoder state, on every canonical HPC decode.

Does each state capture what it claims, judged by spikes that did not choose
the location? The method, its evidence columns and its caveats are in
``continuum_swr_replay.analysis.event_evidence.state_evidence``; this runner feeds
it one epoch at a time and summarizes the pooled result.

Per epoch:

1. **Decode.** ``{epoch}_results.nc`` must carry the ``decode_masks`` of the
   configured SWR source's runs (``saved_decode_masks``): a decode made before
   R11 is refused before anything is loaded. ``{epoch}_80_data_over_time.pkl``,
   read through the SWR source (``analyzed_time.with_swr_source``), gives the time
   axis, head position and speed, linear position and the four state
   probabilities; its own non-local event labels, as the decoder wrote them
   (before the analyzed-time rule), give the event bins the running-only
   encodings leave out. ``{epoch}_detector.pkl`` gives the fitted encoding
   model and ``no_spike_rate``. The probabilities must be finite and sum to 1.
2. **Windows.** Each state's confident bouts and their matched windows, and the
   calibration windows (``build_windows``), seeded by ``(SEED, epoch_id)``. A
   bin in excluded time (``analyzed_time.excluded_intervals``: the artifact mask
   widened by 0.3 s) is in no regime, so every window lies wholly outside it:
   the decode set the mask's bins missing (their stored log-likelihood is 0),
   and their spikes are an artifact's.
3. **Marks** and the decode's masks, through the project's loader
   (``load_data``; read-only Spyglass) and ``decode_masks.hpc_decode_masks``,
   as the decoder built them: the training bins leave out the Kay inventory's
   events and the artifact mask, and the mask's bins are missing. Its time axis
   must be the decode's, and refitting the encoding model on it with those
   training bins must reproduce the stored one exactly, so the marks are the
   decode's.
4. **Encodings** (``state_evidence.running_only_masks``): running-only refits (head speed
   above 4 cm/s), on every running bin and on each fold of alternating 30 s
   blocks (``time_folds``), leaving out running bins within two bins of a
   decoded non-local event bin (one the analyzed-time rule drops included) and
   the decode's missing bins; no event bin may be in the library's padded
   training span of any of them (``training_spike_bins``).
   The canonical encoding is the decode's own.
5. **Per-tetrode terms** for the spikes in the scored bins, one encoding at a
   time. Checked twice: summed over all tetrodes the canonical terms reproduce
   the stored ``results.nc`` log-likelihood on 2000 sampled bins, and every
   encoding's terms reproduce the library's own likelihood
   (``event_likelihood``) on a 200-bin block. Real place bins whose stored
   occupancy is above 0 and below ``UNDERFLOW_OCCUPANCY_FLOOR`` (float32
   subnormals where the animal never went; a GPU decode keeps them, the CPU
   flushes them) are left out of both comparisons and of every encoding's MAP_S
   choice (``subnormal_occupancy_bin_mask``). A bin with an occupancy of exactly
   0 is not: both devices read ``occupancy > 0`` as False and agree there. The
   left-out bins are listed in the validation record (``underflowed_bins``: the
   floor, the count, the bins), and a window whose choice would have been one is
   scored on the remaining bins and marked (``*_mapS_left_out_runs``,
   ``*_mapSr_left_out_runs``) and counted (``windows.left_out_selection``). With
   none, the outputs are unchanged.
6. **Evidence** under every encoding (``window_evidence``), 10 seeded tetrode
   half-partitions x 2 directions. The primary, ``runcv_``, takes each window
   from the fold model without its center bin (``held_out_evidence``), so a
   window's own spikes are not in the model that scores it.

It writes ``per_epoch/{epoch}_windows.parquet`` (one row per window; columns
``runcv_*`` for the primary, time-held-out running-only encoding, ``run_*`` for
the running-only encoding fit on every running bin and ``can_*`` for the
canonical one; ``cv_fold`` and ``cv_insample_share``) and
``per_epoch/{epoch}_validation.json``. An epoch whose decode files are
missing is recorded as skipped with that reason; one that fails a check, or
any step, as failed with its error, and the rest run. Each epoch's record
holds the code's commit and dirty flag and every decode file's path, size and
``mtime_ns``. A rerun reuses an epoch only when all of them match, the run
settings match and neither tree has uncommitted changes (``reuse_reason``);
otherwise, or with ``--overwrite``, it recomputes it and logs why.

Without ``--epochs`` the epochs are every ``*_HPC`` epoch with a canonical
decode file in ``--decode-dir`` (``canonical_epochs``); coverage against the
canonical epoch list is the audit's job, not this script's.

Then, over every epoch written: ``bout_stats.csv``, ``calibration_stats.csv``,
``trend_stats.csv``, ``rate_calibration.csv`` and ``silence_stats.csv``
(``summarize_state_evidence``), three figures (bouts against matched windows,
calibration curves, coordinated silence), ``manifest.json`` (settings,
provenance and every epoch's record) and a ``README.md`` with the caveats.
``--window-level-stats`` adds the window-level columns (``*_window_level``),
which treat windows as independent and serve only to compare with the
prototype; they take most of a summary's time (about an hour for every epoch).

It writes nothing outside ``--output-dir``. Per-epoch logs go to its ``logs/``.

Without ``--cuda_visible_devices`` the epochs run one after another in this
process. With it they run in parallel, as the memoryless detector's runner
(``scripts/detection/run_memoryless_detection.py``) and the decoders run them: a
dask ``LocalCUDACluster`` with one worker per listed GPU runs one epoch per task
(``runs.gpu_cluster.cuda_cluster``), each worker with its share of this
process's CPUs for BLAS and OpenMP. Every process that runs JAX, the workers or
this process without a device list, runs XLA deterministically and with Triton
GEMM off: ``--xla_gpu_deterministic_ops=true`` and
``--xla_gpu_enable_triton_gemm=false`` are added to the ``XLA_FLAGS`` it
inherits (``runs.device.xla_flags``). The run settings record those flags, so a
rerun under other flags recomputes its epochs. A device list is refused when
``dask_cuda`` is not importable.

``--summary-only`` runs no epoch: it re-makes the pooled outputs of
``--output-dir`` from its stored per-epoch windows (the summary code may have
changed since they were written) and adds a dated note to its README.

Usage:
    python scripts/event_evidence/run_state_evidence.py --cuda_visible_devices 0,1,2,3
    python scripts/event_evidence/run_state_evidence.py --epochs chimi20200225_02_r1_HPC \\
        --decode-dir Processed-Data/_staging_redecode_20261004 \\
        --output-dir /tmp/state_evidence --window-level-stats
"""

import argparse
import functools
import json
import sys
import time as clock
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    code_version,
    summarize_state_evidence,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.epoch import (
    canonical_epochs,
    decode_file_stats,
    decode_files,
    output_paths,
    reuse_reason,
    run_epoch,
    run_settings,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.report import (
    read_epoch_windows,
    readme,
    write_summary_tables,
)
from continuum_swr_replay.paths import (
    STATE_EVIDENCE_DIR,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.batch import (
    cuda_cluster_class,
    lost_epoch_record,
    raise_open_file_limit,
    run_epoch_logged,
)
from continuum_swr_replay.runs.batch import (
    run_epochs as batch_run_epochs,
)
from continuum_swr_replay.runs.gpu_cluster import cuda_cluster, environment_holding
from continuum_swr_replay.runs.io import (
    requested_analyzed,
    write_json,
)
from continuum_swr_replay.runs.provenance import (
    produced_by,
    provenance_record,
)
from continuum_swr_replay.visualization.state_evidence_panels import (
    draw_summary_figures,
)

PRODUCED_BY = produced_by(__file__)


def _run_epoch_logged(epoch_id: str, kwargs: dict, log_dir: Path) -> dict:
    """One epoch's task: ``run_epoch``, logged to ``logs/{epoch_id}.log``.

    When the epoch ends, pass or fail, the NWB files ``load_data`` opened through
    Spyglass are closed (``release_nwb_files``): a process runs one epoch at a
    time (this one in turn, or a ``LocalCUDACluster`` worker, which runs one task
    at a time), so no other epoch reads them.
    """

    def describe(record: dict) -> str:
        if record["status"] == "failed":
            return record["error"]
        return f"{epoch_id}: {record['status']}"

    return run_epoch_logged(
        lambda logger: run_epoch(epoch_id, log=logger.info, **kwargs),
        log_name=f"{epoch_id}_state_evidence",
        log_path=log_dir / f"{epoch_id}.log",
        start=f"{epoch_id}: start",
        describe=describe,
        log_provenance=False,
    )


def run_epochs(
    epochs: list[str],
    kwargs: dict,
    *,
    cuda_visible_devices: str | None,
    local_directory: str,
    worker_xla_flags: str,
) -> Iterator[tuple[str, dict]]:
    """Run each epoch; yield its record as it finishes.

    Parameters
    ----------
    epochs : list of str
    kwargs : dict
        Every argument of ``run_epoch`` but the epoch.
    cuda_visible_devices : str or None
        The GPUs, such as ``"0,2,3"``: a ``LocalCUDACluster`` with one worker
        each runs one epoch per task (``cuda_cluster``). None runs the epochs
        one after another in this process.
    local_directory : str
        The workers' scratch folder, with ``cuda_visible_devices``.
    worker_xla_flags : str
        The ``XLA_FLAGS`` of every process that runs an epoch: the run
        settings' ``xla_flags``, so the manifest records what they get.

    Yields
    ------
    epoch_id : str
    record : dict
        In the order the epochs finish. An epoch whose task raised instead of
        returning is ``lost_epoch_record``'s failure. No epochs make no cluster
        (``runs.batch.run_epochs``).
    """
    log_dir = kwargs["output_dir"] / "logs"
    if cuda_visible_devices is None:
        for epoch_id in epochs:
            try:
                # this process runs JAX itself: XLA reads the flags when JAX
                # starts its backend, in the first epoch
                with environment_holding({"XLA_FLAGS": worker_xla_flags}):
                    record = _run_epoch_logged(epoch_id, kwargs, log_dir)
            except Exception as error:  # one epoch must not stop the rest
                record = lost_epoch_record(error)
            yield epoch_id, record
        return
    cluster_factory = functools.partial(
        cuda_cluster, cuda_visible_devices, local_directory, worker_xla_flags
    )
    yield from batch_run_epochs(
        {epoch_id: (epoch_id, kwargs, log_dir) for epoch_id in epochs},
        _run_epoch_logged,
        cluster_factory,
    )


def summarize(
    output_dir: Path, epochs: list[str], *, window_level: bool = False
) -> None:
    """Pool every written epoch: the summary CSVs and the three figures.

    ``window_level`` adds the window-level columns to the CSVs.
    """
    frames = read_epoch_windows(output_dir, epochs)
    if not frames:
        print("no epoch written; no summary", flush=True)
        return
    windows = pd.concat(frames, ignore_index=True)
    started = clock.perf_counter()
    summary = summarize_state_evidence(windows, window_level=window_level)
    print(f"summary of {len(epochs)} epochs in {clock.perf_counter() - started:.0f} s")
    write_summary_tables(summary, output_dir)
    draw_summary_figures(windows, summary, output_dir)
    primary = summary["bouts"][summary["bouts"].primary]
    shown = ["state", "regime", "metric", "n", "n_epochs", "epoch_summary",
             "animal_estimate", "animal_ci_lo", "animal_ci_hi", "p_animal_t",
             "animals_pos", "epochs_pos", "diff_animal_estimate", "diff_animal_ci_lo",
             "diff_animal_ci_hi", "diff_p_animal_t", "diff_animals_pos"]  # fmt: skip
    print(primary[shown].to_string(index=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    """The command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--epochs",
        nargs="+",
        help="HPC epoch ids, such as chimi20200225_02_r1_HPC (default: every "
        "canonical HPC decode in --decode-dir).",
    )
    parser.add_argument(
        "--decode-dir",
        type=Path,
        default=processed_data_dir(),
        help="Where the decodes are read from (default: Processed-Data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=processed_data_dir()
        / f"_refresh_{date.today():%Y%m%d}"
        / STATE_EVIDENCE_DIR,
        help="The only place written to (default: "
        "Processed-Data/_refresh_<today>/state_evidence).",
    )
    parser.add_argument(
        "--cuda_visible_devices",
        help="Run the epochs in parallel on these GPUs, such as 0,1,2: a dask "
        "LocalCUDACluster with one worker per GPU and one epoch per task. "
        "Without it the epochs run one after another in this process.",
    )
    parser.add_argument(
        "--local_scratch_dir",
        default=".local_scratch",
        help="The dask workers' scratch folder, with --cuda_visible_devices.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute epochs already written."
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Run no epoch: re-make the pooled outputs (the summary CSVs and the "
        "three figures) of --output-dir from its stored per-epoch windows, over "
        "the epochs its manifest.json marks ok and with that manifest's "
        "window-level setting, and add a dated note to its README.md. Decodes "
        "nothing; manifest.json and the per-epoch files are not changed.",
    )
    parser.add_argument(
        "--window-level-stats",
        action="store_true",
        help="Also compute the window-level columns (*_window_level), which treat "
        "windows as independent; for comparison with the prototype only, not for "
        "inference. Adds about an hour to a summary of every epoch.",
    )
    return parser


def resummarize(output_dir: Path) -> None:
    """Re-make ``output_dir``'s pooled outputs from its stored per-epoch windows
    (``--summary-only``): :func:`summarize` over the epochs its manifest marks
    ok, with the manifest's window-level setting, then a dated note at the end
    of its README. Decodes nothing and writes nothing else."""
    manifest = json.loads((output_dir / "manifest.json").read_text())
    ok = sorted(k for k, r in manifest["epochs"].items() if r["status"] == "ok")
    window_level = bool(manifest.get("window_level_stats", False))
    written = [
        output_dir / name
        for name in (
            "bout_stats.csv", "calibration_stats.csv", "trend_stats.csv",
            "rate_calibration.csv", "silence_stats.csv", "fig_bouts_vs_matched.png",
            "fig_calibration.png", "fig_coordinated_silence.png", "README.md",
        )
    ]  # fmt: skip
    print("writes:", *(str(path.resolve()) for path in written), sep="\n  ")
    summarize(output_dir, ok, window_level=window_level)
    provenance = provenance_record(repository_root())
    note = (
        f"\n{date.today():%Y-%m-%d}: the summary CSVs and the three figures were "
        f"rewritten at commit {provenance['commit']}"
        f"{' (uncommitted changes)' if provenance['dirty'] else ''} from the stored "
        f"per-epoch windows of the {len(ok)} ok epochs (`run_state_evidence.py "
        "--summary-only`; no epoch recomputed). An animal's value is the median of "
        "its epochs' values for the log-likelihood ratios and their calibration "
        "slopes and the mean for counts, shares and distances "
        "(`state_evidence.summary.animal_step`); every interval is "
        "`state_evidence.summary.nested_intervals`' (the nested bootstrap of the "
        "animals and their epochs, every drawn copy apart, each replicate with the "
        "same estimator). The caveat above that calls an animal's summary the mean "
        "of its epochs' values describes the earlier rule.\n"
    )
    readme = output_dir / "README.md"
    readme.write_text(readme.read_text() + note)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.summary_only:
        resummarize(args.output_dir.resolve())
        return
    if args.epochs:
        # a requested epoch the register does not analyze is refused first
        requested_analyzed(args.epochs)
    decode_dir, output_dir = args.decode_dir.resolve(), args.output_dir.resolve()
    if output_dir == decode_dir:
        parser.error("--output-dir must not be the decode folder itself")
    if args.cuda_visible_devices is not None and cuda_cluster_class() is None:
        sys.exit(
            "--cuda_visible_devices needs dask_cuda, which is not importable. "
            "Install it with `uv sync --frozen --inexact --extra gpu`, or leave out "
            "--cuda_visible_devices to run the epochs one after another in "
            "this process."
        )
    # before the workers start: they inherit this limit
    old_soft, new_soft = raise_open_file_limit()
    print(f"open-file soft limit {old_soft} -> {new_soft}", flush=True)
    epochs = args.epochs or canonical_epochs(decode_dir)
    if not epochs:
        sys.exit(f"No analyzed epoch's HPC decode in {decode_dir}.")
    discovery: dict[str, Any] = {
        "rule": (
            "the epochs given with --epochs"
            if args.epochs
            else "every epoch the epoch register analyzes with a canonical HPC "
            f"decode file in {decode_dir}"
        ),
        "n_epochs": len(epochs),
        "coverage": "Coverage against the canonical epoch list is the audit's "
        "job; this script does not check it.",
    }
    if not args.epochs:
        discovery["n_with_all_files"] = sum(
            all(path.exists() for path in decode_files(e, decode_dir).values())
            for e in epochs
        )

    provenance = provenance_record(repository_root())
    code = code_version(provenance)
    settings = run_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    recomputed: dict[str, str] = {}
    to_run = []
    for epoch_id in epochs:
        paths = output_paths(epoch_id, output_dir)
        previous = (
            json.loads(paths["validation"].read_text())
            if paths["validation"].exists()
            else None
        )
        reason = (
            "--overwrite"
            if args.overwrite
            else reuse_reason(
                previous,
                settings=settings,
                code=code,
                decode_stats=decode_file_stats(epoch_id, decode_dir),
                windows_written=paths["windows"].exists(),
            )
        )
        if reason is None and previous is not None:
            records[epoch_id] = previous
            print(f"{epoch_id}: reused (same commit, settings and decode files)")
        else:
            recomputed[epoch_id] = str(reason)
            to_run.append(epoch_id)
            print(f"{epoch_id}: to compute ({reason})", flush=True)

    def write_manifest() -> None:
        write_json(
            output_dir / "manifest.json",
            {
                "produced_by": PRODUCED_BY,
                "provenance": provenance,
                "settings": settings,
                "window_level_stats": args.window_level_stats,
                "decode_dir": str(decode_dir),
                "discovery": discovery,
                "reused": sorted(set(records) - set(recomputed)),
                "recomputed": dict(sorted(recomputed.items())),
                "epochs": {k: records[k] for k in sorted(records)},
            },
            indent=1,
            default=str,
        )

    where = (
        "one after another in this process"
        if args.cuda_visible_devices is None
        else f"on CUDA devices {args.cuda_visible_devices}, one per task"
    )
    print(
        f"{len(to_run)} of {len(epochs)} epochs to run {where}; "
        f"logs in {output_dir / 'logs'}",
        flush=True,
    )
    kwargs = {"decode_dir": decode_dir, "output_dir": output_dir, "code": code}
    epoch_records = run_epochs(
        to_run,
        kwargs,
        cuda_visible_devices=args.cuda_visible_devices,
        local_directory=args.local_scratch_dir,
        # the processes get the XLA flags the settings record, computed once
        worker_xla_flags=settings["xla_flags"],
    )
    for number, (epoch_id, record) in enumerate(epoch_records, start=1):
        records[epoch_id] = record
        detail = (
            record.get("reason")
            or record.get("error")
            or (
                f"{record['wall_clock_s']:.0f} s, peak RSS {record['peak_rss_gib']:.1f} GiB"
            )
        )
        print(
            f"[{number}/{len(to_run)}] {epoch_id}: {record['status']} ({detail})",
            flush=True,
        )
        write_manifest()
    write_manifest()
    ok = [k for k in sorted(records) if records[k]["status"] == "ok"]
    summarize(output_dir, ok, window_level=args.window_level_stats)
    (output_dir / "README.md").write_text(
        readme(
            records,
            settings,
            provenance,
            discovery,
            recomputed,
            produced_by=PRODUCED_BY,
        )
    )
    # a record that is not ok (failed, or skipped for a missing decode file)
    failed = [k for k, r in records.items() if r["status"] != "ok"]
    if failed:
        sys.exit(f"{len(failed)} epochs failed: {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()
