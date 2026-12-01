#!/usr/bin/env python
"""Run the stages of a rate series run in tmux, with many workers.

Reads the run's plan (``fit_rate_series.py plan``), prints what it will run
(each stage's pieces, the workers, their cores or cards, the tmux session),
and starts it only with ``--go``. It writes a driver script
(``<run folder>/launch/<time>.sh``) that runs the stages in order: for each
stage it removes the stage's claims, starts the workers in the background and
waits for them all; a stage of one piece (``summarize``,
``heldout_summary``, ``checks_summary``) gets one worker. Each worker takes
the pieces that are not finished and that no other worker holds, so the
workers of a stage share its pieces as they come free; a failed piece is
recorded and the worker goes on. At the end it writes ``manifest.json``.
Logs: ``<run folder>/logs/``.

Workers:

- CPU (the default): ``--workers`` processes, each pinned with ``taskset``
  to ``--cores-per-worker`` cores (from ``--first-core`` on), with
  ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``OPENBLAS_NUM_THREADS`` set
  to that number and ``JAX_PLATFORMS`` cpu. The fitter's JAX makes its CPU
  threads from the cores it is allowed; 2 to 4 cores per process is the
  efficient size (a fit gains little from more), so run more workers rather
  than more cores per worker.
- GPU (``--gpus 2 3``): one worker per listed card, each on that card only
  (``--device gpu --gpu <index>``: ``runs.device.configure_jax_gpu``, which
  sets ``CUDA_VISIBLE_DEVICES`` to the card's uuid,
  ``XLA_PYTHON_CLIENT_PREALLOCATE`` false and ``--mem-fraction`` of the
  card), and ``--cores-per-worker`` cores. A card with less than
  ``--min-free-gib`` free, or in use, is refused. One fit of the base model
  takes about 14 GB of a card.

The real response is refused unless ``--allow-real-response`` is given (it
is passed on to every worker).

Usage::

    python scripts/replay_models/rate/launch_rate_series.py --run-dir <run folder> \\
        --stages cohort fit read rates summarize --workers 8 --cores-per-worker 4
    python scripts/replay_models/rate/launch_rate_series.py --run-dir <run folder> \\
        --stages fit --gpus 2 3 --go
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent

#: The script of each stage.
SCRIPT = {
    "cohort": "fit_rate_series.py",
    "fit": "fit_rate_series.py",
    "read": "read_rate_series.py",
    "rates": "read_rate_series.py",
    "summarize": "read_rate_series.py",
    "heldout": "assess_rate_series.py",
    "heldout_summary": "assess_rate_series.py",
    "checks": "assess_rate_series.py",
    "checks_summary": "assess_rate_series.py",
}
#: The stages of one piece, run by one worker.
SINGLE = ("summarize", "heldout_summary", "checks_summary")


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out.add_argument("--run-dir", type=Path, required=True)
    out.add_argument(
        "--stages",
        nargs="+",
        choices=list(rs.STAGES),
        required=True,
        help="Run in this order.",
    )
    out.add_argument("--workers", type=int, default=4, help="CPU workers.")
    out.add_argument("--cores-per-worker", type=int, default=4)
    out.add_argument("--first-core", type=int, default=0)
    out.add_argument("--gpus", type=int, nargs="*", default=None, help="Card indices.")
    out.add_argument("--min-free-gib", type=float, default=20.0)
    out.add_argument("--mem-fraction", type=float, default=0.5)
    out.add_argument("--session", default=None, help="tmux session name.")
    out.add_argument("--overwrite", action="store_true")
    out.add_argument(rs.ALLOW_REAL, action="store_true")
    out.add_argument("--go", action="store_true", help="Start (else only print).")
    rs.add_heldout_arguments(out)
    return out


def _gpu_check(gpus: Sequence[int], min_free_gib: float) -> list[str]:
    """The listed cards' occupancy; refuse a card in use or without room."""
    from continuum_swr_replay.runs.device import occupancy_table, query_gpus

    cards = {c.index: c for c in query_gpus()}
    lines = [occupancy_table([cards[g] for g in gpus if g in cards])]
    for g in gpus:
        card = cards.get(g)
        if card is None:
            raise SystemExit(f"GPU {g} is not on this host")
        free = (card.total_mib - card.used_mib) / 1024
        if free < min_free_gib or card.utilization_pct > 0:
            raise SystemExit(
                f"GPU {g} has {free:.1f} GiB free and {card.utilization_pct} % in use: "
                f"need {min_free_gib} GiB free and none in use"
            )
    return lines


def worker_commands(args, stage: str, tag: str) -> list[str]:
    """The shell commands of a stage's workers (each in the background)."""
    script = HERE / SCRIPT[stage]
    python = shlex.quote(sys.executable)
    common = [stage, "--run-dir", str(args.run_dir)]
    if args.overwrite:
        common += ["--overwrite", "--overwrite-before", args.started]
    if args.allow_real_response:
        common.append(rs.ALLOW_REAL)
    if stage.startswith("heldout"):
        common += ["--n-folds", str(args.n_folds), "--penalties", args.penalties]
        block = "none" if args.block_visits is None else str(args.block_visits)
        common += ["--block-visits", block]
        if args.models:
            common += ["--models", *args.models]
    gpus = args.gpus or []
    n = 1 if stage in SINGLE else (len(gpus) or args.workers)
    out = []
    for k in range(n):
        first = args.first_core + k * args.cores_per_worker
        cores = f"{first}-{first + args.cores_per_worker - 1}"
        threads = " ".join(
            f"{name}={args.cores_per_worker}"
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        )
        if gpus and stage not in SINGLE:
            device = ["--device", "gpu", "--gpu", str(gpus[k])]
            device += ["--mem-fraction", str(args.mem_fraction)]
            env = f"env -u JAX_PLATFORMS XLA_PYTHON_CLIENT_PREALLOCATE=false {threads}"
        else:
            device = ["--device", "cpu"]
            env = f"env JAX_PLATFORMS=cpu {threads}"
        log = args.run_dir / "logs" / f"{stage}{'__' + tag if tag else ''}__w{k}.log"
        words = " ".join(shlex.quote(w) for w in [str(script), *common, *device])
        out.append(
            f"taskset -c {cores} {env} PYTHONPATH={shlex.quote(str(REPO / 'src'))} "
            f"{python} {words} > {shlex.quote(str(log))} 2>&1 &"
        )
    return out


def driver(args, plan: rs.Plan) -> str:
    """The driver script: the stages in order, each stage's workers at once;
    it stops (exit status 1, after the manifest) when a worker of a stage ends
    with an error, so that no later stage reads a failed piece."""
    python = shlex.quote(sys.executable)
    fit = shlex.quote(str(HERE / "fit_rate_series.py"))
    run = shlex.quote(str(args.run_dir))
    lines = [
        "#!/bin/bash",
        "set -eu",
        f"cd {shlex.quote(str(REPO))}",
        f"export PYTHONPATH={shlex.quote(str(REPO / 'src'))}",
    ]
    for stage in args.stages:
        tag = (
            rs.heldout_tag(args.n_folds, args.block_visits, args.penalties, args.models)
            if stage.startswith("heldout")
            else ""
        )
        lines += [
            f'echo "$(date -Is) stage {stage}"',
            f"{python} {fit} clear-claims --run-dir {run} --stage {stage} "
            f"--tag '{tag}' --stale-only",
            "pids=()",
        ]
        for command in worker_commands(args, stage, tag):
            lines += [command, "pids+=($!)"]
        lines += [
            "failed=0",
            'for pid in "${pids[@]}"; do wait "$pid" || failed=1; done',
            'if [ "$failed" = 1 ]; then',
            f"  {python} {fit} manifest --run-dir {run} || true",
            f'  echo "$(date -Is) stage {stage} has failed pieces: stopped"',
            "  exit 1",
            "fi",
        ]
    lines += [f"{python} {fit} manifest --run-dir {run}", 'echo "$(date -Is) done"']
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    args.started = datetime.now(UTC).isoformat()
    plan = rs.read_plan(args.run_dir)
    rs.require_response_allowed(plan.parsed_response, args.allow_real_response)
    gpus = args.gpus or []
    if len(set(gpus)) != len(gpus):
        raise SystemExit(f"a card is listed twice: {gpus}")
    n_workers = max(
        1 if stage in SINGLE else (len(gpus) or args.workers) for stage in args.stages
    )
    wanted = set(
        range(args.first_core, args.first_core + n_workers * args.cores_per_worker)
    )
    missing = sorted(wanted - os.sched_getaffinity(0))
    if missing:
        raise SystemExit(
            f"{n_workers} workers of {args.cores_per_worker} cores from core "
            f"{args.first_core} need cores this machine does not give this process: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )
    print(f"run {plan.run_id}, response {plan.response}, folder {args.run_dir}")
    if args.gpus:
        print("\n".join(_gpu_check(args.gpus, args.min_free_gib)))
    for stage in args.stages:
        n = len(rs.pieces(plan, stage))
        done = sum(rs.finished(args.run_dir, p) for p in rs.pieces(plan, stage))
        workers = 1 if stage in SINGLE else len(args.gpus or []) or args.workers
        where = "gpu " + str(args.gpus) if args.gpus and stage not in SINGLE else "cpu"
        print(f"  {stage}: {n} pieces ({done} finished), {workers} workers on {where}")
    session = args.session or f"rate_series_{plan.run_id}"
    script = driver(args, plan)
    if not args.go:
        print(f"tmux session {session} (not started: give --go)\n---\n{script}")
        return
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = args.run_dir / "launch" / f"{stamp}.sh"
    path.parent.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "logs").mkdir(parents=True, exist_ok=True)
    path.write_text(script)
    log = args.run_dir / "logs" / f"driver_{stamp}.log"
    subprocess.run(
        [
            "tmux",
            "new-session",
            "-d",
            "-s",
            session,
            f"bash {shlex.quote(str(path))} > {shlex.quote(str(log))} 2>&1",
        ],
        check=True,
    )
    print(f"started tmux session {session}: {path}, log {log}")


if __name__ == "__main__":
    main()
