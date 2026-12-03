#!/usr/bin/env python
"""Run the stages of a rate series run in tmux, with many workers.

A run of another family (the plan's ``family``: the content series, the
mPFC series) is launched the same way; its stages run its own scripts
(:data:`SCRIPTS`).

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
- GPU (``--gpus 2 3``): ``--workers-per-gpu`` workers per listed card
  (default 1), each on that card only (``--device gpu --gpu <index>``:
  ``runs.device.configure_jax_gpu``, which sets ``CUDA_VISIBLE_DEVICES`` to
  the card's uuid, ``XLA_PYTHON_CLIENT_PREALLOCATE`` false and
  ``--mem-fraction`` of the card; with more than one worker a card, each takes
  one claim slot of the card), each with its own ``--cores-per-worker`` cores.
  A fit uses a card for a small part of its time, so several workers per card
  raise throughput with the same numbers (measured on one A100, synthetic
  animal: four B6 fits at once 3.15 times the fits per minute of one). More
  than 2 workers a card run with ``XLA_PYTHON_CLIENT_ALLOCATOR=platform``
  (the default allocator keeps about 34 GiB per joint-model fit, so only two
  fit; the platform allocator holds what is in use, at about 20 % more time
  per fit); more than 4 are refused. A card listed twice is refused (the
  option is the way to share a card). A card in use, or without room
  (``--min-free-gib`` for one worker; for N workers, N times
  ``--gib-per-worker``, by default :data:`GIB_PER_WORKER` of the allocator),
  is refused, naming what uses it.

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

#: The script of each stage of the rate series.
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
#: The script of each stage of each family (``_rate_series_run.FAMILIES``);
#: a family's ``fit`` script also writes the manifest and clears claims.
SCRIPTS: dict[str, dict[str, Path]] = {
    "rate": {stage: HERE / name for stage, name in SCRIPT.items()},
    "content": {
        "cohort": HERE.parent / "content" / "fit_content_series.py",
        "fit": HERE.parent / "content" / "fit_content_series.py",
        "read": HERE.parent / "content" / "read_content_series.py",
        "rates": HERE.parent / "content" / "read_content_series.py",
        "summarize": HERE.parent / "content" / "read_content_series.py",
        "heldout": HERE.parent / "content" / "assess_content_series.py",
        "heldout_summary": HERE.parent / "content" / "assess_content_series.py",
        "checks": HERE.parent / "content" / "assess_content_series.py",
        "checks_summary": HERE.parent / "content" / "assess_content_series.py",
    },
    "mpfc": {
        "cohort": HERE.parent / "mpfc" / "fit_mpfc_series.py",
        "fit": HERE.parent / "mpfc" / "fit_mpfc_series.py",
        "read": HERE.parent / "mpfc" / "read_mpfc_series.py",
        "summarize": HERE.parent / "mpfc" / "read_mpfc_series.py",
        "heldout": HERE.parent / "mpfc" / "assess_mpfc_series.py",
        "heldout_summary": HERE.parent / "mpfc" / "assess_mpfc_series.py",
        "checks": HERE.parent / "mpfc" / "assess_mpfc_series.py",
        "checks_summary": HERE.parent / "mpfc" / "assess_mpfc_series.py",
    },
}
#: The stages of one piece, run by one worker.
SINGLE = ("summarize", "heldout_summary", "checks_summary")

#: The most workers that share one card.
MAX_WORKERS_PER_GPU = 4
#: Above this many workers a card, the workers use the platform allocator.
PLATFORM_ALLOCATOR_ABOVE = 2
#: The room one worker needs on a card, GiB, by allocator: the largest
#: measured on one A100 (synthetic animal, 2.05 million bins), the joint
#: model's (the default allocator holds 33.7 GiB for it, 17.7 GiB for B6;
#: the platform allocator 11 GiB for the joint model, 8.4 GiB for B6).
GIB_PER_WORKER: dict[str, float] = {"default": 34.0, "platform": 11.0}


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
    out.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help=f"Workers per card (1 to {MAX_WORKERS_PER_GPU}); above "
        f"{PLATFORM_ALLOCATOR_ABOVE} they use XLA_PYTHON_CLIENT_ALLOCATOR=platform "
        "(about 20 %% more time per fit, a third of the memory).",
    )
    out.add_argument("--min-free-gib", type=float, default=20.0)
    out.add_argument(
        "--gib-per-worker",
        type=float,
        default=None,
        help="With --workers-per-gpu above 1: the room each worker needs "
        f"(default by allocator: {GIB_PER_WORKER}).",
    )
    out.add_argument("--mem-fraction", type=float, default=0.5)
    out.add_argument(
        "--collinearity",
        choices=("measure", "skip"),
        default="measure",
        help="Passed to the fit stage (fit_rate_series.py --collinearity).",
    )
    out.add_argument("--session", default=None, help="tmux session name.")
    out.add_argument("--overwrite", action="store_true")
    out.add_argument(rs.ALLOW_REAL, action="store_true")
    out.add_argument("--go", action="store_true", help="Start (else only print).")
    rs.add_heldout_arguments(out)
    return out


def allocator(workers_per_gpu: int) -> str:
    """The allocator of a card's workers: ``"platform"`` above
    :data:`PLATFORM_ALLOCATOR_ABOVE` workers a card, else ``"default"``."""
    return "platform" if workers_per_gpu > PLATFORM_ALLOCATOR_ABOVE else "default"


def room_needed(args) -> float:
    """The free GiB a card needs: ``--min-free-gib`` for one worker; for N,
    N times ``--gib-per-worker`` (or :data:`GIB_PER_WORKER` of the
    allocator)."""
    n = args.workers_per_gpu
    if n == 1:
        return args.min_free_gib
    per = args.gib_per_worker
    return n * (GIB_PER_WORKER[allocator(n)] if per is None else per)


def _card_users(uuid: str) -> str:
    """The processes on a card (pid, user, MiB), for a refusal's message."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "(its processes could not be read)"
    users = []
    for line in out.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 3 or fields[0] != uuid:
            continue
        who = subprocess.run(
            ["ps", "-o", "user=,comm=", "-p", fields[1]],
            capture_output=True,
            text=True,
        ).stdout.strip()
        users.append(f"pid {fields[1]} ({who or 'gone'}) {fields[2]} MiB")
    return "; ".join(users) or "no process listed"


def _gpu_check(gpus: Sequence[int], need_gib: float, n: int = 1) -> list[str]:
    """The listed cards' occupancy; refuse a card in use, or without
    ``need_gib`` free for its ``n`` workers, naming what uses it."""
    from continuum_swr_replay.runs.device import occupancy_table, query_gpus

    cards = {c.index: c for c in query_gpus()}
    lines = [occupancy_table([cards[g] for g in gpus if g in cards])]
    for g in gpus:
        card = cards.get(g)
        if card is None:
            raise SystemExit(f"GPU {g} is not on this host")
        free = (card.total_mib - card.used_mib) / 1024
        if free < need_gib or card.utilization_pct > 0:
            raise SystemExit(
                f"GPU {g} has {free:.1f} GiB free and {card.utilization_pct} % in use: "
                f"need {need_gib} GiB free"
                + (f" for {n} workers" if n > 1 else "")
                + f" and none in use. On it: {_card_users(card.uuid)}"
            )
    return lines


def worker_commands(args, stage: str, tag: str) -> list[str]:
    """The shell commands of a stage's workers (each in the background)."""
    script = SCRIPTS[rs.read_plan(args.run_dir).family][stage]
    python = shlex.quote(sys.executable)
    common = [stage, "--run-dir", str(args.run_dir)]
    if args.overwrite:
        common += ["--overwrite", "--overwrite-before", args.started]
    if args.allow_real_response:
        common.append(rs.ALLOW_REAL)
    if stage == "fit":
        common += ["--collinearity", args.collinearity]
    if stage.startswith("heldout"):
        common += ["--n-folds", str(args.n_folds), "--penalties", args.penalties]
        block = "none" if args.block_visits is None else str(args.block_visits)
        common += ["--block-visits", block]
        if args.models:
            common += ["--models", *args.models]
    gpus = args.gpus or []
    per_card = args.workers_per_gpu
    n = 1 if stage in SINGLE else (len(gpus) * per_card or args.workers)
    out = []
    for k in range(n):
        first = args.first_core + k * args.cores_per_worker
        cores = f"{first}-{first + args.cores_per_worker - 1}"
        threads = " ".join(
            f"{name}={args.cores_per_worker}"
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        )
        if gpus and stage not in SINGLE:
            device = ["--device", "gpu", "--gpu", str(gpus[k // per_card])]
            device += ["--mem-fraction", str(args.mem_fraction)]
            env = f"env -u JAX_PLATFORMS XLA_PYTHON_CLIENT_PREALLOCATE=false {threads}"
            if per_card > 1:
                device += ["--workers-per-gpu", str(per_card)]
            if allocator(per_card) == "platform":
                env += " XLA_PYTHON_CLIENT_ALLOCATOR=platform"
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
    fit = shlex.quote(str(SCRIPTS[plan.family]["fit"]))
    run = shlex.quote(str(args.run_dir))
    lines = [
        "#!/bin/bash",
        "set -eu",
        f"cd {shlex.quote(str(REPO))}",
        f"export PYTHONPATH={shlex.quote(str(REPO / 'src'))}",
    ]
    for stage in args.stages:
        tag = (
            rs.heldout_tag(
                args.n_folds,
                args.block_visits,
                args.penalties,
                args.models,
                plan.family,
            )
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
    other = [s for s in args.stages if s not in SCRIPTS[plan.family]]
    if other:
        raise SystemExit(f"stages the {plan.family} series does not have: {other}")
    gpus = args.gpus or []
    if len(set(gpus)) != len(gpus):
        raise SystemExit(
            f"a card is listed twice: {gpus} (to share a card, give --workers-per-gpu)"
        )
    if not 1 <= args.workers_per_gpu <= MAX_WORKERS_PER_GPU:
        raise SystemExit(
            f"--workers-per-gpu must be 1 to {MAX_WORKERS_PER_GPU}: "
            f"{args.workers_per_gpu}"
        )
    if args.workers_per_gpu > 1 and not gpus:
        raise SystemExit("--workers-per-gpu is for --gpus")
    n_workers = max(
        1 if stage in SINGLE else (len(gpus) * args.workers_per_gpu or args.workers)
        for stage in args.stages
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
        print("\n".join(_gpu_check(args.gpus, room_needed(args), args.workers_per_gpu)))
    for stage in args.stages:
        n = len(rs.pieces(plan, stage))
        done = sum(rs.finished(args.run_dir, p) for p in rs.pieces(plan, stage))
        workers = (
            1
            if stage in SINGLE
            else len(args.gpus or []) * args.workers_per_gpu or args.workers
        )
        where = "gpu " + str(args.gpus) if args.gpus and stage not in SINGLE else "cpu"
        print(f"  {stage}: {n} pieces ({done} finished), {workers} workers on {where}")
    session = args.session or f"{plan.family}_series_{plan.run_id}"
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
