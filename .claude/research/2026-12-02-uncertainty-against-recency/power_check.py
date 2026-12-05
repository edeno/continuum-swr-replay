#!/usr/bin/env python
"""The power check of "uncertainty beyond recency" (SIMULATION numbers).

Can this task tell an arm's uncertainty from the trials since its last visit?
On a visited other leaf arm the behavior model's uncertainty is nearly a
function of its recency, so the question is whether the content series, at
full size (the real rows of every animal), recovers an uncertainty slope
planted on those arms (``uncertainty_only_no_length``), does not invent one
when only a recency curve is planted (``recency_only_no_length``), and what
both look like with nothing planted (``nothing_no_length``). The scenarios
plant no length term, so every reading has an exact truth
(``content_series_simulation``'s truth rule).

Per data set (a run of the content series runner, response
``simulated:<scenario>:<seed>``) the run fits only what the question needs,
at the animal unit only:

- models (:data:`MODELS`): ``C6``, ``Q-recency``, ``Q-uncertainty``,
  ``joint`` and ``joint:unc-visited`` (stages ``cohort``, ``fit``, ``read``);
- the held-out comparison (:data:`HELDOUT_MODELS`; stages ``heldout``,
  ``heldout_summary``, folds 5, blocks of 5 visits, penalties held):
  ``joint``, ``joint`` without the recency curve, without the uncertainty
  slope, without the three terms of the group "arms not visited recently",
  and ``joint:unc-visited``; the comparisons read
  (``content_series_comparison``): ``UNCERTAINTY_BEYOND_RECENCY`` (3c),
  ``UNCERTAINTY_AGAINST_RECENCY`` (3b, a rival) and ``NOT_VISITED_RECENTLY``
  (3a), and the adjusted gains of the recency curve and the uncertainty
  slope, which the same models give.

Commands:

- ``plan``: the run folders of ``--seeds`` data sets of each scenario
  (``fit_content_series.py plan``), and ``runs.json`` beside them listing
  them (``--output-root``, default the series' root under the data root).
- ``launch``: one driver script that runs every run of ``runs.json`` with the
  GPU launcher's stages (``launch_rate_series.driver``: the stages above,
  each stage's workers on ``--gpus`` with ``--workers-per-gpu``), in
  ``--lanes`` lanes (the cards split between the lanes; each lane takes its
  runs one after the other), in tmux only with ``--go`` (else it prints the
  script). A run whose stage fails stops that run; the lane goes on.
- ``smoke``: the whole chain on the small simulated fixture of the runner's
  tests (``tests.support._content_series_tables.synthetic_sessions``, two
  animals of two sessions of 60 visits, CPU, in this process, two held-out
  folds): plan, the stages, and the launch script written (not run) for the
  smoke runs; ``measure`` then reads them (``--n-folds 2``). It shows that
  the chain works end to end; its numbers mean nothing.
- ``measure``: per scenario and kind, over the data sets (``measure.csv``,
  and the per data set values beside it): the restricted uncertainty slope
  of ``joint:unc-visited`` (per row SD) over the animals, its mean and the
  mean truth, how often its interval over the animals excludes zero; the
  held-out gain of 3c, how often it is positive in at least 4 of 5 animals;
  the rival 3b and the group 3a (the mean over the data sets of the mean
  over animals, the mean number of animals positive and how often at least
  4 of 5); and the leak: ``joint``'s and ``Q-uncertainty``'s uncertainty
  slope over the animals (how often its interval excludes zero), and how
  often the recency curve of ``Q-recency`` and of ``joint`` has a band that
  excludes zero at some point with data, per animal.

Usage::

    python power_check.py smoke --out <folder> [--scenarios ... --run-prefix ...]
    python power_check.py measure --runs <folder>/smoke_runs.json --n-folds 2 \\
        --out <folder>/measure
    python power_check.py plan --run-prefix power1 --seeds 1 2 3 4 5 6 7 8 9 10
    python power_check.py launch --runs <root>/power1_runs.json --gpus 0 1 2 3 4 \\
        --workers-per-gpu 4 --lanes 5 [--go]
    python power_check.py measure --runs <root>/power1_runs.json --out <folder>
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_readings as sr,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_comparison as csc,
)
from continuum_swr_replay.analysis.replay_models import series_runner as rs  # noqa: E402

#: The scenarios of the check.
SCENARIOS = (
    "nothing_no_length",
    "recency_only_no_length",
    "uncertainty_only_no_length",
)
#: The models fitted (and read) in every data set.
MODELS = ("C6", "Q-recency", "Q-uncertainty", "joint", "joint:unc-visited")
#: The models of the held-out stage.
HELDOUT_MODELS = (
    "joint",
    csc.DROP_ONE["Q-recency"].name,
    csc.DROP_ONE["Q-uncertainty"].name,
    csc.NOT_VISITED_RECENTLY_MODEL.name,
    csc.UNCERTAINTY_VISITED.name,
)
#: The held-out settings (the series' defaults).
N_FOLDS, BLOCK_VISITS, PENALTIES = 5, 5, "held"
#: The gains read, by a short name.
GAINS = {
    "beyond_recency_3c": csc.UNCERTAINTY_BEYOND_RECENCY,
    "uncertainty_against_recency_3b": csc.UNCERTAINTY_AGAINST_RECENCY,
    "not_visited_recently_3a": csc.NOT_VISITED_RECENTLY,
    "recency_adjusted": f"joint against {csc.DROP_ONE['Q-recency'].name}",
    "uncertainty_adjusted": f"joint against {csc.DROP_ONE['Q-uncertainty'].name}",
}
STAGES = ("cohort", "fit", "read", "heldout", "heldout_summary")
KINDS = {"swr": "SWR", "no_swr": "No SWR"}
#: The values read over the animals: (model, estimand) -> short name.
VALUES = {
    ("joint:unc-visited", "uncert_visited_arm"): "restricted_uncertainty",
    ("joint", "uncert_arm"): "joint_uncertainty",
    ("Q-uncertainty", "uncert_arm"): "q_uncertainty",
}
#: The curves read per animal: model -> short name.
RECENCY = {"Q-recency": "q_recency_curve", "joint": "joint_recency_curve"}


def heldout_tag(n_folds: int = N_FOLDS) -> str:
    return rs.heldout_tag(n_folds, BLOCK_VISITS, PENALTIES, HELDOUT_MODELS, "content")


def heldout_arguments(n_folds: int = N_FOLDS) -> list[str]:
    return [
        "--n-folds",
        str(n_folds),
        "--block-visits",
        str(BLOCK_VISITS),
        "--penalties",
        PENALTIES,
        "--models",
        *HELDOUT_MODELS,
    ]


# --- plan ------------------------------------------------------------------------------


def plan_runs(
    prefix: str,
    seeds: Sequence[int],
    scenarios: Sequence[str],
    extra: Sequence[str] = (),
    output_root: Path | None = None,
) -> Path:
    """Plan every data set's run; returns ``<root>/<prefix>_runs.json``."""
    from scripts.replay_models.content import fit_content_series as fit_script

    runs = []
    for scenario in scenarios:
        for seed in seeds:
            argv = [
                "plan",
                "--run-id",
                prefix,
                "--response",
                f"simulated:{scenario}:{seed}",
                "--models",
                *MODELS,
                "--fit-by",
                "animal",
                *extra,
            ]
            if output_root is not None:
                argv += ["--output-root", str(output_root)]
            runs.append(str(fit_script.make_plan(argv)))
    path = Path(runs[0]).parent / f"{prefix}_runs.json"
    path.write_text(json.dumps({"runs": runs, "models": MODELS}, indent=2))
    return path


# --- launch ----------------------------------------------------------------------------


def launch_script(
    runs: Sequence[str],
    gpus: Sequence[int],
    workers_per_gpu: int,
    lanes: int,
    cores_per_worker: int,
    first_core: int,
    out: Path,
) -> str:
    """One driver of every run (the launcher's own driver of each run, run
    with ``bash``), in ``lanes`` lanes run at once, each on its share of the
    cards and its own cores."""
    from scripts.replay_models.rate import launch_rate_series as launcher

    cards = [list(gpus[k::lanes]) for k in range(lanes)]
    if lanes < 1 or any(not c for c in cards) and gpus:
        raise SystemExit(f"{lanes} lanes need at least {lanes} cards: {list(gpus)}")
    out.mkdir(parents=True, exist_ok=True)
    lines = ["#!/bin/bash", "set -u", f"cd {shlex.quote(str(REPO))}"]
    for lane in range(lanes):
        mine = runs[lane::lanes]
        n_workers = max(1, len(cards[lane]) * workers_per_gpu)
        core = first_core + lane * n_workers * cores_per_worker
        steps = []
        for run in mine:
            argv = ["--run-dir", run, "--stages", *STAGES]
            argv += ["--cores-per-worker", str(cores_per_worker)]
            argv += ["--first-core", str(core)]
            if cards[lane]:
                argv += ["--gpus", *map(str, cards[lane])]
                argv += ["--workers-per-gpu", str(workers_per_gpu)]
            argv += heldout_arguments()
            args = launcher.parser().parse_args(argv)
            args.started = pd.Timestamp.now(tz="UTC").isoformat()
            script = out / f"{Path(run).name}.sh"
            script.write_text(launcher.driver(args, rs.read_plan(Path(run))))
            # the driver writes each worker's log under the run's ``logs``
            # (the launcher makes the folder when it starts a run itself)
            (Path(run) / "logs").mkdir(parents=True, exist_ok=True)
            log = out / f"{Path(run).name}.log"
            steps.append(
                f"bash {shlex.quote(str(script))} > {shlex.quote(str(log))} 2>&1 "
                f'|| echo "$(date -Is) failed {Path(run).name}"'
            )
        if steps:
            lines += ["(", *(f"  {s}" for s in steps), ") &"]
    lines += ["wait", 'echo "$(date -Is) every lane done"']
    return "\n".join(lines) + "\n"


# --- measure ---------------------------------------------------------------------------


def _scenario_seed(run: Path) -> tuple[str, int]:
    _, scenario, seed = json.loads((run / "run.json").read_text())["response"].split(
        ":"
    )
    return scenario, int(seed)


def _readings(run: Path, table: str) -> pd.DataFrame:
    parts = []
    for path in sorted((run / "readings").glob(f"*__animal/{table}.parquet")):
        parts.append(pd.read_parquet(path))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def measure_run(
    run: Path, n_draws: int = 2000, n_folds: int = N_FOLDS
) -> dict[str, pd.DataFrame]:
    """One data set's readings: the values over the animals, the recency
    curves per animal, the gains per animal; and the planted truth of the
    restricted slope."""
    scenario, seed = _scenario_seed(run)
    info = {"run": run.name, "scenario": scenario, "seed": seed}
    values = _readings(run, "values")
    rows = []
    for (model, estimand), name in VALUES.items():
        of = values[
            (values["model"] == model)
            & (values["estimand_id"] == estimand)
            & (values["scale"] == "per_row_sd")
        ]
        if of.empty or set(of["kind"]) != set(KINDS.values()):
            continue
        summary = sr.summarize_estimands(of, n_draws=n_draws, seed=seed)
        for row in summary[summary["tested"].isin(KINDS.values())].itertuples():
            rows.append(
                info
                | {
                    "value": name,
                    "kind": row.tested,
                    "estimate": row.estimate,
                    "low": row.low,
                    "high": row.high,
                    "n_animals": row.n_animals,
                    "excludes_zero": bool(row.low > 0 or row.high < 0),
                }
            )
    over = pd.DataFrame(rows)
    truth = pd.concat(
        [pd.read_parquet(p) for p in sorted((run / "truth").glob("*.parquet"))],
        ignore_index=True,
    )
    planted = truth[
        (truth["fit_by"] == "animal")
        & (truth["reading"] == "values")
        & (truth["name"] == "uncert_visited_arm")
        & (truth["scale"] == "per_row_sd")
    ]
    mean_truth = planted.groupby("kind")["truth"].mean()
    if len(over):
        restricted = over["value"] == "restricted_uncertainty"
        over.loc[restricted, "truth"] = over.loc[restricted, "kind"].map(mean_truth)
    curves = _readings(run, "recency_curves")
    rows = []
    for model, name in RECENCY.items():
        of = curves[(curves["model"] == model) & (curves["events"] > 0)]
        for (animal, kind), c in of.groupby(["animal", "kind"]):
            excludes = bool(((c["low"] > 0) | (c["high"] < 0)).any())
            rows.append(
                info
                | {
                    "curve": name,
                    "animal": animal,
                    "kind": kind,
                    "excludes_zero": excludes,
                    "mean_estimate": float(c["estimate"].mean()),
                }
            )
    recency = pd.DataFrame(rows)
    path = run / "heldout" / heldout_tag(n_folds) / "summary" / "gains.parquet"
    gains = pd.DataFrame()
    if path.exists():
        g = pd.read_parquet(path)
        g = g[(g["fit_by"] == "animal") & g["comparison"].isin(GAINS.values())]
        names = {v: k for k, v in GAINS.items()}
        gains = g.assign(**info, gain=g["comparison"].map(names))[
            [*info, "gain", "kind", "animal", "gain_per_event", "why_no_gain"]
        ]
    return {"over_animals": over, "recency": recency, "gains": gains}


def summarize(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per scenario and kind, over the data sets (module docstring)."""
    out = []
    over = parts["over_animals"]
    for (scenario, kind, value), g in over.groupby(["scenario", "kind", "value"]):
        out.append(
            {
                "scenario": scenario,
                "kind": kind,
                "measure": value,
                "n_data_sets": g["run"].nunique(),
                "mean_estimate": g["estimate"].mean(),
                "mean_truth": g["truth"].mean() if "truth" in g else np.nan,
                "share_excludes_zero": g["excludes_zero"].mean(),
            }
        )
    recency = parts["recency"]
    for (scenario, kind, curve), g in recency.groupby(["scenario", "kind", "curve"]):
        out.append(
            {
                "scenario": scenario,
                "kind": kind,
                "measure": curve,
                "n_data_sets": g["run"].nunique(),
                "mean_estimate": g["mean_estimate"].mean(),
                "share_excludes_zero": g["excludes_zero"].mean(),
            }
        )
    gains = parts["gains"]
    if len(gains):
        per_set = (
            gains.groupby(["scenario", "kind", "gain", "run"])["gain_per_event"]
            .agg(
                mean="mean",
                n_positive=lambda x: int((x > 0).sum()),
                n_animals=lambda x: int(x.notna().sum()),
            )
            .reset_index()
        )
        for (scenario, kind, gain), g in per_set.groupby(["scenario", "kind", "gain"]):
            out.append(
                {
                    "scenario": scenario,
                    "kind": kind,
                    "measure": gain,
                    "n_data_sets": len(g),
                    "mean_estimate": g["mean"].mean(),
                    "sign_count_positive_mean": g["n_positive"].mean(),
                    "n_animals_mean": g["n_animals"].mean(),
                    "share_positive_in_4_of_5": (g["n_positive"] >= 4).mean(),
                }
            )
    return pd.DataFrame(out).sort_values(["measure", "scenario", "kind"])


def measure(
    runs: Sequence[Path], out: Path, n_draws: int = 2000, n_folds: int = N_FOLDS
) -> pd.DataFrame:
    collected: dict[str, list] = {"over_animals": [], "recency": [], "gains": []}
    for run in runs:
        for name, table in measure_run(Path(run), n_draws, n_folds).items():
            collected[name].append(table)
    parts = {k: pd.concat(v, ignore_index=True) for k, v in collected.items()}
    out.mkdir(parents=True, exist_ok=True)
    for name, table in parts.items():
        table.to_csv(out / f"{name}.csv", index=False)
    table = summarize(parts)
    table.to_csv(out / "measure.csv", index=False)
    return table


# --- smoke -----------------------------------------------------------------------------


#: The smoke's held-out folds (the check's are :data:`N_FOLDS`): two, so that
#: the smoke runs in minutes.
SMOKE_FOLDS = 2


def smoke(
    out: Path, seeds: Sequence[int], scenarios: Sequence[str], prefix: str
) -> Path:
    """The chain on the runner tests' small simulated fixture (module
    docstring), CPU, in this process, with :data:`SMOKE_FOLDS` held-out folds;
    returns the runs file (``measure`` reads it)."""
    from functools import partial

    from continuum_swr_replay.data_loaders import epoch_register
    from scripts.replay_models.content import assess_content_series as assess_script
    from scripts.replay_models.content import fit_content_series as fit_script
    from scripts.replay_models.content import read_content_series as read_script
    from tests.scripts.replay_models.content.test_content_series_runner import (
        _not_at_risk,
    )
    from tests.scripts.replay_models.rate.conftest import KEYS, write_register
    from tests.support._content_series_tables import synthetic_sessions

    out.mkdir(parents=True, exist_ok=True)
    table, experiences, visits = synthetic_sessions(
        tuple(KEYS), n_visits=60, seed=8, no_overlap=True
    )
    event_arms = {
        tuple(str(v) for v in key): part
        for key, part in table.groupby(["animal", "session_date", "epoch"])
    }
    by_session = {
        tuple(key): part
        for key, part in visits.groupby(["animal", "session_date", "epoch"])
    }
    tables = fit_script.ContentTables(
        event_arms=event_arms,
        experiences_of=lambda key: experiences[key],
        visits_of=lambda key: by_session[key],
        not_at_risk_of=partial(_not_at_risk, event_arms),
        inputs={},
    )
    epoch_register.REGISTER_PATH = write_register(out / f"{prefix}_register.csv")
    fit_script.load_tables = lambda: tables
    fit_script._TABLES.clear()
    rs.code_state = lambda: {"commit": "smoke" + "0" * 35, "dirty": False}
    runs_file = plan_runs(
        prefix, seeds, scenarios, extra=("--n-draws", "50"), output_root=out
    )
    runs = json.loads(runs_file.read_text())["runs"]
    for run in runs:
        for stage, script in (
            ("cohort", fit_script),
            ("fit", fit_script),
            ("read", read_script),
        ):
            script.main([stage, "--run-dir", run])
        for stage in ("heldout", "heldout_summary"):
            assess_script.main(
                [stage, "--run-dir", run, *heldout_arguments(SMOKE_FOLDS)]
            )
    folder = out / f"{prefix}_launch"
    script = launch_script(runs, [0, 1], 2, 2, 2, 40, folder)
    (folder / "all.sh").write_text(script)
    print(f"the launch script of the smoke runs (not run): {folder / 'all.sh'}")
    return runs_file


# --- the command line --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--run-prefix", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    p.add_argument("--output-root", type=Path, default=None)
    p = sub.add_parser("launch")
    p.add_argument("--runs", type=Path, required=True, help="The plan's runs.json.")
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--workers-per-gpu", type=int, default=4)
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--cores-per-worker", type=int, default=2)
    p.add_argument("--first-core", type=int, default=0)
    p.add_argument("--session", default="power_check")
    p.add_argument("--go", action="store_true")
    p = sub.add_parser("measure")
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="runs.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-draws", type=int, default=2000)
    p.add_argument("--n-folds", type=int, default=N_FOLDS)
    p = sub.add_parser("smoke")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    p.add_argument("--run-prefix", default="smoke")
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(
            plan_runs(args.run_prefix, args.seeds, args.scenarios, (), args.output_root)
        )
    elif args.command == "launch":
        runs = json.loads(args.runs.read_text())["runs"]
        folder = args.runs.parent / f"{args.runs.stem}_launch"
        script = launch_script(
            runs,
            args.gpus,
            args.workers_per_gpu,
            args.lanes,
            args.cores_per_worker,
            args.first_core,
            folder,
        )
        path = folder / "all.sh"
        path.write_text(script)
        if not args.go:
            print(f"not started (give --go): {path}\n---\n{script}")
            return
        from scripts.replay_models.rate import launch_rate_series as launcher

        need = argparse.Namespace(
            workers_per_gpu=args.workers_per_gpu, min_free_gib=20.0, gib_per_worker=None
        )
        print("\n".join(launcher._gpu_check(args.gpus, launcher.room_needed(need))))
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", args.session, f"bash {path}"],
            check=True,
        )
        print(f"tmux session {args.session}: {path}")
    elif args.command == "measure":
        runs = [r for f in args.runs for r in json.loads(f.read_text())["runs"]]
        table = measure([Path(r) for r in runs], args.out, args.n_draws, args.n_folds)
        print(table.to_string(index=False))
    else:
        print(smoke(args.out, args.seeds, args.scenarios, args.run_prefix))


if __name__ == "__main__":
    main()
