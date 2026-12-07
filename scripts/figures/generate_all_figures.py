#!/usr/bin/env python
"""Generate the main manuscript figures: Figures 1 to 7.

Runs each script in ``FIGURE_SCRIPTS`` in turn, each in its own subprocess
with this Python interpreter, so no matplotlib state carries from one figure
to the next. Run it from the repository root: the script paths are relative
to it.

Figures it covers (``FIGURE_SCRIPTS``):
- figure01 (``generate_figure01.py``): Switching state-space model
  (simulated example)
- figure02 (``generate_figure02.py``): Model works on real data (example +
  distributions + triggered avg)
- figure03 (``generate_figure03.py``): what a single SWR or no-SWR event is,
  its form and where its content lies on the track
- figure04 (``generate_figure04.py``): when SWR and no-SWR events occur in a
  visit (the rate series run ``pinned_runs.RATE_SERIES_RUN``)
- figure05 (``generate_figure05.py``): how the content changes over a visit
  and with experience (the content series run ``pinned_runs.CONTENT_SERIES_RUN``)
- figure06 (``generate_figure06.py``): from one event to the next (the rate
  and the content series runs)
- figure07 (``generate_figure07.py``): mPFC units around SWR and no-SWR
  events (the mPFC series run ``pinned_runs.MPFC_SERIES_RUN``)

With ``--include-supp`` it then draws the supplementary figures S1 to S5
(``SUPPLEMENTARY_FIGURE_SCRIPTS``, ``generate_supp_figure01.py`` to
``generate_supp_figure05.py``), each given the options its script takes.
It does not run ``generate_supp_literature_table.py`` (Supplementary Table
S1); run it directly.

The panel export's options (``visualization/panel_export.py``) are passed to
every script: ``--panels-dir`` (each lettered panel also saved as its own PNG,
for a talk), ``--panels-transparent``, ``--panels-dpi`` and ``--presentation``.
``--output-root`` draws the figures into another folder than
``paper/figures`` (each in its own subfolder; Supplementary Figure S1's
recording numbers go there too, not into ``paper/reported/inputs``); a
presentation render needs it.

Usage:
    uv run python scripts/figures/generate_all_figures.py
    uv run python scripts/figures/generate_all_figures.py --skip figure01 figure07
    uv run python scripts/figures/generate_all_figures.py --only figure02 figure03
    uv run python scripts/figures/generate_all_figures.py --include-supp
    uv run python scripts/figures/generate_all_figures.py --include-supp \
        --output-root /tmp/talk --panels-dir /tmp/talk/panels
"""

import argparse
import logging
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from continuum_swr_replay.paths import PROCESSED_DATA_DIR_ENV

# Map of figure scripts and their output directories
FIGURE_SCRIPTS = {
    "figure01": {
        "script": "scripts/figures/generate_figure01.py",
        "output_dir": "paper/figures/figure01",
    },
    "figure02": {
        "script": "scripts/figures/generate_figure02.py",
        "output_dir": "paper/figures/figure02",
        # its event inputs were made before the table rebuild: without the
        # option the script refuses them
        "args": ["--draft"],
    },
    "figure03": {
        "script": "scripts/figures/generate_figure03.py",
        "output_dir": "paper/figures/figure03",
        # its event inputs were made before the table rebuild: without the
        # option the script refuses them
        "args": ["--draft"],
    },
    "figure04": {
        "script": "scripts/figures/generate_figure04.py",
        "output_dir": "paper/figures/figure04",
    },
    "figure05": {
        "script": "scripts/figures/generate_figure05.py",
        "output_dir": "paper/figures/figure05",
    },
    "figure06": {
        "script": "scripts/figures/generate_figure06.py",
        "output_dir": "paper/figures/figure06",
    },
    "figure07": {
        "script": "scripts/figures/generate_figure07.py",
        "output_dir": "paper/figures/figure07",
    },
}

# The supplementary figures, run after the main ones with --include-supp
SUPPLEMENTARY_FIGURE_SCRIPTS = {
    "supp_figure01": {
        "script": "scripts/figures/generate_supp_figure01.py",
        "output_dir": "paper/figures/supp_figure01",
    },
    "supp_figure02": {
        "script": "scripts/figures/generate_supp_figure02.py",
        "output_dir": "paper/figures/supp_figure02",
        # as S3: its inputs were made before the table rebuild
        "args": ["--draft"],
    },
    "supp_figure03": {
        "script": "scripts/figures/generate_supp_figure03.py",
        "output_dir": "paper/figures/supp_figure03",
        # its event inputs were made before the table rebuild: without the
        # option the script refuses them
        "args": ["--draft"],
    },
    "supp_figure04": {
        "script": "scripts/figures/generate_supp_figure04.py",
        "output_dir": "paper/figures/supp_figure04",
    },
    "supp_figure05": {
        "script": "scripts/figures/generate_supp_figure05.py",
        "output_dir": "paper/figures/supp_figure05",
    },
}


def run_figure_script(
    script_name: str,
    script_config: dict,
    data_dir: Path | None,
    extra_args: Sequence[str] = (),
) -> tuple[bool, float]:
    """Run a single figure generation script.

    Parameters
    ----------
    script_name : str
        Name of the figure (e.g., "figure01")
    script_config : dict
        Script configuration with 'script' and 'output_dir' keys, and
        'args' for the script's own options
    data_dir : Path | None
        The data root the script reads (``$CSR_PROCESSED_DATA_DIR``), when not
        the caller's.
    extra_args : sequence of str, optional
        Options given to every script (the panel export's).

    Returns
    -------
    tuple[bool, float]
        (success, elapsed_time) - whether script succeeded and time taken
    """
    logging.info(f"Generating {script_name}...")

    cmd = [sys.executable, script_config["script"]]
    cmd.extend(["--output-dir", script_config["output_dir"]])
    cmd.extend(script_config.get("args", ()))
    cmd.extend(extra_args)

    # the data root of every script ($CSR_PROCESSED_DATA_DIR, read through paths)
    env = dict(os.environ)
    if data_dir:
        env[PROCESSED_DATA_DIR_ENV] = str(data_dir)

    start_time = time.time()
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        elapsed = time.time() - start_time
        logging.info(f"  {script_name} completed in {elapsed:.1f}s")
        return True, elapsed
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        logging.error(f"  {script_name} failed after {elapsed:.1f}s")
        logging.error(f"  stderr:\n{e.stderr}")
        return False, elapsed


def main(argv: Sequence[str] | None = None) -> None:
    """Main script execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data directory override (default: paths.processed_data_dir())",
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        help="Figure(s) to skip (e.g., --skip figure01 figure07)",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="Only generate specific figure(s) (e.g., --only figure02 figure03)",
    )
    parser.add_argument(
        "--include-supp",
        action="store_true",
        help="After the main figures, also generate Supplementary Figures S1 to S5 "
        "(names supp_figure01 to supp_figure05 for --skip and --only)",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Draw each figure into <root>/<figure> instead of paper/figures "
        "(Supplementary Figure S1's recording numbers into its folder too)",
    )
    parser.add_argument(
        "--panels-dir",
        type=Path,
        default=None,
        help="Also save each figure's lettered panels as PNGs into this folder",
    )
    parser.add_argument("--panels-transparent", action="store_true")
    parser.add_argument("--panels-dpi", type=int, default=None)
    parser.add_argument(
        "--presentation",
        type=float,
        default=None,
        metavar="SCALE",
        help="Draw the figures for a talk, text and lines SCALE times larger "
        "(needs --output-root)",
    )

    args = parser.parse_args(argv)
    if args.presentation is not None and args.output_root is None:
        parser.error("--presentation needs --output-root")

    scripts = dict(FIGURE_SCRIPTS)
    if args.include_supp:
        scripts.update(SUPPLEMENTARY_FIGURE_SCRIPTS)
    if args.output_root is not None:
        scripts = {
            name: {**config, "output_dir": str(args.output_root / name)}
            for name, config in scripts.items()
        }
        if "supp_figure01" in scripts:
            numbers = args.output_root / "supp_figure01" / "recording_numbers.csv"
            config = scripts["supp_figure01"]
            config["args"] = [
                *config.get("args", ()),
                "--recording-numbers",
                str(numbers),
            ]
    extra: list[str] = []
    if args.panels_dir is not None:
        extra += ["--panels-dir", str(args.panels_dir)]
    if args.panels_transparent:
        extra.append("--panels-transparent")
    if args.panels_dpi is not None:
        extra += ["--panels-dpi", str(args.panels_dpi)]
    if args.presentation is not None:
        extra += ["--presentation", str(args.presentation)]

    # Determine which figures to generate
    if args.only:
        figures_to_generate = {k: v for k, v in scripts.items() if k in args.only}
    else:
        figures_to_generate = {k: v for k, v in scripts.items() if k not in args.skip}

    # Validate figure names
    invalid_names = set(args.skip + args.only) - set(scripts.keys())
    if invalid_names:
        logging.error(f"Invalid figure name(s): {', '.join(invalid_names)}")
        logging.error(f"Valid names: {', '.join(scripts.keys())}")
        sys.exit(1)

    # Print summary
    logging.info("=" * 60)
    logging.info("Generating Manuscript Figures")
    logging.info("=" * 60)
    logging.info(f"Figures: {', '.join(figures_to_generate.keys())}")
    if args.skip:
        logging.info(f"Skipping: {', '.join(args.skip)}")
    logging.info("=" * 60)

    # Run each figure script
    results = {}
    total_start = time.time()

    for name, config in figures_to_generate.items():
        success, elapsed = run_figure_script(name, config, args.data_dir, extra)
        results[name] = {"success": success, "time": elapsed}

    total_elapsed = time.time() - total_start

    # Print summary
    logging.info("=" * 60)
    logging.info("Summary")
    logging.info("=" * 60)

    successful = [name for name, res in results.items() if res["success"]]
    failed = [name for name, res in results.items() if not res["success"]]

    for name in successful:
        logging.info(f"  {name:12s} {results[name]['time']:6.1f}s")

    for name in failed:
        logging.error(f"  {name:12s} {results[name]['time']:6.1f}s")

    logging.info("-" * 60)
    logging.info(
        f"Total: {len(successful)}/{len(results)} succeeded in {total_elapsed:.1f}s"
    )

    if failed:
        logging.error(f"Failed: {', '.join(failed)}")
        sys.exit(1)
    else:
        logging.info("All figures generated successfully!")


if __name__ == "__main__":
    main()
