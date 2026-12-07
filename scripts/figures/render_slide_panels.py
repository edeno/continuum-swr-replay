#!/usr/bin/env python
"""Render figures' panels for slides and gather each panel's chosen render.

By default each figure is drawn only at the presentation factors its panels'
recorded choices use (``panel_export.SLIDE_CHOICES``, in the catalog's
folder), and each panel is taken from its recorded render: a panel that its
recorded render no longer exports, or that met the slide spec there and no
longer does, stops the run with its name. With ``--full-search`` each figure
is drawn at every factor of its search (:data:`SEARCH`), each panel's best
render is chosen (``slide_spec.choose_render``), and the choices are
rewritten, printing what changed: run it when a layout changes.

The renders of the figures named replace theirs in ``RENDERS``; the panels of
every figure rendered there are then gathered into ``SLIDES`` and their build
steps into ``BUILDS`` (``panel_export.collect_slide_panels``). Run from the
checkout with ``$CSR_PROCESSED_DATA_DIR`` set; nothing is written under
``paper/`` (Supplementary Figure S1's recording numbers go to ``RENDERS``).

Usage
-----
    python scripts/figures/render_slide_panels.py 4 --renders R --slides S
    python scripts/figures/render_slide_panels.py 1 2 3 4 5 6 7 S1 \\
        --renders R --slides S --builds B --jobs 16 [--full-search]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from continuum_swr_replay.visualization.panel_export import (
    SLIDE_CHOICES,
    chosen_factors,
    collect_slide_panels,
    read_slide_choices,
    record_slide_choices,
)

SCALES = tuple(round(1.0 + 0.1 * k, 1) for k in range(11))
"""The presentation factors of a full search, 1.0 to 2.0."""

Factor = tuple[float, float | None]

SEARCH: dict[str, tuple[Factor, ...]] = {
    **{f"{n}": tuple((s, None) for s in SCALES) for n in range(3, 8)},
    "1": (
        *((s, None) for s in SCALES),
        (2.0, 1.2),
        (2.0, 1.4),
        (2.0, 1.6),
        (1.8, 1.2),
        (1.6, 1.2),
        (1.8, 1.4),
    ),
    # above 1.3 the fit of Figure 2's bottom row diverges (panel_layout.fit_panel)
    "2": tuple((s, None) for s in SCALES[:4]),
    # S1a's examples are tall columns of four rows: text larger than the
    # figure's height needs a height factor under the scale
    "S1": (
        *((s, None) for s in SCALES),
        (1.2, 1.0),
        (1.4, 1.2),
        (1.5, 1.3),
        (1.6, 1.4),
        (1.8, 1.5),
        (2.0, 1.7),
        (2.0, 1.5),
        (2.0, 1.4),
        (2.0, 1.3),
        (1.8, 1.3),
        (1.8, 1.2),
    ),
}
"""Each figure's renders in a full search: (scale, height factor or None)."""

SLOW = ("7", "2", "1")
"""The figures whose renders take longest (Figure 7's about 5 minutes)."""

DRAFT = {"2", "3"}
"""The figures drawn with ``--draft`` (their pinned runs are drafts)."""


def names(figure: str) -> tuple[str, str]:
    """A figure's (saved name, label in the panels' file names)."""
    if figure.startswith("S"):
        number = int(figure[1:])
        return f"supp_figure{number:02d}", f"figS{number}"
    return f"figure{int(figure):02d}", f"fig{int(figure):02d}"


def tag(factor: Factor) -> str:
    scale, height = factor
    return f"x{scale}" + ("" if height is None else f"h{height}")


def render(figure: str, factor: Factor, renders: Path, timeout: float) -> str:
    """Draw ``figure`` once at ``factor`` into ``renders``; the result's line."""
    name, label = names(figure)
    command = [
        sys.executable,
        f"scripts/figures/generate_{name}.py",
        "--output-dir",
        str(renders / "render" / tag(factor) / name),
        "--panels-dir",
        str(renders / tag(factor) / label),
        "--presentation",
        str(factor[0]),
    ]
    if factor[1] is not None:
        command += ["--presentation-height", str(factor[1])]
    if figure in DRAFT:
        command.append("--draft")
    if figure == "S1":
        numbers = renders / "render" / tag(factor) / "recording_numbers.csv"
        command += ["--recording-numbers", str(numbers)]
    log = renders / f"{label}_{tag(factor)}.log"
    start = time.monotonic()
    with open(log, "w") as handle:
        try:
            code = subprocess.run(
                command, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            code = -1
    return f"{label} {tag(factor)} exit={code} {time.monotonic() - start:.0f}s"


def clear(figure: str, renders: Path) -> None:
    """Remove ``figure``'s earlier renders from ``renders``."""
    name, label = names(figure)
    for old in [*renders.glob(f"x*/{label}"), *renders.glob(f"render/x*/{name}")]:
        shutil.rmtree(old)
    for log in renders.glob(f"{label}_x*.log"):
        log.unlink()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("figures", nargs="+", choices=sorted(SEARCH))
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--slides", type=Path, required=True)
    parser.add_argument("--builds", type=Path, default=None)
    parser.add_argument("--full-search", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--choices", type=Path, default=SLIDE_CHOICES)
    args = parser.parse_args(argv)
    choices = read_slide_choices(args.choices)
    jobs = []
    for figure in args.figures:
        label = names(figure)[1]
        factors = SEARCH[figure] if args.full_search else chosen_factors(choices, label)
        if not factors:
            parser.error(f"{label} has no recorded choices: run --full-search")
        jobs += [(figure, factor) for factor in factors]
    # the slowest figures first, so that the last renders to start are short
    jobs.sort(key=lambda job: SLOW.index(job[0]) if job[0] in SLOW else len(SLOW))
    args.renders.mkdir(parents=True, exist_ok=True)
    for figure in args.figures:
        clear(figure, args.renders)
    start = time.monotonic()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(
            pool.map(lambda job: render(*job, args.renders, args.timeout), jobs)
        )
    print("\n".join(results))
    print(f"{len(jobs)} renders in {time.monotonic() - start:.0f} s")
    failed = [line for line in results if " exit=0 " not in line]
    if failed:
        sys.exit(f"failed renders (logs in {args.renders}): {failed}")
    searched = [names(f)[1] for f in args.figures] if args.full_search else []
    slides = args.slides.with_name(args.slides.name + ".new")
    swaps = [(slides, args.slides)]
    builds_new = slides / "builds"
    if args.builds is not None:
        builds_new = args.builds.with_name(args.builds.name + ".new")
        swaps.append((builds_new, args.builds))
    for new, _ in swaps:
        shutil.rmtree(new, ignore_errors=True)
    rows = collect_slide_panels(args.renders, slides, builds_new, choices, searched)
    for new, old in swaps:
        shutil.rmtree(old, ignore_errors=True)
        if new.exists():
            new.rename(old)
    meeting = sum(bool(row.get("meets_slide_spec")) for row in rows)
    print(f"{len(rows)} panels to {args.slides}; {meeting} meet the slide spec")
    if searched:
        changes = record_slide_choices(rows, searched, args.choices)
        print(f"choices of {', '.join(searched)} in {args.choices}:")
        print("\n".join(f"  {c}" for c in changes) or "  unchanged")


if __name__ == "__main__":
    main()
