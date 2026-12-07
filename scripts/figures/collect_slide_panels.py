#!/usr/bin/env python
"""Gather each panel's PNG for a slide from presentation renders at several
scales: for each panel, the render whose text lands nearest the slide spec at
its placed size (``visualization.panel_export.collect_slide_panels``).

Usage
-----
    python scripts/figures/generate_figure04.py --output-dir R/x1.3 \\
        --panels-dir R/x1.3/panels --presentation 1.3   # and other scales
    python scripts/figures/collect_slide_panels.py R slides/
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from continuum_swr_replay.visualization.panel_export import collect_slide_panels


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "source", type=Path, help="A folder of presentation renders' panels"
    )
    parser.add_argument("output", type=Path, help="Where the chosen panels go")
    parser.add_argument(
        "builds",
        type=Path,
        nargs="?",
        default=None,
        help="Where the chosen panels' build steps go (default: OUTPUT/builds)",
    )
    args = parser.parse_args(argv)
    rows = collect_slide_panels(args.source, args.output, args.builds)
    meeting = sum(bool(row.get("meets_slide_spec")) for row in rows)
    print(f"{len(rows)} panels to {args.output}; {meeting} meet the slide spec")


if __name__ == "__main__":
    main()
