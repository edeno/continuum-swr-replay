"""Check the summaries and the figures' records before a milestone: summaries present, built from committed code, current with it and with their inputs, and tagged with known questions; figures drawn from committed code and the pinned runs.

Run at a milestone (a draft going to the co-authors, submission, a release), not on
every commit: during development a summary may lag the code, and
``emit_reported_values.py`` only reports it. Run it where the processed data is, so
the inputs can be re-checked. Exits 1, naming each summary to rebuild and why, when:

- a summary's ``<name>.json`` is missing, or another ``.json`` is there;
- a summary has no code record;
- it was built from uncommitted files (a trial build put among the summaries);
- its recorded files (its code, and the inputs the repository tracks), or
  ``uv.lock``, have changed since;
- a recorded single-file input has changed since, or is not on this machine
  (``--code-only`` skips the inputs, and says so);
- it has values with tag problems (the question list does not know a tag, or the
  question does not list the figure);
- the manuscript cites one of its values that is pending;
- ``paper/reported_values.tex`` is not what the summaries give (edited by hand,
  or not regenerated after a rebuild);
- a committed figure's record (``paper/figures/<figure>/<figure>.provenance.json``)
  says it was drawn from uncommitted code, is a draft render, or names a series
  run other than the pinned one, whose values the text cites; or the figure's
  PDF embeds a font other than Arial (a render on a machine whose matplotlib
  did not find Arial) (``reported.release.figure_problems``).

Which values the manuscript cites is read from ``paper/main.tex`` and the other
``.tex`` files under ``paper/``, by their macros; how many is listed as a note. Sets of input files are not re-checked
(their records name a label, not the builder's selection); they are noted too.

Usage::

    uv run --frozen python scripts/reported/check_release.py
    uv run --frozen python scripts/reported/check_release.py --code-only
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from continuum_swr_replay.paths import (
    figure_dir,
    manuscript_path,
    reported_values_tex,
    repository_root,
    summary_dir,
)
from continuum_swr_replay.reported.emit import manuscript_source, tex_file
from continuum_swr_replay.reported.release import figure_problems, release_problems
from continuum_swr_replay.reported.values import read_summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="check the code records and tags, not the inputs",
    )
    args = parser.parse_args(argv)
    root, tex_path = repository_root(), reported_values_tex()
    try:
        summaries = read_summaries(summary_dir())
    except ValueError as error:
        print(error)
        return 1
    problems, notes = release_problems(
        summaries,
        root,
        manuscript_source(manuscript_path(), tex_path),
        check_inputs=not args.code_only,
    )
    macros_current = tex_path.read_text() == tex_file(summaries)
    figures = figure_problems(figure_dir())
    n_figures = len(list(figure_dir().glob("*/*.provenance.json")))
    for name in summaries:
        print(f"{name}.json:")
        for problem in problems.get(name, []):
            print(f"  - {problem}")
        for note in notes.get(name, []):
            print(f"  (note) {note}")
    if not macros_current:
        print(
            f"{tex_path.relative_to(root)} is not what the summaries give; "
            "run `make reported-values`"
        )
    if problems:
        print(
            f"{len(problems)} of {len(summaries)} summaries with problems; rebuild a "
            "stale one with scripts/reported/summarize.py, then `make reported-values`"
        )
    for figure, found in figures.items():
        print(f"{figure}:")
        for problem in found:
            print(f"  - {problem}")
    if figures:
        print(
            f"{len(figures)} of {n_figures} figure records with problems; render "
            "it again from a clean commit, on the pinned runs, without --draft and "
            "where matplotlib finds Arial"
        )
    if problems or not macros_current or figures:
        return 1
    checked = (
        "code, tags, citations and macros"
        if args.code_only
        else "code, tags, citations, macros and single-file inputs"
    )
    print(f"all {len(summaries)} summaries are current: {checked} checked")
    print(
        f"all {n_figures} figure records are current: commit, draft, runs and "
        "font checked"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
