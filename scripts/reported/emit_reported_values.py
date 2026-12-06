"""Write the reported values into paper/reported_values.tex and the docs' inline markers.

Reads every summary file in ``paper/reported/`` (``summarize.py`` writes
them), writes the LaTeX macros and ``paper/reported/questions.md`` (every question
of ``reported/questions.py`` with the values that answer it), and rewrites the
number inside every
``<!--v:<summary>.key-->...<!--/v-->`` marker in the markdown under ``paper/``
and ``docs/``. Every number it changes is listed on the screen and in
``paper/reported/changes.md`` (a dated section is appended for each emit that
changes numbers), so a replaced number is never silent. It also prints how many
values ``paper/main.tex`` cites, read from the macros the manuscript uses.

Everything that can fail runs before anything is written: the summaries are
read (exactly one ``<name>.json`` per summary), ``questions.md`` is rendered, each
summary's staleness is worked out and every doc's markers are filled in memory.
Only then are the files written and the changes logged, so a replaced number is
never left unlisted by a crash.

A summary written before the question list changed its tags is still emitted: the
number of values with tag problems is printed for each summary, and each one is
listed in ``questions.md``, until the summary is rebuilt. A summary whose code has
changed since it was built is named too, but never refused: ``check_release.py``
is the check that fails, at a milestone.

Usage::

    uv run --frozen python scripts/reported/emit_reported_values.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from continuum_swr_replay.paths import (
    manuscript_path,
    reported_values_tex,
    repository_root,
    summary_dir,
)
from continuum_swr_replay.reported.emit import (
    cited_values,
    emit,
    manuscript_source,
    marked_docs,
    questions_view,
)
from continuum_swr_replay.reported.release import staleness
from continuum_swr_replay.reported.values import read_summaries, summary_tag_problems


def doc_roots() -> tuple[Path, ...]:
    """The folders whose docs carry value markers: ``paper/`` and ``docs/``."""
    return (repository_root() / "paper", repository_root() / "docs")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    root = repository_root()
    tex_path, manuscript = reported_values_tex(), manuscript_path()
    summaries_dir = summary_dir()
    changes_path = summaries_dir / "changes.md"
    questions_path = summaries_dir / "questions.md"
    summaries = read_summaries(summaries_dir)
    view = questions_view(summaries)
    notices = []
    for name, summary in summaries.items():
        problems = summary_tag_problems(summary)
        if problems:
            notices.append(
                f"  {name}.json: {len(problems)} values with tag problems "
                "(listed in questions.md; rebuild the summary)"
            )
        notices += [f"  {name}.json: {r}" for r in staleness(summary, root)]
    cited = cited_values(summaries, manuscript_source(manuscript, tex_path))
    docs = marked_docs(doc_roots())
    changes = emit(summaries, tex_path, docs, root)
    if changes:
        if not changes_path.exists():
            changes_path.write_text(
                "# Reported values the emitter changed\n\n"
                "Each section is one emit that changed numbers: the text that was in each\n"
                "marker, and the computed value now there. Newest last.\n"
            )
        section = [
            "",
            f"## {date.today().isoformat()}",
            "",
            "| Doc | Key | Was | Now |",
            "|---|---|---|---|",
            *(f"| `{c.doc}` | `{c.key}` | {c.old} | {c.new} |" for c in changes),
            "",
        ]
        with changes_path.open("a") as f:
            f.write("\n".join(section))
    questions_path.write_text(view)
    print(
        f"wrote {tex_path.relative_to(root)} and "
        f"{questions_path.relative_to(root)}; filled {len(docs)} docs"
    )
    print(
        f"{manuscript.relative_to(root)} cites "
        f"{sum(map(len, cited.values()))} of "
        f"{sum(len(s.values) for s in summaries.values())} values"
    )
    for notice in notices:
        print(notice)
    for c in changes:
        print(f"  {c.doc}: {c.key}: {c.old!r} -> {c.new!r}")
    print(f"{len(changes)} numbers changed; listed in {changes_path.relative_to(root)}")


if __name__ == "__main__":
    main()
