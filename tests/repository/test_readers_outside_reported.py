"""The readers of stored outputs live outside the summary builders.

``reported/`` names and describes values. The readers of stored outputs and
their checks (where an output is, why it is stale, what a figure refuses) live
in the foundation or beside the analysis that owns the output, so a figure, an
analysis or a runner reads a stored output without importing the builders.
Nothing outside ``reported/``, ``scripts/reported/`` and the tests imports the
builders' input modules (:data:`INPUT_MODULES`; ``reported/inputs.py``, which
held the readers until 2026-12-06, is named so that it does not come back).
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.support._imports import parse

REPO = Path(__file__).resolve().parents[2]

INPUT_MODULES = frozenset(
    {
        "continuum_swr_replay.reported.inputs",
        "continuum_swr_replay.reported.events.inputs",
    }
)

ALLOWED = ("src/continuum_swr_replay/reported/", "scripts/reported/", "tests/")


def _imported_names(tree: ast.Module) -> set[str]:
    """The names taken from :data:`INPUT_MODULES`; a whole module counts as
    ``*``."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module in INPUT_MODULES:
                names |= {alias.name for alias in node.names}
            elif any(
                f"{node.module}.{alias.name}" in INPUT_MODULES for alias in node.names
            ):
                names.add("*")
        elif isinstance(node, ast.Import):
            if any(alias.name in INPUT_MODULES for alias in node.names):
                names.add("*")
    return names


def test_nothing_outside_the_builders_imports_their_inputs():
    found = {}
    for path in sorted([*REPO.glob("src/**/*.py"), *REPO.glob("scripts/**/*.py")]):
        relative = path.relative_to(REPO).as_posix()
        if relative.startswith(ALLOWED):
            continue
        names = _imported_names(parse(path))
        if names:
            found[relative] = names
    assert found == {}
