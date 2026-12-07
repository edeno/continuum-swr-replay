"""The pinned runs are read when called, as ``pinned_runs.<PIN>``.

A pin (a public constant of :mod:`continuum_swr_replay.pinned_runs`) names the
stored run the paper reads. Changing or patching it is the whole switch to
another run only when every reader looks it up on the module at the call. This
test fails, anywhere under ``src/`` and ``scripts/``, on

- (a) a pin imported by name (``from continuum_swr_replay.pinned_runs import
  RATE_SERIES_RUN``, or the relative form), which binds the value at import;
- (b) ``pinned_runs.<PIN>`` read at import: in a module-level statement, a
  class body (a dataclass field's default among them), a default argument or
  a decorator.

The code under ``if __name__ == "__main__":`` and inside functions and lambdas
runs later, so it is not checked. Tests may import a pin by value to compare
against it. There is no exception list. The rule is stated at the top of
``pinned_runs.py``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from continuum_swr_replay import pinned_runs
from tests.support._imports import REPO, parse

ROOTS = (REPO / "src", REPO / "scripts")
PINNED_RUNS_FILE = REPO / "src" / "continuum_swr_replay" / "pinned_runs.py"
PINS = frozenset(
    name for name in vars(pinned_runs) if name.isupper() and not name.startswith("_")
)


def _module_names(tree: ast.Module) -> set[str]:
    """The names the file binds to the ``pinned_runs`` module."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "pinned_runs"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[-1] == "pinned_runs":
                    names.add(alias.asname or alias.name)
    return names


def _import_time(body: list[ast.stmt]) -> Iterator[tuple[ast.AST, str]]:
    """Each expression of ``body`` evaluated at import, with where it sits."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for expr in node.decorator_list:
                yield expr, "decorator"
            for expr in node.args.defaults + node.args.kw_defaults:
                if expr is not None:
                    yield expr, "default argument"
        elif isinstance(node, ast.ClassDef):
            for expr in node.decorator_list + node.bases:
                yield expr, "class header"
            for expr, where in _import_time(node.body):
                yield expr, "class body" if where == "module level" else where
        elif isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            continue
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            for field in ("test", "iter"):
                if isinstance(getattr(node, field, None), ast.AST):
                    yield getattr(node, field), "module level"
            for item in getattr(node, "items", []):
                yield item, "module level"
            nested = [*node.body, *getattr(node, "orelse", [])]
            nested += getattr(node, "finalbody", [])
            for handler in getattr(node, "handlers", []):
                nested += handler.body
            yield from _import_time(nested)
        else:
            yield node, "module level"


def _evaluated(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and its children, leaving out the bodies of lambdas."""
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, ast.Lambda):
            yield from _evaluated(child)


def _violations(path: Path, repo: Path = REPO) -> list[tuple[str, int, str, str]]:
    """``(file, line, kind, pin)`` for each binding of a pin at import in ``path``."""
    tree = parse(path)
    file = str(path.relative_to(repo))
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[-1] == "pinned_runs"
        ):
            found += [
                (file, node.lineno, "(a) imported by name", alias.name)
                for alias in node.names
                if alias.name in PINS or alias.name == "*"
            ]
    modules = _module_names(tree)
    for expr, where in _import_time(tree.body):
        for node in _evaluated(expr):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in PINS
                and ast.unparse(node.value) in modules
            ):
                found.append(
                    (file, node.lineno, f"(b) read at import, {where}", node.attr)
                )
    return found


def test_the_pins_are_the_constants_of_pinned_runs():
    assert PINS == set(pinned_runs.__all__)


def test_no_pin_is_bound_at_import():
    found = sorted(
        violation
        for root in ROOTS
        for path in sorted(root.rglob("*.py"))
        if path != PINNED_RUNS_FILE and "__pycache__" not in path.parts
        for violation in _violations(path)
    )

    assert found == [], (
        "These bind a pinned run at import. Read it when called, as "
        f"pinned_runs.<PIN> inside the function that uses it: {found}"
    )


def test_the_rule_finds_each_kind(tmp_path):
    """Imports by name (absolute, relative, aliased) and reads at import are
    found; reads inside a function, a lambda or the main block are not."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from continuum_swr_replay.pinned_runs import RATE_SERIES_RUN\n"
        "from ..pinned_runs import CONTENT_SERIES_RUN as run\n"
        "from continuum_swr_replay import pinned_runs\n"
        "from continuum_swr_replay import pinned_runs as pins\n"
        "RUN_DIR = 'root' / pinned_runs.MPFC_SERIES_RUN\n"
        "def f(run=pins.EVENT_FEATURES_RUN):\n"
        "    return pinned_runs.STATE_EVIDENCE_RUN\n"
        "class Inputs:\n"
        "    run: str = pinned_runs.SWR_INVENTORY_RUN\n"
        "    def g(self):\n"
        "        return pinned_runs.SWR_INVENTORY_RUN\n"
        "LATER = lambda: pinned_runs.RATE_SERIES_HELDOUT\n"
        "if __name__ == '__main__':\n"
        "    print(pinned_runs.RATE_SERIES_HELDOUT)\n"
    )

    assert _violations(probe, tmp_path) == [
        ("probe.py", 1, "(a) imported by name", "RATE_SERIES_RUN"),
        ("probe.py", 2, "(a) imported by name", "CONTENT_SERIES_RUN"),
        ("probe.py", 5, "(b) read at import, module level", "MPFC_SERIES_RUN"),
        ("probe.py", 6, "(b) read at import, default argument", "EVENT_FEATURES_RUN"),
        ("probe.py", 9, "(b) read at import, class body", "SWR_INVENTORY_RUN"),
    ]
