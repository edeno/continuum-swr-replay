"""Importing a script changes no global state.

A script sets up logging, the matplotlib backend, the figure style and warning
filters in its ``main()``, never at module level: the tests import scripts, and a
filter or a style set at import would reach every test of the process (a figure
test once passed or failed with the order of the files for that reason). A
blanket ``warnings.filterwarnings("ignore")`` hid a division by zero in a figure
check, so a warning filter is banned at module level whatever it filters. No
script edits ``sys.path`` at import either: scripts import only the package.

This test reads every ``scripts/**/*.py`` and fails on a module-level statement
(outside every function and class, and outside the ``if __name__ == "__main__":``
block) that calls one of :data:`BANNED`, unless the (file, call) pair is in
:data:`ALLOWED`. The allowlist only shrinks: an entry whose statement is gone
fails the test.

Not banned, because it must run before an import: setting ``os.environ`` (the
JAX platform, the BLAS thread count) at the top of a runner.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.support._imports import REPO, parse

SCRIPTS = REPO / "scripts"

#: The calls a script may not make at import, as dotted names (the last part of an
#: attribute chain is enough: ``figure_utilities.set_figure_defaults`` matches).
BANNED = frozenset(
    {
        "logging.basicConfig",
        "warnings.filterwarnings",
        "warnings.simplefilter",
        "matplotlib.use",
        "mpl.use",
        "set_figure_defaults",
        "set_publication_style",
        "plt.style.use",
        "sys.path.insert",
        "sys.path.append",
    }
)

#: (file relative to the repository, banned call) -> why it is allowed for now.
ALLOWED: dict[tuple[str, str], str] = {
    (
        "scripts/figures/generate_supp_figure02.py",
        "logging.basicConfig",
    ): "moved into main() on the Figure S2 branch, not merged yet",
    (
        "scripts/figures/generate_supp_figure02.py",
        "set_figure_defaults",
    ): "moved into main() on the Figure S2 branch, not merged yet",
    (
        "scripts/figures/generate_supp_figure02.py",
        "set_publication_style",
    ): "moved into main() on the Figure S2 branch, not merged yet",
    (
        "scripts/figures/generate_supp_figure02.py",
        "warnings.filterwarnings",
    ): "removed on the Figure S2 branch, not merged yet",
}


def _dotted(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _is_main_guard(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


def _module_level_calls(body: list[ast.stmt]) -> list[str]:
    """The dotted name of every call a module makes when it is imported: in its
    top-level statements and in the blocks they hold (``if``, ``for``, ``with``,
    ``try``), but in no function, class, lambda or ``__main__`` block."""
    calls: list[str] = []

    def visit(node: ast.AST) -> None:
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            return
        if isinstance(node, ast.Call) and (name := _dotted(node.func)):
            calls.append(name)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for node in body:
        if not _is_main_guard(node):
            visit(node)
    return calls


def _banned(name: str) -> str | None:
    """The banned call ``name`` is, or None."""
    for banned in BANNED:
        if name == banned or name.endswith(f".{banned}"):
            return banned
    return None


def side_effects(root: Path = SCRIPTS) -> set[tuple[str, str]]:
    """Each (file relative to ``root``'s parent, banned call) made at import."""
    found = set()
    for path in sorted(root.rglob("*.py")):
        for name in _module_level_calls(parse(path).body):
            if (banned := _banned(name)) is not None:
                found.add((str(path.relative_to(root.parent)), banned))
    return found


def test_no_script_changes_global_state_at_import():
    new = sorted(side_effects() - set(ALLOWED))

    assert new == [], (
        "These scripts change global state when imported; make the call the "
        f"first lines of main(): {new}"
    )


def test_the_allowlist_only_names_statements_that_exist():
    """An allowlist entry whose statement is gone must be removed."""
    assert sorted(set(ALLOWED) - side_effects()) == []


def test_the_rule_sees_a_call_in_a_block_and_not_one_in_a_function(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "at_import.py").write_text(
        "import logging\nimport warnings\n"
        "from x import figure_utilities\n"
        "for category in (UserWarning,):\n"
        "    warnings.filterwarnings('ignore', category=category)\n"
        "figure_utilities.set_figure_defaults(context='paper')\n"
        "try:\n    logging.basicConfig(level=10)\nexcept Exception:\n    pass\n"
        "if True:\n    def later():\n        logging.basicConfig()\n"
    )
    (scripts / "in_main.py").write_text(
        "import logging\nimport os\nimport sys\n"
        "os.environ.setdefault('JAX_PLATFORMS', 'cpu')\n"
        "def main():\n"
        "    logging.basicConfig(level=10)\n"
        "    sys.path.insert(0, '.')\n"
        "class A:\n    def b(self):\n        logging.basicConfig()\n"
        "if __name__ == '__main__':\n    logging.basicConfig()\n    main()\n"
    )

    assert side_effects(scripts) == {
        ("scripts/at_import.py", "warnings.filterwarnings"),
        ("scripts/at_import.py", "set_figure_defaults"),
        ("scripts/at_import.py", "logging.basicConfig"),
    }
