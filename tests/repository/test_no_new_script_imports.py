"""Scripts are not libraries: no script imports ``scripts``.

Shared code belongs in the package (``src/continuum_swr_replay``), which a
script imports without putting the repository root on ``sys.path``. This test
fails on any ``from scripts.<path> import`` or ``import scripts.<path>`` in a
file under ``scripts/``, unless the (importing file, target module) pair is in
:data:`ALLOWED`. Tests may import scripts. The package may not import
``scripts`` at all (``test_import_layering``'s ``src_imports_no_scripts``).

:data:`ALLOWED` is the current exception list and only shrinks: an entry whose
import is gone fails the test, so moving shared code out removes its entry.
``scripts/README.md`` states the rule and points here.
"""

from __future__ import annotations

import functools
from pathlib import Path

from tests.support._imports import REPO, imported_modules, module_index

SCRIPTS = REPO / "scripts"

#: (importing file relative to the repo, target module) -> why it is allowed.
ALLOWED: dict[tuple[str, str], str] = {
    ("scripts/decoding/run_decoding_bandit.py", "scripts.decoding._decode_runner"): (
        "The decode runner reads analysis.event_definition (the SWR source and the "
        "decode masks), which decoding/, a foundation package, may not import; its "
        "home in the package is not decided."
    ),
}


def _script_imports(path: Path, root: Path = SCRIPTS) -> set[str]:
    """Every ``scripts.*`` module ``path`` (a file under ``root``) imports."""
    return {m for m in imported_modules(path, root) if m.split(".")[0] == "scripts"}


@functools.cache
def _forbidden_imports(root: Path = SCRIPTS) -> frozenset[tuple[str, str]]:
    return frozenset(
        (str(path.relative_to(root.parent)), target)
        for path in module_index(root).values()
        for target in _script_imports(path, root)
    )


def test_no_script_imports_another_script_outside_the_allowlist():
    new = sorted(_forbidden_imports() - set(ALLOWED))

    assert new == [], (
        "These import from scripts/. Move the shared code into "
        f"src/continuum_swr_replay (see scripts/README.md): {new}"
    )


def test_the_allowlist_only_names_imports_that_exist():
    """An allowlist entry whose import is gone must be removed, so the list shrinks."""
    stale = sorted(set(ALLOWED) - _forbidden_imports())

    assert stale == []


def test_the_rule_reads_the_module_not_the_imported_name(tmp_path):
    """Any module of ``scripts``, ``_``-prefixed or not, inside a function or not,
    is reported; an import of the package is not."""
    root = tmp_path / "scripts"
    for module in (
        "checks/_helper.py",
        "detector_comparison/report_inventory_comparison.py",
        "detector_comparison/run_event_features.py",
        "replay_models/content/fit_replay_content_models.py",
    ):
        (root / module).parent.mkdir(parents=True, exist_ok=True)
        (root / module).write_text("")
    probe = root / "checks" / "probe.py"
    probe.write_text(
        "from scripts.checks import _helper\n"
        "from scripts.detector_comparison import run_event_features\n"
        "from scripts.detector_comparison.report_inventory_comparison import _private\n"
        "from continuum_swr_replay.runs import io\n"
        "def run():\n"
        "    import scripts.replay_models.content.fit_replay_content_models as fitter\n"
    )
    assert _script_imports(probe, root) == {
        "scripts.checks._helper",
        "scripts.detector_comparison.run_event_features",
        "scripts.detector_comparison.report_inventory_comparison",
        "scripts.replay_models.content.fit_replay_content_models",
    }
    assert _forbidden_imports(root) == {
        ("scripts/checks/probe.py", "scripts.checks._helper"),
        ("scripts/checks/probe.py", "scripts.detector_comparison.run_event_features"),
        (
            "scripts/checks/probe.py",
            "scripts.detector_comparison.report_inventory_comparison",
        ),
        (
            "scripts/checks/probe.py",
            "scripts.replay_models.content.fit_replay_content_models",
        ),
    }
