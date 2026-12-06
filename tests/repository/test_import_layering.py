"""The package's import layering, checked statically.

Each rule names edges that are forbidden by design and cheap to reintroduce by
adding a convenient import. The rules are predicates over the module import
graph (:func:`tests.support._imports.module_edges`) and the package graph built
from it (:func:`package_graph`). Nothing is imported, so a violation is
reported as a plain edge rather than as an ``ImportError`` from a cycle:

- ``data_loaders_import_no_analysis``: loading is upstream of every analysis;
  the reverse edge makes the loaders unusable on their own and invites an
  import cycle.
- ``analysis_imports_no_visualization``: analysis code does not import
  plotting code.
- ``src_imports_no_scripts``: the package does not import the ``scripts/``
  tree.
- ``foundation_imports_only_foundation``: a foundation module
  (:data:`FOUNDATION`) imports, from within the package, only other
  foundation modules, and nothing from ``scripts``.
- ``event_definition_imports_only_foundation``: the rule
  (``analysis.event_definition``: analyzed time, immobility, the non-local
  event rule, the canonical SWR source) imports, from within the package, only
  foundation modules, ``analysis.constants``, ``analysis.shared_statistics``
  and itself, and nothing from ``scripts``.
- ``regression_imports_only_foundation``: the shared fitter
  (``analysis.regression``: likelihoods, penalized Newton, penalized splines)
  knows nothing of the task. It imports, from within the package, only
  foundation modules, ``analysis.constants``, ``analysis.shared_statistics``
  and itself, and nothing from ``scripts``; any ``analysis`` package may
  import it.
- ``event_packages_import_in_order``: the Part 1 and Part 2 packages
  (:data:`EVENT_RANK`) import in pipeline order: ``event_definition``, then
  ``decode_quality``, then ``detection``, then ``event_evidence``, then
  ``event_properties`` and ``detector_comparison``. A package imports only
  those of a lower rank, so ``decode_quality`` does not import ``detection``
  and ``event_properties`` and ``detector_comparison`` do not import each
  other.
- ``event_packages_import_no_behavior``: the packages of
  :data:`EVENT_RANK` above ``event_definition`` do not reach into
  ``behavior``, ``event_tables`` or ``replay_models``.
  Several of those import them, so a back edge is also a cycle; this rule
  holds the event packages below them even if one stops importing them.
- ``data_flow_packages_import_one_way``: ``analysis.behavior``,
  ``analysis.event_tables`` and ``analysis.replay_models`` import in that
  order (:data:`DATA_FLOW_RANK`): ``behavior`` imports neither of the others,
  and ``event_tables`` does not import ``replay_models``.
- ``behavior_top_level_imports_no_covariates``: a module at the top level of
  ``analysis.behavior`` (``design_constants``, ``history_basis``,
  ``spatial_mapping``) does not import the ``covariates`` subpackage, which
  reads them.
- ``replay_models_subpackages_import_no_other``: inside
  ``analysis.replay_models`` the subpackages ``rate``, ``content`` and
  ``mpfc`` (:data:`REPLAY_MODELS_SUBPACKAGES`) do not
  import one another.
- ``replay_models_top_level_imports_no_subpackage``: a module at the top level
  of ``analysis.replay_models`` (the ladders, the per-bin design, the fitters,
  the cohort and contrast machinery) imports none of those subpackages.
  ``analysis.replay_models.families`` (:data:`REPLAY_MODELS_FAMILIES`) is the
  one named place that imports all three, so that a script that imports it
  knows every family.
- ``replay_models_families_imported_by_nothing``: no module of the package
  outside ``analysis.replay_models.families`` imports it; only the scripts do.
- ``analysis_and_visualization_import_no_reported``: nothing in ``analysis`` or
  ``visualization`` imports ``reported``; the analysis does not depend on the
  reporting.
- ``reported_imports_only_foundation_and_analysis``: the summary builders
  (``reported``) import, from within the package, only foundation modules,
  ``analysis`` and themselves.
- ``constants_imports_only_foundation``: ``analysis.constants`` imports, from
  within the package, only foundation modules.
- ``shared_statistics_imports_nothing_from_the_package``:
  ``analysis.shared_statistics`` imports no module of the package.
- ``validation_imported_only_by_validation``: a module of a ``validation``
  subpackage (the checks of the fitter and the memoryless detector against
  stored outputs and other software) is imported by no module of the package
  outside a ``validation`` subpackage; the scripts under ``scripts/checks/``
  and the tests import it.
- ``no_package_cycles``: the package graph is acyclic.
- ``no_module_cycles``: the module graph is acyclic, so a cycle between the
  modules of one package, which the package graph cannot see, is reported
  too. An import inside an ``if TYPE_CHECKING:`` block does not count here:
  it never runs.

Imports inside functions count: a function-local import is how a cycle is
usually hidden, and it is still a dependency.
"""

from __future__ import annotations

import graphlib
from pathlib import Path

import pytest

from tests.support._imports import (
    FOUNDATION,
    SRC,
    module_edges,
    module_index,
    package_of,
)

#: Package nodes, besides the foundation, that ``analysis.event_definition`` may import.
EVENT_DEFINITION_MAY_IMPORT = frozenset(
    {"analysis.event_definition", "analysis.constants", "analysis.shared_statistics"}
)

#: Package nodes, besides the foundation, that ``analysis.regression`` may import.
REGRESSION_MAY_IMPORT = frozenset(
    {"analysis.regression", "analysis.constants", "analysis.shared_statistics"}
)

#: The Part 1 and Part 2 packages, ranked in pipeline order: one imports only
#: those of a lower rank.
EVENT_RANK = {
    "analysis.event_definition": 0,
    "analysis.decode_quality": 1,
    "analysis.detection": 2,
    "analysis.event_evidence": 3,
    "analysis.event_properties": 4,
    "analysis.detector_comparison": 4,
}

#: The three data-flow packages, ranked: one imports only those of a lower rank.
DATA_FLOW_RANK = {
    "analysis.behavior": 0,
    "analysis.event_tables": 1,
    "analysis.replay_models": 2,
}

#: The ``analysis.replay_models`` subpackages; none imports another.
REPLAY_MODELS_SUBPACKAGES = frozenset({"rate", "content", "mpfc"})

#: The one place that imports every subpackage of ``analysis.replay_models``;
#: no module of the package imports it.
REPLAY_MODELS_FAMILIES = "analysis.replay_models.families"


def package_graph(root: Path = SRC) -> dict[str, set[str]]:
    """Package node -> the other package nodes it imports, within ``root``."""
    index = module_index(root)
    graph: dict[str, set[str]] = {package_of(m): set() for m in index}
    for importer, imported in module_edges(root):
        if imported not in index:
            continue
        a, b = package_of(importer), package_of(imported)
        if a != b:
            graph[a].add(b)
    return graph


def _cycle_edges(graph: dict[str, set[str]]) -> set[tuple[str, str]]:
    """The ``(importer, imported)`` package edges of one cycle, or none."""
    try:
        graphlib.TopologicalSorter(graph).prepare()
    except graphlib.CycleError as error:
        # Each node of the cycle is a predecessor -- an import -- of the next.
        cycle = error.args[1]
        return set(zip(cycle[1:], cycle[:-1], strict=True))
    return set()


def module_cycle_edges(root: Path = SRC) -> set[tuple[str, str]]:
    """Every ``(importer, imported)`` module edge that lies on a cycle of the
    module graph within ``root``, without the ``TYPE_CHECKING`` imports."""
    index = module_index(root)
    graph: dict[str, set[str]] = {m: set() for m in index}
    for importer, imported in module_edges(root, runtime=True):
        if imported in index:
            graph[importer].add(imported)

    def reach(start: str) -> set[str]:
        seen: set[str] = set()
        stack = list(graph[start])
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(graph[node])
        return seen

    reachable = {m: reach(m) for m in graph}
    # An edge a -> b closes a cycle exactly when b leads back to a.
    return {(a, b) for a in graph for b in graph[a] if a in reachable[b]}


def _in_validation(module: str, index: dict[str, Path]) -> bool:
    """Whether a module is a ``validation`` subpackage or lies under one.

    A plain module named ``validation`` (``reported.events.validation``) is not.
    """
    parts = module.split(".")
    is_package = module in index and index[module].name == "__init__.py"
    return "validation" in parts[:-1] or (parts[-1] == "validation" and is_package)


def _starts_with(module: str, *prefixes: str) -> bool:
    return any(module == p or module.startswith(f"{p}.") for p in prefixes)


def _subpackage_part(
    module: str, package: str, subpackages: frozenset[str]
) -> tuple[str | None, str | None]:
    """``(subpackage, top-level module)`` of a module of ``package``.

    A module of one of ``subpackages`` gives ``(subpackage, None)``, a top-level
    module ``(None, module)``; the package's own ``__init__`` and anything
    outside ``package`` give ``(None, None)``.
    """
    prefix = f"{package}."
    if not module.startswith(prefix):
        return None, None
    first = module[len(prefix) :].split(".")[0]
    if first in subpackages:
        return first, None
    return None, first


def _replay_models_part(module: str) -> tuple[str | None, str | None]:
    return _subpackage_part(module, "analysis.replay_models", REPLAY_MODELS_SUBPACKAGES)


def _behavior_part(module: str) -> tuple[str | None, str | None]:
    return _subpackage_part(module, "analysis.behavior", frozenset({"covariates"}))


def rule_violations(root: Path = SRC) -> dict[str, set[tuple[str, str]]]:
    """Each rule's ``(importer, imported)`` violations, relative to ``root``."""
    edges = module_edges(root)
    index = module_index(root)

    def outside(b: str, allowed: frozenset[str]) -> bool:
        return (b in index and package_of(b) not in allowed) or _starts_with(
            b, "scripts"
        )

    return {
        "data_loaders_import_no_analysis": {
            (a, b)
            for a, b in edges
            if _starts_with(a, "data_loaders") and _starts_with(b, "analysis")
        },
        "analysis_imports_no_visualization": {
            (a, b)
            for a, b in edges
            if _starts_with(a, "analysis") and _starts_with(b, "visualization")
        },
        "src_imports_no_scripts": {
            (a, b) for a, b in edges if _starts_with(b, "scripts")
        },
        "foundation_imports_only_foundation": {
            (a, b)
            for a, b in edges
            if package_of(a) in FOUNDATION and outside(b, FOUNDATION)
        },
        "event_definition_imports_only_foundation": {
            (a, b)
            for a, b in edges
            if package_of(a) == "analysis.event_definition"
            and outside(b, FOUNDATION | EVENT_DEFINITION_MAY_IMPORT)
        },
        "regression_imports_only_foundation": {
            (a, b)
            for a, b in edges
            if package_of(a) == "analysis.regression"
            and outside(b, FOUNDATION | REGRESSION_MAY_IMPORT)
        },
        "event_packages_import_in_order": {
            (a, b)
            for a, b in edges
            if (pa := package_of(a)) in EVENT_RANK
            and (pb := package_of(b)) in EVENT_RANK
            and pa != pb
            and EVENT_RANK[pb] >= EVENT_RANK[pa]
        },
        "event_packages_import_no_behavior": {
            (a, b)
            for a, b in edges
            if EVENT_RANK.get(package_of(a), 0) > 0 and _starts_with(b, *DATA_FLOW_RANK)
        },
        "data_flow_packages_import_one_way": {
            (a, b)
            for a, b in edges
            if (pa := package_of(a)) in DATA_FLOW_RANK
            and (pb := package_of(b)) in DATA_FLOW_RANK
            and DATA_FLOW_RANK[pb] > DATA_FLOW_RANK[pa]
        },
        "behavior_top_level_imports_no_covariates": {
            (a, b)
            for a, b in edges
            if _behavior_part(a)[1] is not None and _behavior_part(b)[0] is not None
        },
        "replay_models_subpackages_import_no_other": {
            (a, b)
            for a, b in edges
            if (sa := _replay_models_part(a)[0]) is not None
            and (sb := _replay_models_part(b)[0]) is not None
            and sa != sb
        },
        "replay_models_top_level_imports_no_subpackage": {
            (a, b)
            for a, b in edges
            if _replay_models_part(a)[1] is not None
            and not _starts_with(a, REPLAY_MODELS_FAMILIES)
            and _replay_models_part(b)[0] is not None
        },
        "replay_models_families_imported_by_nothing": {
            (a, b)
            for a, b in edges
            if _starts_with(b, REPLAY_MODELS_FAMILIES)
            and not _starts_with(a, REPLAY_MODELS_FAMILIES)
        },
        "analysis_and_visualization_import_no_reported": {
            (a, b)
            for a, b in edges
            if _starts_with(a, "analysis", "visualization")
            and _starts_with(b, "reported")
        },
        "reported_imports_only_foundation_and_analysis": {
            (a, b)
            for a, b in edges
            if _starts_with(a, "reported")
            and outside(b, FOUNDATION)
            and not _starts_with(b, "analysis", "reported")
        },
        "constants_imports_only_foundation": {
            (a, b)
            for a, b in edges
            if a == "analysis.constants" and outside(b, FOUNDATION)
        },
        "shared_statistics_imports_nothing_from_the_package": {
            (a, b) for a, b in edges if a == "analysis.shared_statistics" and b in index
        },
        "validation_imported_only_by_validation": {
            (a, b)
            for a, b in edges
            if _in_validation(b, index) and not _in_validation(a, index)
        },
        "no_package_cycles": _cycle_edges(package_graph(root)),
        "no_module_cycles": module_cycle_edges(root),
    }


RULES = sorted(rule_violations())


def test_the_graph_is_not_vacuous() -> None:
    """The scan sees the packages the rules are about, and their known edges."""
    graph = package_graph()
    for node in (
        "analysis.event_definition",
        "analysis.decode_quality",
        "analysis.detection",
        "analysis.event_evidence",
        "analysis.event_properties",
        "analysis.detector_comparison",
        "reported",
        "analysis.behavior",
        "analysis.event_tables",
        "analysis.replay_models",
        "analysis.regression",
        "data_loaders",
    ):
        assert node in graph, f"{node} missing from the package graph"
    assert "analysis.behavior.covariates" in module_index(SRC)
    assert "analysis.detection" in graph["analysis.event_tables"]
    assert "analysis.decode_quality" in graph["analysis.detection"]
    assert "analysis.detection" in graph["analysis.event_evidence"]
    assert "analysis.event_evidence" in graph["analysis.event_properties"]
    assert "analysis.event_evidence" in graph["analysis.detector_comparison"]
    assert "analysis.behavior" in graph["analysis.event_tables"]
    assert "analysis.event_tables" in graph["analysis.replay_models"]
    assert set(FOUNDATION) <= set(graph), sorted(set(FOUNDATION) - set(graph))


@pytest.mark.parametrize("rule", RULES)
def test_layering_rule(rule: str) -> None:
    violations = rule_violations()[rule]
    assert not violations, f"{rule}:\n" + "\n".join(map(str, sorted(violations)))


def test_graph_rules_see_function_local_imports_and_cycles(tmp_path: Path) -> None:
    """A cycle closed by a lazy, function-local import is still a cycle.

    The same synthetic tree checks that a relative import resolves to the
    module it names, that an import of ``scripts`` is seen, and that a
    foundation module
    importing any non-foundation module of the package -- not only
    ``analysis`` -- is seen, while one importing another foundation module
    is not.
    """
    root = tmp_path / "continuum_swr_replay"
    for package in ("analysis/alpha", "analysis/beta", "visualization"):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text("")
    (root / "__init__.py").write_text("")
    (root / "analysis" / "__init__.py").write_text("")
    (root / "analysis" / "alpha" / "a.py").write_text(
        "from continuum_swr_replay.analysis.beta import b\n"
    )
    (root / "analysis" / "beta" / "b.py").write_text(
        "import scripts.qa.tool\n"
        "def f():\n    from ..alpha.a import x\n    from ...visualization import v\n"
    )
    (root / "visualization" / "v.py").write_text("")
    (root / "driver.py").write_text("")
    (root / "data_types.py").write_text("")
    (root / "parameters.py").write_text(
        "from . import data_types\nfrom .driver import run\n"
    )

    found = rule_violations(root)
    assert found["no_package_cycles"] == {
        ("analysis.alpha", "analysis.beta"),
        ("analysis.beta", "analysis.alpha"),
    }
    assert found["analysis_imports_no_visualization"] == {
        ("analysis.beta.b", "visualization.v")
    }
    assert found["src_imports_no_scripts"] == {("analysis.beta.b", "scripts.qa.tool")}
    assert found["foundation_imports_only_foundation"] == {("parameters", "driver")}


def test_module_cycle_rule_sees_a_cycle_inside_one_package(tmp_path: Path) -> None:
    """Two modules of one package that import each other, one of them inside
    a function, are a module cycle, though the package graph has no edge; an
    import under ``if TYPE_CHECKING:`` closes no cycle, and a module that only
    imports one of them is not on it."""
    root = tmp_path / "continuum_swr_replay"
    (root / "analysis" / "alpha").mkdir(parents=True)
    for init in (root, root / "analysis", root / "analysis" / "alpha"):
        (init / "__init__.py").write_text("")
    alpha = root / "analysis" / "alpha"
    (alpha / "low.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from .typed import T\n"
        "def f():\n    from .high import g\n"
    )
    (alpha / "high.py").write_text("from .low import f\n")
    (alpha / "typed.py").write_text("from .low import f\n")
    (alpha / "user.py").write_text("from .high import g\n")

    found = rule_violations(root)
    assert found["no_package_cycles"] == set()
    assert found["no_module_cycles"] == {
        ("analysis.alpha.low", "analysis.alpha.high"),
        ("analysis.alpha.high", "analysis.alpha.low"),
    }


def test_regression_rule_sees_a_task_import(tmp_path: Path) -> None:
    """The shared fitter may import the constants, not a task package."""
    root = tmp_path / "continuum_swr_replay"
    for package in ("analysis/regression", "analysis/replay_models"):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text("")
    (root / "__init__.py").write_text("")
    (root / "analysis" / "__init__.py").write_text("")
    (root / "analysis" / "constants.py").write_text("")
    (root / "analysis" / "replay_models" / "fitting.py").write_text("")
    (root / "analysis" / "regression" / "newton.py").write_text(
        "from .. import constants\nfrom ..replay_models import fitting\n"
    )

    assert rule_violations(root)["regression_imports_only_foundation"] == {
        ("analysis.regression.newton", "analysis.replay_models.fitting")
    }


def test_a_longer_cycle_is_reported_in_import_order(tmp_path: Path) -> None:
    """Each reported edge points from the importer to the module it imports."""
    root = tmp_path / "continuum_swr_replay"
    (root / "analysis").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "analysis" / "__init__.py").write_text("")
    for name, imports in (("a", "b"), ("b", "c"), ("c", "a")):
        (root / "analysis" / f"{name}.py").write_text(f"from . import {imports}\n")

    assert rule_violations(root)["no_package_cycles"] == {
        ("analysis.a", "analysis.b"),
        ("analysis.b", "analysis.c"),
        ("analysis.c", "analysis.a"),
    }


def test_event_definition_rule_allows_only_foundation_constants_and_itself(
    tmp_path: Path,
) -> None:
    """An ``analysis.event_definition`` module may import the foundation,
    ``analysis.constants`` and its own package; a function-local import of
    an analysis package, or of ``scripts``, is a violation."""
    root = tmp_path / "continuum_swr_replay"
    for package in ("analysis/event_definition", "analysis/detection"):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text("")
    (root / "__init__.py").write_text("")
    (root / "analysis" / "__init__.py").write_text("")
    (root / "analysis" / "constants.py").write_text("")
    (root / "intervals.py").write_text("")
    (root / "analysis" / "detection" / "h.py").write_text("")
    (root / "analysis" / "event_definition" / "other.py").write_text("")
    (root / "analysis" / "event_definition" / "e.py").write_text(
        "from continuum_swr_replay import intervals\n"
        "from ..constants import X\n"
        "from .other import Y\n"
        "import numpy\n"
        "def f():\n"
        "    from ..detection import h\n"
        "    import scripts.qa.tool\n"
    )

    assert rule_violations(root)["event_definition_imports_only_foundation"] == {
        ("analysis.event_definition.e", "analysis.detection.h"),
        ("analysis.event_definition.e", "scripts.qa.tool"),
    }


def test_data_flow_and_reporting_rules_see_a_planted_import(tmp_path: Path) -> None:
    """Each new rule reports the import it forbids and none of its neighbors.

    Forbidden: ``behavior`` importing ``event_tables``, ``event_tables``
    importing ``replay_models``, a top-level ``behavior`` module importing
    ``covariates``, ``rate`` and ``content`` importing each other (one of them
    inside a function), a top-level ``replay_models`` module importing a
    subpackage, and ``analysis`` and ``visualization`` importing ``reported``.
    Allowed, so not reported: ``event_tables`` importing ``behavior``,
    ``mpfc`` importing ``event_tables``, ``rate`` importing ``covariates``,
    ``cohort_audit`` importing ``covariates``, a top-level module importing a
    top-level module, ``covariates`` importing a top-level ``behavior`` module,
    and ``reported`` importing ``analysis``.
    """
    root = tmp_path / "continuum_swr_replay"
    analysis = root / "analysis"
    packages = (
        "behavior",
        "behavior/covariates",
        "event_tables",
        "replay_models",
        "replay_models/mpfc",
        "replay_models/rate",
        "replay_models/content",
    )
    for package in packages:
        (analysis / package).mkdir(parents=True)
        (analysis / package / "__init__.py").write_text("")
    for package in (root / "reported", root / "visualization"):
        package.mkdir()
        (package / "__init__.py").write_text("")
    for init in (root, analysis):
        (init / "__init__.py").write_text("")
    base = "continuum_swr_replay.analysis"
    (analysis / "behavior" / "design_constants.py").write_text("")
    (analysis / "behavior" / "spatial_mapping.py").write_text(
        f"from {base}.behavior.covariates import c\n"
    )
    (analysis / "behavior" / "covariates" / "c.py").write_text(
        f"from {base}.behavior import design_constants\n"
        f"from {base}.event_tables import t\n"
    )
    (analysis / "event_tables" / "t.py").write_text(
        f"from {base}.behavior.covariates import c\n"
        f"from {base}.replay_models.mpfc import k\n"
    )
    (analysis / "replay_models" / "mpfc" / "k.py").write_text(
        f"from {base}.event_tables import t\n"
    )
    (analysis / "replay_models" / "rate" / "r.py").write_text(
        f"from {base}.behavior.covariates import c\n"
        "def f():\n    from ..content import q\n"
    )
    (analysis / "replay_models" / "content" / "q.py").write_text(
        f"from {base}.replay_models.rate import r\n"
    )
    (analysis / "replay_models" / "cohort_audit.py").write_text(
        f"from {base}.behavior.covariates import c\n"
    )
    (analysis / "replay_models" / "fitting.py").write_text(
        f"from {base}.replay_models.rate import r\n"
        f"from {base}.replay_models import cohort_audit\n"
    )
    (root / "reported" / "values.py").write_text(
        f"from {base}.replay_models import fitting\n"
    )
    (analysis / "shared.py").write_text(
        "from continuum_swr_replay.reported import values\n"
    )
    (root / "visualization" / "v.py").write_text(
        "from continuum_swr_replay.reported import values\n"
    )

    found = rule_violations(root)
    assert found["data_flow_packages_import_one_way"] == {
        ("analysis.behavior.covariates.c", "analysis.event_tables.t"),
        ("analysis.event_tables.t", "analysis.replay_models.mpfc.k"),
    }
    assert found["behavior_top_level_imports_no_covariates"] == {
        ("analysis.behavior.spatial_mapping", "analysis.behavior.covariates.c"),
    }
    assert found["replay_models_subpackages_import_no_other"] == {
        ("analysis.replay_models.rate.r", "analysis.replay_models.content.q"),
        ("analysis.replay_models.content.q", "analysis.replay_models.rate.r"),
    }
    assert found["replay_models_top_level_imports_no_subpackage"] == {
        ("analysis.replay_models.fitting", "analysis.replay_models.rate.r"),
    }
    assert found["analysis_and_visualization_import_no_reported"] == {
        ("analysis.shared", "reported.values"),
        ("visualization.v", "reported.values"),
    }


def test_families_rules_see_a_planted_import(tmp_path: Path) -> None:
    """``families`` may import the three subpackages; nothing may import it.

    Forbidden: a top-level ``replay_models`` module, a ``rate`` module (inside
    a function) and a module outside ``replay_models`` importing ``families``,
    and a top-level module importing ``rate``. Allowed, so not reported:
    ``families`` importing ``rate``, ``content`` and ``mpfc``.
    """
    root = tmp_path / "continuum_swr_replay"
    analysis = root / "analysis"
    for package in (
        "replay_models",
        "replay_models/families",
        "replay_models/rate",
        "replay_models/content",
        "replay_models/mpfc",
        "event_tables",
    ):
        (analysis / package).mkdir(parents=True)
        (analysis / package / "__init__.py").write_text("")
    for init in (root, analysis):
        (init / "__init__.py").write_text("")
    base = "continuum_swr_replay.analysis.replay_models"
    (analysis / "replay_models" / "families" / "__init__.py").write_text(
        f"import {base}.rate.r\nimport {base}.content.q\nimport {base}.mpfc.k\n"
    )
    (analysis / "replay_models" / "rate" / "r.py").write_text(
        f"def f():\n    from {base} import families\n"
    )
    (analysis / "replay_models" / "content" / "q.py").write_text("")
    (analysis / "replay_models" / "mpfc" / "k.py").write_text("")
    (analysis / "replay_models" / "series_runner.py").write_text(
        f"from {base} import families\nfrom {base}.rate import r\n"
    )
    (analysis / "event_tables" / "t.py").write_text(f"import {base}.families\n")

    found = rule_violations(root)
    assert found["replay_models_families_imported_by_nothing"] == {
        ("analysis.replay_models.rate.r", "analysis.replay_models.families"),
        ("analysis.replay_models.series_runner", "analysis.replay_models.families"),
        ("analysis.event_tables.t", "analysis.replay_models.families"),
    }
    assert found["replay_models_top_level_imports_no_subpackage"] == {
        ("analysis.replay_models.series_runner", "analysis.replay_models.rate.r"),
    }
    assert found["replay_models_subpackages_import_no_other"] == set()


def test_event_rank_and_leaf_rules_see_a_planted_import(tmp_path: Path) -> None:
    """Each pipeline-order and leaf rule reports the import it forbids.

    Forbidden: ``decode_quality`` importing ``detection``, ``event_properties``
    importing ``detector_comparison``, ``detection`` importing ``event_tables``,
    ``reported`` importing ``visualization``,
    ``analysis.constants`` importing ``analysis.shared_statistics``, and
    ``analysis.shared_statistics`` importing ``intervals``. Allowed, so not
    reported: ``detection`` importing ``decode_quality``, ``event_properties``
    importing ``event_evidence``, ``reported`` importing ``analysis``, and
    ``analysis.constants`` importing ``parameters``.
    """
    root = tmp_path / "continuum_swr_replay"
    analysis = root / "analysis"
    packages = (
        "decode_quality",
        "detection",
        "event_evidence",
        "event_properties",
        "detector_comparison",
        "event_tables",
    )
    for package in packages:
        (analysis / package).mkdir(parents=True)
        (analysis / package / "__init__.py").write_text("")
    for package in (root / "reported", root / "visualization"):
        package.mkdir()
        (package / "__init__.py").write_text("")
    for init in (root, analysis):
        (init / "__init__.py").write_text("")
    base = "continuum_swr_replay.analysis"
    (root / "parameters.py").write_text("")
    (root / "intervals.py").write_text("")
    (root / "visualization" / "v.py").write_text("")
    (analysis / "event_tables" / "t.py").write_text("")
    (analysis / "detector_comparison" / "c.py").write_text("")
    (analysis / "event_evidence" / "e.py").write_text("")
    (analysis / "decode_quality" / "q.py").write_text(
        f"from {base}.detection import d\n"
    )
    (analysis / "detection" / "d.py").write_text(
        f"from {base}.decode_quality import q\nfrom {base}.event_tables import t\n"
    )
    (analysis / "event_properties" / "x.py").write_text(
        f"from {base}.event_evidence import e\n"
        f"from {base}.detector_comparison import c\n"
    )
    (analysis / "constants.py").write_text(
        "from continuum_swr_replay import parameters\n"
        "from continuum_swr_replay.analysis import shared_statistics\n"
    )
    (analysis / "shared_statistics.py").write_text(
        "from continuum_swr_replay import intervals\n"
    )
    (root / "reported" / "r.py").write_text(
        f"from {base}.detection import d\n"
        "from continuum_swr_replay.visualization import v\n"
    )

    found = rule_violations(root)
    assert found["event_packages_import_in_order"] == {
        ("analysis.decode_quality.q", "analysis.detection.d"),
        ("analysis.event_properties.x", "analysis.detector_comparison.c"),
    }
    assert found["event_packages_import_no_behavior"] == {
        ("analysis.detection.d", "analysis.event_tables.t"),
    }
    assert found["reported_imports_only_foundation_and_analysis"] == {
        ("reported.r", "visualization.v"),
    }
    assert found["constants_imports_only_foundation"] == {
        ("analysis.constants", "analysis.shared_statistics"),
    }
    assert found["shared_statistics_imports_nothing_from_the_package"] == {
        ("analysis.shared_statistics", "intervals"),
    }


def test_validation_rule_sees_a_planted_import(tmp_path: Path) -> None:
    """Only a ``validation`` module may import a ``validation`` module.

    Forbidden: a module outside any ``validation`` subpackage importing one
    (at the top of the file, from a package import, and inside a function).
    Allowed, so not reported: a ``validation`` module importing its neighbor
    or the package beside it, and a plain module that is named ``validation``.
    """
    root = tmp_path / "continuum_swr_replay"
    analysis = root / "analysis"
    for package in ("regression", "regression/validation", "detection"):
        (analysis / package).mkdir(parents=True)
        (analysis / package / "__init__.py").write_text("")
    for init in (root, analysis):
        (init / "__init__.py").write_text("")
    base = "continuum_swr_replay.analysis"
    (analysis / "regression" / "fit.py").write_text("")
    (analysis / "regression" / "validation" / "cases.py").write_text(
        f"from {base}.regression import fit\n"
    )
    (analysis / "regression" / "validation" / "data_sets.py").write_text(
        f"from {base}.regression.validation import cases\n"
    )
    (analysis / "regression" / "other.py").write_text(
        f"from {base}.regression.validation import cases\n"
    )
    (analysis / "detection" / "d.py").write_text(
        f"def f():\n    import {base}.regression.validation.data_sets\n"
    )
    (analysis / "detection" / "validation.py").write_text("")
    (analysis / "detection" / "e.py").write_text(
        f"from {base}.detection import validation\n"
    )

    found = rule_violations(root)
    assert found["validation_imported_only_by_validation"] == {
        ("analysis.regression.other", "analysis.regression.validation.cases"),
        ("analysis.detection.d", "analysis.regression.validation.data_sets"),
    }
