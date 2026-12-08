"""Every analysis reads the analyzed events and the analyzed visit time: the
label of a well visit AND the cap on the time since its first poke-in (the
lead's decision of 2026-12-06, ``analysis.constants.VISIT_TIME_CAP_S``).

The uncapped selection (``cohort_selection.select_visit_context_uncapped``)
and the uncapped time masks (``well_visits.in_well_visit``,
``well_visits.well_visit_index``) are for the code that labels the visits,
checks the labels, or needs every event that happened (the rate bins' event
history, the cohort step before its cap, the content rows before the previous
event's columns). This test fails when any other module of ``src/`` or
``scripts/`` names one of them, so that a reader cannot forget the cap: it
calls ``select_analyzed_events``, ``in_analyzed_visit_time`` or
``analyzed_visit_index``.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = "src/continuum_swr_replay/analysis"

#: The uncapped names, and the modules allowed to name them.
ALLOWED: dict[str, frozenset[str]] = {
    "select_visit_context_uncapped": frozenset(
        {
            f"{PACKAGE}/event_definition/cohort_selection.py",
            f"{PACKAGE}/replay_models/visit_design.py",
            f"{PACKAGE}/replay_models/visit_cohort.py",
            f"{PACKAGE}/replay_models/content_cohort.py",
        }
    ),
    "in_well_visit": frozenset(
        {
            f"{PACKAGE}/event_definition/well_visits.py",
            f"{PACKAGE}/event_definition/cohort_selection.py",
        }
    ),
    "well_visit_index": frozenset(
        {
            f"{PACKAGE}/event_definition/well_visits.py",
            f"{PACKAGE}/behavior/covariates/context.py",
            f"{PACKAGE}/event_tables/visit_context.py",
            f"{PACKAGE}/replay_models/visit_design.py",
            # the mPFC rows' two labels, no cap: each 2 ms bin's visit, for the
            # counts of the bins left out (the cap is applied to the stop
            # bins after it, well_visits.within_visit_time_cap), and the visit
            # of an E_swr event's matched ripple start (counted only); E_lfp
            # reads analyzed_visit_index with the cap and the exclusions
            f"{PACKAGE}/replay_models/mpfc/rows.py",
        }
    ),
    # the earlier name of select_analyzed_events, no longer named by the mPFC
    # rows
    "select_visit_context": frozenset(
        {
            f"{PACKAGE}/event_definition/cohort_selection.py",
        }
    ),
}


def _names(path: Path) -> set[str]:
    """The names a module imports, calls or reads (not its docstrings)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.ImportFrom):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.FunctionDef):
            found.add(node.name)
    return found


def test_only_the_history_code_names_the_uncapped_selection_or_masks():
    offenders = {}
    for root in ("src", "scripts"):
        for path in sorted((REPO / root).rglob("*.py")):
            relative = path.relative_to(REPO).as_posix()
            named = _names(path)
            bad = sorted(
                name
                for name, allowed in ALLOWED.items()
                if name in named and relative not in allowed
            )
            if bad:
                offenders[relative] = bad
    assert not offenders, (
        "these modules name an uncapped selection or time mask; read the "
        "analyzed events and time (select_analyzed_events, "
        f"in_analyzed_visit_time, analyzed_visit_index): {offenders}"
    )


def test_every_allowed_module_exists():
    for allowed in ALLOWED.values():
        for relative in allowed:
            assert (REPO / relative).is_file(), relative


#: The per-sample selections, whose ``exclusions`` keyword every caller passes.
PER_SAMPLE = frozenset({"in_analyzed_visit_time", "analyzed_visit_index"})


def _calls_without_exclusions(path: Path) -> list[int]:
    """The lines of ``path`` that call a per-sample selection without
    ``exclusions=``."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in PER_SAMPLE and "exclusions" not in {k.arg for k in node.keywords}:
            lines.append(node.lineno)
    return lines


def test_every_per_sample_selection_names_its_analysis_exclusions():
    """Analysis exclusions (``analysis_exclusions``, the lead's decision of
    2026-12-07): in-visit seconds, bins and samples leave out the active
    reasons, so every caller of the per-sample selection says which, by
    ``exclusions=`` (``analysis_exclusions.active_epoch_exclusions`` of the
    epoch, or ``NO_EXCLUSIONS`` on purpose)."""
    offenders = {}
    for root in ("src", "scripts"):
        for path in sorted((REPO / root).rglob("*.py")):
            relative = path.relative_to(REPO).as_posix()
            if lines := _calls_without_exclusions(path):
                offenders[relative] = lines
    assert not offenders, (
        "these call in_analyzed_visit_time or analyzed_visit_index without "
        f"exclusions=: {offenders}"
    )


def test_the_exclusions_rule_finds_a_call_without_them(tmp_path):
    path = tmp_path / "x.py"
    path.write_text(
        "from w import in_analyzed_visit_time as f, analyzed_visit_index\n"
        "analyzed_visit_index(t, a, d)\n"
        "w.in_analyzed_visit_time(t, a, d, exclusions=e)\n"
    )
    assert _calls_without_exclusions(path) == [2]
