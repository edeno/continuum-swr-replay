"""The guard of the one record of the analysis rules
(``docs/design/2026-12-10-rules-record.md``).

(a) Every module-level upper-case number, string, tuple or mapping of the rule
modules is recorded (a source of ``analysis_rules.RULE_SOURCES``) or listed in
:data:`NOT_RECORDED` with the reason; (b) changing each recorded constant
changes its leaf of the record; (c) every dict literal that records the
session cache (``"session_cache": session_cache_record(...)``) also records
the rules, in it or in a dict around it; (d) the names the design removed do
not come back.
"""

from __future__ import annotations

import ast
import importlib
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from continuum_swr_replay.analysis.event_definition import analysis_rules as ar

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "continuum_swr_replay"

#: Each rule module by the prefix its constants have in ``RULE_SOURCES``.
RULE_MODULES = {
    "analysis.constants": "continuum_swr_replay.analysis.constants",
    "visit_rules": "continuum_swr_replay.analysis.event_definition.visit_rules",
    "noise_rules": "continuum_swr_replay.analysis.event_definition.noise_rules",
    "analysis_exclusions": (
        "continuum_swr_replay.analysis.event_definition.analysis_exclusions"
    ),
    "well_visits": "continuum_swr_replay.analysis.event_definition.well_visits",
    "tracking": "continuum_swr_replay.data_loaders.tracking",
}

#: The single constants of other modules that are rules.
SINGLE_RULES = ("session_cache.VISIT_END", "pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN")

#: Where a ``RULE_SOURCES`` prefix is.
MODULES = {
    **RULE_MODULES,
    "analysis_rules": "continuum_swr_replay.analysis.event_definition.analysis_rules",
    "session_cache": "continuum_swr_replay.session_cache",
    "pinned_runs": "continuum_swr_replay.pinned_runs",
}

NOT_RECORDED = {
    "analysis.constants.REMOTE_CM": "a parameter of the spike-evidence measure "
    "(its remote subset), not of which events or time are analyzed",
    "analysis.constants.IN_WELL_VISIT": "one of STARTS_IN_WELL_VISIT, recorded "
    "through it",
    "analysis.constants.VISIT_CONTEXTS": "the vocabulary of the labels, not a "
    "selection",
    "analysis.constants.VISIT_WELL_RADIUS_CM": "places the labels outside a visit, "
    "which no analysis selects (its use in the intervals is "
    "visit_rules.EXCURSION_RETURN_RADIUS_CM, recorded)",
    "analysis.constants.VISIT_JUNCTION_RADIUS_CM": "places the labels outside a "
    "visit, which no analysis selects",
    "visit_rules.VISIT_END_RULE_CONSTANTS": "the names of recorded constants",
    "visit_rules.POKE_BOUT_COLUMNS": "column names",
    "noise_rules.NOISE_CONSTANT_NAMES": "the names of recorded constants",
    "analysis_exclusions.REASONS": "the vocabulary of the reasons",
    "analysis_exclusions.LABEL_COLUMN": "a column name",
    "analysis_exclusions.LABEL_SEPARATOR": "the labels' format",
    "analysis_exclusions.INTERVALS_NAME": "a file name",
    "analysis_exclusions.INTERVAL_COLUMNS": "column names",
    "analysis_exclusions.OUTPUT_KEY": "a record's key",
    "tracking.POSITION_GROUP": "where the NWB file keeps the position",
    "tracking.LED_DESCRIPTION_NAMES": "the NWB file's column names",
}
"""Each constant of the rule modules that the record does not hold, and why."""


def _value_constants(module) -> list[str]:
    """The upper-case public names the module itself binds at its top level
    (not those it imports) to a number, a string, a tuple or a mapping."""
    tree = ast.parse(Path(module.__file__).read_text())
    bound = set()
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        bound |= {t.id for t in targets if isinstance(t, ast.Name)}
    return [
        name
        for name in sorted(bound)
        if name.isupper()
        and not name.startswith("_")
        and isinstance(getattr(module, name), int | float | str | tuple | Mapping)
        and not isinstance(getattr(module, name), bool)
    ]


def test_every_rule_constant_is_recorded_or_said_why_not():
    recorded = set(ar.RULE_SOURCES.values())
    found = [
        f"{prefix}.{name}"
        for prefix, path in RULE_MODULES.items()
        for name in _value_constants(importlib.import_module(path))
    ] + list(SINGLE_RULES)
    unaccounted = sorted(c for c in found if c not in recorded | set(NOT_RECORDED))
    assert not unaccounted, (
        f"constants of the rule modules neither recorded (RULE_SOURCES) nor listed "
        f"in NOT_RECORDED: {unaccounted}"
    )
    stale = sorted(set(NOT_RECORDED) - set(found))
    assert not stale, f"NOT_RECORDED lists constants that are gone: {stale}"


def _other(value):
    if isinstance(value, Mapping):
        return {key: _other(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return value[:-1] if len(value) > 1 else (*value, *value)
    if isinstance(value, str):
        return value + "_other"
    if value is None:
        return "a_run"
    return value + 1


#: The values a constant takes in (b) where any other is refused.
OTHER_VALUES = {
    "session_cache.VISIT_END": "final_beam_break",
    "analysis_exclusions.DEFAULT_ACTIVE_REASONS": ("time_away",),
}


@pytest.mark.parametrize("leaf", sorted(ar.RULE_SOURCES))
def test_changing_a_recorded_constant_changes_its_leaf(leaf, monkeypatch):
    source = ar.RULE_SOURCES[leaf]
    prefix, name = source.rsplit(".", 1)
    module = importlib.import_module(MODULES[prefix])

    def record():
        if leaf.startswith("intervals_rules."):
            return ar.intervals_run_rules("a_run")
        return ar.analysis_rules()

    before = ar._leaves(record())
    monkeypatch.setattr(
        module, name, OTHER_VALUES.get(source, _other(getattr(module, name)))
    )
    after = ar._leaves(record())
    assert before.get(leaf) != after.get(leaf), f"{leaf} did not follow {source}"


def _dicts_with_session_cache(tree: ast.AST):
    """Each dict literal that records ``session_cache`` as a call, with
    whether it or a dict literal around it records ``rules``."""
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def keys(node: ast.Dict) -> set:
        return {k.value for k in node.keys if isinstance(k, ast.Constant)}

    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        records = any(
            isinstance(k, ast.Constant)
            and k.value == "session_cache"
            and isinstance(v, ast.Call)
            for k, v in zip(node.keys, node.values, strict=True)
        )
        if not records:
            continue
        around, has_rules = node, False
        while around is not None:
            if isinstance(around, ast.Dict) and "rules" in keys(around):
                has_rules = True
                break
            around = parents.get(around)
        yield node.lineno, has_rules


#: Files whose record of the session cache gains its rules in a later step.
LATER = {
    # removed with the mPFC call sites (step 6)
    "src/continuum_swr_replay/analysis/replay_models/mpfc/family.py",
}


def test_every_record_of_the_session_cache_records_the_rules():
    missing = []
    for path in sorted([*SRC.rglob("*.py"), *(REPO / "scripts").rglob("*.py")]):
        name = str(path.relative_to(REPO))
        if name in LATER:
            continue
        for line, has_rules in _dicts_with_session_cache(ast.parse(path.read_text())):
            if not has_rules:
                missing.append(f"{name}:{line}")
    assert not missing, f"records of the session cache without the rules: {missing}"


#: The names the record replaced (``docs/design/2026-12-10-rules-record.md``).
REMOVED = (
    "ANALYZED_SUBSET",
    "analyzed_subset",
    "subset_staleness",
    "UNSTAMPED_TABLE_VISIT_END",
    "TABLE_VISIT_END_ATTR",
    "stamp_visit_end",
    "table_visit_end",
    "table_visit_end_staleness",
    "stamp_exclusions_run",
    "table_exclusions_run",
    "table_exclusions_run_staleness",
    "TABLE_RUN_ATTR",
    "visit_rules_staleness",
    "VISIT_END_TEXT",
    "VISIT_END_PHRASE",
)


def test_the_removed_names_do_not_come_back():
    pattern = re.compile(r"\b(" + "|".join(REMOVED) + r")\b")
    found = []
    for root in (SRC, REPO / "scripts", REPO / "tests"):
        for path in sorted(root.rglob("*.py")):
            if path == Path(__file__).resolve():
                continue
            for k, line in enumerate(path.read_text().splitlines(), start=1):
                if pattern.search(line):
                    found.append(f"{path.relative_to(REPO)}:{k}")
    assert not found, f"removed names in use: {found}"
