"""A visit's end is chosen in one place (the lead's decision of 2026-12-07).

The session cache keeps both ends of every visit (``final_poke_out_time``, its
final beam break; ``last_nose_poke_out_time``, its last nose poke), and one
setting (``session_cache.VISIT_END``) picks which one is a visit's
``departure_time``: ``session_cache.with_visit_end``, called by
``prepare_port_experiences``. Everything downstream reads that one
``departure_time``. This test fails when:

- a module outside :data:`END_COLUMN_MODULES` names either end's column (it
  would read a visit's end around the preparing function);
- a module outside :data:`ENTRY_READERS` reads an entry's raw visits
  (``cached_port_experiences``, ``load_behavioral_context``); each listed one
  prepares them with an explicit end (``prepare_port_experiences(...,
  visit_end=...)``) or picks it with ``with_visit_end``;
- a call of ``well_visit_times`` or ``prepared_port_experiences`` (the readers
  of an epoch's prepared visits), or of ``prepare_port_experiences`` in an
  entry reader, does not name its end (``visit_end=``).

The mPFC series' modules are owned by another session: listed, not checked for
``visit_end=`` (their ``prepare_port_experiences`` calls take the setting).
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = "src/continuum_swr_replay"

END_COLUMNS = frozenset({"final_poke_out_time", "last_nose_poke_out_time"})

#: The modules that may name an end's column, and why.
END_COLUMN_MODULES: dict[str, str] = {
    f"{PACKAGE}/session_cache.py": "the cache's contract and the one switch",
    f"{PACKAGE}/data_loaders/trials.py": "writes the final beam break",
    f"{PACKAGE}/analysis/event_definition/visit_rules.py": "rule 1: both ends",
    f"{PACKAGE}/analysis/event_tables/visit_end_rule.py": "writes both ends",
}

#: The modules that read an entry's raw visits, and how they choose the end.
ENTRY_READERS: dict[str, str] = {
    f"{PACKAGE}/session_cache.py": "the cache itself",
    f"{PACKAGE}/analysis/behavior/covariates/visit_intervals.py": (
        "prepared_port_experiences(visit_end=)"
    ),
    f"{PACKAGE}/analysis/event_tables/prepare_data.py": (
        "prepare_port_experiences(visit_end=)"
    ),
    f"{PACKAGE}/analysis/event_tables/table_runner.py": (
        "prepare_port_experiences(visit_end=); the cache population reads none"
    ),
    f"{PACKAGE}/analysis/detection/artifacts/analysis_only_run.py": (
        "with_visit_end; detection may not import behavior"
    ),
    # the mPFC series' family, owned by another session: its rows call
    # prepare_port_experiences, which takes the setting
    f"{PACKAGE}/analysis/replay_models/mpfc/family.py": "the mPFC side",
}

RAW_READS = frozenset({"cached_port_experiences", "load_behavioral_context"})
EXPLICIT = frozenset({"well_visit_times", "prepared_port_experiences"})
MPFC = (f"{PACKAGE}/analysis/replay_models/mpfc/", "scripts/replay_models/mpfc/")


def _modules():
    for root in ("src", "scripts"):
        for path in sorted((REPO / root).rglob("*.py")):
            yield path.relative_to(REPO).as_posix(), ast.parse(path.read_text())


def _called(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _names_end_column(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value in END_COLUMNS:
            return True
        if isinstance(node, ast.Attribute) and node.attr in END_COLUMNS:
            return True
    return False


def _calls(tree: ast.AST, names: frozenset[str]) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _called(node) in names
    ]


def _without_visit_end(calls: list[ast.Call]) -> list[int]:
    return [
        call.lineno
        for call in calls
        if "visit_end" not in {keyword.arg for keyword in call.keywords}
    ]


def test_only_the_cache_and_rule_1_name_an_ends_column():
    offenders = sorted(
        relative
        for relative, tree in _modules()
        if relative not in END_COLUMN_MODULES and _names_end_column(tree)
    )
    assert not offenders, (
        "these modules name a visit end's column; read departure_time from "
        f"prepare_port_experiences(..., visit_end=...): {offenders}"
    )


def test_only_the_entry_readers_read_raw_visits_and_they_name_the_end():
    offenders: dict[str, object] = {}
    for relative, tree in _modules():
        raw = _calls(tree, RAW_READS)
        if raw and relative not in ENTRY_READERS:
            offenders[relative] = [call.lineno for call in raw]
        if raw and relative in ENTRY_READERS and not relative.startswith(MPFC):
            lines = _without_visit_end(
                _calls(tree, frozenset({"prepare_port_experiences"}))
            )
            if lines:
                offenders[relative] = lines
    assert not offenders, (
        "these modules read an entry's raw visits, or prepare them without "
        f"visit_end=: {offenders}"
    )


def test_every_reader_of_prepared_visits_names_the_end():
    offenders = {
        relative: lines
        for relative, tree in _modules()
        if not relative.startswith(MPFC)
        and (lines := _without_visit_end(_calls(tree, EXPLICIT)))
    }
    assert not offenders, f"these calls do not name visit_end=: {offenders}"


def test_every_listed_module_exists():
    for relative in (*END_COLUMN_MODULES, *ENTRY_READERS):
        assert (REPO / relative).is_file(), relative


def test_the_rules_find_what_they_guard(tmp_path):
    tree = ast.parse(
        "x = frame['final_poke_out_time']\n"
        "well_visit_times(e)\n"
        "well_visit_times(e, visit_end=v)\n"
        "prepare_port_experiences(cached_port_experiences(e))\n"
    )
    assert _names_end_column(tree)
    assert _without_visit_end(_calls(tree, EXPLICIT)) == [2]
    assert [c.lineno for c in _calls(tree, RAW_READS)] == [4]
    assert _without_visit_end(_calls(tree, frozenset({"prepare_port_experiences"})))
