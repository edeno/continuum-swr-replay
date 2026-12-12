"""Stand-in session-cache entries, for tests of a producer that records the entries
it read the well visits from (``session_cache.session_cache_record``)."""

from __future__ import annotations

import pickle
from pathlib import Path

from continuum_swr_replay.analysis.event_definition.visit_rules import (
    visit_end_rule_constants,
)
from continuum_swr_replay.session_cache import (
    VISIT_END_RULES,
    behavioral_context_cache_path,
)


def entry_bytes(content: bytes) -> bytes:
    """A stand-in entry's bytes: ``content`` and the turned-around rule's
    constants of the code now (``session_cache.VISIT_END_RULES``)."""
    return pickle.dumps(
        {"content": content, VISIT_END_RULES: visit_end_rule_constants()}
    )


def write_session_cache_entries(
    identifiers: list[str], content: bytes = b"the epoch's visits"
) -> list[Path]:
    """One entry per epoch, holding ``content`` and the turned-around rule's
    constants of the code now (``session_cache.VISIT_END_RULES``), where the
    cache is read; the paths. The visits themselves are stubbed by the test
    (the entry holds none)."""
    paths = []
    for identifier in identifiers:
        path = behavioral_context_cache_path({"session_id": identifier})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(entry_bytes(content + identifier.encode()))
        paths.append(path)
    return paths
