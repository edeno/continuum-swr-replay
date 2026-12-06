"""Phase-4 fast path: ``--from-cache`` rebuilds are byte-identical to a Spyglass run.

The unit tests in ``tests/test_session_cache.py`` pin the cache *seam*
(:func:`load_behavioral_context`) with fake inputs. This slow test closes the
end-to-end gap the reviewer flagged: it runs the *whole* :func:`build_session_tables`
(all four table builders) twice for one real session — once populating the cache from
Spyglass (``from_cache=False``), once served entirely from the cache
(``from_cache=True``) — and asserts every output frame is identical. A future change to
``build_session_tables``'s control flow (e.g. reordering the cache write relative to a
builder) that broke cache/no-cache parity would fail here.

Needs materialized session inputs on disk and a reachable Spyglass (the cold pass needs
``load_data``), so it is opt-in (``-m real_data``) and fails when either is missing.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates import load_contingency
from continuum_swr_replay.analysis.event_tables import prepare_data as pdm
from continuum_swr_replay.analysis.event_tables.table_runner import find_sessions
from continuum_swr_replay.paths import replay_content_dir

pytestmark = [pytest.mark.slow, pytest.mark.integration, pytest.mark.real_data]

_FRAMES = ("event_table", "event_arm_table", "stop_table", "event_sequence_table")


def test_process_session_cache_parity(tmp_path, monkeypatch):
    sessions = find_sessions(max_per_animal=1)
    assert sessions, "no materialized session inputs on disk"
    session = sessions[0]

    # Isolate the cache so the test never touches the canonical _session_cache.
    cache_dir = tmp_path
    try:
        cont = load_contingency(replay_content_dir() / "qvals_table.parquet")
    except ValueError as exc:
        stale = ("legacy or mismatched covariate schema", "covariate schema version")
        if not any(reason in str(exc) for reason in stale):
            raise
        pytest.fail(f"materialized qvals requires canonical regeneration: {exc}")

    cold = pdm.build_session_tables(
        session, contingency=cont, from_cache=False, cache_dir=cache_dir
    )
    assert cold is not None, "session could not be loaded (missing trials/track_graph)"

    # Cache must now exist; warm pass reads it (no Spyglass).
    assert session_cache.behavioral_context_cache_path(
        session, cache_dir=cache_dir
    ).exists()
    warm = pdm.build_session_tables(
        session, contingency=cont, from_cache=True, cache_dir=cache_dir
    )
    assert warm is not None

    for key in _FRAMES:
        a, b = cold[key], warm[key]
        if a is None and b is None:
            continue
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=key)
