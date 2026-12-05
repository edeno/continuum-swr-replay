"""``docs/rate_series.md`` must mirror the kind model's table of models.

The table under "The models of the kind" has one row per model of
``event_kind_model.KIND_MODELS``, in its order: the name, the parent, the terms
it adds to its parent and its question.
"""

from __future__ import annotations

from pathlib import Path

from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek

DOC = Path(__file__).resolve().parents[2] / "docs" / "rate_series.md"


def _rows() -> list[list[str]]:
    rows, inside = [], False
    for line in DOC.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[:2] == ["Kind model", "Parent"]:
            inside = True
            continue
        if inside and line.startswith("| ---"):
            continue
        if inside and line.startswith("|"):
            rows.append(cells)
        elif inside:
            break
    return rows


def test_the_doc_mirrors_the_kind_models() -> None:
    rows = _rows()
    assert [r[0] for r in rows] == list(ek.KIND_MODELS)
    for name, parent, adds, question in rows:
        model = ek.KIND_MODELS[name]
        assert parent == (model.parent or "-"), name
        assert adds == f"`{' + '.join(model.added(ek.KIND_MODELS))}`", name
        assert question == model.question, name
