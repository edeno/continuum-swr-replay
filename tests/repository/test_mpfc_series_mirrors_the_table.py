"""``docs/mpfc_series.md`` must mirror the mPFC series' table of models.

The table in the doc has one row per model of ``models.MODELS``, in its
order: the name, the layer, the parent, the terms it adds to its parent, and
the question.
"""

from __future__ import annotations

from pathlib import Path

from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models

DOC = Path(__file__).resolve().parents[2] / "docs" / "mpfc_series.md"


def _rows() -> list[list[str]]:
    """The rows of the doc's table of models: those under its header line."""
    rows, inside = [], False
    for line in DOC.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[:2] == ["Model", "Layer"]:
            inside = True
            continue
        if inside and line.startswith("| ---"):
            continue
        if inside and line.startswith("|"):
            rows.append(cells)
        elif inside:
            break
    return rows


def test_the_doc_mirrors_the_table_of_models() -> None:
    rows = _rows()
    assert [r[0] for r in rows] == list(mpfc_models.MODELS)
    for name, layer, parent, adds, question in rows:
        model = mpfc_models.MODELS[name]
        assert layer == model.layer, name
        assert parent == (model.parent or "-"), name
        assert adds == f"`{' + '.join(model.added(mpfc_models.MODELS))}`", name
        assert question == model.question, name
