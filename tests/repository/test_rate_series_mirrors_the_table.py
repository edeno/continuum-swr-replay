"""``docs/rate_series.md`` must mirror the rate series' table of models.

The table in the doc has one row per model of ``visit_rate.MODELS``, in its
order: the name, the layer, the parent, the terms it adds to its parent, whether
every term is built, and the question.
"""

from __future__ import annotations

from pathlib import Path

from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr

DOC = Path(__file__).resolve().parents[2] / "docs" / "rate_series.md"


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
    assert [r[0] for r in rows] == list(vr.MODELS)
    for name, layer, parent, adds, built, question in rows:
        model = vr.MODELS[name]
        assert layer == model.layer, name
        assert parent == (model.parent or "-"), name
        assert adds == f"`{' + '.join(model.added(vr.MODELS))}`", name
        is_built = all(vr.TERMS[t].build is not None for t in model.terms)
        assert built == ("yes" if is_built else "no"), name
        assert question == model.question, name
