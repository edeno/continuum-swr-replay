"""The analysis-only intervals stay out of the decodes and the detectors.

The lead's decision of 2026-12-07: the run of analysis-only intervals
(``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``) takes time out of analyzed time
and nothing else. The decodes, the decode masks, the SWR inventory and the
other detectors read the artifact mask alone, so no epoch is decoded or
detected again when the run changes. This test fails when a module of
``decoding/``, ``analysis/detection/``, the decode masks
(``analysis/event_definition/decode_masks.py``) or the decoding and detection
scripts that run a decoder or a detector names the pin or a function that
reads the pinned run. Writing a run (``detection.artifacts.analysis_only_run``,
with the writer of ``event_definition.analysis_exclusions``) reads no pin and
is allowed; so do the analyses of a decode (``measure_decoder_quality.py``),
which select in-visit time like every analysis.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.support._imports import REPO, SRC, parse

GUARDED = (
    SRC / "decoding",
    SRC / "analysis" / "detection",
    SRC / "analysis" / "event_definition" / "decode_masks.py",
    REPO / "scripts" / "decoding" / "run_decoding_bandit.py",
    REPO / "scripts" / "detection",
)

READERS = frozenset(
    {
        "ANALYSIS_ONLY_INTERVALS_RUN",
        "analysis_only_run_dir",
        "stored_intervals",
        "read_epoch_intervals",
        "epoch_exclusions",
        "active_epoch_exclusions",
        "analyzed_visits",
    }
)
"""The pin and every function that reads the pinned run, or names it."""


def _files() -> list[Path]:
    files: list[Path] = []
    for root in GUARDED:
        files += [root] if root.is_file() else sorted(root.rglob("*.py"))
    return [path for path in files if "__pycache__" not in path.parts]


def _reads(path: Path) -> list[tuple[str, int, str]]:
    """``(file, line, name)`` for each reference to a reader in ``path``."""
    found = []
    for node in ast.walk(parse(path)):
        name = None
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Attribute):
            name = node.attr
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in READERS:
                    found.append((str(path), node.lineno, alias.name))
            continue
        if name in READERS:
            found.append((str(path), node.lineno, name))
    return found


def test_the_guarded_modules_exist():
    assert all(root.exists() for root in GUARDED)
    assert len(_files()) > 20


def test_no_input_reads_the_analysis_only_intervals():
    found = sorted(hit for path in _files() for hit in _reads(path))
    assert found == [], (
        "These decode, detect or mask an input and read the analysis-only "
        f"intervals, which only analyzed time may read: {found}"
    )


def test_the_rule_finds_each_kind(tmp_path):
    cases = {
        "pin.py": "from continuum_swr_replay import pinned_runs\n"
        "x = lambda: pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN\n",
        "imported.py": "from continuum_swr_replay.analysis.event_definition."
        "analysis_exclusions import epoch_exclusions\n",
        "attribute.py": "from continuum_swr_replay.analysis.event_definition "
        "import analysis_exclusions as x\nx.active_epoch_exclusions('e')\n",
        "reader.py": "from continuum_swr_replay.analysis.event_definition."
        "analysis_exclusions import stored_intervals\n",
        "writer.py": "from continuum_swr_replay.analysis.event_definition."
        "analysis_exclusions import write_intervals\n",
    }
    hits = {}
    for name, text in cases.items():
        path = tmp_path / name
        path.write_text(text)
        hits[name] = bool(_reads(path))
    assert hits == {
        "pin.py": True,
        "imported.py": True,
        "attribute.py": True,
        "reader.py": True,
        "writer.py": False,
    }
