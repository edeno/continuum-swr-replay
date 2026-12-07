"""The full check of a stored fit runs where the matrix of the rows is built
(the lead's decision of 2026-12-07, B).

A read (``Family.load_fit``: ``stored_designs.rebuilt_designs``) checks only
what needs no matrix; the full check (``Family.load_checked_fit``:
``stored_designs.checked_designs``) is what the checks stage, the held-out
stage's full-data fits and the verify step read with. This test reads the
runner's functions (``ast``) and asserts which loader each one names, and
that each series registers both loaders, each calling its own level.
"""

from __future__ import annotations

import ast
import inspect

from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.content import family as cfam
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io


def _names(function) -> set[str]:
    """Every name, attribute and string constant a function's source holds."""
    tree = ast.parse(inspect.getsource(function).lstrip())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value)
    return out


def test_the_checks_and_heldout_stages_read_with_the_full_check():
    assert "_checked_fit_and_cohort" in _names(rs.checks_piece)
    assert "_stored_fit_and_cohort" not in _names(rs.checks_piece)
    assert "load_checked_fit" in _names(rs._checked_fit_and_cohort)
    assert "load_checked_fit" in _names(rs.heldout_full_fits)
    assert "load_fit" not in _names(rs.heldout_full_fits)
    assert "load_checked_fit" in _names(rs.verify_fits)
    assert "heldout_full_fits" in _names(rs.heldout_piece)


def test_the_read_stage_reads_without_the_matrix():
    assert "_stored_fit_and_cohort" in _names(rs.read_piece)
    assert "load_fit" in _names(rs._stored_fit_and_cohort)


def test_each_series_registers_both_levels():
    for name, read, checked in (
        ("rate", rate_io.load_fit, rate_io.load_checked_fit),
        ("content", cfam.load_content_fit, cfam.load_checked_content_fit),
    ):
        family = rs.FAMILIES[name]
        assert family.load_fit is read and family.load_checked_fit is checked


def test_each_level_calls_its_own_check():
    for loader in (rate_io._load, cfam._load_content):
        names = _names(loader)
        assert {"rebuilt_designs", "checked_designs"} <= names
