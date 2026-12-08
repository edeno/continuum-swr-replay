"""The mPFC mgcv comparison script makes its day ready with the settings the
committed fixture was made with and the tests compare on
(``mgcv_comparison.SETTINGS``: the arrival clock over 0 to 20 s, no cap), so a
fixture made again is on the basis the tests read it on."""

from __future__ import annotations

import ast
import inspect

from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    mgcv_comparison,
)
from scripts.checks import compare_mpfc_series_to_mgcv as script
from tests.analysis.replay_models.mpfc import test_mpfc_mgcv


def test_the_script_and_the_tests_use_the_same_settings_object():
    assert script.SETTINGS is mgcv_comparison.SETTINGS
    assert test_mpfc_mgcv.SETTINGS is mgcv_comparison.SETTINGS
    # the comparison's basis is not the series' default: a script that made
    # the day with the defaults would write a fixture on another basis
    assert mgcv_comparison.SETTINGS != mpfc_models.default_settings()


def test_the_script_makes_its_day_ready_with_those_settings():
    calls = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(script)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "prepare_day"
    ]
    assert len(calls) == 1, "the script makes its day ready in one place"
    (call,) = calls
    passed = [*call.args[1:], *(k.value for k in call.keywords)]
    assert [getattr(a, "id", None) for a in passed] == ["SETTINGS"]
    main = ast.parse(inspect.getsource(script.main))
    assert "prepared_day" in {
        n.func.id
        for n in ast.walk(main)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def test_the_prepared_day_holds_the_comparisons_settings():
    prepared = script.prepared_day()
    assert prepared.settings == mgcv_comparison.SETTINGS.resolved()
