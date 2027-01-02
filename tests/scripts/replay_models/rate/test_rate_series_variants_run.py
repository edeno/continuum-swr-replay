"""A small simulated rate run with the joint model and every variant of it
(``rate.models.VARIANTS``) planned: every stage of the runner, from the plan
to the held-out and the checks' summaries, ends ``ok`` at the animal and the
day. The variants' fits on the joint model's terms reach every reading
(unlike the light-path fits of ``test_rate_series_variants.py``). Every
fitted number here is a simulation number."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models import visit_tables as vt
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import (
    summaries as vst,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    PORT_BELIEFS,
    PORT_VARIANCES,
    QVALS_TRIAL,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    VALUE,
)
from continuum_swr_replay.data_loaders.constants import (
    WELL_ARMS,
    WELL_PATCH_MAPPING,
)
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import read_rate_series as read_script
from tests.scripts.replay_models.rate.conftest import KEYS, _plan
from tests.support._content_series_tables import walk
from tests.support._event_history_simulation import (
    SimulatedSession,
    simulate_session,
)

MODELS = ("joint", *rate_models.VARIANTS)


def _qvals(stops: pd.DataFrame, experiences: pd.DataFrame) -> pd.DataFrame:
    """A behavior model's rows for the session's stops: each stop's trial is
    its visit's, the chosen arm the visit's well's, and the belief about each
    well before the outcome a Beta(1 + rewards, 1 + omissions) of the well's
    earlier visits in the session (its mean and variance; the chosen arm's are
    its well's); a rule change every 15 trials."""
    port = experiences["port"].to_numpy(dtype=int)
    reward = experiences["is_reward"].to_numpy(dtype=bool)
    at_well = port[:, None] == np.arange(len(WELL_ARMS))  # (n_visits, n_wells)
    rewarded, omitted = at_well & reward[:, None], at_well & ~reward[:, None]
    alpha = 1.0 + rewarded.cumsum(axis=0) - rewarded
    beta = 1.0 + omitted.cumsum(axis=0) - omitted
    n = alpha + beta
    mean, variance = alpha / n, alpha * beta / (n**2 * (n + 1))
    on = stops[stops["overlapping_visit_id"].notna()]
    visit = on["overlapping_visit_id"].to_numpy(dtype=int)
    return pd.DataFrame(
        {
            "stop_id": on["stop_id"].to_numpy(),
            QVALS_TRIAL: visit,
            "chosen_arm": np.asarray(WELL_ARMS)[port[visit]],
            "trial_reward": reward[visit].astype(int),
            VALUE: mean[visit, port[visit]],
            UNCERTAINTY: variance[visit, port[visit]],
            SINCE_RULE_CHANGE: (visit % 15).astype(float),
            **dict(zip(PORT_BELIEFS, mean[visit].T, strict=True)),
            **dict(zip(PORT_VARIANCES, variance[visit].T, strict=True)),
        }
    )


def _on_a_walk(session: SimulatedSession, seed: int) -> SimulatedSession:
    """The session with its visits at the wells of a walk that mostly stays in
    a patch (``walk``)."""
    experiences = session.port_experiences
    wells = walk(len(experiences), np.random.default_rng(seed), stay=0.7)
    patches = [WELL_PATCH_MAPPING[w] for w in wells]
    return dataclasses.replace(
        session, port_experiences=experiences.assign(port=wells, patch=patches)
    )


@pytest.fixture(scope="module")
def tables() -> vt.Tables:
    """The runner's simulated sessions (``conftest.tables``) with stop ids
    unique over the sessions, a behavior model's rows for them, so that the
    models with a visit covariate have their columns, and the wells in the
    order of a walk: round the wells in turn, as the simulator's visits go,
    the trials since a well's previous visit are always six and their curve
    has nothing to fit. The simulated events do not depend on the well."""
    sessions = {
        key: _on_a_walk(simulate_session(key, n_visits=30, seed=i), seed=i)
        for i, key in enumerate(KEYS)
    }
    stops = {
        k: s.stop_table.assign(stop_id=s.stop_table["stop_id"] + 1000 * i)
        for i, (k, s) in enumerate(sessions.items())
    }
    qvals = pd.concat(
        [_qvals(stops[k], s.port_experiences) for k, s in sessions.items()],
        ignore_index=True,
    )
    return vt.Tables(
        stops=stops,
        events={k: s.events for k, s in sessions.items()},
        excluded={
            k: s.excluded_intervals for k, s in sessions.items() if k != KEYS[-1]
        },
        qvals=qvals,
        experiences_of=lambda key: sessions[key].port_experiences,
        inputs={},
    )


@pytest.mark.slow
def test_a_run_of_joint_and_its_variants_goes_through_every_stage(simulated, tmp_path):
    run_dir = _plan(
        tmp_path,
        "--animals",
        "chimi",
        response="simulated:all_planted:3",
        models=MODELS,
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    for stage in ("read", "rates", "summarize"):
        read_script.main([stage, "--run-dir", str(run_dir)])
    # two folds, not the default five: each fold refits every model with REML
    # (most of the test's time), and what is asserted, that every stage ends
    # ok and every variant has a gain, does not depend on the number of folds
    common = ["--run-dir", str(run_dir), "--models", *MODELS, "--block-visits", "2"]
    common += ["--n-folds", "2"]
    assess.main(["heldout", *common])
    assess.main(["heldout_summary", *common])
    assess.main(["checks", "--run-dir", str(run_dir)])
    assess.main(["checks_summary", "--run-dir", str(run_dir)])
    stages = rs.manifest(run_dir)["stages"]
    # the held-out stages run under their settings' tag; the untagged entry
    # is the default settings' plan, not run here
    stages = {
        n: r for n, r in stages.items() if not n.startswith("heldout") or "__" in n
    }
    assert sum(n.startswith("heldout") for n in stages) == 2
    for name, record in stages.items():
        assert record["planned"] > 0, name
        assert record["ok"] == record["planned"], (name, record)
    # each variant's readings: the value as a smooth has value_curves and
    # rew:value's own reading, not the two that need the straight-line slope
    readings = run_dir / "readings"
    smooth = readings / "chimi__swr__joint_value-smooth__animal"
    assert (smooth / "value_curves.parquet").exists()
    values = pd.read_parquet(smooth / "values.parquet")
    names = set(values["estimand_id"])
    assert vst.VALUE_REWARDED_LESS_UNREWARDED in names
    assert not {vst.VALUE_IN_REWARDED_TIME, vst.VALUE_IN_UNREWARDED_TIME} & names
    assert rate_models.VALUE not in names
    evidence = pd.read_parquet(
        readings / "chimi__swr__joint_evidence__animal" / "values.parquet"
    )
    assert rate_models.EVIDENCE in set(evidence["estimand_id"])
    (folder,) = (run_dir / "heldout").iterdir()
    gains = pd.read_parquet(folder / "summary" / "gains.parquet")
    expected = {f"{name} against joint" for name in rate_models.VARIANTS}
    assert expected <= set(gains["comparison"])
