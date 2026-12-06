"""Not a script, and it holds no family: it imports the three series' family
modules (``analysis/replay_models/rate/rate_series_family.py``,
``content/content_series_family.py``, ``mpfc/mpfc_series_family.py``), each
of which registers its family in the series' runner's
:data:`~continuum_swr_replay.analysis.replay_models.series_runner.FAMILIES`
on import, so that a script that imports this module knows every family.

The order rate, content, mpfc is the order of ``FAMILIES`` (it keeps the
order of registration), which ``series_runner.read_plan``'s message lists.
The list is here, in the scripts, because a module at the top level of
``analysis/replay_models`` may not import its ``rate``, ``content`` or
``mpfc`` subpackages (``tests/repository/test_import_layering.py``). Every
script of the three series imports this module.
"""

# isort: off
import continuum_swr_replay.analysis.replay_models.rate.rate_series_family  # noqa: F401
import continuum_swr_replay.analysis.replay_models.content.content_series_family  # noqa: F401
import continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_family  # noqa: F401

# isort: on
