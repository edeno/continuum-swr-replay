"""The three series' families, registered: it holds no family, and importing it
imports the three family modules (``rate/rate_series_family.py``,
``content/content_series_family.py``, ``mpfc/mpfc_series_family.py``), each
of which registers its family in the series' runner's
:data:`~continuum_swr_replay.analysis.replay_models.series_runner.FAMILIES`
on import, so that a script that imports it knows every family.

The order rate, content, mpfc is the order of ``FAMILIES`` (it keeps the
order of registration), which ``series_runner.read_plan``'s message lists.
This is the one place that imports the ``rate``, ``content`` and ``mpfc``
subpackages together: a module at the top level of ``analysis/replay_models``
may import none of them, and no module of the package imports this one
(``tests/repository/test_import_layering.py``). Every script of the three
series imports it.
"""

# isort: off
import continuum_swr_replay.analysis.replay_models.rate.rate_series_family  # noqa: F401
import continuum_swr_replay.analysis.replay_models.content.content_series_family  # noqa: F401
import continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_family  # noqa: F401

# isort: on
