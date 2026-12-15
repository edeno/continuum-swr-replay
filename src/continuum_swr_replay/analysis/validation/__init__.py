"""Checks of the shared statistics (``analysis/shared_statistics.py``), the
across-session band and one fit's band in simulation.

These modules produce no result of the paper. They measure how the project's
intervals behave on simulated data whose truth is known (``interval_coverage``).
Nothing in the package outside ``validation`` imports them; the scripts under
``scripts/checks/`` and the tests do.
"""
