"""Checks of the memoryless sequence detector against another implementation.

``matlab_reference`` produces no result of the paper: it is an independent
re-implementation of the published detector's arithmetic, which the port is
checked against. Nothing in the package outside ``validation`` imports it; the
scripts under ``scripts/checks/`` and the tests do.
"""
