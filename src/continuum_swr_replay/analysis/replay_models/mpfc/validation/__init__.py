"""Synthetic recording days of the mPFC series, for its tests and checks.

These modules produce no result of the paper. ``mgcv_comparison`` is our side of
the comparison with R's mgcv and the agreement of the two. ``synthetic_days`` builds
recording days of rows, cells and event sets in the form ``rows.day_rows``
gives, for the tests and for the comparison with R's mgcv
(``scripts/checks/compare_mpfc_series_to_mgcv.py``). Nothing in the package
outside ``validation`` imports them; the scripts under ``scripts/checks/``
and the tests do.
"""
