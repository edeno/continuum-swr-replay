"""Checks of the shared fitter against stored outputs and other software.

These modules produce no result of the paper. They exist to check the code beside
them against stored outputs (``reference_cases``) or against other software (the
synthetic data sets of the comparisons with R's mgcv, ``mgcv_data_sets``).
Nothing in the package outside ``validation`` imports them; the scripts under
``scripts/checks/`` and the tests do.
"""
