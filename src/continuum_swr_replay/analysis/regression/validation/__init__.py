"""Checks of the shared fitter against stored outputs and other software.

These modules produce no result of the paper. They exist to check the code beside
them against stored outputs (``reference_cases``) or against other software (the
synthetic data sets of the comparisons with R's mgcv and their design,
``mgcv_data_sets``; the shared fitter's fits of them and their agreement with
mgcv's ``gam``, ``gam_comparison``, and with ``bam``, ``bam_comparison``).
Nothing in the package outside ``validation`` imports them; the scripts under
``scripts/checks/`` and the tests do.
"""
