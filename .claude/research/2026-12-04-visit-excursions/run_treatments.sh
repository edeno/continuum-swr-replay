#!/bin/bash
cd "$(dirname "$0")"
export PYTHONPATH=/cumulus/edeno/continuum-swr-replay-visit-excursions/src CSR_PROCESSED_DATA_DIR=/cumulus/edeno/continuum-swr-replay/Processed-Data JAX_PLATFORMS=cpu
taskset -c 16-31 /cumulus/edeno/continuum-swr-replay/.venv/bin/python treatments.py > treatments.log 2>&1
echo DONE >> treatments.log
