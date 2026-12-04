#!/bin/bash
# Runs extract_epoch.py over the 242 epochs in 4 processes on cores 16-31.
cd "$(dirname "$0")"
export PYTHONPATH=/cumulus/edeno/continuum-swr-replay-visit-excursions/src CSR_PROCESSED_DATA_DIR=/cumulus/edeno/continuum-swr-replay/Processed-Data JAX_PLATFORMS=cpu
for i in 0 1 2 3; do
  taskset -c 16-31 /cumulus/edeno/continuum-swr-replay/.venv/bin/python extract_epoch.py $(cat epochs_$i.txt) > extract_$i.log 2>&1 &
done
wait
echo ALLDONE > extract_done.txt
