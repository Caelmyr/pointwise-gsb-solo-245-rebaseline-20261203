#!/bin/sh
# Reopen the PhotonDecay workbench for the exposure-recovery task.
# All Saved findings (Map f51e0553… and decision/plan c093c936…) live in
# /workspace/scratch/pd-data (SQLite + content-addressed blobs).
set -eu
cd /workspace
export PYTHONPATH=/workspace/scratch/pylibs:/workspace:/opt/pointwise-env/site-packages
export PHOTONDECAY_DATA=/workspace/scratch/pd-data
export PHOTONDECAY_PORT="${PHOTONDECAY_PORT:-20648}"
export PHOTONDECAY_BIND=127.0.0.1
exec python3 -m photondecay.web
