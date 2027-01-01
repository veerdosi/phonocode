#!/usr/bin/env bash
# From the repository root, before startup and whenever probes change.
set -euo pipefail
rsync -az -e 'ssh -o BatchMode=yes' --exclude='__pycache__/' --exclude='*.wav' \
  --exclude='*heldout*' --exclude='runs/' --exclude='*.npz' \
  config data eval src hpc scripts baselines probes edits tests pyproject.toml \
  aspire2a:/scratch/users/ntu/veer001/phonocode/repo/
rsync -az -e 'ssh -o BatchMode=yes' --exclude='__pycache__/' --exclude='*.wav' \
  --exclude='*heldout*' --exclude='*.npz' experiments/m4_hg \
  aspire2a:/scratch/users/ntu/veer001/phonocode/repo/experiments/
