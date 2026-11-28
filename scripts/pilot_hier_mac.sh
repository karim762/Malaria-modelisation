#!/usr/bin/env bash
# Pilot on 5 districts: which mass-matrix structure, and whether the centred
# form helps, before the 27-district fit (docs/hierarchical.md, Section 4).
# Five single-chain runs in parallel, kept awake with caffeinate (macOS).
# Run again to resume; progress and leapfrog steps:
#   for r in pilot_diag pilot_blocks pilot_merged pilot_full pilot_centred; do
#     python scripts/12_fit_hier.py --run $r --status; done
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--districts 5 --warmup 1000 --samples 300 --chunk 50 --chain 0"
start() {
  local run=$1; shift
  mkdir -p "results/cache/hier/$run"
  python scripts/12_fit_hier.py --run "$run" $COMMON "$@" --init-only
  nohup caffeinate -is python scripts/12_fit_hier.py --run "$run" $COMMON "$@" \
    >> "results/cache/hier/$run/stdout.txt" 2>&1 &
  echo "$run started, pid $!"
}
start pilot_diag --mass diag
start pilot_blocks --mass blocks
start pilot_merged --mass merged
start pilot_full --mass full
start pilot_centred --mass blocks --centred log_R_ref,beta,logit_rho,log_sigma
