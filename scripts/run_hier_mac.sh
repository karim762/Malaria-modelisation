#!/usr/bin/env bash
# Start the chains of a hierarchical run in parallel, one process each, kept
# awake with caffeinate (macOS). Run again with the same arguments to resume.
#
#   scripts/run_hier_mac.sh full 4                   # 27 districts, 4 chains
#   scripts/run_hier_mac.sh test5 2 --districts 5 --warmup 300 --samples 200
#   python scripts/12_fit_hier.py --run full --status
set -euo pipefail
RUN=${1:?usage: run_hier_mac.sh RUN_NAME [N_CHAINS] [options for 12_fit_hier.py]}
CHAINS=${2:-4}
shift $(( $# >= 2 ? 2 : 1 ))
cd "$(dirname "$0")/.."
OUT="results/cache/hier/$RUN"
mkdir -p "$OUT"
# create config.json once, before the chains start
python scripts/12_fit_hier.py --run "$RUN" --init-only "$@"
for c in $(seq 0 $((CHAINS - 1))); do
  nohup caffeinate -is python scripts/12_fit_hier.py --run "$RUN" --chain "$c" "$@" \
    >> "$OUT/stdout_chain$c.txt" 2>&1 &
  echo "chain $c started, pid $!, log $OUT/chain$c/log.txt"
done
echo "progress: python scripts/12_fit_hier.py --run $RUN --status"
