"""Run chains of scripts/12_fit_hier.py as a queue, at most --jobs at a time.

    python scripts/15_run_queue.py pilot --jobs 2
    python scripts/15_run_queue.py run full --chains 4 --jobs 2 -- --mass blocks
    python scripts/15_run_queue.py run check27 --chains 2 --jobs 2 -- \\
        --mass blocks --warmup 500 --samples 250

`pilot` compares three mass-matrix structures on 5 districts, two chains
each (docs/hierarchical.md, Section 4); `run` starts any run, the options
after `--` going to 12_fit_hier.py. Chains are queued so that the first chain
of every run comes before the second ones. On macOS the computer is kept awake
(caffeinate) while the queue runs. Running the same command again resumes:
finished chains are skipped, interrupted ones continue from their last chunk.
Each chain writes its output to <run directory>/stdout_chain<i>.txt.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "scripts" / "12_fit_hier.py"
RUNS = ROOT / "results" / "cache" / "hier"
PILOT_COMMON = ["--districts", "5", "--warmup", "1000", "--samples", "500", "--chunk", "50"]
PILOT = {f"pilot_{m}": PILOT_COMMON + ["--mass", m] for m in ("diag", "blocks", "merged")}
SINGLE_THREAD = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


def say(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')}  {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p1 = sub.add_parser("pilot")
    p2 = sub.add_parser("run")
    p2.add_argument("name")
    p2.add_argument("--chains", type=int, default=4)
    for p in (p1, p2):
        p.add_argument("--jobs", type=int, default=1, help="chains running at the same time")
        p.add_argument("--chains-pilot", dest="chains_pilot", type=int, default=2,
                       help=argparse.SUPPRESS)
        p.add_argument("--single-thread", dest="single_thread", action="store_true",
                       help="limit each chain to one XLA thread")
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    args = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)

    if args.mode == "pilot":
        runs, n_chains = PILOT, args.chains_pilot
    else:
        runs, n_chains = {args.name: extra}, args.chains
    env = dict(os.environ)
    if args.single_thread:
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + SINGLE_THREAD).strip()
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])

    for run, opts in runs.items():                 # config.json written once per run
        subprocess.run([sys.executable, str(FIT), "--run", run, "--init-only", *opts],
                       check=True, env=env)
    queue = [(run, c) for c in range(n_chains) for run in runs
             if not (RUNS / run / f"chain{c}" / "done").exists()]
    say(f"{len(queue)} chains to run, {args.jobs} at a time")
    running = {}
    failed = []
    while queue or running:
        while queue and len(running) < args.jobs:
            run, c = queue.pop(0)
            out = open(RUNS / run / f"stdout_chain{c}.txt", "a")
            proc = subprocess.Popen([sys.executable, str(FIT), "--run", run, "--chain", str(c),
                                     *runs[run]], stdout=out, stderr=subprocess.STDOUT, env=env)
            running[proc] = (run, c, out)
            say(f"started {run} chain {c} (pid {proc.pid})")
        time.sleep(20)
        for proc in [p for p in running if p.poll() is not None]:
            run, c, out = running.pop(proc)
            out.close()
            if proc.returncode:
                failed.append((run, c))
                say(f"FAILED {run} chain {c}, exit code {proc.returncode}; see "
                    f"{RUNS / run / f'stdout_chain{c}.txt'}")
            else:
                say(f"finished {run} chain {c}")
    for run in runs:
        subprocess.run([sys.executable, str(FIT), "--run", run, "--status"], env=env)
    if failed:
        sys.exit(f"{len(failed)} chain(s) failed: {failed}")


if __name__ == "__main__":
    main()
