"""Sustained throughput of the hierarchical log-posterior gradient with 1 or
more processes at once (docs/hierarchical.md, Section 4).

Each worker evaluates the log-posterior and its gradient in a loop for a fixed
time and records the duration of every evaluation. A short benchmark
overestimates the speed of a passively cooled laptop, which slows down after
some minutes of sustained load, so the test runs for 20 minutes by default and
reports the time per evaluation minute by minute.

    python scripts/14_throughput.py --workers 1
    python scripts/14_throughput.py --workers 2
    python scripts/14_throughput.py --workers 2 --single-thread

Writes results/cache/throughput/<label>.json and prints a summary: time per
evaluation per worker, and evaluations per second summed over workers, over the
first and the last 5 minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cache" / "throughput"
SINGLE_THREAD = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


def worker(index: int, districts: int, minutes: float, out: Path) -> None:
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.flatten_util import ravel_pytree
    from numpyro.infer import init_to_median
    from numpyro.infer.util import initialize_model

    from malaria import hier
    from malaria.data import load_panel

    raw = load_panel()
    p = hier.make_panel(raw, tuple(sorted(raw["name"].unique()))[:districts])
    info = initialize_model(jax.random.PRNGKey(index), hier.model, model_args=(p, 32),
                            init_strategy=init_to_median(num_samples=15))
    v, unravel = ravel_pytree(info.param_info.z)
    vg = jax.jit(jax.value_and_grad(lambda x: info.potential_fn(unravel(x))))
    jax.block_until_ready(vg(v))                         # compile
    rng = np.random.default_rng(index)
    t_start, stamps = time.time(), []
    while time.time() - t_start < 60 * minutes:
        x = v + 0.01 * rng.standard_normal(v.size)        # avoid any caching of results
        t = time.time()
        jax.block_until_ready(vg(x))
        stamps.append((t - t_start, time.time() - t))
    out.write_text(json.dumps(stamps))


def summarise(files, minutes: float) -> dict:
    per_worker = [np.array(json.loads(f.read_text())) for f in files]
    res = {"per_minute_median_seconds": [], "first_5_min": {}, "last_5_min": {}}
    for m in range(int(np.ceil(minutes))):
        res["per_minute_median_seconds"].append(
            [round(float(np.median(w[(w[:, 0] >= 60 * m) & (w[:, 0] < 60 * (m + 1)), 1])), 4)
             if np.any((w[:, 0] >= 60 * m) & (w[:, 0] < 60 * (m + 1))) else None
             for w in per_worker])
    for key, lo, hi in (("first_5_min", 0, 300), ("last_5_min", 60 * minutes - 300, 60 * minutes)):
        sel = [w[(w[:, 0] >= lo) & (w[:, 0] < hi)] for w in per_worker]
        res[key] = {
            "median_seconds_per_evaluation": [round(float(np.median(s[:, 1])), 4) for s in sel],
            "evaluations_per_second_all_workers": round(sum(len(s) / (hi - lo) for s in sel), 3)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--districts", type=int, default=27)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--single-thread", dest="single_thread", action="store_true",
                    help="limit each worker to one XLA thread")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker is not None:
        worker(args.worker, args.districts, args.minutes, Path(args.out))
        return
    if args.minutes < 5:
        sys.exit("--minutes must be at least 5")
    label = f"{args.districts}d_{args.workers}w" + ("_1thread" if args.single_thread else "")
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if args.single_thread:
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + SINGLE_THREAD).strip()
    files = [OUT / f"{label}_worker{i}.json" for i in range(args.workers)]
    print(f"{args.workers} worker(s), {args.districts} districts, {args.minutes:g} min ...",
          flush=True)
    procs = [subprocess.Popen([sys.executable, __file__, "--worker", str(i), "--districts",
                               str(args.districts), "--minutes", str(args.minutes),
                               "--out", str(f)], env=env) for i, f in enumerate(files)]
    if any(p.wait() for p in procs):
        sys.exit("a worker failed")
    res = {"label": label, "workers": args.workers, "districts": args.districts,
           "minutes": args.minutes, "single_thread": args.single_thread,
           "machine": platform.machine(), "platform": platform.platform(),
           "cpu_count": os.cpu_count(), **summarise(files, args.minutes)}
    (OUT / f"{label}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("label", "first_5_min", "last_5_min")}, indent=2))


if __name__ == "__main__":
    main()
