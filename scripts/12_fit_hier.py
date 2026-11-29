"""Fit the hierarchical model with NUTS, one chain per process, resumable.

The NUTS transition is iterated directly (NumPyro's kernel.sample), so that
warm-up and sampling are both saved in chunks of iterations: after every chunk
the draws go to their own file and the full sampler state (position, step
size, mass matrix, adaptation windows, random key) to state.pkl. Running the
same command again resumes each chain from its last saved chunk, and gives
exactly the draws an uninterrupted run would have given; finished chains are
skipped.

    python scripts/12_fit_hier.py --run full --chain 0          # one chain
    python scripts/12_fit_hier.py --run full --chain 0 1 2 3    # sequentially
    python scripts/12_fit_hier.py --run full --status           # progress

scripts/15_run_queue.py runs several chains as a queue, a set number at a time,
after writing config.json once (--init-only). The run directory holds config.json
(arguments, git commit, package versions, platform, checksums of the data
files) and, per chain, log.txt, warmup_*.npz, draws_*.npz and state.pkl.
A run directory is never reused with different settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from functools import partial
from datetime import datetime
from importlib import metadata
from pathlib import Path

import jax
import numpy as np
from numpyro.infer import NUTS, init_to_sample
from numpyro.infer.util import constrain_fn

from malaria import hier
from malaria.data import DATA_DIR, load_panel

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cache" / "hier"
KEEP = hier.GLOBALS + ["eta", "eps_year"]
EXTRA = ("num_steps", "diverging", "accept_prob", "energy", "potential_energy")
SETTINGS = ("districts", "centred", "mass", "train_end", "warmup", "samples", "chunk", "substeps",
            "max_tree_depth", "target_accept", "seed")


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "machine": platform.machine(), "xla_flags": os.environ.get("XLA_FLAGS", "")}
    for pkg in ("jax", "jaxlib", "numpyro", "numpy", "scipy", "pandas"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    try:
        out["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                           capture_output=True).stdout.strip()
        # tracked files only: logs and results written next to the code do not count
        out["git_dirty"] = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True,
            capture_output=True).stdout.strip())
    except OSError:
        out["git_commit"] = None
    return out


def data_checksums() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in sorted(DATA_DIR.rglob("*.csv"))}


def check_config(run_dir: Path, args) -> dict:
    settings = {k: getattr(args, k) for k in SETTINGS}
    path = run_dir / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["settings"] != settings:
            sys.exit(f"{run_dir} was created with other settings:\n{old['settings']}\n"
                     f"now: {settings}\nUse another --run name.")
        if old["data"] != data_checksums():
            sys.exit("data files changed since this run was created; use another --run name")
        return old
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"settings": settings, "created": datetime.now().isoformat(timespec="seconds"),
           "versions": versions(), "data": data_checksums()}
    path.write_text(json.dumps(cfg, indent=2))
    return cfg


def select_districts(panel, spec: str):
    names = sorted(panel["name"].unique())
    if spec == "all":
        return tuple(names)
    if spec.isdigit():
        return tuple(names[: int(spec)])
    return tuple(spec.split(","))


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')}  {msg}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def save_state(state, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(jax.device_get(state), f)
    tmp.replace(path)                  # atomic: never leaves a half-written state


def load_state(path: Path):
    with open(path, "rb") as f:
        return jax.tree.map(jax.numpy.asarray, pickle.load(f))


def run_chain(chain: int, args, panel, run_dir: Path) -> None:
    cdir = run_dir / f"chain{chain}"
    cdir.mkdir(exist_ok=True)
    log = Log(cdir / "log.txt")
    if (cdir / "done").exists():
        log(f"chain {chain}: already finished, skipped")
        return
    C, W = args.chunk, args.warmup
    n_chunks = (args.warmup + args.samples) // C
    model_args = (panel, args.substeps)
    centred = tuple(c for c in args.centred.split(",") if c)
    model = partial(hier.model, centred=centred)
    keep = [k for k in KEEP if k != "eta" or len(centred) < len(hier.HYPER)] + \
        (["theta"] if centred else [])
    kernel = NUTS(model, init_strategy=init_to_sample,
                  dense_mass=hier.dense_blocks(centred, args.mass),
                  max_tree_depth=args.max_tree_depth, target_accept_prob=args.target_accept)
    # init always runs: it builds the transition function; the starting point
    # depends only on the seed, so a resumed chain has the same set-up
    state = kernel.init(jax.random.PRNGKey(args.seed + chain), W, model_args=model_args)
    state_path = cdir / "state.pkl"
    if state_path.exists():
        state = load_state(state_path)
        log(f"chain {chain}: resuming at iteration {int(state.i)} of {W + args.samples}")
    else:
        log(f"chain {chain}: start, {W} warm-up and {args.samples} kept iterations, "
            f"{len(panel.names)} districts")
    step = jax.jit(lambda st: kernel.sample(st, model_args, {}))
    constrain = jax.jit(jax.vmap(lambda z: constrain_fn(model, model_args, {}, z)))
    t_run = []
    for k in range(int(state.i) // C, n_chunks):
        t1 = time.time()
        zs, xs = [], {n: [] for n in EXTRA}
        for _ in range(C):
            state = step(state)
            zs.append(state.z)
            for n in EXTRA:
                xs[n].append(np.asarray(getattr(state, n)))
        z = jax.tree.map(lambda *a: jax.numpy.stack(a), *zs)
        vals = constrain(z)
        warm = k * C < W
        name = f"warmup_{k:03d}.npz" if warm else f"draws_{k - W // C:03d}.npz"
        t_run.append(time.time() - t1)
        np.savez_compressed(cdir / name, **{f"s_{n}": np.asarray(vals[n]) for n in keep},
                            **{f"x_{n}": np.stack(v) for n, v in xs.items()},
                            seconds=t_run[-1])
        save_state(state, state_path)
        left = np.mean(t_run[-5:]) * (n_chunks - k - 1) / 3600
        log(f"chain {chain}: {'warm-up' if warm else 'sampling'} iteration {int(state.i)}/"
            f"{W + args.samples}, chunk {t_run[-1]:.0f} s, mean leapfrog steps "
            f"{np.mean(xs['num_steps']):.1f}, divergences {int(np.sum(xs['diverging']))}, "
            f"acceptance {np.mean(xs['accept_prob']):.2f}, step size "
            f"{float(state.adapt_state.step_size):.3g}, about {left:.1f} h left")
    (cdir / "done").write_text(datetime.now().isoformat(timespec="seconds"))
    log(f"chain {chain}: finished")


def status(run_dir: Path) -> None:
    cfg = json.loads((run_dir / "config.json").read_text())["settings"]
    for cdir in sorted(run_dir.glob("chain*")):
        nw, ns = len(list(cdir.glob("warmup_*.npz"))), len(list(cdir.glob("draws_*.npz")))
        state = "finished" if (cdir / "done").exists() else "running or stopped"
        last = (cdir / "log.txt").read_text().strip().splitlines()[-1:] \
            if (cdir / "log.txt").exists() else [""]
        print(f"{cdir.name}: {state}, warm-up chunks {nw}/{cfg['warmup'] // cfg['chunk']}, "
              f"kept chunks {ns}/{cfg['samples'] // cfg['chunk']} | {last[0]}")
        if ns:
            x = [np.load(f) for f in sorted(cdir.glob("draws_*.npz"))]
            steps = np.concatenate([z["x_num_steps"] for z in x])
            div = sum(int(z["x_diverging"].sum()) for z in x)
            print(f"    kept draws {steps.size}: mean leapfrog steps {steps.mean():.1f}, "
                  f"at the depth limit {np.mean(steps >= 2 ** cfg['max_tree_depth'] - 1):.0%}, "
                  f"divergences {div}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="name of the run directory")
    ap.add_argument("--chain", type=int, nargs="*", default=[0])
    ap.add_argument("--districts", default="all", help="all, a number, or names with commas")
    ap.add_argument("--centred", default="",
                    help="district parameters in centred form, with commas "
                         f"(any of {','.join(hier.HYPER)}); the others are non-centred")
    ap.add_argument("--mass", choices=("diag", "blocks", "merged", "full"), default="blocks",
                    help="structure of the mass matrix (see hier.dense_blocks)")
    ap.add_argument("--train-end", dest="train_end", default=None,
                    help="last month used for standardisation (forecasting runs)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--substeps", type=int, default=32)
    ap.add_argument("--max-tree-depth", dest="max_tree_depth", type=int, default=8)
    ap.add_argument("--target-accept", dest="target_accept", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--init-only", dest="init_only", action="store_true",
                    help="write config.json and exit")
    args = ap.parse_args()
    if args.samples % args.chunk or args.warmup % args.chunk:
        sys.exit("--warmup and --samples must be multiples of --chunk")
    run_dir = RUNS / args.run
    if args.status:
        status(run_dir)
        return
    bad = [c for c in args.centred.split(",") if c and c not in hier.HYPER]
    if bad:
        sys.exit(f"unknown district parameters: {bad}")
    raw = load_panel()
    names = select_districts(raw, args.districts)
    args.districts = ",".join(names)
    check_config(run_dir, args)
    if args.init_only:
        return
    panel = hier.make_panel(raw, names, train_end=args.train_end)
    for c in args.chain:
        run_chain(c, args, panel, run_dir)


if __name__ == "__main__":
    main()
