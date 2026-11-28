"""Compare runs of scripts/12_fit_hier.py: convergence and efficiency.

For each run, over its kept draws: largest R-hat and smallest bulk and tail ESS
(over the global parameters, and over all parameters including the district
effects and the yearly innovations), divergences, E-BFMI per chain, mean
leapfrog steps, and ESS per second: smallest bulk ESS of the global parameters
divided by the sampling time, and by the total time including warm-up (summed
over chains). Timings are comparable only between runs made under the same
conditions (same machine, same number of chains at once).

    python scripts/16_compare_runs.py                     # the three pilot runs
    python scripts/16_compare_runs.py full --out results/fit_hier_full_diagnostics.json

Writes results/pilot_comparison.json by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np

from malaria import hier

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cache" / "hier"
PILOTS = ["pilot_diag", "pilot_blocks", "pilot_merged"]


def load_run(run: str):
    cfg = json.loads((RUNS / run / "config.json").read_text())["settings"]
    chains = []
    for cdir in sorted((RUNS / run).glob("chain*")):
        draws = sorted(cdir.glob("draws_*.npz"))
        if not draws:
            continue
        z = [np.load(f) for f in draws]
        warm = [np.load(f) for f in sorted(cdir.glob("warmup_*.npz"))]
        chains.append({
            "s": {k[2:]: np.concatenate([a[k] for a in z]) for k in z[0].files if k.startswith("s_")},
            "x": {k[2:]: np.concatenate([a[k] for a in z]) for k in z[0].files if k.startswith("x_")},
            "seconds_sampling": sum(float(a["seconds"]) if "seconds" in a.files else np.nan
                                    for a in z),
            "seconds_warmup": sum(float(a["seconds"]) if "seconds" in a.files else np.nan
                                  for a in warm),
            "finished": (cdir / "done").exists()})
    return cfg, chains


def diagnose(run: str) -> dict:
    cfg, chains = load_run(run)
    if not chains:
        return {"run": run, "chains": 0}
    n = min(len(c["x"]["num_steps"]) for c in chains)
    post = {k: np.stack([c["s"][k][:n] for c in chains]) for k in chains[0]["s"]}
    stats = {"energy": np.stack([c["x"]["energy"][:n] for c in chains]),
             "diverging": np.stack([c["x"]["diverging"][:n] for c in chains])}
    idata = az.from_dict({"posterior": post, "sample_stats": stats})
    summ = az.summary(idata, round_to="none")
    glob = summ.loc[[i for i in summ.index if i.split("[")[0] in hier.GLOBALS]]
    steps = np.concatenate([c["x"]["num_steps"][:n] for c in chains])
    t_s = sum(c["seconds_sampling"] for c in chains)
    t_w = sum(c["seconds_warmup"] for c in chains)
    out = {
        "run": run, "mass": cfg.get("mass", "blocks"), "centred": cfg.get("centred", ""),
        "districts": len(cfg["districts"].split(",")), "chains": len(chains),
        "draws_per_chain": int(n), "all_chains_finished": all(c["finished"] for c in chains),
        "max_rhat_globals": float(glob["r_hat"].max()),
        "min_ess_bulk_globals": float(glob["ess_bulk"].min()),
        "min_ess_tail_globals": float(glob["ess_tail"].min()),
        "max_rhat_all": float(summ["r_hat"].max()),
        "min_ess_bulk_all": float(summ["ess_bulk"].min()),
        "min_ess_tail_all": float(summ["ess_tail"].min()),
        "divergences": int(stats["diverging"].sum()),
        "ebfmi": [round(float(b), 3) for b in np.asarray(az.bfmi(idata)["energy"]).ravel()],
        "mean_leapfrog_steps": float(steps.mean()),
        "share_at_depth_limit": float(np.mean(steps >= 2 ** cfg["max_tree_depth"] - 1)),
        "hours_sampling": t_s / 3600, "hours_total": (t_s + t_w) / 3600,
    }
    out["ess_bulk_per_second_sampling"] = out["min_ess_bulk_globals"] / t_s
    out["ess_bulk_per_second_total"] = out["min_ess_bulk_globals"] / (t_s + t_w)
    worst = glob.sort_values("ess_bulk").index[:3].tolist()
    out["lowest_ess_globals"] = worst
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", default=PILOTS)
    ap.add_argument("--out", default=str(ROOT / "results" / "pilot_comparison.json"))
    args = ap.parse_args()
    res = [diagnose(r) for r in args.runs if (RUNS / r / "config.json").exists()]
    cols = [("run", "{}"), ("chains", "{}"), ("draws_per_chain", "{}"),
            ("max_rhat_all", "{:.3f}"), ("min_ess_bulk_globals", "{:.0f}"),
            ("min_ess_tail_globals", "{:.0f}"), ("min_ess_bulk_all", "{:.0f}"),
            ("divergences", "{}"), ("mean_leapfrog_steps", "{:.0f}"),
            ("hours_total", "{:.1f}"), ("ess_bulk_per_second_total", "{:.4f}")]
    print("| " + " | ".join(c for c, _ in cols) + " |")
    print("|" + "---|" * len(cols))
    for r in res:
        if r.get("chains"):
            print("| " + " | ".join(f.format(r[c]) for c, f in cols) + " |")
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
