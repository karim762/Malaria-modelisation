"""Summary of the hierarchical MAP runs (scripts/18_map_hier.py).

For every run: log posterior density at the mode, convergence of L-BFGS,
global parameters, spreads between districts, ranges of the district
parameters and log-likelihood. Per variant: agreement between starts, and the
spreads at the mode against the prior and the pilot posterior. Climatological
R0 by district for the best run of each variant, where it can be computed (at
a degenerate mode the periodic system is too stiff for the monodromy step).
These modes are documented as what did not work (docs/hierarchical.md,
Section 7); the district results used later come from scripts/20_district_fits.py.

Writes results/map_hier.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from malaria import fit
from malaria import forced as fm
from malaria import hier
from malaria.data import load_panel

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache" / "map"


def natural(v: dict) -> dict:
    """Global parameters on their natural scale (medians over districts for the
    district parameters)."""
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    out = {"alpha": float(np.exp(v["v_log_alpha"])), "inv_r_days": float(np.exp(v["v_log_inv_r"])),
           "D": float(v["v_D"]), "delay_days": float(v["v_delay"]),
           "sigma_year": float(v["v_sigma_year"]) if "v_sigma_year" in v else None,
           "phi": float(v["v_phi"]),
           "nu": float(1 + v["v_nu_m1"])}
    for k, f in (("log_R_ref", np.exp), ("log_g", np.exp), ("beta", lambda x: x),
                 ("log_tau", np.exp), ("logit_rho", sig), ("log_sigma", np.exp)):
        out[f"{k}_mu_natural"] = float(f(v[f"v_mu_{k}"]))
        d = f(v[f"v_{k}"])
        out[f"{k}_district_range_natural"] = [float(d.min()), float(d.max())]
        if f"v_s_{k}" in v:
            out[f"s_{k}"] = float(v[f"v_s_{k}"])
    out["log_lik"] = float(np.sum(v["v_log_lik_district"]))
    return out


def district_r0(v: dict, data) -> np.ndarray:
    r0 = []
    for j in range(data.z.shape[0]):
        th = fit.theta_from(float(v["v_log_alpha"]), float(v["v_log_R_ref"][j]),
                            float(v["v_log_g"][j]), float(v["v_log_inv_r"]), float(v["v_D"]),
                            float(v["v_beta"][j]), float(v["v_log_tau"][j]),
                            float(data.temp_ref[j]))
        th = fm.Theta(*(float(x) for x in th))
        try:
            with np.errstate(all="ignore"):
                r0.append(fm.climatological_r0(th, data.clim_days[j], data.clim_z[j],
                                               np.asarray(data.clim_temp[j]), h=1.0))
        except np.linalg.LinAlgError:
            r0.append(np.nan)
    return np.array(r0)


def main() -> None:
    runs = {}
    for f in sorted(CACHE.glob("*.json")):
        info = json.loads(f.read_text())
        v = dict(np.load(f.with_suffix(".npz")))
        runs[f.stem] = {"info": info, "v": v}
    res = {"runs": {}, "variants": {}}
    for name, r in runs.items():
        i = r["info"]
        res["runs"][name] = {"variant": i["variant"], "start": i["start"],
                             "seconds": round(i["seconds"]),
                             "log_density": i["steps32"]["log_density"],
                             "iterations_16_then_32": [i["steps16"]["iterations"],
                                                       i["steps32"]["iterations"]],
                             "message": i["steps32"]["message"],
                             "grad_max": i["steps32"]["grad_max"],
                             **natural(r["v"])}
    pilot = json.loads((ROOT / "results" / "pilot_modes.json").read_text())["global_medians"]
    for var in sorted({r["info"]["variant"] for r in runs.values()}):
        rr = {n: res["runs"][n] for n in res["runs"] if res["runs"][n]["variant"] == var}
        best = max(rr, key=lambda n: rr[n]["log_density"])
        res["variants"][var] = {
            "best_start": rr[best]["start"],
            "log_density_by_start": {rr[n]["start"]: round(rr[n]["log_density"], 2) for n in rr},
            "spreads_at_best": {k: round(v, 3) for k, v in rr[best].items() if k.startswith("s_")},
            "pilot_posterior_medians_A_B": {k: pilot[k] for k in pilot if k.startswith("s_")},
            "prior_medians": {f"s_{k}": round(0.6745 * v[2], 3) for k, v in hier.HYPER.items()}}

    panel = hier.make_panel(load_panel())
    names, data = panel.names, panel.data
    r0 = {}
    for var in ("g_common", "g_district", "g_common_centred", "fixed_A", "fixed_B"):
        if var not in res["variants"]:
            continue
        best = f"{var}_{res['variants'][var]['best_start']}"
        r0[var] = district_r0(runs[best]["v"], data)
        res["variants"][var]["climatological_r0"] = {
            n: (None if np.isnan(x) else round(float(x), 3)) for n, x in zip(names, r0[var])}
    (ROOT / "results" / "map_hier.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "climatological_r0"}
                      for k, v in res["variants"].items()}, indent=1))
    for n, r in res["runs"].items():
        print(n, round(r["log_density"], 2), r["iterations_16_then_32"], f"{r['grad_max']:.1e}",
              r["message"][:40])

    (ROOT / "results" / "map_hier.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
