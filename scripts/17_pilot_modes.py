"""What separates the chains of the 5-district pilot (docs/hierarchical.md, Section 6).

Uses only the saved draws of the three pilot runs. Chain 1 of pilot_merged
spent most of its time at long breeding-site memory (mu_log_tau > 2.8), which
the five other chains visited only briefly. For the regions "A" (the five
other chains) and "B" (draws of pilot_merged chain 1 with mu_log_tau > 2.8):

1. correlations within each chain (phi and sigma_year, mu_log_g and
   mu_log_tau, log(1/r) and mu_logit_rho);
2. distribution of the potential energy (minus the log posterior density on
   the sampler's scale) in each region;
3. the parameters at every divergent transition;
4. the climatological R0 of each district in each region (40 draws each);
5. how far 1/r is from its prior.

Writes results/pilot_modes.json and figures/pilot_modes.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from malaria import fit
from malaria import forced as fm
from malaria import hier
from malaria import plotting as pl
from malaria.data import load_panel

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cache" / "hier"
PILOTS = ["pilot_diag", "pilot_blocks", "pilot_merged"]
B_TAU = 2.8                      # mu_log_tau threshold (tau about 16 days)
N_R0 = 40


def load(run, chain, kind="draws"):
    files = sorted((RUNS / run / f"chain{chain}").glob(f"{kind}_*.npz"))
    z = [np.load(f) for f in files]
    return {k: np.concatenate([a[k] for a in z]) for k in z[0].files if k != "seconds"}


def q(v, p=(5, 50, 95)):
    return np.round(np.percentile(v, p), 3).tolist()


def district_r0(draws, idx, data, names):
    """Climatological R0 per district for the draws idx."""
    out = np.empty((len(idx), len(names)))
    for a, i in enumerate(idx):
        prm = {k: draws[f"s_{k}"][i] for k in hier.GLOBALS + ["eta"]}
        v = hier.district_values(prm)
        for j in range(len(names)):
            th = fit.theta_from(prm["log_alpha"], v["log_R_ref"][j], v["log_g"][j],
                                prm["log_inv_r"], prm["D"], v["beta"][j], v["log_tau"][j],
                                float(data.temp_ref[j]))
            th = fm.Theta(*(float(x) for x in th))
            out[a, j] = fm.climatological_r0(th, data.clim_days[j], data.clim_z[j],
                                             np.asarray(data.clim_temp[j]), h=1.0)
    return out


def main() -> None:
    pl.setup()
    rng = np.random.default_rng(11)
    chains = {(r, c): load(r, c) for r in PILOTS for c in (0, 1)}
    warm = {(r, c): load(r, c, "warmup") for r in PILOTS for c in (0, 1)}
    cfg = json.loads((RUNS / "pilot_diag" / "config.json").read_text())["settings"]
    names = tuple(cfg["districts"].split(","))
    data = hier.make_panel(load_panel(), names).data
    res = {"districts": names, "region_B_definition": f"mu_log_tau > {B_TAU}"}

    # share of region B per chain, warm-up after 300 iterations and kept draws
    res["share_B"] = {f"{r} {c}": {"warmup_after_300": float(np.mean(warm[r, c]["s_mu_log_tau"][300:] > B_TAU)),
                                   "kept": float(np.mean(d["s_mu_log_tau"] > B_TAU))}
                      for (r, c), d in chains.items()}

    # 1. correlations within each chain
    pairs = [("phi", "sigma_year"), ("mu_log_g", "mu_log_tau"), ("log_inv_r", "mu_logit_rho")]
    res["correlations_within_chain"] = {
        f"{r} {c}": {f"{a}~{b}": round(float(np.corrcoef(d[f"s_{a}"], d[f"s_{b}"])[0, 1]), 3)
                     for a, b in pairs} for (r, c), d in chains.items()}

    # regions
    others = [d for k, d in chains.items() if k != ("pilot_merged", 1)]
    m1 = chains["pilot_merged", 1]
    inB = m1["s_mu_log_tau"] > B_TAU
    A = {k: np.concatenate([d[k] for d in others]) for k in others[0]}
    Bd = {k: v[inB] for k, v in m1.items()}
    res["n_draws"] = {"A": int(len(A["s_D"])), "B": int(inB.sum())}

    # 2. potential energy
    res["potential_energy"] = {
        "A_q05_q50_q95": q(A["x_potential_energy"]),
        "B_q05_q50_q95": q(Bd["x_potential_energy"]),
        "merged_chain1_outside_B": q(m1["x_potential_energy"][~inB])}

    # parameters by region
    keys = hier.GLOBALS
    res["global_medians"] = {k: {"A": round(float(np.median(A[f"s_{k}"])), 3),
                                 "B": round(float(np.median(Bd[f"s_{k}"])), 3)} for k in keys}

    # 3. divergences
    div = []
    for (r, c), d in chains.items():
        for i in np.flatnonzero(d["x_diverging"]):
            div.append({"run": r, "chain": c, "draw": int(i),
                        **{k: round(float(d[f"s_{k}"][i]), 3) for k in
                           ("mu_log_tau", "s_log_tau", "s_log_g", "s_beta", "s_logit_rho",
                            "s_log_R_ref", "log_inv_r")}})
    res["divergences"] = div
    s_tau_all = A["s_s_log_tau"]
    res["divergences_s_log_tau_rank_in_A"] = [
        round(float(np.mean(s_tau_all < dv["s_log_tau"])), 3) for dv in div]

    # 4. climatological R0 per district
    iA = rng.choice(len(A["s_D"]), N_R0, replace=False)
    iB = rng.choice(int(inB.sum()), N_R0, replace=False)
    rA = district_r0(A, iA, data, names)
    rB = district_r0(Bd, iB, data, names)
    res["climatological_r0"] = {n: {"A": q(rA[:, j]), "B": q(rB[:, j])}
                                for j, n in enumerate(names)}

    # 5. 1/r against its prior
    res["inv_r_days"] = {"A": q(np.exp(A["s_log_inv_r"])), "B": q(np.exp(Bd["s_log_inv_r"])),
                         "prior_median": 160.0,
                         "prior_sd_from_centre_A": round(float((np.log(160) - np.median(A["s_log_inv_r"])) / 0.45), 2),
                         "prior_sd_from_centre_B": round(float((np.log(160) - np.median(Bd["s_log_inv_r"])) / 0.45), 2)}
    res["rho_district_medians"] = {
        "A": np.round(np.median(1 / (1 + np.exp(-(A["s_mu_logit_rho"][:, None] + A["s_s_logit_rho"][:, None] * A["s_eta"][:, :, 4]))), 0), 3).tolist(),
        "B": np.round(np.median(1 / (1 + np.exp(-(Bd["s_mu_logit_rho"][:, None] + Bd["s_s_logit_rho"][:, None] * Bd["s_eta"][:, :, 4]))), 0), 3).tolist()}

    (ROOT / "results" / "pilot_modes.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "divergences"}, indent=1))

    # figure: trajectories of mu_log_tau, then scatter of the scales, then R0
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
    ax = axes[0]
    for (r, c), d in chains.items():
        t = np.concatenate([warm[r, c]["s_mu_log_tau"], d["s_mu_log_tau"]])
        special = (r, c) == ("pilot_merged", 1)
        ax.plot(t, lw=0.5 if not special else 0.7, color=pl.C1 if special else pl.NEUTRAL,
                alpha=1 if special else 0.5)
    ax.axvline(1000, color=pl.TEXT_2, lw=0.6, ls="--")
    ax.axhline(B_TAU, color=pl.TEXT_2, lw=0.6, ls=":")
    ax.set_xlabel("iteration (warm-up, then kept)")
    ax.set_ylabel(r"$\mu_{\log\tau}$")
    ax.set_title("pilot_merged chain 1 (colour) and the 5 others")
    ax = axes[1]
    ax.scatter(A["s_s_log_tau"], A["s_s_log_g"], s=2, color=pl.NEUTRAL, alpha=0.3, label="A")
    ax.scatter(Bd["s_s_log_tau"], Bd["s_s_log_g"], s=3, color=pl.C1, alpha=0.6, label="B")
    for dv in div:
        ax.plot(dv["s_log_tau"], dv["s_log_g"], "x", color=pl.TEXT, ms=5)
    ax.set_xlabel(r"$s_{\log\tau}$ (spread of $\tau$ between districts)")
    ax.set_ylabel(r"$s_{\log g}$ (spread of $g$)")
    ax.set_title("scales by region; x: divergences")
    ax.legend(loc="upper right", markerscale=4)
    ax = axes[2]
    y = np.arange(len(names))
    for j in range(len(names)):
        for vals, off, col in ((rA[:, j], -0.12, pl.NEUTRAL), (rB[:, j], 0.12, pl.C1)):
            lo, mid, hi = np.percentile(vals, [5, 50, 95])
            ax.plot([lo, hi], [j + off, j + off], color=col, lw=2)
            ax.plot(mid, j + off, "o", color=col, ms=4)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(1, color=pl.TEXT_2, lw=0.6, ls="--")
    ax.set_xlabel(r"climatological $R_0$ (5, 50, 95 %)")
    ax.set_title("by district: A (grey), B (colour)")
    pl.save(fig, ROOT / "figures" / "pilot_modes.png")


if __name__ == "__main__":
    main()
