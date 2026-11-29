"""Scenarios of insecticide-treated net (ITN) use, built on the district fits.

What is observed, what is assumed and what is simulated is kept apart
(docs/itn.md):

- observed: ITN ownership and use by region, Malawi Malaria Indicator Survey
  2017 (MIS 2017), and national use in 2012 and 2017;
- assumed: the fraction of bites taken in bed, the outcome of a feeding
  attempt on a net user (killed, repelled without a blood meal, or fed), and
  the length of the gonotrophic cycle;
- simulated: the climatological R0 of every district as a function of ITN use,
  the use at which it would fall below 1, and the long-run annual incidence
  relative to the fitted state.

Model of the net effect (docs/itn.md, Section 3). A feeding attempt meets a net
in use with probability q = phi_B u (u: fraction of people sleeping under an
ITN, phi_B: fraction of bites taken in bed). It then kills the mosquito with
probability k_N and ends without a blood meal (repelled) with probability r_N.
Relative to the fitted state, at use u_obs:

    s(u)  = 1 - phi_B u (k_N + r_N)                   mean feeding success
    s2(u) = u e^2 + 1 - u,  e = 1 - phi_B (k_N + r_N)  users / non-users
    lam   -> lam   * s(u) / s(u_obs)
    alpha -> alpha * [s2(u) / s2(u_obs)] / [s(u) / s(u_obs)]
    g     -> g + [ln(1 - phi_B u_obs k_N) - ln(1 - phi_B u k_N)] / T_c

R0^2 is proportional to alpha * lam at fixed g, so R0(u) is the R0 at the new
g times sqrt(s2(u) / s2(u_obs)); the R0 at a given g is interpolated from a
grid of exact computations (16 values of g per district and setting).

    python scripts/22_itn_scenarios.py grid --part 0 --of 2
    python scripts/22_itn_scenarios.py summarise

Needs the district fits (scripts/20_district_fits.py). Writes
results/itn_scenarios.json and figures/itn_*.png.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from malaria import fit
from malaria import forced as fm
from malaria import plotting as pl
from malaria.data import load_panel
from malaria.inputs import district_inputs

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
FITS = ROOT / "results" / "cache" / "district_fits"
OUT = ROOT / "results" / "cache" / "itn"
MEDIANS = ROOT / "results" / "ntcheu_common_medians.json"
GEO = ROOT / "covariates" / "districts_malawi.geojson"
SETTINGS = {"main": None, "inv_r_90": 90.0, "inv_r_300": 300.0}
G_GRID = np.exp(np.linspace(np.log(0.02), np.log(0.45), 16))

# ------------------------------------------------------------ observed data
# Malawi MIS 2017, key indicators (NMCP and ICF, 2018), percent, by region.
MIS2017 = {
    "households_with_itn": {"North": 85.4, "Central": 73.8, "South": 88.8, "National": 82.1},
    "households_universal_coverage": {"North": 53.1, "Central": 29.9, "South": 49.7,
                                      "National": 41.7},
    "population_with_access": {"North": 71.9, "Central": 52.8, "South": 70.6, "National": 63.1},
    "use_in_households_with_itn": {"North": 66.3, "Central": 59.8, "South": 71.4,
                                   "National": 66.2},
    "children_under5_slept_under_itn": {"North": 69.4, "Central": 62.5, "South": 72.1,
                                        "National": 67.6},
}
# Population that slept under an ITN the previous night, MIS 2012 and 2017
# (Tangena et al., 2023).
NATIONAL_USE = {2012: 41.1, 2017: 57.4}
REGION = {
    "North": ["Chitipa", "Karonga", "Rumphi", "Mzimba", "NkhataBay"],
    "Central": ["Kasungu", "Nkhotakota", "Ntchisi", "Dowa", "Salima", "Lilongwe", "Mchinji",
                "Dedza", "Ntcheu"],
    "South": ["Balaka", "Blantyre", "Chikwawa", "Chiradzulu", "Machinga", "Mangochi", "Mulanje",
              "Mwanza", "Neno", "Nsanje", "Phalombe", "Thyolo", "Zomba"],
}
REGION_OF = {n: r for r, ns in REGION.items() for n in ns}


def observed_use(reference: str = "mis2017") -> dict:
    """Population ITN use by region, approximated by ownership times use in
    owning households (MIS 2017). 'mis2012' scales it to the national use of
    2012 (41.1% instead of 57.4%), for an earlier reference period."""
    u = {r: MIS2017["households_with_itn"][r] * MIS2017["use_in_households_with_itn"][r] / 1e4
         for r in REGION}
    if reference == "mis2012":
        u = {r: v * NATIONAL_USE[2012] / NATIONAL_USE[2017] for r, v in u.items()}
    return u


# -------------------------------------------------------------- assumptions
# Outcome of a feeding attempt on a person sleeping under the net: killed (k_N)
# or repelled without a blood meal (r_N); the rest feed. Three scenarios, not
# estimates (docs/itn.md, Section 2).
EFFICACY = {"susceptible": {"kill": 0.50, "repel": 0.40},
            "moderate resistance": {"kill": 0.25, "repel": 0.45},
            "high resistance": {"kill": 0.10, "repel": 0.40}}
REFERENCE = {"efficacy": "moderate resistance", "phi_b": 0.79, "t_c": 3.0,
             "setting": "main", "use_reference": "mis2017"}
VARIANTS = {                      # one-at-a-time around REFERENCE
    "phi_b = 0.6": {"phi_b": 0.6}, "phi_b = 0.9": {"phi_b": 0.9},
    "T_c = 2 days": {"t_c": 2.0}, "T_c = 4 days": {"t_c": 4.0},
    "1/r = 90 days": {"setting": "inv_r_90"}, "1/r = 300 days": {"setting": "inv_r_300"},
    "reference use at 2012 level": {"use_reference": "mis2012"},
    "susceptible": {"efficacy": "susceptible"}, "high resistance": {"efficacy": "high resistance"},
}
# Daily survival above 0.98 is outside the range reported across field studies
# (0.68-0.98, Matthews et al. 2020; docs/inference.md, Section 4).
G_PLAUSIBLE_MIN = -np.log(0.98)
USE_SCENARIOS = [0.7, 0.8, 0.9, 1.0]


def net_factors(u, u_obs, phi_b, kill, repel, t_c, g):
    """Relative factors for lam and alpha, and the new mosquito death rate."""
    s = lambda v: 1 - phi_b * v * (kill + repel)
    e = 1 - phi_b * (kill + repel)
    s2 = lambda v: v * e ** 2 + 1 - v
    f_lam = s(u) / s(u_obs)
    f_prod = s2(u) / s2(u_obs)
    g_new = g + (np.log1p(-phi_b * u_obs * kill) - np.log1p(-phi_b * u * kill)) / t_c
    return f_lam, f_prod / f_lam, f_prod, g_new


# ------------------------------------------------------------- the fits
def district_theta(name, panel, setting, med):
    d = fit.make_data(district_inputs(panel, name, lag=0), constant_temperature=True)
    if setting == "main":
        a, b = (json.loads((FITS / f"{name}_main_{s}.json").read_text())
                for s in ("median", "shifted"))
        res = a if a["log_density"] >= b["log_density"] else b
    else:
        res = json.loads((FITS / f"{name}_{setting}_median.json").read_text())
    log_inv_r = med["log_inv_r"] if SETTINGS[setting] is None else np.log(SETTINGS[setting])
    th = fit.theta_from(med["log_alpha"], np.log(res["R_ref"]), med["log_g"], log_inv_r,
                        med["D"], res["beta"], np.log(res["tau_days"]), d.temp_ref)
    return fm.Theta(*(float(v) for v in th)), d, res


def r0(th, d):
    return fm.climatological_r0(th, np.asarray(d.clim_days), np.asarray(d.clim_z),
                                np.asarray(d.clim_temp), h=1.0)


def grid(part: int, of: int) -> None:
    """Exact climatological R0 on G_GRID (alpha and lam fixed) for every district
    and setting, plus three off-grid checks of the interpolation."""
    OUT.mkdir(parents=True, exist_ok=True)
    med = json.loads(MEDIANS.read_text())["medians"]
    panel = load_panel()
    names = sorted(panel["name"].unique())[part::of]
    for name in names:
        for setting in SETTINGS:
            path = OUT / f"{name}_{setting}.json"
            if path.exists():
                continue
            t0 = time.time()
            th, d, res = district_theta(name, panel, setting, med)
            vals = [r0(th._replace(g=float(g)), d) for g in G_GRID]
            checks = [0.0894, 0.137, 0.26]
            path.write_text(json.dumps({
                "g": G_GRID.tolist(), "r0": vals, "r0_fit": r0(th, d), "g_fit": th.g,
                "check_g": checks, "check_r0": [r0(th._replace(g=g), d) for g in checks]}))
            print(f"{name:11s} {setting:9s} {time.time() - t0:.0f} s", flush=True)


class R0Curve:
    """R0 at fixed alpha, lam as a function of g (cubic spline in log-log)."""

    def __init__(self, rec):
        self.sp = CubicSpline(np.log(rec["g"]), np.log(rec["r0"]))
        self.rec = rec

    def __call__(self, g):
        return np.exp(self.sp(np.log(g)))

    def check(self):
        return max(abs(self(g) / v - 1) for g, v in zip(self.rec["check_g"], self.rec["check_r0"]))


def r0_of_use(curve, u, u_obs, phi_b, kill, repel, t_c, g):
    _, _, f_prod, g_new = net_factors(u, u_obs, phi_b, kill, repel, t_c, g)
    return curve(g_new) * np.sqrt(f_prod)


def threshold_use(curve, u_obs, phi_b, kill, repel, t_c, g):
    """Smallest use u in [u_obs, 1] with R0 < 1; NaN if not reached."""
    f = lambda u: r0_of_use(curve, u, u_obs, phi_b, kill, repel, t_c, g) - 1
    if f(u_obs) < 0:
        return u_obs
    if f(1.0) > 0:
        return float("nan")
    lo, hi = u_obs, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


@jax.jit
def long_run_incidence(th_base, th_new, days, z, temp):
    """Annual infections per person, year by year, over 40 climatological years
    after switching from the fitted (baseline) seasonal state to th_new."""
    u = fm.spin_up(th_base, days, z, temp, years=8)
    zeros = jnp.zeros(12)

    def one_year(u, _):
        inc, u = fm.simulate(th_new, days, z, temp, zeros, u)
        return u, inc.sum()

    _, annual = jax.lax.scan(one_year, u, None, length=40)
    return annual


def config(**over):
    c = {**REFERENCE, **over}
    eff = EFFICACY[c["efficacy"]]
    return c, eff["kill"], eff["repel"]


def summarise() -> None:
    pl.setup()
    med = json.loads(MEDIANS.read_text())["medians"]
    panel = load_panel()
    names = sorted(panel["name"].unique())
    curves = {(n, s): R0Curve(json.loads((OUT / f"{n}_{s}.json").read_text()))
              for n in names for s in SETTINGS}
    interp_err = max(c.check() for c in curves.values())
    g_fit = float(np.exp(med["log_g"]))

    # consistency: death rate implied without nets at the observed use
    implied = {}
    for eff, kr in EFFICACY.items():
        for phi_b in (0.6, 0.79, 0.9):
            for t_c in (2.0, 3.0, 4.0):
                for reg, u_obs in observed_use().items():
                    g0 = g_fit + np.log1p(-phi_b * u_obs * kr["kill"]) / t_c
                    implied[f"{eff} | phi_b={phi_b} | T_c={t_c} | {reg}"] = round(float(g0), 4)

    def run(**over):
        c, kill, repel = config(**over)
        uo = observed_use(c["use_reference"])
        out = {}
        for n in names:
            cv = curves[n, c["setting"]]
            u_obs = uo[REGION_OF[n]]
            args = (u_obs, c["phi_b"], kill, repel, c["t_c"], g_fit)
            out[n] = {"u_obs": round(u_obs, 4),
                      "r0_obs": float(r0_of_use(cv, u_obs, *args)),
                      "r0_at": {str(u): float(r0_of_use(cv, u, *args)) for u in USE_SCENARIOS},
                      "u_threshold": threshold_use(cv, *args)}
            # coverage: access needed if use per person with access stays as observed
            # (only meaningful with the MIS 2017 reference, where use and access match)
            ratio = u_obs / (MIS2017["population_with_access"][REGION_OF[n]] / 100)
            out[n]["access_needed"] = (out[n]["u_threshold"] / ratio
                                       if c["use_reference"] == "mis2017" else None)
        return out

    ref = run()
    by_efficacy = {e: run(efficacy=e) for e in EFFICACY}
    variants = {k: run(**v) for k, v in VARIANTS.items()}

    # long-run incidence under the reference assumptions and each efficacy scenario
    incidence = {}
    for e, kr in EFFICACY.items():
        incidence[e] = {}
        for n in names:
            th, d, _ = district_theta(n, panel, "main", med)
            clim = (jnp.asarray(d.clim_days), jnp.asarray(d.clim_z), jnp.asarray(d.clim_temp))
            thj = fm.Theta(*map(jnp.asarray, th))
            base = np.asarray(long_run_incidence(thj, thj, *clim))
            u_obs = observed_use()[REGION_OF[n]]
            row = {}
            for u in USE_SCENARIOS:
                f_lam, f_alpha, _, g_new = net_factors(u, u_obs, REFERENCE["phi_b"], kr["kill"],
                                                       kr["repel"], REFERENCE["t_c"], g_fit)
                th_new = thj._replace(lam=thj.lam * f_lam, alpha=thj.alpha * f_alpha,
                                      g=jnp.asarray(g_new))
                ann = np.asarray(long_run_incidence(thj, th_new, *clim))
                # change over the last simulated year, relative to the baseline
                row[str(u)] = {"ratio": float(ann[-1] / base[-1]),
                               "last_year_change": float(abs(ann[-1] - ann[-2]) / base[-1])}
            incidence[e][n] = {"baseline_infections_per_person_year": float(base[-1]), **row}

    def stats(res, key):
        v = np.array([res[n][key] for n in names], float)
        a = np.array([np.nan if res[n]["access_needed"] is None else res[n]["access_needed"]
                      for n in names], float)
        med_all = float(np.median(np.nan_to_num(v, nan=np.inf)))   # not reached = above 1
        return {"reached": int(np.isfinite(v).sum()),
                "median_all_districts": med_all if np.isfinite(med_all) else "above 1",
                "access_needed_at_most_1": (None if all(res[n]["access_needed"] is None
                                                        for n in names)
                                            else int((a <= 1).sum()))}

    out = {
        "observed": {"source": "Malawi MIS 2017 key indicators; national use 2012 and 2017 "
                               "from Tangena et al. (2023)",
                     "mis2017_percent": MIS2017, "national_use_percent": NATIONAL_USE,
                     "use_by_region_approx": {r: round(v, 4) for r, v in observed_use().items()}},
        "assumptions": {"efficacy_scenarios": EFFICACY, "reference": REFERENCE,
                        "variants": VARIANTS, "g_fitted": g_fit,
                        "g_plausible_min_per_day": G_PLAUSIBLE_MIN,
                        "implied_g_without_nets": implied},
        "simulated": {
            "interpolation_max_relative_error": float(interp_err),
            "reference": ref,
            "by_efficacy": by_efficacy,
            "threshold_summary": {**{e: stats(by_efficacy[e], "u_threshold") for e in EFFICACY},
                                  **{k: stats(v, "u_threshold") for k, v in variants.items()}},
            "variants": variants,
            "incidence_ratio": incidence}}
    (ROOT / "results" / "itn_scenarios.json").write_text(json.dumps(out, indent=1))
    print("interpolation error", interp_err)
    print(json.dumps(out["simulated"]["threshold_summary"], indent=1))
    figures(names, curves, by_efficacy, variants, incidence, g_fit)


EFF_COL = {"susceptible": pl.C1, "moderate resistance": pl.C2, "high resistance": pl.C3}


def figures(names, curves, by_efficacy, variants, incidence, g_fit):
    uo = observed_use()
    # 1. R0 against use, one line per district, three efficacy scenarios
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, constrained_layout=True)
    u = np.linspace(0, 1, 101)
    for ax, (e, kr) in zip(axes, EFFICACY.items()):
        for n in names:
            u_obs = uo[REGION_OF[n]]
            args = (u_obs, REFERENCE["phi_b"], kr["kill"], kr["repel"], REFERENCE["t_c"], g_fit)
            g_new = net_factors(u, *args)[3]
            ok = g_new >= G_GRID[0]
            y = np.full_like(u, np.nan)
            y[ok] = r0_of_use(curves[n, "main"], u[ok], *args)
            ax.plot(u[u >= u_obs], y[u >= u_obs], color=pl.NEUTRAL, lw=0.8)
            ax.plot(u[u <= u_obs], y[u <= u_obs], color=pl.NEUTRAL, lw=0.6, ls=":")
            ax.plot(u_obs, by_efficacy[e][n]["r0_obs"], "o", color=EFF_COL[e], ms=3)
        ax.axhline(1, color=pl.TEXT_2, lw=0.6, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("population sleeping under an ITN, $u$")
        ax.set_title(f"{e}: $k_N$={kr['kill']}, $r_N$={kr['repel']}", fontsize=9)
    axes[0].set_ylabel(r"climatological $R_0$")
    fig.suptitle("Simulated $R_0$ by district (one line each); dot: fitted state at the "
                 "MIS 2017 regional use; dotted: below the observed use", fontsize=9)
    pl.save(fig, ROOT / "figures" / "itn_r0_use.png")

    # 2. threshold use, one-at-a-time sensitivity around the reference
    ref = by_efficacy[REFERENCE["efficacy"]]
    key = lambda n: (np.nan_to_num(ref[n]["u_threshold"], nan=2.0), ref[n]["r0_obs"])
    order = sorted(names, key=key)
    fig, ax = plt.subplots(figsize=(6.2, 6.6), constrained_layout=True)
    y = np.arange(len(order))
    for i, n in enumerate(order):
        vals = [variants[k][n]["u_threshold"] for k in variants] + [ref[n]["u_threshold"]]
        v = np.nan_to_num(np.array(vals, float), nan=1.05)
        ax.hlines(i, v.min(), v.max(), color=pl.NEUTRAL, lw=2.5)
        t = ref[n]["u_threshold"]
        ax.plot(t if np.isfinite(t) else 1.05, i, "o" if np.isfinite(t) else "x",
                color=pl.C2, ms=5)
        ax.plot(uo[REGION_OF[n]], i, "|", color=pl.TEXT, ms=7)
    ax.axvspan(1.0, 1.08, color=pl.SHADE)
    ax.text(1.04, -0.9, "not\nreached", ha="center", va="bottom", fontsize=7,
            color=pl.TEXT_2)
    ax.set_yticks(y, order, fontsize=8)
    ax.set_xlim(0.4, 1.08)
    ax.set_ylim(-1.2, len(order) - 0.5)
    ax.set_xlabel("use $u^*$ at which the simulated $R_0$ falls below 1")
    ax.set_title("dot: reference assumptions (moderate resistance); bar: one-at-a-time\n"
                 "variants (efficacy, $\\varphi_B$, $T_c$, 1/r, reference use); "
                 "tick: MIS 2017 use", fontsize=8)
    pl.save(fig, ROOT / "figures" / "itn_threshold.png")

    # 3. long-run incidence ratio
    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    for e in EFFICACY:
        r = np.array([[incidence[e][n][str(u)]["ratio"] for u in USE_SCENARIOS] for n in names])
        q = np.quantile(r, [0.1, 0.5, 0.9], axis=0)
        ax.fill_between(USE_SCENARIOS, q[0], q[2], color=EFF_COL[e], alpha=0.15, lw=0)
        ax.plot(USE_SCENARIOS, q[1], "o-", color=EFF_COL[e], ms=4, label=e)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(USE_SCENARIOS)
    ax.set_xlabel("population sleeping under an ITN, $u$")
    ax.set_ylabel("annual infections relative to the fitted state")
    ax.set_title("Simulated long-run incidence: median and 10-90% range over districts",
                 fontsize=9)
    ax.legend(loc="lower left")
    pl.save(fig, ROOT / "figures" / "itn_incidence.png")

    # 4. map of the threshold use, three efficacy scenarios
    if GEO.exists():
        import geopandas as gpd
        import pandas as pd
        gdf = gpd.read_file(GEO)
        ids = pd.read_csv(ROOT / "data" / "district_map.csv")[["district_id", "name"]]
        gdf = gdf.drop(columns=[c for c in ("name",) if c in gdf]).merge(ids, on="district_id")
        fig, axes = plt.subplots(1, 3, figsize=(8.4, 5.6), constrained_layout=True)
        for ax, e in zip(axes, EFFICACY):
            gdf["u"] = gdf["name"].map({n: by_efficacy[e][n]["u_threshold"] for n in names})
            if gdf["u"].isna().any():
                gdf[gdf["u"].isna()].plot(ax=ax, color=pl.SHADE, edgecolor=pl.NEUTRAL,
                                          linewidth=0.4, hatch="////")
            m = gdf[gdf["u"].notna()]
            if len(m):
                m.plot(column="u", ax=ax, cmap=pl.SEQ, vmin=0.5, vmax=1.0, edgecolor="white",
                       linewidth=0.5)
            ax.set_axis_off()
            ax.set_title(e, fontsize=9)
        sm = plt.cm.ScalarMappable(cmap=pl.SEQ, norm=plt.Normalize(0.5, 1.0))
        fig.colorbar(sm, ax=axes, shrink=0.5, label="use $u^*$ for simulated $R_0$ < 1")
        fig.suptitle("Hatched: $R_0$ stays above 1 even at $u$ = 1. Scenarios under stated "
                     "assumptions, not estimates.", fontsize=8)
        pl.save(fig, ROOT / "figures" / "itn_threshold_map.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--part", type=int, default=0)
    g.add_argument("--of", type=int, default=1)
    sub.add_parser("summarise")
    args = ap.parse_args()
    grid(args.part, args.of) if args.cmd == "grid" else summarise()


if __name__ == "__main__":
    main()
