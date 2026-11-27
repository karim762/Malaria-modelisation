#!/usr/bin/env python3
"""Fetch monthly climate covariates for the 27 Malawi districts, 2005-2023.

Rainfall    CHIRPS v3.0 monthly (0.05 deg), averaged over each district polygon.
Climate     NASA POWER monthly point API at the district coordinates of the case
            file: T2M, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, and the MERRA-2 soil
            wetness fractions GWETTOP and GWETROOT (0-1).
Boundaries  GADM 4.1, level 1 (the 28 districts).

District IDs in the case file are anonymous. Each ID is assigned one-to-one to
a boundary polygon (see match_districts); the mapping is written out for review.

Usage
    python fetch_covariates.py [--out covariates] [--start 2005] [--end 2023]
                               [--skip-chirps]

Outputs (in --out)
    covariates_malawi.csv     one row per district and month
    district_map.csv          district_id -> district name
    districts_malawi.geojson  simplified boundaries (not redistributed)
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Coordinates as given in malawi_malaria_incidence_mte2025_2023-2025.csv
DISTRICTS = {
    1: (35.06, -15.04), 2: (34.95, -15.67), 3: (34.71, -16.16),
    4: (35.21, -15.75), 5: (33.50, -9.96), 6: (34.23, -14.27),
    7: (33.79, -13.57), 8: (33.88, -10.08), 9: (33.38, -12.98),
    11: (33.68, -14.02), 12: (35.57, -14.94), 13: (35.19, -14.36),
    14: (33.06, -13.69), 15: (35.51, -15.94), 16: (34.52, -15.66),
    17: (33.64, -11.77), 18: (34.70, -15.46), 19: (34.04, -11.67),
    20: (34.09, -12.84), 21: (35.14, -16.74), 22: (34.71, -14.82),
    23: (33.92, -13.30), 24: (35.69, -15.67), 25: (33.81, -10.82),
    26: (34.38, -13.74), 27: (35.14, -16.10), 28: (35.43, -15.40),
}

# Malawi bounding box with a margin, lon/lat
BBOX = (32.5, -17.3, 36.1, -9.2)

GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_MWI_1.json"
# CHIRPS v3.0 products, tried in order.
CHC = "https://data.chc.ucsb.edu/products"
CHIRPS_URLS = [
    CHC + "/CHIRPS/v3.0/monthly/africa/tifs/chirps-v3.0.{y}.{m:02d}.tif",
    CHC + "/CHIRPS/v3.0/monthly/global/tifs/chirps-v3.0.{y}.{m:02d}.tif",
]
POWER_API = "https://power.larc.nasa.gov/api/temporal/monthly/point"
POWER_PARAMS = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR",
                "GWETTOP", "GWETROOT"]


def log(msg: str) -> None:
    print(msg, flush=True)


def get(url: str, retries: int = 4, **kw) -> requests.Response:
    for k in range(retries):
        try:
            r = requests.get(url, timeout=120,
                             headers={"User-Agent": "malaria-r0/0.1"}, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if k == retries - 1:
                raise
            log(f"  retry {k + 1} after error: {e}")
            time.sleep(3 * (k + 1))
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------- boundaries


def load_gadm():
    """GADM 4.1 level 1 = the 28 districts of Malawi."""
    import io
    import zipfile

    import geopandas as gpd

    for url in (GADM_URL, GADM_URL + ".zip"):
        try:
            content = get(url).content
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    content = z.read(z.namelist()[0])
            feats = json.loads(content)["features"]
            gdf = gpd.GeoDataFrame.from_features(feats, crs=4326)
            log(f"GADM 4.1 MWI level 1: {len(gdf)} units")
            return gdf[["NAME_1", "geometry"]].rename(columns={"NAME_1": "name"})
        except Exception as e:  # noqa: BLE001
            log(f"  GADM {url} failed: {e}")
    return None


def load_boundaries():
    gdf = load_gadm()
    if gdf is None or not 25 <= len(gdf) <= 40:
        raise RuntimeError("could not load the GADM district boundaries")
    return gdf, "GADM41_1"


def match_districts(gdf, districts=DISTRICTS) -> pd.DataFrame:
    """Map each case-file district ID to one boundary polygon, one-to-one.

    Cost = distance from the point to the polygon (0 if inside) plus a small
    weight on the distance to the polygon centroid, which breaks ties when a
    point sits just inside a neighbouring district.
    """
    import geopandas as gpd
    from scipy.optimize import linear_sum_assignment

    ids = list(districts)
    pts = gpd.GeoSeries(gpd.points_from_xy(*zip(*districts.values())),
                        crs=4326).to_crs(32736)  # UTM 36S, metres
    polys = gdf.geometry.to_crs(32736)
    cents = polys.centroid
    cost = np.array([[polys.iloc[j].distance(p) + 0.1 * cents.iloc[j].distance(p)
                      for j in range(len(polys))] for p in pts])
    rows_, cols = linear_sum_assignment(cost)
    out = []
    for i, j in zip(rows_, cols):
        inside = polys.iloc[j].contains(pts.iloc[i])
        out.append({"district_id": ids[i], "poly_index": gdf.index[j],
                    "name": gdf.iloc[j]["name"],
                    "match": "contains" if inside else
                    f"nearest ({polys.iloc[j].distance(pts.iloc[i]) / 1000:.1f} km)"})
    out = pd.DataFrame(out).sort_values("district_id").reset_index(drop=True)
    unused = sorted(set(gdf["name"]) - set(out["name"]))
    log(f"boundary units without a case-file ID: {unused}")
    return out


# ------------------------------------------------------------------ rainfall


def district_masks(geoms, transform, shape) -> list[np.ndarray]:
    from rasterio.features import geometry_mask

    masks = []
    for g in geoms:
        m = geometry_mask([g], out_shape=shape, transform=transform, invert=True)
        if not m.any():  # very small polygon: fall back to touched cells
            m = geometry_mask([g], out_shape=shape, transform=transform,
                              invert=True, all_touched=True)
        masks.append(m)
    return masks


def zonal_means(arr: np.ndarray, masks: list[np.ndarray], nodata=-9999.0) -> np.ndarray:
    a = np.where(arr <= nodata + 1, np.nan, arr.astype(float))
    return np.array([np.nanmean(a[m]) if m.any() else np.nan for m in masks])


def read_window(path_or_url: str, window=None):
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(path_or_url) as src:
        if window is None:
            window = from_bounds(*BBOX, transform=src.transform)
            window = window.round_offsets().round_lengths()
        arr = src.read(1, window=window)
        transform = src.window_transform(window)
        nodata = src.nodata if src.nodata is not None else -9999.0
    return arr, transform, window, nodata


def chirps_read(url: str, mode: str, cache: Path, window=None):
    """Read the Malawi window of one CHIRPS file.

    mode 'remote' reads only the needed bytes over HTTP (GDAL /vsicurl/);
    mode 'download' fetches the whole file into the cache first.
    """
    if mode == "remote":
        return read_window("/vsicurl/" + url, window)
    name = url.rsplit("/", 1)[1]
    tif = cache / name.removesuffix(".gz")
    if not tif.exists():
        tmp = cache / (name + ".part")
        with open(tmp, "wb") as f:
            f.write(get(url).content)
        if name.endswith(".gz"):
            with gzip.open(tmp, "rb") as src, open(tif, "wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.unlink()
        else:
            tmp.rename(tif)
    return read_window(str(tif), window)


def chirps_source(cache: Path) -> tuple[str, str]:
    """Find the first CHIRPS product and access mode that works."""
    for mode in ("remote", "download"):
        for tpl in CHIRPS_URLS:
            try:
                chirps_read(tpl.format(y=2005, m=1), mode, cache)
                return tpl, mode
            except Exception as e:  # noqa: BLE001
                log(f"  {mode} {tpl.format(y=2005, m=1)} failed: {e}")
    raise RuntimeError("no CHIRPS product reachable")


def fetch_rainfall(gdf, mapping, years, cache: Path) -> pd.DataFrame:
    tpl, mode = chirps_source(cache)
    log(f"CHIRPS source: {tpl} ({mode})")
    geoms = gdf.loc[mapping.poly_index, "geometry"].tolist()
    masks = window = None
    rows = []
    for y in years:
        for m in range(1, 13):
            arr, transform, window, nodata = chirps_read(
                tpl.format(y=y, m=m), mode, cache, window)
            if masks is None:
                masks = district_masks(geoms, transform, arr.shape)
                log("pixels per district: "
                    + ", ".join(f"{d}:{int(k.sum())}"
                                for d, k in zip(mapping.district_id, masks)))
            vals = zonal_means(arr, masks, nodata)
            rows += [{"district_id": d, "year": y, "month": m, "rain_chirps_mm": v}
                     for d, v in zip(mapping.district_id, vals)]
        log(f"  CHIRPS {y} done")
    return pd.DataFrame(rows)


# --------------------------------------------------------------- NASA POWER


POWER_NAMES = {
    "T2M": "t2m_c", "T2M_MAX": "t2m_max_c", "T2M_MIN": "t2m_min_c",
    "RH2M": "rh2m_pct", "PRECTOTCORR": "prec_power_mm_day",
    "GWETTOP": "soilwet_top", "GWETROOT": "soilwet_root",
}


def power_point(lon, lat, params, years) -> dict:
    q = {"parameters": ",".join(params), "community": "AG",
         "longitude": lon, "latitude": lat,
         "start": years[0], "end": years[-1], "format": "JSON"}
    return get(POWER_API, params=q, retries=2).json()["properties"]["parameter"]


def fetch_power(years) -> pd.DataFrame:
    climate = [p for p in POWER_PARAMS if not p.startswith("GWET")]
    soil = [p for p in POWER_PARAMS if p.startswith("GWET")]
    rows = []
    for did, (lon, lat) in DISTRICTS.items():
        data = power_point(lon, lat, climate, years)
        try:  # soil wetness in a separate request so a failure cannot block the rest
            data.update(power_point(lon, lat, soil, years))
        except Exception as e:  # noqa: BLE001
            log(f"  soil wetness unavailable for district {did}: {e}")
        for key in data[climate[0]]:
            y, m = int(key[:4]), int(key[4:])
            if m == 13:  # annual value
                continue
            row = {"district_id": did, "year": y, "month": m}
            for p in POWER_PARAMS:
                v = data.get(p, {}).get(key)
                row[p] = np.nan if v is None or v <= -998 else v
            rows.append(row)
        log(f"  POWER district {did} done")
        time.sleep(0.5)
    return pd.DataFrame(rows).rename(columns=POWER_NAMES)


# ---------------------------------------------------------------------- main


def checks(df: pd.DataFrame) -> None:
    log("\n--- checks ---")
    log(f"rows: {len(df)}  (expected {27 * 12 * df.year.nunique()})")
    log("missing values:\n" + df.isna().sum().to_string())
    clim = df.groupby("month")[["rain_chirps_mm", "t2m_c"]].mean().round(1)
    log("national monthly climatology:\n" + clim.to_string())
    power_mm = df.prec_power_mm_day * df.apply(
        lambda r: pd.Period(f"{int(r.year)}-{int(r.month):02d}").days_in_month, axis=1)
    r = np.corrcoef(df.rain_chirps_mm.fillna(0), power_mm.fillna(0))[0, 1]
    log(f"corr(CHIRPS, POWER precipitation) = {r:.3f}  (expect > 0.8)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="covariates")
    ap.add_argument("--start", type=int, default=2005)
    ap.add_argument("--end", type=int, default=2023)
    ap.add_argument("--skip-chirps", action="store_true",
                    help="reuse rainfall from an existing covariates_malawi.csv")
    args = ap.parse_args()

    out = Path(args.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    years = list(range(args.start, args.end + 1))

    gdf, level = load_boundaries()
    mapping = match_districts(gdf)
    mapping.drop(columns="poly_index").assign(level=level).to_csv(
        out / "district_map.csv", index=False)
    log(mapping.drop(columns="poly_index").to_string(index=False))

    sel = gdf.loc[mapping.poly_index].copy()
    sel["district_id"] = mapping.district_id.values
    sel["geometry"] = sel.geometry.simplify(0.005, preserve_topology=True)
    sel.to_file(out / "districts_malawi.geojson", driver="GeoJSON")

    log("\nNASA POWER")
    power = fetch_power(years)
    if args.skip_chirps:
        prev = pd.read_csv(out / "covariates_malawi.csv")
        rain = prev[["district_id", "year", "month", "rain_chirps_mm"]]
        log("\nCHIRPS: reused from existing file")
    else:
        log("\nCHIRPS")
        rain = fetch_rainfall(gdf, mapping, years, cache)

    df = rain.merge(power, on=["district_id", "year", "month"], how="outer")
    df = df.merge(mapping[["district_id", "name"]], on="district_id")
    df = df.sort_values(["district_id", "year", "month"])
    df.to_csv(out / "covariates_malawi.csv", index=False)
    checks(df)
    log(f"\nwritten: {out / 'covariates_malawi.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
