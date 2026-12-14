"""Data access for the Zenodo record 'Sentinel-1 Derived Snow Depths and SnowEx Lidar Netcdfs'
(https://zenodo.org/records/10913396).

Variables used (names from the record description): s1 (VV, VH, incidence angle), ims (4 = snow,
2 = none), fcf (forest cover %), lidar-sd (label, m), lidar-dem, aspect (deg), wet_snow (optional).

Verified against Cameron_2021-03-19.nc and Frasier_2021-03-19.nc: dims (time, band[VV,VH,inc], y, x),
90 m grid, `lidar-sd` is ONE static map (date in attrs['lidar-flight-time']), no `aspect` variable
(computed here from `lidar-dem`), `fcf` already in 0-1, `inc` in radians. Labels therefore exist only
for the S1 acquisitions within `lidar_window_hours` of the lidar flight.

Modalities: sar | optical | ancillary. The dataset has NO Sentinel-2 imagery, so `optical` is a
PROXY (IMS snow-cover mask). WARNING: IMS is constant ('snow') on the lidar date in both verified files,
so the proxy carries no information there; a real optical source (Sentinel-2 from CDSE) is needed.
"""
import numpy as np

GROUPS = {
    "sar": ["vv_db", "vh_db", "inc_angle", "cross_ratio"],
    "optical": ["ims_snow"],
    "ancillary": ["dem", "sin_aspect", "cos_aspect", "fcf", "sin_doy", "cos_doy"],
}
COLUMNS = [c for g in GROUPS.values() for c in g]


def group_slices(groups=None):
    groups = groups or GROUPS
    out, i = {}, 0
    for g, cols in groups.items():
        out[g] = slice(i, i + len(cols))
        i += len(cols)
    return out


def _features(vv, vh, inc, ims, dem, aspect_deg, fcf_frac, doy):
    cols = [vv, vh, inc, vh - vv, (ims == 4).astype(np.float32), dem,
            np.sin(np.deg2rad(aspect_deg)), np.cos(np.deg2rad(aspect_deg)), fcf_frac,
            np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)]
    return np.stack(cols, axis=-1).astype(np.float32)


def make_synthetic(n_sites, n_per_site, seed):
    """Toy data with the same columns as the real loader (for smoke tests only)."""
    rng = np.random.default_rng(seed)
    Xs, ys, sites = [], [], []
    for s in range(n_sites):
        n = n_per_site
        dem = rng.uniform(1500, 3000, n)
        fcf = rng.uniform(0, 100, n)
        t = rng.uniform(0, 1, n)                       # fraction of winter elapsed
        doy = (305 + 180 * t) % 365
        depth = np.clip(1.2 * (dem - 1200) / 1800 * np.sin(np.pi * t) * (1 - 0.004 * fcf)
                        + 0.15 * rng.standard_normal(n), 0, None)
        vv = -12 + rng.normal(0, 1, n)
        vh = vv - 6 + 1.5 * depth / (1 + depth) + rng.normal(0, 0.8, n)   # weak SAR signal
        inc = rng.uniform(30, 45, n)
        ims = np.where(rng.random(n) < 0.05, 2 + 2 * (depth <= 0.05), 2 + 2 * (depth > 0.05))
        Xs.append(_features(vv, vh, inc, ims, dem, rng.uniform(0, 360, n), fcf / 100.0, doy))
        ys.append(depth.astype(np.float32))
        sites.append(np.full(n, s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(sites)


def inspect_netcdf(path):
    import xarray as xr
    ds = xr.open_dataset(path)
    print(ds)
    for v in ["s1", "ims", "fcf", "lidar-sd", "lidar-dem", "aspect", "wet_snow"]:
        print(f"{v:10s}", dict(ds[v].sizes) if v in ds else "MISSING")


def aspect_from_dem(dem, y, spacing_m):
    """Downslope compass bearing (deg, 0 = north) from a DEM on a regular grid. NaN where DEM has gaps."""
    d_row, d_col = np.gradient(dem, spacing_m)           # per metre, along rows / columns
    north_up = float(y[0]) > float(y[-1])                # rows run north -> south
    g_north = -d_row if north_up else d_row
    return (np.degrees(np.arctan2(-d_col, -g_north)) % 360.0).astype(np.float32)


def load_netcdf(path, dims, max_samples, seed, lidar_date=None, drop_wet=False, window_hours=24):
    """One site NetCDF -> (X [N,F], y [N], ref [N]) using S1 acquisitions within `window_hours` of the
    lidar flight. `ref` is the file's own retrieved `snow_depth` (a reference, NOT a model input)."""
    import xarray as xr
    ds = xr.open_dataset(path)
    T, B, Y, X = dims["time"], dims["band"], dims["y"], dims["x"]
    s1 = ds["s1"].transpose(T, B, Y, X)
    nt, ny, nx = s1.sizes[T], s1.sizes[Y], s1.sizes[X]
    shape = (nt, ny, nx)
    vv, vh, inc = (s1.sel({B: b}).values for b in ("VV", "VH", "inc")) if B in ds.coords else \
        (s1.isel({B: i}).values for i in range(3))

    def static(name):
        return np.broadcast_to(ds[name].transpose(Y, X).values, shape)

    def maybe_time(name):
        da = ds[name]
        return da.transpose(T, Y, X).values if T in da.dims else static(name)

    sd = ds["lidar-sd"]
    if T in sd.dims:
        label = sd.transpose(T, Y, X).values
    else:
        date = lidar_date or ds.attrs.get("lidar-flight-time")
        if date is None:
            raise ValueError(f"{path}: 'lidar-sd' is static and no lidar date found; set data.lidar_dates")
        dt_h = np.abs(ds[T].values - np.datetime64(date)).astype("timedelta64[h]").astype(float)
        keep = dt_h <= max(window_hours, dt_h.min())    # always keep at least the nearest acquisition
        label = np.full(shape, np.nan, dtype=np.float32)
        label[keep] = sd.transpose(Y, X).values
    dem = ds["lidar-dem"].transpose(Y, X).values
    aspect = (ds["aspect"].transpose(Y, X).values if "aspect" in ds
              else aspect_from_dem(dem, ds[Y].values, float(ds.attrs.get("resolution", 90))))
    fcf = ds["fcf"].transpose(Y, X).values
    fcf = fcf / 100.0 if np.nanmax(fcf) > 1.5 else fcf
    doy = np.broadcast_to(ds[T].dt.dayofyear.values[:, None, None], shape)
    feats = _features(vv, vh, inc, maybe_time("ims"), np.broadcast_to(dem, shape),
                      np.broadcast_to(aspect, shape), np.broadcast_to(fcf, shape), doy)
    ok = np.isfinite(feats).all(-1) & np.isfinite(label) & (label >= 0)
    if drop_wet and "wet_snow" in ds:
        ok &= maybe_time("wet_snow") == 0
    ref = maybe_time("snow_depth").astype(np.float32) if "snow_depth" in ds else np.full(shape, np.nan, np.float32)
    idx = np.flatnonzero(ok.ravel())
    if len(idx) > max_samples:
        idx = np.random.default_rng(seed).choice(idx, max_samples, replace=False)
    return (feats.reshape(-1, feats.shape[-1])[idx], label.ravel()[idx].astype(np.float32), ref.ravel()[idx])


def load_alps(path):
    """Dunmire et al. (RSE 2024) Alps in-situ table -> X, y (in-situ depth, m), ref, fold, site, groups.

    Feature set follows the paper's 12 model features: scaled cross-ratio and VV (orbit/year-scaled),
    local incidence angle, snow-cover products, cumulative snow cover, day of snow year, forest cover,
    snow class (one-hot), elevation, slope, aspect, TPI. `sd_hans` (the change-detection retrieval) is a
    reference only; the paper notes its parameters were calibrated on these same sites.
    Evidence groups: sar | optical (snow-cover products) | terrain | land | season.
    """
    import pandas as pd
    df = pd.read_pickle(path)
    df = df.dropna(subset=["sd_insitu", "ims"]).reset_index(drop=True)
    asp = np.deg2rad(df["aspect"].to_numpy(dtype=np.float64))
    sc_vals = sorted(df.snowclass.unique())
    cols = {
        "sar": [("cross_ratio_scaled_db", df.cr_scaled), ("vv_scaled_db", df.vv_scaled),
                ("local_inc_angle", df.lia), ("ascending_desc", df.ad)],
        "optical": [("ims", df.ims), ("sc_cum", df.sc_cum), ("sc_per", df.sc_per), ("sc_percum", df.sc_percum)],
        "terrain": [("elevation", df.elevation), ("slope", df.slope), ("sin_aspect", np.sin(asp)),
                    ("cos_aspect", np.cos(asp)), ("tpi", df.tpi)],
        "land": [("fcf", df.fcf)] + [(f"snowclass_{int(v)}", (df.snowclass == v).astype(np.float32)) for v in sc_vals],
        "season": [("day_of_season", df.DayOfSeason)],
    }
    groups = {g: [n for n, _ in c] for g, c in cols.items()}
    X = np.stack([np.asarray(a, dtype=np.float32) for c in cols.values() for _, a in c], axis=1)
    ok = np.isfinite(X).all(1)
    meta = {"site": df.site.to_numpy(int)[ok], "lat": df.lat.to_numpy(float)[ok], "lon": df.lon.to_numpy(float)[ok],
            "date": pd.to_datetime(df.time).dt.strftime("%Y-%m-%d").to_numpy()[ok],
            "orbit": pd.to_numeric(df.orbit, errors="coerce").fillna(-1).astype(int).to_numpy()[ok]}
    return (X[ok], df.sd_insitu.to_numpy(np.float32)[ok], df.sd_hans.to_numpy(np.float32)[ok],
            df.fold.to_numpy(int)[ok], df.site.to_numpy(int)[ok], groups, meta)


def load_cpu_eval_cache(path):
    """Load the committed CPU evaluation slice. Arrays match get_data() for config/cpu.yaml."""
    z = np.load(path, allow_pickle=False)
    groups = {}
    for g, cols in zip(z["group_names"].tolist(), z["group_columns"].tolist()):
        groups[str(g)] = str(cols).split(",")
    meta = {
        "site": z["meta_site"],
        "lat": z["meta_lat"],
        "lon": z["meta_lon"],
        "date": z["meta_date"],
        "orbit": z["meta_orbit"],
    }
    return {
        "Xtr": z["Xtr"], "ytr": z["ytr"],
        "Xva": z["Xva"], "yva": z["yva"],
        "Xte": z["Xte"], "yte": z["yte"], "rte": z["rte"],
        "groups": groups, "meta_te": meta,
        "dataset_sha256": str(z["dataset_sha256"]),
    }
