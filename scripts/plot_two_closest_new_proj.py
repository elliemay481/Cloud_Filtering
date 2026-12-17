import os
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from cloud_filtering.analysis.MTG_utils import (
    parse_sensing_start, get_mtg_lonlat_bounds
)

# --- config -------------------------------------------------------------------

TARGET_DATE   = datetime(2025, 6, 5)
AWS_CHANNEL   = 34
STEP          = 300   # scans per chunk
MTG_SUBSAMPLE = 2     # subsample MTG to keep pcolormesh fast

DATA_PATH    = "../../../DataStorage"
FIGURES_PATH = "../figures/retrievals_on_obs/MTG_comparison/two_closest"


# --- MTG helpers ----------------------------------------------------------------

def get_two_closest_MTG(dt, mtg_times_arr, mtg_files, max_delta_minutes=30):
    """
    Return the two closest MTG files to dt, as ((file, time), (file, time)).
    Either entry may be (None, None) if fewer than 2 are within the time limit.
    """
    deltas     = np.array([(t - dt).total_seconds() for t in mtg_times_arr])
    sorted_idx = np.argsort(np.abs(deltas))

    results = []
    for idx in sorted_idx[:2]:
        if abs(deltas[idx]) <= max_delta_minutes * 60:
            results.append((mtg_files[mtg_times_arr[idx]], mtg_times_arr[idx]))

    while len(results) < 2:
        results.append((None, None))

    return results[0], results[1]


# --- MTG reprojection (same as earlier scripts) ---------------------------------

def project_scan_angles_to_coords(ds_MTG, x, y):
    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    h_sat   = proj_attrs["perspective_point_height"]
    r_eq    = proj_attrs["semi_major_axis"]
    r_pol   = proj_attrs["semi_minor_axis"]
    H       = h_sat + r_eq
    theta_0 = proj_attrs["longitude_of_projection_origin"]

    a = ((np.sin(x))**2 +
         (np.cos(x))**2 * ((np.cos(y))**2 + ((r_eq**2 / r_pol**2) * (np.sin(y))**2)))
    b = -2 * H * np.cos(x) * np.cos(y)
    c = H**2 - r_eq**2

    discriminant = b**2 - 4*a*c
    r_s = np.where(discriminant >= 0,
                   (-b - np.sqrt(np.maximum(discriminant, 0))) / (2*a),
                   np.nan)

    s_x = r_s * np.cos(x) * np.cos(y)
    s_y = -r_s * np.sin(x)
    s_z = r_s * np.cos(x) * np.sin(y)

    lat = np.arctan(((r_eq**2) / (r_pol**2)) *
                    (s_z / np.sqrt(np.square(H - s_x) + s_y**2)))
    lon = theta_0 - np.rad2deg(np.arctan(s_y / (H - s_x)))

    return np.rad2deg(lat), lon


def mtg_latlon_phase(ds_MTG):
    """
    Reproject MTG x/y scan angles to lat/lon using the manual ellipsoid
    intersection. Returns lons, lats, phase as 2D arrays (subsampled).
    """
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)
    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase  = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    height = ds_MTG["retrieved_cloud_top_height"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]

    phase = phase.astype(float)

    # mask liquid (phase 1) below 3000 m (as in the earlier scripts)
    phase = np.where((phase == 1) & (height < 3000), np.nan, phase)

    # mask invalid phases
    phase = np.where(np.isin(phase, [1, 2, 3]), phase, np.nan)

    # mask phase where coordinates are invalid (off-disk pixels)
    phase[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan

    # pcolormesh requires finite coordinate arrays -- fill with 0 where invalid
    lons = np.where(np.isfinite(lons), lons, 0.0)
    lats = np.where(np.isfinite(lats), lats, 0.0)

    return lons, lats, phase


# --- plotting -------------------------------------------------------------------

def style_ax(ax, extent):
    ax.set_extent(extent)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, zorder=3)
    ax.add_feature(cfeature.LAND,      facecolor="lightgray", alpha=0.8, zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="white",     zorder=0)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="gray",
                      alpha=0.5, linestyle="--")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 10}


def plot_mtg_panel(ax, ds_MTG, extent, title):
    style_ax(ax, extent)
    mtg_lons, mtg_lats, mtg_phase = mtg_latlon_phase(ds_MTG)
    phase_cmap = ListedColormap(["#DDCC77", "#332288", "#CC6677"])
    phase_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], ncolors=3)
    ax.pcolormesh(mtg_lons, mtg_lats,
                  np.ma.masked_invalid(mtg_phase),
                  transform=ccrs.PlateCarree(),
                  cmap=phase_cmap, norm=phase_norm,
                  shading='nearest',
                  rasterized=True)
    ax.legend(handles=[
        Patch(facecolor="#DDCC77", label="Liquid"),
        Patch(facecolor="#332288", label="Ice"),
        Patch(facecolor="#CC6677", label="Two-layer"),
    ], loc="lower left", fontsize=8, framealpha=0.7)
    ax.set_title(title, fontsize=12)


def plot_panel(cs_ds, mtg1, mtg2, i, start_dt, end_dt, save_path):
    (mtg_file1, mtg_t1), (mtg_file2, mtg_t2) = mtg1, mtg2

    lons = cs_ds.longitude[i:i+STEP].values
    lats = cs_ds.latitude[i:i+STEP].values
    sig  = cs_ds[f"Ta_CloudSignal_AWS{AWS_CHANNEL}_mean"][i:i+STEP].values

    lon_min, lon_max = np.nanmin(lons), np.nanmax(lons)
    lat_min, lat_max = np.nanmin(lats), np.nanmax(lats)
    extent = [lon_min - 0.5, lon_max + 0.5, lat_min - 0.5, lat_max + 0.5]

    fig, axes = plt.subplots(1, 3, figsize=(21, 7),
                             subplot_kw={"projection": ccrs.PlateCarree()})

    # panel 1 -- AWS raw signal
    ax = axes[0]
    style_ax(ax, extent)
    pcm = ax.pcolormesh(lons, lats, np.ma.masked_invalid(sig),
                        transform=ccrs.PlateCarree(),
                        cmap="RdYlBu_r", vmin=-2, vmax=6)
    plt.colorbar(pcm, ax=ax, orientation="horizontal", pad=0.05,
                 label="Cloud signal (K)")
    ax.set_title(f"AWS{AWS_CHANNEL} cloud signal\n"
                 f"{start_dt.strftime('%H:%M:%S')} - {end_dt.strftime('%H:%M:%S')} UTC",
                 fontsize=12)

    # panel 2 -- closest MTG
    if mtg_file1 is not None:
        ds_MTG1 = xr.open_dataset(mtg_file1)
        plot_mtg_panel(axes[1], ds_MTG1, extent,
                       f"MTG cloud phase\n{mtg_t1.strftime('%H:%M:%S')} UTC")
        ds_MTG1.close()
    else:
        axes[1].set_visible(False)

    # panel 3 -- second closest MTG
    if mtg_file2 is not None:
        ds_MTG2 = xr.open_dataset(mtg_file2)
        plot_mtg_panel(axes[2], ds_MTG2, extent,
                       f"MTG cloud phase\n{mtg_t2.strftime('%H:%M:%S')} UTC")
        ds_MTG2.close()
    else:
        axes[2].set_visible(False)

    fig.suptitle(f"Scans {i}-{i+STEP}", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- build MTG index ------------------------------------------------------------

mtg_files  = {}
mtg_bounds = {}

for nc_file in glob.glob(f"{DATA_PATH}/MTG/**/*.nc", recursive=True):
    t = parse_sensing_start(os.path.dirname(nc_file))
    if t is None:
        continue
    mtg_files[t]  = nc_file
    bounds = get_mtg_lonlat_bounds(nc_file)
    if bounds:
        mtg_bounds[t] = bounds
    print(f"Indexed MTG: {t}")

mtg_times_arr = np.array(sorted(mtg_files.keys()))

# --- main loop ------------------------------------------------------------------

os.makedirs(FIGURES_PATH, exist_ok=True)

retrieval_files = sorted(glob.glob(f"{DATA_PATH}/AWS/l2_cloud_signal/l2_cloud_signal_*.nc"))
retrieval_files = [
    f for f in retrieval_files
    if datetime.strptime(f[-32:-24], "%Y%m%d").date() == TARGET_DATE.date()
]

if not retrieval_files:
    print(f"No retrieval files found for {TARGET_DATE.date()}")

for retrieval_filename in retrieval_files[6:]:
    print(f"\n{'='*60}\nProcessing: {retrieval_filename}")
    cs_ds = xr.open_dataset(retrieval_filename)
    scans = cs_ds.scan.values

    for i in range(0, len(scans), STEP):
        if i == 0:
            continue
        chunk  = scans[i:i+STEP]
        mid_dt = pd.Timestamp(chunk[len(chunk)//2]).floor("s").to_pydatetime()

        mtg1, mtg2 = get_two_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
        if mtg1[0] is None:
            print(f"  Chunk {i}: no MTG within 30 min, skipping")
            continue

        chunk_lons = cs_ds.longitude[i:i+STEP].values
        chunk_lats = cs_ds.latitude[i:i+STEP].values
        lon_min, lon_max = np.nanmin(chunk_lons), np.nanmax(chunk_lons)
        lat_min, lat_max = np.nanmin(chunk_lats), np.nanmax(chunk_lats)

        b = mtg_bounds.get(mtg1[1])
        if b and (lon_max < b[0] or lon_min > b[1] or lat_max < b[2] or lat_min > b[3]):
            print(f"  Chunk {i}: outside MTG coverage, skipping")
            continue

        start_dt     = pd.Timestamp(scans[i]).floor("s").to_pydatetime()
        end_dt       = pd.Timestamp(scans[min(i+STEP-1, len(scans)-1)]).floor("s").to_pydatetime()
        datetime_str = retrieval_filename[-32:-3]
        save_path    = f"{FIGURES_PATH}/two_closest_{datetime_str}_{i}_{i+STEP}.png"

        plot_panel(cs_ds, mtg1, mtg2, i, start_dt, end_dt, save_path)
        print(f"  Saved: {save_path}")

    cs_ds.close()