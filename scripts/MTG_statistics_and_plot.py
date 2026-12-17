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
    parse_sensing_start, get_closest_MTG, get_mtg_lonlat_bounds
)

# ── config ────────────────────────────────────────────────────────────────────

TARGET_DATE     = datetime(2025, 6, 5)
AWS_CHANNEL     = 34
STEP            = 300
MTG_SUBSAMPLE   = 1
BIN_SIZE        = 0.2
CLOUD_THRESHOLD = 1.0

DATA_PATH    = "../../../DataStorage"
FIGURES_PATH = "../figures/retrievals_on_obs/MTG_comparison/statistics"


# ── MTG reprojection ──────────────────────────────────────────────────────────

def project_scan_angles_to_coords(ds_MTG, x, y):
    """
    Convert MTG scan angles (radians) to lat/lon (degrees) using the
    standard geostationary projection equations.
    """
    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    h_sat = proj_attrs["perspective_point_height"]
    r_eq  = proj_attrs["semi_major_axis"]
    r_pol = proj_attrs["semi_minor_axis"]
    H     = h_sat + r_eq
    theta_0 = proj_attrs["longitude_of_projection_origin"]

    a = (np.sin(x))**2 + (np.cos(x))**2 * ((np.cos(y))**2 + ((r_eq**2 / r_pol**2) * (np.sin(y))**2))
    b = -2 * H * np.cos(x) * np.cos(y)
    c = H**2 - r_eq**2

    discriminant = b**2 - 4*a*c
    r_s = np.where(discriminant >= 0,
                   (-b - np.sqrt(np.maximum(discriminant, 0))) / (2*a),
                   np.nan)

    s_x = r_s * np.cos(x) * np.cos(y)
    s_y = -r_s * np.sin(x)
    s_z = r_s * np.cos(x) * np.sin(y)

    lat = np.arctan(((r_eq**2) / (r_pol**2)) * (s_z / np.sqrt(np.square(H - s_x) + s_y**2)))
    lon = theta_0 - np.rad2deg(np.arctan(s_y / (H - s_x)))

    return np.rad2deg(lat), lon


def mtg_latlon_phase(ds_MTG):
    """
    Reproject full MTG cloud phase to lat/lon.
    Returns lons, lats, phase as 2D arrays (subsampled).
    Off-disk pixels are NaN in phase; lons/lats filled with 0 for pcolormesh.
    """
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)

    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    phase = np.where(np.isin(phase, [1, 2, 3]), phase.astype(float), np.nan)
    phase[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan

    lons = np.where(np.isfinite(lons), lons, 0.0)
    lats = np.where(np.isfinite(lats), lats, 0.0)

    return lons, lats, phase


def mtg_to_latlon(ds_MTG, lon_min, lon_max, lat_min, lat_max, aws_coverage):
    """
    Get lat/lon positions of MTG ice/two-layer pixels, masked to bins
    where AWS has valid data.
    """
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)

    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]

    # find ice/two-layer pixels
    ice_mask = np.isin(phase, [2, 3]) & np.isfinite(lons) & np.isfinite(lats)
    all_lons = lons[ice_mask]
    all_lats = lats[ice_mask]

    # filter to swath bounding box
    in_swath = (
        (all_lons >= lon_min) & (all_lons <= lon_max) &
        (all_lats >= lat_min) & (all_lats <= lat_max)
    )
    lons_s = all_lons[in_swath]
    lats_s = all_lats[in_swath]

    # filter to bins where AWS has good data
    lon_edges = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
    lat_edges = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)
    lon_idx   = np.digitize(lons_s, lon_edges) - 1
    lat_idx   = np.digitize(lats_s, lat_edges) - 1

    shape     = aws_coverage.shape
    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    covered = np.zeros(len(lons_s), dtype=bool)
    covered[in_bounds] = aws_coverage[lat_idx[in_bounds], lon_idx[in_bounds]]

    return lons_s[covered], lats_s[covered]


# ── AWS helpers ───────────────────────────────────────────────────────────────

def get_aws_coverage_grid(cs_ds, i, lon_edges, lat_edges):
    """
    Returns a 2D boolean grid (lat x lon): True where at least one
    valid, non-bad AWS pixel falls in that bin.
    """
    lons = cs_ds.longitude[i:i+STEP].values.ravel()
    lats = cs_ds.latitude[i:i+STEP].values.ravel()
    bad  = cs_ds.flag_bad_data[i:i+STEP].values.ravel() != 0

    good    = np.isfinite(lons) & np.isfinite(lats) & ~bad
    lon_idx = np.digitize(lons[good], lon_edges) - 1
    lat_idx = np.digitize(lats[good], lat_edges) - 1

    shape     = (len(lat_edges)-1, len(lon_edges)-1)
    grid      = np.zeros(shape, dtype=bool)
    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    grid[lat_idx[in_bounds], lon_idx[in_bounds]] = True
    return grid


def bin_aws(cs_ds, i, lon_edges, lat_edges):
    """
    Returns a 2D grid (lat x lon): 1 where any good AWS pixel has
    cloud signal > threshold, 0 where good pixels exist but no cloud,
    NaN where no good pixels.
    """
    lons = cs_ds.longitude[i:i+STEP].values.ravel()
    lats = cs_ds.latitude[i:i+STEP].values.ravel()
    sig  = cs_ds[f"Ta_CloudSignal_AWS{AWS_CHANNEL}_mean"][i:i+STEP].values.ravel()
    bad  = cs_ds.flag_bad_data[i:i+STEP].values.ravel() != 0

    good = np.isfinite(lons) & np.isfinite(lats) & np.isfinite(sig) & ~bad
    lons, lats, sig = lons[good], lats[good], sig[good]

    cloud_flag = (sig > CLOUD_THRESHOLD).astype(float)
    lon_idx    = np.digitize(lons, lon_edges) - 1
    lat_idx    = np.digitize(lats, lat_edges) - 1

    shape = (len(lat_edges)-1, len(lon_edges)-1)
    grid  = np.full(shape, np.nan)

    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    for k in np.where(in_bounds)[0]:
        li, loi = lat_idx[k], lon_idx[k]
        grid[li, loi] = max(0.0 if np.isnan(grid[li, loi]) else grid[li, loi],
                            cloud_flag[k])
    return grid


def bin_mtg(mtg_lons, mtg_lats, lon_edges, lat_edges):
    """
    Returns a 2D grid (lat x lon): 1 where any MTG ice/two-layer pixel
    falls in that bin, 0 otherwise.
    """
    lon_idx = np.digitize(mtg_lons, lon_edges) - 1
    lat_idx = np.digitize(mtg_lats, lat_edges) - 1

    shape = (len(lat_edges)-1, len(lon_edges)-1)
    grid  = np.zeros(shape, dtype=float)

    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    grid[lat_idx[in_bounds], lon_idx[in_bounds]] = 1.0
    return grid


# ── plotting ──────────────────────────────────────────────────────────────────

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


def plot_panel(cs_ds, ds_MTG, i, start_dt, end_dt, mtg_t, save_path):

    lons = cs_ds.longitude[i:i+STEP].values
    lats = cs_ds.latitude[i:i+STEP].values
    sig  = cs_ds[f"Ta_CloudSignal_AWS{AWS_CHANNEL}_mean"][i:i+STEP].values

    lon_min, lon_max = np.nanmin(lons), np.nanmax(lons)
    lat_min, lat_max = np.nanmin(lats), np.nanmax(lats)
    extent = [lon_min - 0.5, lon_max + 0.5, lat_min - 0.5, lat_max + 0.5]

    lon_edges    = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
    lat_edges    = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)
    aws_coverage = get_aws_coverage_grid(cs_ds, i, lon_edges, lat_edges)
    mtg_lons, mtg_lats = mtg_to_latlon(
        ds_MTG, lon_min, lon_max, lat_min, lat_max, aws_coverage
    )

    aws_bin = bin_aws(cs_ds, i, lon_edges, lat_edges)
    mtg_bin = bin_mtg(mtg_lons, mtg_lats, lon_edges, lat_edges)

    lon_centres = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
    lon_grid, lat_grid = np.meshgrid(lon_centres, lat_centres)

    both_valid = np.isfinite(aws_bin)
    both_yes   = both_valid & (aws_bin == 1) & (mtg_bin == 1)
    aws_only   = both_valid & (aws_bin == 1) & (mtg_bin == 0)
    mtg_only   = both_valid & (aws_bin == 0) & (mtg_bin == 1)

    phase_cmap = ListedColormap(["#DDCC77", "#332288", "#CC6677"])
    phase_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], ncolors=3)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7),
                                subplot_kw={"projection": ccrs.PlateCarree()})

    # panel 1 — AWS raw signal
    ax = axes[0]
    style_ax(ax, extent)
    pcm = ax.pcolormesh(lons, lats, np.ma.masked_invalid(sig),
                        transform=ccrs.PlateCarree(),
                        cmap="RdYlBu_r", vmin=-2, vmax=6)
    plt.colorbar(pcm, ax=ax, orientation="horizontal", pad=0.05, label="Cloud signal (K)")
    ax.set_title(f"AWS{AWS_CHANNEL} cloud signal\n"
                 f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')} UTC",
                 fontsize=12)

    # panel 2 — MTG cloud phase in lat/lon
    ax = axes[1]
    style_ax(ax, extent)
    mtg_plot_lons, mtg_plot_lats, mtg_plot_phase = mtg_latlon_phase(ds_MTG)
    ax.pcolormesh(mtg_plot_lons, mtg_plot_lats, np.ma.masked_invalid(mtg_plot_phase),
                  transform=ccrs.PlateCarree(),
                  cmap=phase_cmap, norm=phase_norm,
                  shading='nearest', rasterized=True)
    ax.legend(handles=[
        Patch(facecolor="#DDCC77", label="Liquid"),
        Patch(facecolor="#332288", label="Ice"),
        Patch(facecolor="#CC6677", label="Two-layer"),
    ], loc="lower left", fontsize=8, framealpha=0.7)
    ax.set_title(f"MTG cloud phase\n{mtg_t.strftime('%H:%M:%S')} UTC", fontsize=12)

    # panel 3 — comparison grid
    ax = axes[2]
    style_ax(ax, extent)

    # build a colour grid: 0=no cloud either, 1=both, 2=AWS only, 3=MTG only
    comparison = np.full(aws_bin.shape, np.nan)
    comparison[both_valid & (aws_bin == 0) & (mtg_bin == 0)] = 0
    comparison[both_yes]  = 1
    comparison[aws_only]  = 2
    comparison[mtg_only]  = 3

    comp_cmap = ListedColormap(["lightgray", "#44AA99", "#CC3311", "#555555"])
    comp_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], ncolors=4)
    ax.pcolormesh(lon_grid, lat_grid, np.ma.masked_invalid(comparison),
                  transform=ccrs.PlateCarree(),
                  cmap=comp_cmap, norm=comp_norm,
                  shading='nearest')
    ax.legend(handles=[
        Patch(facecolor="lightgray",  label="No cloud"),
        Patch(facecolor="#44AA99",    label="Both"),
        Patch(facecolor="#CC3311",    label="AWS only"),
        Patch(facecolor="#555555",    label="MTG only"),
    ], loc="lower left", fontsize=8, framealpha=0.7)
    ax.set_title("AWS vs MTG cloud", fontsize=12)

    fig.suptitle(f"Scans {i}–{i+STEP}", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── build MTG index ───────────────────────────────────────────────────────────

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

# ── main loop ─────────────────────────────────────────────────────────────────

os.makedirs(FIGURES_PATH, exist_ok=True)

retrieval_files = sorted(glob.glob(f"{DATA_PATH}/AWS/l2_cloud_signal/l2_cloud_signal_*.nc"))
retrieval_files = [
    f for f in retrieval_files
    if datetime.strptime(f[-32:-24], "%Y%m%d").date() == TARGET_DATE.date()
]

if not retrieval_files:
    print(f"No retrieval files found for {TARGET_DATE.date()}")

for retrieval_filename in retrieval_files[:1]:
    print(f"\n{'='*60}\nProcessing: {retrieval_filename}")
    cs_ds = xr.open_dataset(retrieval_filename)
    scans = cs_ds.scan.values

    for i in range(0, len(scans), STEP):
        if i == 0:
            continue
        chunk  = scans[i:i+STEP]
        mid_dt = pd.Timestamp(chunk[len(chunk)//2]).floor("s").to_pydatetime()

        mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
        if mtg_file is None:
            print(f"  Chunk {i}: no MTG within 30 min, skipping")
            continue

        chunk_lons = cs_ds.longitude[i:i+STEP].values
        chunk_lats = cs_ds.latitude[i:i+STEP].values
        lon_min, lon_max = np.nanmin(chunk_lons), np.nanmax(chunk_lons)
        lat_min, lat_max = np.nanmin(chunk_lats), np.nanmax(chunk_lats)

        b = mtg_bounds.get(mtg_t)
        if b and (lon_max < b[0] or lon_min > b[1] or lat_max < b[2] or lat_min > b[3]):
            print(f"  Chunk {i}: outside MTG coverage, skipping")
            continue

        ds_MTG = xr.open_dataset(mtg_file)

        start_dt     = pd.Timestamp(scans[i]).floor("s").to_pydatetime()
        end_dt       = pd.Timestamp(scans[min(i+STEP-1, len(scans)-1)]).floor("s").to_pydatetime()
        datetime_str = retrieval_filename[-32:-3]
        save_path    = f"{FIGURES_PATH}/stats_{datetime_str}_{i}_{i+STEP}.png"

        plot_panel(cs_ds, ds_MTG, i, start_dt, end_dt, mtg_t, save_path)
        print(f"  Saved: {save_path}")

        ds_MTG.close()

    cs_ds.close()