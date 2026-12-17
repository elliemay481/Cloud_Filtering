import os
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb

from cloud_filtering.analysis.MTG_utils import (
    parse_sensing_start, get_closest_MTG, get_mtg_lonlat_bounds
)

plt.style.use('../plotstyling.mplstyle')

# ── config ────────────────────────────────────────────────────────────────────

TARGET_DATE   = datetime(2025, 6, 5)
STEP          = 800
MTG_SUBSAMPLE = 1
BIN_SIZE      = 0.2
THRESHOLD     = 1.0   # K

DATA_PATH    = "../../../DataStorage"
FIGURES_PATH = "../figures/retrievals_on_obs/MTG_comparison/cloud_types/low_cloud/"

CHANNEL_PAIRS = [(44, 33), (43, 34), (42, 35), (41, 36)]

# Low cloud top = AWS44 signal, NOT AWS41/42/43
# Medium = 4X signal, not 3X in same pair
# Thick  = both 4X and 3X in same pair
# We want: low cloud top AND (medium OR thick)

COLORS = {
    "low_medium": "#648fff",
    "low_thick":  "#dc267f",
}


# ── MTG reprojection ──────────────────────────────────────────────────────────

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


# ── per-observation masks ─────────────────────────────────────────────────────

def compute_obs_masks(retrieval_ds, i):
    lons = retrieval_ds.longitude[i:i+STEP].values.ravel()
    lats = retrieval_ds.latitude[i:i+STEP].values.ravel()
    bad  = retrieval_ds.flag_bad_data[i:i+STEP].values.ravel() != 0
    good = np.isfinite(lons) & np.isfinite(lats) & ~bad

    # load all channels
    all_chs = {41, 42, 43, 44, 33, 34, 35, 36}
    channel_cloud = {}
    for ch in all_chs:
        sig = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][i:i+STEP].values.ravel()
        channel_cloud[ch] = good & np.isfinite(sig) & (sig > THRESHOLD)

    # height: low cloud top = AWS44, NOT AWS41/42/43
    low_top = (
        channel_cloud[44] &
        ~channel_cloud[43] &
        ~channel_cloud[42] &
        ~channel_cloud[41]
    )

    # thickness across pairs (OR logic)
    thick  = np.zeros(len(lons), dtype=bool)
    medium = np.zeros(len(lons), dtype=bool)

    for ch_4x, ch_3x in CHANNEL_PAIRS:
        thick  |= channel_cloud[ch_4x] & channel_cloud[ch_3x]
        medium |= channel_cloud[ch_4x] & ~channel_cloud[ch_3x]

    medium &= ~thick   # priority: thick > medium

    # final masks: low top AND thickness category
    low_medium = low_top & medium & good
    low_thick  = low_top & thick  & good

    return lons, lats, good, low_medium, low_thick


# ── plotting ──────────────────────────────────────────────────────────────────

def style_ax(ax, extent, left_labels=True, bottom_labels=True):
    ax.set_extent(extent)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, zorder=3)
    ax.add_feature(cfeature.LAND,      facecolor="lightgray", alpha=0.8, zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="white",     zorder=0)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray',
                      alpha=0.5, linestyle='--')
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = left_labels
    gl.bottom_labels = bottom_labels
    gl.xlabel_style  = gl.ylabel_style = {'size': 12}


def create_plot(retrieval_ds, i):
    raw_lons = retrieval_ds.longitude[i:i+STEP].values
    raw_lats = retrieval_ds.latitude[i:i+STEP].values
    lon_min, lon_max = np.nanmin(raw_lons), np.nanmax(raw_lons)
    lat_min, lat_max = np.nanmin(raw_lats), np.nanmax(raw_lats)
    extent = [lon_min - 0.5, lon_max + 0.5, lat_min - 0.5, lat_max + 0.5]

    obs_lons, obs_lats, obs_good, low_medium, low_thick = \
        compute_obs_masks(retrieval_ds, i)

    any_plotted = low_medium.any() or low_thick.any()
    if not any_plotted:
        return None

    # swath outline
    valid     = np.isfinite(raw_lons) & np.isfinite(raw_lats)
    swath_lon = np.concatenate([
        raw_lons[:, 0][valid[:, 0]],
        raw_lons[-1, :][valid[-1, :]],
        raw_lons[:, -1][valid[:, -1]][::-1],
        raw_lons[0, ::-1][valid[0, ::-1]],
    ])
    swath_lat = np.concatenate([
        raw_lats[:, 0][valid[:, 0]],
        raw_lats[-1, :][valid[-1, :]],
        raw_lats[:, -1][valid[:, -1]][::-1],
        raw_lats[0, ::-1][valid[0, ::-1]],
    ])

    fig = plt.figure(figsize=(10, 10))
    gs  = gridspec.GridSpec(1, 2, width_ratios=[2, 1])
    ax1 = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
    ax2 = fig.add_subplot(gs[1])

    style_ax(ax1, extent)

    if low_medium.any():
        ax1.scatter(obs_lons[low_medium], obs_lats[low_medium],
                    c=COLORS["low_medium"], s=1,
                    transform=ccrs.PlateCarree(),
                    zorder=3, rasterized=True, linewidths=0,
                    label="Low top, medium")

    if low_thick.any():
        ax1.scatter(obs_lons[low_thick], obs_lats[low_thick],
                    c=COLORS["low_thick"], s=1,
                    transform=ccrs.PlateCarree(),
                    zorder=4, rasterized=True, linewidths=0,
                    label="Low top, thick")

    ax1.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
             color="k", linewidth=1.5, zorder=5)

    n_medium = low_medium.sum()
    n_thick  = low_thick.sum()
    ax1.set_title(
        f"Low cloud top — medium: {n_medium}, thick: {n_thick}",
        fontsize=11, loc="left"
    )

    ax2.axis("off")
    ax2.legend(handles=[
        Patch(facecolor=COLORS["low_medium"], label="Low top, medium\n(AWS44, not 3X in pair)"),
        Patch(facecolor=COLORS["low_thick"],  label="Low top, thick\n(AWS44 + 3X in pair)"),
    ], loc="center", fontsize=10, frameon=False)

    fig.tight_layout()
    return fig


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
mtg_times_arr = np.array(sorted(mtg_files.keys()))

# ── main loop ─────────────────────────────────────────────────────────────────

os.makedirs(FIGURES_PATH, exist_ok=True)

retrieval_files = sorted(glob.glob(
    f"{DATA_PATH}/AWS/l2_cloud_signal/l2_cloud_signal_*.nc"
))
retrieval_files = [
    f for f in retrieval_files
    if datetime.strptime(f[-32:-24], "%Y%m%d").date() == TARGET_DATE.date()
]

if not retrieval_files:
    print(f"No retrieval files found for {TARGET_DATE.date()}")

for retrieval_filename in retrieval_files:
    print(f"\n{'='*60}\nProcessing: {retrieval_filename}")
    retrieval_ds = xr.open_dataset(retrieval_filename)
    datetime_str = retrieval_filename[-32:-3]
    scans        = retrieval_ds.scan.values

    for i in range(0, len(scans), STEP):
        fig = create_plot(retrieval_ds, i)
        if fig is None:
            print(f"  Chunk {i}: no low cloud cases, skipping")
            continue

        save_path = f"{FIGURES_PATH}/low_cloud_{datetime_str}_{i}_{i+STEP}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved: {save_path}")

    retrieval_ds.close()