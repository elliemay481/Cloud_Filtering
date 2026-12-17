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
from itertools import combinations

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
FIGURES_PATH = "../figures/retrievals_on_obs/MTG_comparison/cloud_types/"

CHANNEL_PAIRS = [(44, 33), (43, 34), (42, 35), (41, 36)]

# ── mask definitions ──────────────────────────────────────────────────────────
# AWS masks use per-observation logic (no binning).
# MTG thin cloud mask uses binning — evaluated separately and plotted first.

MTG_THIN_COLOR = "#ffdd92"

AWS_MASK_DEFS = [
    {
        "label":      "High cloud top",
        "long_label": "High cloud top (AWS41)",
        "color":      "#000000",
        "pair_logic": None,
        "cloud_chs":  [41],
        "nocld_chs":  [],
    },
    {
        "label":      "Mid-level cloud top",
        "long_label": "Mid-level (AWS42/43, not AWS41)",
        "color":      "#868686",
        "pair_logic": None,
        "cloud_chs":  [42, 43],
        "nocld_chs":  [41],
    },
    {
        "label":      "Low cloud top",
        "long_label": "Low cloud top (AWS44, not AWS41/42/43)",
        "color":      "#FFFFFF",
        "pair_logic": None,
        "cloud_chs":  [44],
        "nocld_chs":  [43, 42, 41],
    },
    {
        "label":      "Medium cloud",
        "long_label": "Medium (4X signal, not 3X in same pair)",
        "color":      "#648fff",
        "pair_logic": "medium",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
    {
        "label":      "Thick cloud",
        "long_label": "Thick (both 4X and 3X in same pair)",
        "color":      "#dc267f",
        "pair_logic": "thick",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
]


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


# ── MTG thin cloud (binned) ───────────────────────────────────────────────────

def get_aws_coverage_grid(retrieval_ds, i, lon_edges, lat_edges):
    lons = retrieval_ds.longitude[i:i+STEP].values.ravel()
    lats = retrieval_ds.latitude[i:i+STEP].values.ravel()
    bad  = retrieval_ds.flag_bad_data[i:i+STEP].values.ravel() != 0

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


def get_mtg_thin_cloud_grid(ds_MTG, retrieval_ds, i, lon_edges, lat_edges, aws_coverage):
    """
    Bins where MTG has ice/two-layer cloud AND no AWS signal in any channel,
    restricted to bins with valid AWS data.
    """
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)
    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase    = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    ice_mask = np.isin(phase, [2, 3]) & np.isfinite(lons) & np.isfinite(lats)

    lon_min, lon_max = lon_edges[0], lon_edges[-1]
    lat_min, lat_max = lat_edges[0], lat_edges[-1]

    all_lons = lons[ice_mask]
    all_lats = lats[ice_mask]

    in_box = (
        (all_lons >= lon_min) & (all_lons <= lon_max) &
        (all_lats >= lat_min) & (all_lats <= lat_max)
    )
    lons_s = all_lons[in_box]
    lats_s = all_lats[in_box]

    lon_idx = np.digitize(lons_s, lon_edges) - 1
    lat_idx = np.digitize(lats_s, lat_edges) - 1

    shape     = aws_coverage.shape
    mtg_grid  = np.zeros(shape, dtype=bool)
    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    mtg_grid[lat_idx[in_bounds], lon_idx[in_bounds]] = True

    # thin cloud = MTG ice AND no AWS signal in any channel
    all_aws_chs = set()
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        all_aws_chs.add(ch_4x)
        all_aws_chs.add(ch_3x)

    any_aws = np.zeros(shape, dtype=bool)
    lons_obs = retrieval_ds.longitude[i:i+STEP].values.ravel()
    lats_obs = retrieval_ds.latitude[i:i+STEP].values.ravel()
    bad_obs  = retrieval_ds.flag_bad_data[i:i+STEP].values.ravel() != 0
    good_obs = np.isfinite(lons_obs) & np.isfinite(lats_obs) & ~bad_obs

    for ch in all_aws_chs:
        sig     = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][i:i+STEP].values.ravel()
        cloud   = good_obs & np.isfinite(sig) & (sig > THRESHOLD)
        li      = np.digitize(lats_obs[cloud], lat_edges) - 1
        loi     = np.digitize(lons_obs[cloud], lon_edges) - 1
        ib      = (li >= 0) & (li < shape[0]) & (loi >= 0) & (loi < shape[1])
        any_aws[li[ib], loi[ib]] = True

    thin_cloud = mtg_grid & ~any_aws & aws_coverage
    return thin_cloud


# ── per-observation AWS masks ─────────────────────────────────────────────────

def compute_obs_masks(retrieval_ds, i):
    lons = retrieval_ds.longitude[i:i+STEP].values.ravel()
    lats = retrieval_ds.latitude[i:i+STEP].values.ravel()
    bad  = retrieval_ds.flag_bad_data[i:i+STEP].values.ravel() != 0
    good = np.isfinite(lons) & np.isfinite(lats) & ~bad

    all_chs = set()
    for md in AWS_MASK_DEFS:
        all_chs.update(md["cloud_chs"])
        all_chs.update(md["nocld_chs"])
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        all_chs.add(ch_4x)
        all_chs.add(ch_3x)

    channel_cloud = {}
    for ch in all_chs:
        sig = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][i:i+STEP].values.ravel()
        channel_cloud[ch] = good & np.isfinite(sig) & (sig > THRESHOLD)

    # pair-based thickness
    thick   = np.zeros(len(lons), dtype=bool)
    medium  = np.zeros(len(lons), dtype=bool)
    only_3x = np.zeros(len(lons), dtype=bool)

    for ch_4x, ch_3x in CHANNEL_PAIRS:
        thick   |= channel_cloud[ch_4x] & channel_cloud[ch_3x]
        medium  |= channel_cloud[ch_4x] & ~channel_cloud[ch_3x]
        only_3x |= channel_cloud[ch_3x] & ~channel_cloud[ch_4x]

    medium  &= ~thick
    only_3x &= ~thick & ~medium

    pair_masks = {"thick": thick & good, "medium": medium & good,
                  "3x_only": only_3x & good}

    masks = []
    for md in AWS_MASK_DEFS:
        if md["pair_logic"] is not None:
            m = pair_masks[md["pair_logic"]]
        else:
            m = good.copy()
            if md["cloud_chs"]:
                cond = np.zeros(len(lons), dtype=bool)
                for ch in md["cloud_chs"]:
                    cond |= channel_cloud[ch]
                m = m & cond
            for ch in md["nocld_chs"]:
                m = m & ~channel_cloud[ch]
        masks.append(m)

    return lons, lats, good, masks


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


def create_plot(retrieval_ds, ds_MTG, i):

    raw_lons = retrieval_ds.longitude[i:i+STEP].values
    raw_lats = retrieval_ds.latitude[i:i+STEP].values
    lon_min, lon_max = np.nanmin(raw_lons), np.nanmax(raw_lons)
    lat_min, lat_max = np.nanmin(raw_lats), np.nanmax(raw_lats)
    extent = [lon_min - 0.5, lon_max + 0.5, lat_min - 0.5, lat_max + 0.5]

    lon_edges = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
    lat_edges = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)

    # binned MTG thin cloud
    aws_coverage = get_aws_coverage_grid(retrieval_ds, i, lon_edges, lat_edges)
    thin_grid    = get_mtg_thin_cloud_grid(ds_MTG, retrieval_ds, i,
                                            lon_edges, lat_edges, aws_coverage)

    lon_centres = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
    lon_grid, lat_grid = np.meshgrid(lon_centres, lat_centres)

    # per-observation AWS masks
    obs_lons, obs_lats, obs_good, aws_masks = compute_obs_masks(retrieval_ds, i)

    # build per-observation colour via RGB blending
    rgb_colors = [np.array(to_rgb(md["color"])) for md in AWS_MASK_DEFS]
    n_obs      = len(obs_lons)
    rgb_sum    = np.zeros((n_obs, 3))
    mask_count = np.zeros(n_obs)
    for k, m in enumerate(aws_masks):
        rgb_sum[m]    += rgb_colors[k]
        mask_count[m] += 1
    touched    = mask_count > 0
    obs_colors = np.ones((n_obs, 3))
    obs_colors[touched] = rgb_sum[touched] / mask_count[touched, np.newaxis]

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

    # ── plot MTG thin cloud bins first (background layer) ────────────────────
    thin_cmap = ListedColormap([MTG_THIN_COLOR])
    thin_norm = BoundaryNorm([0.5, 1.5], ncolors=1)
    thin_data = np.where(thin_grid, 1.0, np.nan)
    ax1.pcolormesh(lon_grid, lat_grid, np.ma.masked_invalid(thin_data),
                   cmap=thin_cmap, norm=thin_norm,
                   transform=ccrs.PlateCarree(),
                   shading='nearest', zorder=2)

    # ── overlay AWS scatter ───────────────────────────────────────────────────
    ax1.scatter(
        obs_lons[touched], obs_lats[touched],
        c=obs_colors[touched],
        s=1, transform=ccrs.PlateCarree(),
        zorder=3, rasterized=True, linewidths=0,
    )

    ax1.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
             color="k", linewidth=1.5, zorder=5)

    # ── legend ────────────────────────────────────────────────────────────────
    ax2.axis("off")
    legend_handles = (
        [Patch(facecolor=MTG_THIN_COLOR, label="Thin cloud (MTG ice, no AWS)",
               edgecolor="lightgray", linewidth=0.5)] +
        [Patch(facecolor=md["color"], label=md["long_label"],
               edgecolor="lightgray", linewidth=0.5)
         for md in AWS_MASK_DEFS]
    )
    ax2.legend(handles=legend_handles, loc="center", fontsize=10, frameon=False)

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

current_mtg_file = None
ds_MTG_cached    = None

for retrieval_filename in retrieval_files:
    print(f"\n{'='*60}\nProcessing: {retrieval_filename}")
    retrieval_ds = xr.open_dataset(retrieval_filename)
    datetime_str = retrieval_filename[-32:-3]
    scans        = retrieval_ds.scan.values

    for i in range(0, len(scans), STEP):
        chunk  = scans[i:i+STEP]
        mid_dt = pd.Timestamp(chunk[len(chunk)//2]).floor("s").to_pydatetime()

        mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
        if mtg_file is None:
            print(f"  Chunk {i}: no MTG within 30 min, skipping")
            continue

        chunk_lons = retrieval_ds.longitude[i:i+STEP].values
        chunk_lats = retrieval_ds.latitude[i:i+STEP].values
        b = mtg_bounds.get(mtg_t)
        if b:
            in_view = (
                (chunk_lons >= b[0]) & (chunk_lons <= b[1]) &
                (chunk_lats >= b[2]) & (chunk_lats <= b[3])
            )
            if not in_view.any():
                print(f"  Chunk {i}: outside MTG coverage, skipping")
                continue

        if mtg_file != current_mtg_file:
            if ds_MTG_cached is not None:
                ds_MTG_cached.close()
            print(f"  Loading MTG: {mtg_t}")
            ds_MTG_cached    = xr.open_dataset(mtg_file)
            current_mtg_file = mtg_file

        fig = create_plot(retrieval_ds, ds_MTG_cached, i)
        save_path = f"{FIGURES_PATH}/longer_swaths/0506/masks_{datetime_str}_{i}_{i+STEP}.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved: {save_path}")

    retrieval_ds.close()

if ds_MTG_cached is not None:
    ds_MTG_cached.close()