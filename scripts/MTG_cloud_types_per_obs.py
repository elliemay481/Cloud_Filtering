import os
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
import cmcrameri as cmc

from cloud_filtering.analysis.MTG_utils import (
    parse_sensing_start, get_closest_MTG, get_mtg_lonlat_bounds
)

plt.style.use('../plotstyling.mplstyle')

# ── config ────────────────────────────────────────────────────────────────────

#AWS_FILE   = "../../../DataStorage/AWS/l2_cloud_signal/l2_cloud_signal_20250605103622_20250605121253.nc"
#SCAN_START = 500
#SCAN_END   = 1000

AWS_FILE   = "../../../DataStorage/AWS/l2_cloud_signal/l2_cloud_signal_20250605005256_20250605023242.nc"
SCAN_START = 3300
SCAN_END   = 3600
datetime_str = AWS_FILE[-32:-3]

#AWS_FILE   = "../../../DataStorage/AWS/l2_cloud_signal/l2_cloud_signal_20250605121220_20250605134837.nc"
#SCAN_START = 200
#SCAN_END   = 800

MTG_SUBSAMPLE = 1
THRESHOLD     = 1.0   # K
BIN_SIZE      = 0.2

# thickness ratio bins (4X/3X): smaller ratio = thicker cloud
# classes: thin (4X only), thick (ratio >= 4), thick_ratio_4 (3-4),
#          thick_ratio_3 (2-3), thick_ratio_2 (< 2)

DATA_PATH = "../../../DataStorage"
SAVE_PATH = f"../figures/retrievals_on_obs/MTG_comparison/cloud_types/cloud_types_{datetime_str}_{SCAN_START}_{SCAN_END}.png"

CHANNEL_PAIRS  = [(44, 33), (43, 34), (42, 35), (41, 36)]
MTG_THIN_COLOR = "#ffdd92"

MASK_DEFS = [
    {
        "label":      "High cloud top",
        "long_label": "High cloud top (AWS41)",
        "color":      cmc.cm.batlow_r(0.9),
        "pair_logic": None,
        "cloud_chs":  [41],
        "nocld_chs":  [],
        "weight": 1.0,
    },
    {
        "label":      "Mid-level higher cloud top",
        "long_label": "Mid-level higher (AWS42, not AWS41)",
        "color":      cmc.cm.batlow_r(0.66),
        "pair_logic": None,
        "cloud_chs":  [42],
        "nocld_chs":  [41],
        "weight": 1.0,
    },
    {
        "label":      "Mid-level lower cloud top",
        "long_label": "Mid-level lower (AWS43, not AWS42/41)",
        "color":      cmc.cm.batlow_r(0.33),
        "pair_logic": None,
        "cloud_chs":  [43],
        "nocld_chs":  [42, 41],
        "weight": 1.0,
    },
    {
        "label":      "Low cloud top",
        "long_label": "Low cloud top (AWS44, not AWS41/42/43)",
        "color":      cmc.cm.batlow_r(0.1),
        "pair_logic": None,
        "cloud_chs":  [44],
        "nocld_chs":  [43, 42, 41],
        "weight": 1.0,
    },
    {
        "label":      "Thin cloud",
        "long_label": "Thin (4X signal, not 3X in same pair)",
        "color":      cmc.cm.lapaz_r(0.2),
        "pair_logic": "thin",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
    {
        "label":      "Thick (ratio > 4)",
        "long_label": "Thick (4X and 3X > 1 K, 4X > 4x3X)",
        "color":      cmc.cm.lapaz_r(0.4),
        "pair_logic": "thick",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
    {
        "label":      "Thick (ratio 3-4)",
        "long_label": "thick_ratio_4 (3x3X < 4X < 4x3X)",
        "color":      cmc.cm.lapaz_r(0.6),
        "pair_logic": "thick_ratio_4",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
    {
        "label":      "Thick (ratio 2-3)",
        "long_label": "thick_ratio_3 (2x3X < 4X < 3x3X)",
        "color":      cmc.cm.lapaz_r(0.8),
        "pair_logic": "thick_ratio_3",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
    {
        "label":      "Thick (ratio < 2)",
        "long_label": "thick_ratio_2 (4X < 2x3X)",
        "color":      cmc.cm.lapaz_r(0.99),
        "pair_logic": "thick_ratio_2",
        "cloud_chs":  [],
        "nocld_chs":  [],
    },
]

PLOT_MASKS = list(range(len(MASK_DEFS)))
PLOT_MASKS_HEIGHT = list(range(len(MASK_DEFS[:4])))
PLOT_MASKS_DEPTH = [4, 5, 6, 7, 8]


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


def mtg_latlon_phase_height(ds_MTG):
    """Reproject MTG cloud phase and cloud top height."""
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)
    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase  = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    height = ds_MTG["retrieved_cloud_top_height"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]

    phase = phase.astype(float)
    phase = np.where((phase == 1) & (height < 3000), np.nan, phase)
    phase = np.where(np.isin(phase, [1, 2, 3]), phase, np.nan)

    height = height.astype(float)
    height = np.where(np.isfinite(phase), height, np.nan)

    phase[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan
    height[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan

    # convert log10 → linear COT
    ot_upper = 10 ** ds_MTG["retrieved_cloud_optical_thickness"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE, 0].astype(float)
    ot_lower = ds_MTG["retrieved_cloud_optical_thickness"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE, 1].astype(float)

    # lower layer is NaN for single-layer pixels
    ot_lower_linear = np.where(np.isfinite(ot_lower), 10**ot_lower, 0.0)

    # total COT = sum of layers, then back to log10 for display
    opt_thick = ot_upper + ot_lower_linear

    opt_thick = np.where(np.isfinite(phase), opt_thick, np.nan)
    opt_thick[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan

    lons = np.where(np.isfinite(lons), lons, 0.0)
    lats = np.where(np.isfinite(lats), lats, 0.0)

    return lons, lats, phase, height, opt_thick


# ── MTG thin cloud (binned) ───────────────────────────────────────────────────

def get_aws_coverage_grid(retrieval_ds, lon_edges, lat_edges):
    lons = retrieval_ds.longitude[SCAN_START:SCAN_END].values.ravel()
    lats = retrieval_ds.latitude[SCAN_START:SCAN_END].values.ravel()
    bad  = retrieval_ds.flag_bad_data[SCAN_START:SCAN_END].values.ravel() != 0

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


def get_mtg_thin_cloud_grid(ds_MTG, retrieval_ds, lon_edges, lat_edges, aws_coverage):
    """Bins with MTG ice/two-layer and no AWS signal in any channel."""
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
    in_box   = (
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

    # any AWS cloud signal in any channel
    all_aws_chs = set()
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        all_aws_chs.add(ch_4x)
        all_aws_chs.add(ch_3x)

    lons_obs = retrieval_ds.longitude[SCAN_START:SCAN_END].values.ravel()
    lats_obs = retrieval_ds.latitude[SCAN_START:SCAN_END].values.ravel()
    bad_obs  = retrieval_ds.flag_bad_data[SCAN_START:SCAN_END].values.ravel() != 0
    good_obs = np.isfinite(lons_obs) & np.isfinite(lats_obs) & ~bad_obs

    any_aws = np.zeros(shape, dtype=bool)
    for ch in all_aws_chs:
        sig   = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][SCAN_START:SCAN_END].values.ravel()
        cloud = good_obs & np.isfinite(sig) & (sig > THRESHOLD)
        li    = np.digitize(lats_obs[cloud], lat_edges) - 1
        loi   = np.digitize(lons_obs[cloud], lon_edges) - 1
        ib    = (li >= 0) & (li < shape[0]) & (loi >= 0) & (loi < shape[1])
        any_aws[li[ib], loi[ib]] = True

    return mtg_grid & ~any_aws & aws_coverage


# ── per-observation AWS masks ─────────────────────────────────────────────────

def compute_obs_masks(retrieval_ds):
    lons = retrieval_ds.longitude[SCAN_START:SCAN_END].values.ravel()
    lats = retrieval_ds.latitude[SCAN_START:SCAN_END].values.ravel()
    bad  = retrieval_ds.flag_bad_data[SCAN_START:SCAN_END].values.ravel() != 0
    good = np.isfinite(lons) & np.isfinite(lats) & ~bad

    all_chs = set()
    for md in MASK_DEFS:
        all_chs.update(md["cloud_chs"])
        all_chs.update(md["nocld_chs"])
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        all_chs.add(ch_4x)
        all_chs.add(ch_3x)

    channel_cloud  = {}
    channel_signal = {}
    for ch in all_chs:
        sig = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][SCAN_START:SCAN_END].values.ravel()
        channel_signal[ch] = sig
        channel_cloud[ch]  = np.isfinite(sig) & (sig > THRESHOLD)

    thin          = np.zeros(len(lons), dtype=bool)
    thick         = np.zeros(len(lons), dtype=bool)
    thick_ratio_4 = np.zeros(len(lons), dtype=bool)
    thick_ratio_3 = np.zeros(len(lons), dtype=bool)
    thick_ratio_2 = np.zeros(len(lons), dtype=bool)
    only_3x       = np.zeros(len(lons), dtype=bool)

    for ch_4x, ch_3x in CHANNEL_PAIRS:
        c4, c3 = channel_cloud[ch_4x], channel_cloud[ch_3x]
        s4, s3 = channel_signal[ch_4x], channel_signal[ch_3x]
        both   = c4 & c3

        # ratio bins (4X/3X); both signals > THRESHOLD > 0 here,
        # so the comparisons are safe
        thick_ratio_2 |= both & (s4 < 2 * s3)
        thick_ratio_3 |= both & (s4 < 3 * s3)
        thick_ratio_4 |= both & (s4 < 4 * s3)
        thick         |= both
        thin          |= c4 & ~c3
        only_3x       |= c3 & ~c4

    # mutual exclusivity, thickest class wins:
    # ratio_2 > ratio_3 > ratio_4 > thick > thin > 3x_only
    thick_ratio_3 &= ~thick_ratio_2
    thick_ratio_4 &= ~thick_ratio_3 & ~thick_ratio_2
    any_ratio      = thick_ratio_2 | thick_ratio_3 | thick_ratio_4
    thick         &= ~any_ratio
    thin          &= ~thick & ~any_ratio
    only_3x       &= ~thin & ~thick & ~any_ratio

    pair_masks = {
        "thin":          thin & good,
        "thick":         thick & good,
        "thick_ratio_4": thick_ratio_4 & good,
        "thick_ratio_3": thick_ratio_3 & good,
        "thick_ratio_2": thick_ratio_2 & good,
        "3x_only":       only_3x & good,
    }

    masks = []
    for md in MASK_DEFS:
        if md["pair_logic"] is not None:
            m = pair_masks[md["pair_logic"]]
        else:
            m = good.copy()
            if md["cloud_chs"]:
                cloud_cond = np.zeros(len(lons), dtype=bool)
                for ch in md["cloud_chs"]:
                    cloud_cond |= channel_cloud[ch]
                m = m & cloud_cond
            for ch in md["nocld_chs"]:
                m = m & ~channel_cloud[ch]
        masks.append(m)

    return lons, lats, good, masks


# ── plotting ──────────────────────────────────────────────────────────────────

def style_ax(ax, extent, left_labels=True, bottom_labels=True):
    ax.set_extent(extent)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=10)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, zorder=10)
    ax.add_feature(cfeature.LAND,      facecolor="lightgray", alpha=0.8, zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="white",     zorder=0)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray',
                      alpha=0.5, linestyle='--')
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = left_labels
    gl.bottom_labels = bottom_labels
    gl.xlabel_style = {'size': 12, 'rotation': 45}
    gl.ylabel_style = {'size': 12}


def add_class_strip(fig, rect, colors, title, left_label, right_label):
    """Discrete colorbar-style strip with a single low -> high arrow under it."""
    cax  = fig.add_axes(rect)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(cmap.N + 1), cmap.N)
    cb   = fig.colorbar(ScalarMappable(cmap=cmap, norm=norm),
                        cax=cax, orientation="horizontal")
    cb.set_ticks([])
    cb.outline.set_linewidth(0.5)
    cax.set_title(title, fontsize=15)
    cax.text(0.0, -0.56, left_label, transform=cax.transAxes,
             ha="left", va="center", fontsize=13)
    cax.text(1.0, -0.56, right_label, transform=cax.transAxes,
             ha="right", va="center", fontsize=13)
    cax.annotate("", xy=(0.80, -0.56), xytext=(0.20, -0.56),
                 xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
    return cb


# ── main ──────────────────────────────────────────────────────────────────────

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

retrieval_ds = xr.open_dataset(AWS_FILE)
scans        = retrieval_ds.scan.values
raw_lons     = retrieval_ds.longitude[SCAN_START:SCAN_END].values
raw_lats     = retrieval_ds.latitude[SCAN_START:SCAN_END].values

mid_dt = pd.Timestamp(scans[(SCAN_START + SCAN_END) // 2]).floor("s").to_pydatetime()
mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
if mtg_file is None:
    raise RuntimeError(f"No MTG file within 30 min of {mid_dt}")
print(f"Using MTG: {mtg_t}")
ds_MTG = xr.open_dataset(mtg_file)

# bins for MTG thin cloud
lon_min, lon_max = np.nanmin(raw_lons), np.nanmax(raw_lons)
lat_min, lat_max = np.nanmin(raw_lats), np.nanmax(raw_lats)
lon_edges    = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
lat_edges    = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)
aws_coverage = get_aws_coverage_grid(retrieval_ds, lon_edges, lat_edges)
thin_grid    = get_mtg_thin_cloud_grid(ds_MTG, retrieval_ds, lon_edges, lat_edges,
                                        aws_coverage)

lon_centres = (lon_edges[:-1] + lon_edges[1:]) / 2
lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
lon_grid, lat_grid = np.meshgrid(lon_centres, lat_centres)

# per-observation masks
obs_lons, obs_lats, obs_good, masks = compute_obs_masks(retrieval_ds)

# MTG phase and height
mtg_lons_plot, mtg_lats_plot, mtg_phase_plot, mtg_height_plot, mtg_opt_thick_plot = \
    mtg_latlon_phase_height(ds_MTG)

# swath outline — edge concatenation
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

extent   = [lon_min - 0.5, lon_max + 0.5, lat_min - 0.5, lat_max + 0.5]
start_dt = pd.Timestamp(scans[SCAN_START]).floor("s").to_pydatetime()
end_dt   = pd.Timestamp(scans[min(SCAN_END - 1, len(scans) - 1)]).floor("s").to_pydatetime()

# per-observation colours (only height)
rgb_colors = [np.array(to_rgb(MASK_DEFS[idx]["color"])) for idx in PLOT_MASKS_HEIGHT]
n_obs      = len(obs_lons)
rgb_sum_height    = np.zeros((n_obs, 3))
mask_count = np.zeros(n_obs)
weight_sum_height = np.zeros(n_obs)
for k, idx in enumerate(PLOT_MASKS_HEIGHT):
    w = MASK_DEFS[idx].get("weight", 1.0)
    m = masks[idx]
    rgb_sum_height[m]    += rgb_colors[k] * w
    weight_sum_height[m] += w

touched_height = weight_sum_height > 0
obs_colors_height = np.ones((n_obs, 3))
obs_colors_height[touched_height] = rgb_sum_height[touched_height] / weight_sum_height[touched_height, np.newaxis]

# per-observation colours (only thickness)
rgb_colors = [np.array(to_rgb(MASK_DEFS[idx]["color"])) for idx in PLOT_MASKS_DEPTH]
n_obs      = len(obs_lons)
rgb_sum_depth    = np.zeros((n_obs, 3))
mask_count = np.zeros(n_obs)
weight_sum_depth = np.zeros(n_obs)
for k, idx in enumerate(PLOT_MASKS_DEPTH):
    w = MASK_DEFS[idx].get("weight", 1.0)
    m = masks[idx]
    rgb_sum_depth[m]    += rgb_colors[k] * w
    weight_sum_depth[m] += w

touched_depth = weight_sum_depth > 0
obs_colors_depth = np.ones((n_obs, 3))
obs_colors_depth[touched_depth] = rgb_sum_depth[touched_depth] / weight_sum_depth[touched_depth, np.newaxis]


# per-observation RGB blending
rgb_colors = [np.array(to_rgb(MASK_DEFS[idx]["color"])) for idx in PLOT_MASKS]
n_obs      = len(obs_lons)
rgb_sum    = np.zeros((n_obs, 3))
mask_count = np.zeros(n_obs)
weight_sum = np.zeros(n_obs)
for k, idx in enumerate(PLOT_MASKS):
    w = MASK_DEFS[idx].get("weight", 1.0)
    m = masks[idx]
    rgb_sum[m]    += rgb_colors[k] * w
    weight_sum[m] += w

touched = weight_sum > 0
obs_colors = np.ones((n_obs, 3))
obs_colors[touched] = rgb_sum[touched] / weight_sum[touched, np.newaxis]

# ── figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 7))
gs  = gridspec.GridSpec(1, 5, width_ratios=[2, 2, 2, 2, 2.5], wspace=0.12)
ax_depth  = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())  # a) AWS thickness
ax2       = fig.add_subplot(gs[1], projection=ccrs.PlateCarree())  # b) MTG optical thickness
ax_height = fig.add_subplot(gs[2], projection=ccrs.PlateCarree())  # c) AWS height
ax3       = fig.add_subplot(gs[3], projection=ccrs.PlateCarree())  # d) MTG cloud top height
#ax1       = fig.add_subplot(gs[4], projection=ccrs.PlateCarree())  # e) AWS combined
ax4       = fig.add_subplot(gs[4])

# ── subplot 1: AWS cloud depth ────────────────────────────────
style_ax(ax_depth, extent)

ax_depth.scatter(
    obs_lons[touched_depth], obs_lats[touched_depth],
    c=obs_colors_depth[touched_depth],
    s=3, transform=ccrs.PlateCarree(),
    zorder=3, rasterized=True, linewidths=0,
)
ax_depth.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax_depth.set_title(f"a) AWS cloud thickness\n"
              f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')} UTC",
              fontsize=16, loc="left")

# ── subplot 2: AWS cloud height ────────────────────────────────
style_ax(ax_height, extent, left_labels=False)

ax_height.scatter(
    obs_lons[touched_height], obs_lats[touched_height],
    c=obs_colors_height[touched_height],
    s=3, transform=ccrs.PlateCarree(),
    zorder=3, rasterized=True, linewidths=0,
)
ax_height.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax_height.set_title(f"c) AWS cloud height\n"
              f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')} UTC",
              fontsize=16, loc="left")
"""
# ── subplot 3: AWS cloud type + MTG thin cloud ────────────────────────────────
style_ax(ax1, extent, left_labels=False)

ax1.pcolormesh(lon_grid, lat_grid,
               np.ma.masked_invalid(np.where(thin_grid, 1.0, np.nan)),
               cmap=ListedColormap([MTG_THIN_COLOR]),
               norm=BoundaryNorm([0.5, 1.5], ncolors=1),
               transform=ccrs.PlateCarree(),
               shading='nearest', zorder=2)

ax1.scatter(
    obs_lons[touched], obs_lats[touched],
    c=obs_colors[touched],
    s=3, transform=ccrs.PlateCarree(),
    zorder=3, rasterized=True, linewidths=0,
)
ax1.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax1.set_title(f"e) AWS combined classes\n"
              f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')} UTC",
              fontsize=16, loc="left")
"""
# ── subplot 2: MTG cloud optical thickness ────────────────────────────────────
style_ax(ax2, extent, left_labels=False)
pcm_ot = ax2.pcolormesh(mtg_lons_plot, mtg_lats_plot,
               np.ma.masked_invalid(mtg_opt_thick_plot),
               transform=ccrs.PlateCarree(),
               cmap=cmc.cm.lapaz_r,
               norm=LogNorm(vmin=0.5, vmax=100),
               shading='nearest', rasterized=True)
ax2.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax2.set_title(f"b) MTG\n{mtg_t.strftime('%H:%M:%S')} UTC",
              fontsize=16, loc="left")

# ── subplot 3: MTG cloud top height ──────────────────────────────────────────
style_ax(ax3, extent, left_labels=False)
height_km = mtg_height_plot / 1000.0
pcm = ax3.pcolormesh(mtg_lons_plot, mtg_lats_plot,
                     np.ma.masked_invalid(height_km),
                     transform=ccrs.PlateCarree(),
                     cmap=cmc.cm.batlow_r, vmin=2, vmax=12,
                     shading='nearest', rasterized=True)
ax3.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax3.set_title(f"d) MTG\n{mtg_t.strftime('%H:%M:%S')} UTC",
              fontsize=16, loc="left")

# ── subplot 6: AWS class strips + MTG colorbars ───────────────────────────────
ax4.axis("off")

fig.tight_layout()

pos = ax4.get_position()
strip_x = pos.x0 + pos.width * 0.1
strip_w = pos.width * 0.75

# 1. AWS thickness strip (thin -> thick, PLOT_MASKS_DEPTH already in that order)
depth_colors = [MASK_DEFS[idx]["color"] for idx in PLOT_MASKS_DEPTH]
add_class_strip(fig,
                [strip_x, pos.y0 + 0.59, strip_w, 0.025],
                depth_colors,
                "AWS cloud thickness", "Thin", "Thick")

# 2. MTG optical thickness colorbar
cax_ot = fig.add_axes([strip_x, pos.y0 + 0.46, strip_w, 0.025])
cbar = fig.colorbar(pcm_ot, cax=cax_ot, orientation="horizontal")
cax_ot.set_title("MTG cloud optical thickness", fontsize=15)
cbar.ax.tick_params(labelsize=13)

# 3. AWS cloud top height strip (low -> high, so reverse MASK_DEFS order)
height_colors = [MASK_DEFS[idx]["color"] for idx in PLOT_MASKS_HEIGHT][::-1]
add_class_strip(fig,
                [strip_x, pos.y0 + 0.33, strip_w, 0.025],
                height_colors,
                "AWS cloud top height", "Low", "High")

# 4. MTG cloud top height colorbar
cax_h = fig.add_axes([strip_x, pos.y0 + 0.2, strip_w, 0.025])
cbar = fig.colorbar(pcm, cax=cax_h, orientation="horizontal")
cax_h.set_title("MTG cloud top height (km)", fontsize=15)
cbar.ax.tick_params(labelsize=13)
cbar.set_ticks([2, 4, 6, 8, 10, 12])
"""
# 5. "MTG only" patch (for the combined cloud class panel)
ax4.legend(handles=[Patch(facecolor=MTG_THIN_COLOR, label="MTG only",
                          edgecolor="lightgray", linewidth=0.5)],
           loc="upper center", fontsize=15, frameon=False,
           bbox_to_anchor=(0.5, 0.2))
"""
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {SAVE_PATH}")

ds_MTG.close()
retrieval_ds.close()