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

#AWS_FILE   = "../../../DataStorage/AWS/l2_cloud_signal/l2_cloud_signal_20250605103622_20250605121253.nc"
#SCAN_START = 300
#SCAN_END   = 1500

#AWS_FILE   = "../../../DataStorage/AWS/l2_cloud_signal/l2_cloud_signal_20250705075634_20250705093326.nc"
#SCAN_START = 400
#SCAN_END   = 1500

AWS_FILE   = "../../../DataStorage/AWS/l2_cloud_signal/l2_cloud_signal_20250605121220_20250605134837.nc"
SCAN_START = 200
SCAN_END   = 800


MTG_SUBSAMPLE = 1
BIN_SIZE      = 0.2
THRESHOLD     = 1.0   # K

DATA_PATH = "../../../DataStorage"
SAVE_PATH = "../figures/retrievals_on_obs/MTG_comparison/cloud_types/single_plot.png"

# ── channel pairs (4X, 3X) ────────────────────────────────────────────────────
CHANNEL_PAIRS = [(44, 33), (43, 34), (42, 35), (41, 36)]

# ── mask definitions ──────────────────────────────────────────────────────────
MASK_DEFS = [
    {
        "label":      "High cloud top",
        "long_label": "High cloud top (AWS41)",
        "color":      "#000000",
        "pair_logic": None,
        "cloud_chs":  [41],
        "nocld_chs":  [],
        "mtg_ice":    False,
        "no_mtg_ice": False,
    },
    {
        "label":      "Mid-level cloud top",
        "long_label": "Mid-level (AWS42/43, not AWS41)",
        "color":      "#868686",
        "pair_logic": None,
        "cloud_chs":  [42, 43],
        "nocld_chs":  [41],
        "mtg_ice":    False,
        "no_mtg_ice": False,
    },
    {
        "label":      "Low cloud top",
        "long_label": "Low cloud top (AWS44, not AWS41/42/43)",
        "color":      "#FFFFFF",
        "pair_logic": None,
        "cloud_chs":  [44],
        "nocld_chs":  [43, 42, 41],
        "mtg_ice":    False,
        "no_mtg_ice": False,
    },
    {
        "label":      "Thin cloud (MTG only)",
        "long_label": "Thin cloud (MTG ice, no AWS)",
        "color":      "#ffdd92",
        "pair_logic": None,
        "cloud_chs":  [],
        "nocld_chs":  [44, 43, 42, 41, 33, 34, 35, 36],
        "mtg_ice":    True,
        "no_mtg_ice": False,
    },
    {
        "label":      "Medium cloud",
        "long_label": "Medium (4X signal, not 3X in same pair)",
        "color":      "#648fff",
        "pair_logic": "medium",
        "cloud_chs":  [],
        "nocld_chs":  [],
        "mtg_ice":    False,
        "no_mtg_ice": False,
    },
    {
        "label":      "Thick cloud",
        "long_label": "Thick (both 4X and 3X in same pair)",
        "color":      "#dc267f",
        "pair_logic": "thick",
        "cloud_chs":  [],
        "nocld_chs":  [],
        "mtg_ice":    False,
        "no_mtg_ice": False,
    },
]

COMPATIBLE_PAIRS = []
DEPTH_MASKS   = [3, 4, 5]
HEIGHT_MASKS   = [0, 1, 2]
SUBPLOT1_MASKS   = [0, 1, 2, 3, 4, 5]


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


def mtg_latlon_phase(ds_MTG):
    """Reproject full MTG cloud phase for plotting."""
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)
    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase  = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    height = ds_MTG["retrieved_cloud_top_height"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]

    phase = phase.astype(float)
    phase = np.where((phase == 1) & (height < 3000), np.nan, phase)
    phase = np.where(np.isin(phase, [1, 2, 3]), phase, np.nan)
    phase[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan

    lons = np.where(np.isfinite(lons), lons, 0.0)
    lats = np.where(np.isfinite(lats), lats, 0.0)

    return lons, lats, phase


def mtg_ice_latlon(ds_MTG, lon_min, lon_max, lat_min, lat_max, aws_coverage,
                   lon_edges, lat_edges):
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)
    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase    = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    ice_mask = np.isin(phase, [2, 3]) & np.isfinite(lons) & np.isfinite(lats)

    all_lons = lons[ice_mask]
    all_lats = lats[ice_mask]

    in_swath = (
        (all_lons >= lon_min) & (all_lons <= lon_max) &
        (all_lats >= lat_min) & (all_lats <= lat_max)
    )
    lons_s = all_lons[in_swath]
    lats_s = all_lats[in_swath]

    lon_idx = np.digitize(lons_s, lon_edges) - 1
    lat_idx = np.digitize(lats_s, lat_edges) - 1

    shape     = aws_coverage.shape
    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    covered = np.zeros(len(lons_s), dtype=bool)
    covered[in_bounds] = aws_coverage[lat_idx[in_bounds], lon_idx[in_bounds]]

    return lons_s[covered], lats_s[covered]


# ── binning ───────────────────────────────────────────────────────────────────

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


def bin_aws_channel(retrieval_ds, ch, lon_edges, lat_edges):
    lons = retrieval_ds.longitude[SCAN_START:SCAN_END].values.ravel()
    lats = retrieval_ds.latitude[SCAN_START:SCAN_END].values.ravel()
    sig  = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][SCAN_START:SCAN_END].values.ravel()
    bad  = retrieval_ds.flag_bad_data[SCAN_START:SCAN_END].values.ravel() != 0

    good = np.isfinite(lons) & np.isfinite(lats) & np.isfinite(sig) & ~bad
    lons, lats, sig = lons[good], lats[good], sig[good]

    cloud_flag = (sig > THRESHOLD).astype(float)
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


def compute_pair_masks(aws_bins, aws_coverage, shape):
    thick   = np.zeros(shape, dtype=bool)
    medium  = np.zeros(shape, dtype=bool)
    only_3x = np.zeros(shape, dtype=bool)

    for ch_4x, ch_3x in CHANNEL_PAIRS:
        has_4x = (aws_bins[ch_4x] == 1)
        has_3x = (aws_bins[ch_3x] == 1)
        thick   |= has_4x & has_3x
        medium  |= has_4x & ~has_3x
        only_3x |= has_3x & ~has_4x

    medium  &= ~thick
    only_3x &= ~thick & ~medium

    return {
        "thick":   thick   & aws_coverage,
        "medium":  medium  & aws_coverage,
        "3x_only": only_3x & aws_coverage,
    }


def compute_masks(retrieval_ds, ds_MTG, lon_edges, lat_edges, aws_coverage):
    aws_bins = {}
    all_chs  = set()
    for md in MASK_DEFS:
        all_chs.update(md["cloud_chs"])
        all_chs.update(md["nocld_chs"])
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        all_chs.add(ch_4x)
        all_chs.add(ch_3x)
    for ch in all_chs:
        aws_bins[ch] = bin_aws_channel(retrieval_ds, ch, lon_edges, lat_edges)

    lon_min, lon_max = lon_edges[0], lon_edges[-1]
    lat_min, lat_max = lat_edges[0], lat_edges[-1]
    mtg_lons, mtg_lats = mtg_ice_latlon(ds_MTG, lon_min, lon_max,
                                         lat_min, lat_max, aws_coverage,
                                         lon_edges, lat_edges)
    mtg_bin = bin_mtg(mtg_lons, mtg_lats, lon_edges, lat_edges)

    shape      = aws_coverage.shape
    pair_masks = compute_pair_masks(aws_bins, aws_coverage, shape)

    masks = []
    for md in MASK_DEFS:
        if md["pair_logic"] is not None:
            m = pair_masks[md["pair_logic"]]
        else:
            m = aws_coverage.copy()
            if md["cloud_chs"]:
                cloud_condition = np.zeros(shape, dtype=bool)
                for ch in md["cloud_chs"]:
                    cloud_condition |= (aws_bins[ch] == 1)
                m = m & cloud_condition
            for ch in md["nocld_chs"]:
                m = m & (aws_bins[ch] != 1)
            if md["mtg_ice"]:
                m = m & (mtg_bin == 1)
            if md["no_mtg_ice"]:
                m = m & (mtg_bin != 1)
        masks.append(m)

    return masks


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


# ── main ──────────────────────────────────────────────────────────────────────

# build MTG index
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

# load AWS data
retrieval_ds = xr.open_dataset(AWS_FILE)
scans        = retrieval_ds.scan.values

raw_lons = retrieval_ds.longitude[SCAN_START:SCAN_END].values
raw_lats = retrieval_ds.latitude[SCAN_START:SCAN_END].values

# find closest MTG file
mid_dt   = pd.Timestamp(scans[(SCAN_START + SCAN_END) // 2]).floor("s").to_pydatetime()
mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
if mtg_file is None:
    raise RuntimeError(f"No MTG file within 30 min of {mid_dt}")
print(f"Using MTG: {mtg_t}")

print(mtg_file)
ds_MTG = xr.open_dataset(mtg_file)

# compute bins and masks
lon_min, lon_max = np.nanmin(raw_lons), np.nanmax(raw_lons)
lat_min, lat_max = np.nanmin(raw_lats), np.nanmax(raw_lats)
lon_edges = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
lat_edges = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)

aws_coverage = get_aws_coverage_grid(retrieval_ds, lon_edges, lat_edges)
masks        = compute_masks(retrieval_ds, ds_MTG, lon_edges, lat_edges, aws_coverage)

lon_centres = (lon_edges[:-1] + lon_edges[1:]) / 2
lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
lon_grid, lat_grid = np.meshgrid(lon_centres, lat_centres)

# blend colours for subplot 3 - mixed masks
colors     = [MASK_DEFS[idx]["color"] for idx in SUBPLOT1_MASKS]
rgb_colors = [np.array(to_rgb(c)) for c in colors]
n_lat, n_lon = lat_grid.shape
rgb_sum    = np.zeros((n_lat, n_lon, 3))
mask_count = np.zeros((n_lat, n_lon))
for k, idx in enumerate(DEPTH_MASKS):
    m = masks[idx]
    rgb_sum[m]    += rgb_colors[k]
    mask_count[m] += 1
touched = mask_count > 0
blended = np.ones((n_lat, n_lon, 3))
blended[touched] = rgb_sum[touched] / mask_count[touched, np.newaxis]
rgba_depth = np.ones((n_lat, n_lon, 4))
rgba_depth[:, :, :3] = blended
rgba_depth[:, :, 3]  = np.where(touched, 1.0, 0.0)

# blend colours for subplot 3 - mixed masks
colors     = [MASK_DEFS[idx]["color"] for idx in SUBPLOT1_MASKS]
rgb_colors = [np.array(to_rgb(c)) for c in colors]
n_lat, n_lon = lat_grid.shape
rgb_sum    = np.zeros((n_lat, n_lon, 3))
mask_count = np.zeros((n_lat, n_lon))
for k, idx in enumerate(SUBPLOT1_MASKS):
    m = masks[idx]
    rgb_sum[m]    += rgb_colors[k]
    mask_count[m] += 1
touched = mask_count > 0
blended = np.ones((n_lat, n_lon, 3))
blended[touched] = rgb_sum[touched] / mask_count[touched, np.newaxis]
rgba = np.ones((n_lat, n_lon, 4))
rgba[:, :, :3] = blended
rgba[:, :, 3]  = np.where(touched, 1.0, 0.0)

# MTG phase for subplot 2
mtg_lons_plot, mtg_lats_plot, mtg_phase_plot = mtg_latlon_phase(ds_MTG)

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

start_dt = pd.Timestamp(scans[SCAN_START]).floor("s").to_pydatetime()
end_dt   = pd.Timestamp(scans[min(SCAN_END - 1, len(scans) - 1)]).floor("s").to_pydatetime()
extent   = [lon_min - 0.5, lon_max + 0.5, lat_min - 0.5, lat_max + 0.5]

# ── figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 9))
gs  = gridspec.GridSpec(1, 5, width_ratios=[2, 2, 2, 2, 1], wspace=0.08)
ax_depth = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
ax_height = fig.add_subplot(gs[1], projection=ccrs.PlateCarree())
ax1 = fig.add_subplot(gs[2], projection=ccrs.PlateCarree())
ax2 = fig.add_subplot(gs[3], projection=ccrs.PlateCarree())
ax3 = fig.add_subplot(gs[4])

# ── subplot 1: AWS cloud type mask - optical depth ────────────────────────────────────────────
style_ax(ax1, extent)
ax_depth.imshow(
    rgba_depth,
    origin="lower",
    extent=[lon_grid[0, 0], lon_grid[0, -1], lat_grid[0, 0], lat_grid[-1, 0]],
    transform=ccrs.PlateCarree(),
    aspect="equal",
    interpolation="none",
)
ax1.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax1.set_title(f"a) AWS cloud type mask\n"
              f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')} UTC",
              fontsize=12, loc="left")

# ── subplot 3: AWS cloud type mask ────────────────────────────────────────────
style_ax(ax1, extent)
ax1.imshow(
    rgba,
    origin="lower",
    extent=[lon_grid[0, 0], lon_grid[0, -1], lat_grid[0, 0], lat_grid[-1, 0]],
    transform=ccrs.PlateCarree(),
    aspect="equal",
    interpolation="none",
)
ax1.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax1.set_title(f"a) AWS cloud type mask\n"
              f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')} UTC",
              fontsize=12, loc="left")

# ── subplot 2: MTG cloud phase ────────────────────────────────────────────────
style_ax(ax2, extent, left_labels=False)
phase_cmap = ListedColormap(["#DDCC77", "#332288", "#CC6677"])
phase_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], ncolors=3)
ax2.pcolormesh(mtg_lons_plot, mtg_lats_plot,
               np.ma.masked_invalid(mtg_phase_plot),
               transform=ccrs.PlateCarree(),
               cmap=phase_cmap, norm=phase_norm,
               shading='nearest', rasterized=True)
ax2.plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
         color="k", linewidth=1.5, zorder=5)
ax2.set_title(f"b) MTG cloud phase\n{mtg_t.strftime('%H:%M:%S')} UTC",
              fontsize=12, loc="left")

# ── subplot 3: legend ─────────────────────────────────────────────────────────
ax3.axis("off")

aws_legend = [Patch(facecolor=MASK_DEFS[idx]["color"],
                    label=MASK_DEFS[idx]["long_label"],
                    edgecolor="lightgray", linewidth=0.5)
              for idx in SUBPLOT1_MASKS]

mtg_legend = [
    Patch(facecolor="#DDCC77", label="MTG liquid"),
    Patch(facecolor="#332288", label="MTG ice"),
    Patch(facecolor="#CC6677", label="MTG two-layer"),
]

ax3.legend(handles=aws_legend + [Patch(visible=False)] + mtg_legend,
           loc="center", fontsize=9, frameon=False)

fig.tight_layout()
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
plt.savefig(SAVE_PATH, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {SAVE_PATH}")

ds_MTG.close()
retrieval_ds.close()