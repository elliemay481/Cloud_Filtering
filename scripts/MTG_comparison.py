import os
import glob
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm

from cloud_filtering.analysis.MTG_utils import (
    parse_sensing_start, get_closest_MTG, get_mtg_lonlat_bounds
)

plt.style.use('../plotstyling.mplstyle')

# ── config ────────────────────────────────────────────────────────────────────

TARGET_DATE        = datetime(2025, 6, 5)
STEP               = 300
MTG_SUBSAMPLE      = 1
BIN_SIZE           = 0.2
CLOUD_THRESHOLD    = 1.0
COMPARISON_CHANNEL = 43

AWS_CHANNELS = [31, 32, 33, 34, 35, 36, 41, 42, 43, 44]
GROUP3       = [36, 35, 34, 33, 32, 31]
GROUP4       = [41, 42, 43, 44]

DATA_PATH    = "../../../DataStorage"
FIGURES_PATH = "../figures/retrievals_on_obs/MTG_comparison"

PANEL_LABELS = "abcdefghijklmnopqrstuvwxyz"

sig_cmap = "RdBu_r"
sig_norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=5)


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


# Parallax-corrected MTG geolocation.
# Drop-in replacements for mtg_latlon_phase and mtg_ice_latlon.
# project_scan_angles_to_coords stays exactly as it is in your script.

import numpy as np


def parallax_correct(lats, lons, cth_m, sat_lon, h_sat,
                     r_earth=6_371_000.0):
    """
    Shift cloud pixel coordinates toward the sub-satellite point to
    compensate for parallax displacement.

    lats, lons : degrees (any shape)
    cth_m      : cloud top height in metres, same shape; NaN or <=0 -> no shift
    sat_lon    : sub-satellite longitude in degrees (0.0 for MTG)
    h_sat      : satellite height above the ellipsoid in metres
                 (perspective_point_height from mtg_geos_projection)

    Returns (lats_corrected, lons_corrected).
    """
    lat_r  = np.deg2rad(lats)
    dlon_r = np.deg2rad(lons - sat_lon)

    # angular distance (at Earth centre) from pixel to sub-satellite point
    cos_c = np.cos(lat_r) * np.cos(dlon_r)
    cos_c = np.clip(cos_c, -1.0, 1.0)
    sin_c = np.sqrt(np.maximum(1.0 - cos_c**2, 0.0))
    c     = np.arccos(cos_c)

    # viewing zenith angle at the pixel
    vza = np.arctan2((r_earth + h_sat) * sin_c,
                     (r_earth + h_sat) * cos_c - r_earth)

    # horizontal displacement, expressed as an angle at Earth centre
    cth = np.where(np.isfinite(cth_m) & (cth_m > 0), cth_m, 0.0)
    d_angle = (cth * np.tan(vza)) / r_earth

    # fraction of the way from the pixel to the sub-satellite point
    frac = np.where(c > 1e-9, d_angle / c, 0.0)

    # linear interpolation toward the sub-satellite point (lat 0, sat_lon);
    # fine for shifts of a few tens of km
    lats_c = lats + frac * (0.0 - lats)
    lons_c = lons + frac * (sat_lon - lons)
    return lats_c, lons_c


def _mtg_geolocate_corrected(ds_MTG):
    """
    Project the fixed grid to lat/lon and apply the parallax correction
    using retrieved_cloud_top_height. Returns lats, lons (parallax-
    corrected where a valid cloud height exists), plus the raw phase and
    height arrays. Off-disk pixels keep NaN coordinates here; callers
    decide how to fill them.
    """
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)
    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

    phase  = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    height = ds_MTG["retrieved_cloud_top_height"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]
    height = height.astype(float)

    # guard against fill values slipping through as huge numbers:
    # anything outside a physical range is treated as no-cloud
    height = np.where((height > 0) & (height < 30000), height, np.nan)

    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    sat_lon = float(proj_attrs["longitude_of_projection_origin"])
    h_sat   = float(proj_attrs["perspective_point_height"])
    r_eq    = float(proj_attrs["semi_major_axis"])

    lats_c, lons_c = parallax_correct(lats, lons, height,
                                      sat_lon=sat_lon, h_sat=h_sat,
                                      r_earth=r_eq)

    return lats_c, lons_c, phase, height


def mtg_latlon_phase(ds_MTG):
    lats, lons, phase, height = _mtg_geolocate_corrected(ds_MTG)

    phase = phase.astype(float)

    # mask liquid (phase 1) below 3000 m
    phase = np.where((phase == 1) & (height < 3000), np.nan, phase)

    # mask invalid phases
    phase = np.where(np.isin(phase, [1, 2, 3]), phase, np.nan)

    phase[~np.isfinite(lons) | ~np.isfinite(lats)] = np.nan
    lons = np.where(np.isfinite(lons), lons, 0.0)
    lats = np.where(np.isfinite(lats), lats, 0.0)

    return lons, lats, phase


def mtg_phase_latlon(ds_MTG, lon_min, lon_max, lat_min, lat_max,
                     aws_coverage, phases=(2, 3)):
    lats, lons, phase, height = _mtg_geolocate_corrected(ds_MTG)

    sel_mask = np.isin(phase, list(phases)) & np.isfinite(lons) & np.isfinite(lats)

    all_lons = lons[sel_mask]
    all_lats = lats[sel_mask]

    in_swath = (
        (all_lons >= lon_min) & (all_lons <= lon_max) &
        (all_lats >= lat_min) & (all_lats <= lat_max)
    )
    lons_s = all_lons[in_swath]
    lats_s = all_lats[in_swath]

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


# ── binning ───────────────────────────────────────────────────────────────────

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


def bin_aws_channel(retrieval_ds, i, lon_edges, lat_edges):
    lons = retrieval_ds.longitude[i:i+STEP].values.ravel()
    lats = retrieval_ds.latitude[i:i+STEP].values.ravel()
    sig  = retrieval_ds[f"Ta_CloudSignal_AWS{COMPARISON_CHANNEL}_mean"][i:i+STEP].values.ravel()
    bad  = retrieval_ds.flag_bad_data[i:i+STEP].values.ravel() != 0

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

def style_ax(ax, extent, left_labels=True, bottom_labels=True):
    ax.set_extent(extent)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, zorder=3)
    ax.add_feature(cfeature.LAND,      facecolor="lightgray", alpha=0.4, zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="white",     zorder=0)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray',
                      alpha=0.5, linestyle='--')
    gl.top_labels   = False
    gl.right_labels = False
    gl.left_labels  = left_labels
    gl.bottom_labels = bottom_labels
    gl.xlabel_style = gl.ylabel_style = {'size': 14}

def create_plot(cloud_masks, surface_masks, retrieval_ds, ds_MTG, bad_mask, i):

    n_cols = 6
    fig = plt.figure(figsize=(19, 9))
    gs  = gridspec.GridSpec(
        3, n_cols,
        height_ratios=[1, 1, 0.12],
        hspace=0.35, wspace=0.1
    )

    # map axes — rows 0 and 1
    axes_2d = np.array([
        [fig.add_subplot(gs[r, c], projection=ccrs.PlateCarree())
         for c in range(n_cols)]
        for r in range(2)
    ])

    # legend axes — row 2
    leg_axes = [fig.add_subplot(gs[2, c]) for c in range(n_cols)]
    for ax in leg_axes:
        ax.axis("off")

    raw_lons = retrieval_ds.longitude[i:i+STEP].values
    raw_lats = retrieval_ds.latitude[i:i+STEP].values
    lons = np.where(np.isfinite(raw_lons), raw_lons, 0.0)
    lats = np.where(np.isfinite(raw_lats), raw_lats, 0.0)
    extent = [np.nanmin(raw_lons), np.nanmax(raw_lons),
              np.nanmin(raw_lats), np.nanmax(raw_lats)]

    mtg_col  = len(GROUP4)
    comp_col = n_cols - 1

    all_aws_axes = (
        list(zip([0]*len(GROUP3), range(len(GROUP3)))) +
        list(zip([1]*len(GROUP4), range(len(GROUP4))))
    )
    for col, ch in enumerate(GROUP3):
        style_ax(axes_2d[0, col], extent,
                 left_labels=(col == 0), bottom_labels=False)

    for col, ch in enumerate(GROUP4):
        style_ax(axes_2d[1, col], extent,
                 left_labels=(col == 0), bottom_labels=True)

    style_ax(axes_2d[1, mtg_col],  extent, left_labels=False, bottom_labels=True)
    style_ax(axes_2d[1, comp_col], extent, left_labels=False, bottom_labels=True)

    # ── shared bad-data mask ──────────────────────────────────────────────────
    bad_masked = np.ma.masked_invalid(np.where(bad_mask, 0.0, np.nan))

    # define signal colormap once, used by all AWS panels
    sig_vmin, sig_vmax = -2, 10

    def plot_swath_panel(ax, data_arr, surface_mask_ch):
        pcm = ax.pcolormesh(lons, lats, np.ma.masked_invalid(data_arr),
                            transform=ccrs.PlateCarree(),
                            cmap=sig_cmap, norm=sig_norm)
        #if surface_mask_ch.any():
        #    ax.pcolormesh(lons, lats,
        #                  np.ma.masked_invalid(np.where(surface_mask_ch, 0.0, np.nan)),
        #                  transform=ccrs.PlateCarree(),
        #                  cmap=ListedColormap(["indianred"]))
        ax.pcolormesh(lons, lats, bad_masked,
                      transform=ccrs.PlateCarree(),
                      cmap=ListedColormap(["grey"]))
        return pcm

    for col, ch in enumerate(GROUP3):
        data_arr = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][i:i+STEP].values
        pcm = plot_swath_panel(axes_2d[0, col], data_arr, surface_masks[ch])
        axes_2d[0, col].set_title(
            f"{PANEL_LABELS[col]}) AWS{ch}", fontsize=16, loc="left")

    for col, ch in enumerate(GROUP4):
        data_arr = retrieval_ds[f"Ta_CloudSignal_AWS{ch}_mean"][i:i+STEP].values
        pcm = plot_swath_panel(axes_2d[1, col], data_arr, surface_masks[ch])
        axes_2d[1, col].set_title(
            f"{PANEL_LABELS[len(GROUP3) + col]}) AWS{ch}", fontsize=16, loc="left")

    # ── MTG panel ─────────────────────────────────────────────────────────────
    ax_mtg = axes_2d[1, mtg_col]
    ax_mtg.set_title(
        f"{PANEL_LABELS[len(GROUP3) + len(GROUP4)]}) MTG cloud phase",
        fontsize=16, loc="left")

    mtg_lons_plot, mtg_lats_plot, mtg_phase_plot = mtg_latlon_phase(ds_MTG)
    phase_cmap = ListedColormap(["#DDCC77", "#332288", "#CC6677"])
    phase_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], ncolors=3)
    ax_mtg.pcolormesh(mtg_lons_plot, mtg_lats_plot,
                      np.ma.masked_invalid(mtg_phase_plot),
                      transform=ccrs.PlateCarree(),
                      cmap=phase_cmap, norm=phase_norm,
                      shading='nearest', rasterized=True)

    # ── comparison panel ──────────────────────────────────────────────────────
    ax_comp = axes_2d[1, comp_col]
    ax_comp.set_title(
        f"{PANEL_LABELS[len(GROUP3) + len(GROUP4) + 1]}) AWS{COMPARISON_CHANNEL} vs MTG ice",
        fontsize=16, loc="left")

    lon_min, lon_max = np.nanmin(raw_lons), np.nanmax(raw_lons)
    lat_min, lat_max = np.nanmin(raw_lats), np.nanmax(raw_lats)
    lon_edges    = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
    lat_edges    = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)
    aws_coverage = get_aws_coverage_grid(retrieval_ds, i, lon_edges, lat_edges)
    #mtg_lons_bin, mtg_lats_bin = mtg_ice_latlon(
    #    ds_MTG, lon_min, lon_max, lat_min, lat_max, aws_coverage
    #)
    #aws_bin = bin_aws_channel(retrieval_ds, i, lon_edges, lat_edges)
    #mtg_bin = bin_mtg(mtg_lons_bin, mtg_lats_bin, lon_edges, lat_edges)

    mtg_lons_bin, mtg_lats_bin = mtg_phase_latlon(
        ds_MTG, lon_min, lon_max, lat_min, lat_max, aws_coverage, phases=(2, 3)
    )
    mtg_lons_all, mtg_lats_all = mtg_phase_latlon(
        ds_MTG, lon_min, lon_max, lat_min, lat_max, aws_coverage, phases=(1, 2, 3)
    )
    aws_bin     = bin_aws_channel(retrieval_ds, i, lon_edges, lat_edges)
    mtg_bin     = bin_mtg(mtg_lons_bin, mtg_lats_bin, lon_edges, lat_edges)
    mtg_bin_all = bin_mtg(mtg_lons_all, mtg_lats_all, lon_edges, lat_edges)

    lon_centres = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
    lon_grid, lat_grid = np.meshgrid(lon_centres, lat_centres)

    both_valid = np.isfinite(aws_bin)
    both_yes   = both_valid & (aws_bin == 1) & (mtg_bin == 1)
    aws_only   = both_valid & (aws_bin == 1) & (mtg_bin == 0)
    mtg_only   = both_valid & (aws_bin == 0) & (mtg_bin == 1)

    comparison = np.full(aws_bin.shape, np.nan)
    comparison[both_yes] = 1
    comparison[aws_only] = 2
    comparison[mtg_only] = 3

    comp_cmap = ListedColormap(["grey", "#B6DEBE", "#FFBCB0"])
    comp_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], ncolors=3)
    ax_comp.pcolormesh(lon_grid, lat_grid, np.ma.masked_invalid(comparison),
                       transform=ccrs.PlateCarree(),
                       cmap=comp_cmap, norm=comp_norm,
                       shading='nearest')

    # ── swath outline ─────────────────────────────────────────────────────────
    valid = np.isfinite(raw_lons) & np.isfinite(raw_lats)
    swath_lon = np.concatenate([
        raw_lons[:, 0][valid[:, 0]],   raw_lons[-1, :][valid[-1, :]],
        raw_lons[:, -1][valid[:, -1]][::-1], raw_lons[0, ::-1][valid[0, ::-1]],
    ])
    swath_lat = np.concatenate([
        raw_lats[:, 0][valid[:, 0]],   raw_lats[-1, :][valid[-1, :]],
        raw_lats[:, -1][valid[:, -1]][::-1], raw_lats[0, ::-1][valid[0, ::-1]],
    ])
    for row, col in all_aws_axes:
        axes_2d[row, col].plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
                               color="k", linewidth=1.5, zorder=5)
    axes_2d[1, mtg_col].plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
                              color="k", linewidth=1.5, zorder=5)
    axes_2d[1, comp_col].plot(swath_lon, swath_lat, transform=ccrs.PlateCarree(),
                               color="k", linewidth=1.5, zorder=5)

    # ── legend row ────────────────────────────────────────────────────────────
    # MTG legend — col 4


    leg_axes[mtg_col].legend(handles=[
        Patch(facecolor="#DDCC77", label="Liquid"),
        Patch(facecolor="#332288", label="Ice"),
        Patch(facecolor="#CC6677", label="Two-layer"),
    ], loc="center", ncol=3, fontsize=13, frameon=False,
    bbox_transform=fig.transFigure,
    bbox_to_anchor=(0.51, 0.15))

    # comparison legend + stat — col 5
    n_aws_cloud     = both_yes.sum() + aws_only.sum()
    p_mtg_given_aws = both_yes.sum() / n_aws_cloud if n_aws_cloud > 0 else np.nan
    leg_axes[comp_col].legend(handles=[
        Patch(facecolor="grey", label="Both"),
        Patch(facecolor="#B6DEBE", label="AWS only"),
        Patch(facecolor="#FFBCB0", label="MTG ice only"),
    ], loc="center left", ncol=3, fontsize=13, frameon=False,
    bbox_transform=fig.transFigure,
    bbox_to_anchor=(0.65, 0.15))

    leg_axes[comp_col].text(
        0.75, 0.1,
        f"P(MTG ice $|$ AWS{COMPARISON_CHANNEL} cloud) = {p_mtg_given_aws:.2f}",
        transform=fig.transFigure,
        fontsize=13, verticalalignment='bottom',
    )

    # all-cloud (liquid + ice + two-layer) contingency
    both_yes_all = both_valid & (aws_bin == 1) & (mtg_bin_all == 1)
    aws_only_all = both_valid & (aws_bin == 1) & (mtg_bin_all == 0)
    mtg_only_all = both_valid & (aws_bin == 0) & (mtg_bin_all == 1)
    
    def _cond_prob(n_joint, n_given):
        return n_joint / n_given if n_given > 0 else np.nan
    
    n_aws            = both_yes.sum() + aws_only.sum()          # same denominator both ways
    n_mtg_ice        = both_yes.sum() + mtg_only.sum()
    n_mtg_all        = both_yes_all.sum() + mtg_only_all.sum()
    
    p_mtg_ice_given_aws = _cond_prob(both_yes.sum(),     n_aws)
    p_mtg_all_given_aws = _cond_prob(both_yes_all.sum(), n_aws)
    p_aws_given_mtg_ice = _cond_prob(both_yes.sum(),     n_mtg_ice)
    p_aws_given_mtg_all = _cond_prob(both_yes_all.sum(), n_mtg_all)
    
    print(f"    P(MTG ice | AWS{COMPARISON_CHANNEL})   = {p_mtg_ice_given_aws:.3f}  (n={n_aws})")
    print(f"    P(MTG cloud | AWS{COMPARISON_CHANNEL}) = {p_mtg_all_given_aws:.3f}  (n={n_aws})")
    print(f"    P(AWS{COMPARISON_CHANNEL} | MTG ice)   = {p_aws_given_mtg_ice:.3f}  (n={n_mtg_ice})")
    print(f"    P(AWS{COMPARISON_CHANNEL} | MTG cloud) = {p_aws_given_mtg_all:.3f}  (n={n_mtg_all})")

    # colorbar spanning cols 0–3 in the legend row
    # merge those axes into one for the colorbar
    cbar_ax = fig.add_axes([
        axes_2d[1, 0].get_position().x0,       # left edge of col 0
        leg_axes[0].get_position().y0 + 0.035,  # just inside legend row
        axes_2d[1, 1].get_position().x1 - axes_2d[1, 0].get_position().x0,  # width
        0.015                                   # height
    ])
    sm = plt.cm.ScalarMappable(cmap=sig_cmap, norm=sig_norm)
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="both")
    cb.set_label("Cloud signal (K)", fontsize=13)
    cb.ax.tick_params(labelsize=11)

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
    print(f"Indexed MTG: {t} | bounds: {bounds}")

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

for f, retrieval_filename in enumerate(retrieval_files):
    print(f)
    if f < 6:
        continue
    print(f"\n{'='*60}\nProcessing: {retrieval_filename}")
    retrieval_ds = xr.open_dataset(retrieval_filename)
    datetime_str = retrieval_filename[-32:-3]
    scans        = retrieval_ds.scan.values

    for i in range(0, len(scans), STEP):
        if i < 500:
            continue
        chunk  = scans[i:i+STEP]
        mid_dt = pd.Timestamp(chunk[len(chunk)//2]).floor("s").to_pydatetime()

        mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
        print(mtg_file)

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

        
        bad_mask = retrieval_ds.flag_bad_data[i:i+STEP].values != 0

        cloud_masks   = {}
        surface_masks = {}
        for ch in AWS_CHANNELS:
            var_name          = f"Ta_CloudSignal_AWS{ch}_mean"
            nan_mask_ch       = np.isnan(retrieval_ds[var_name][i:i+STEP].values)
            surface_masks[ch] = nan_mask_ch & ~bad_mask
            cloud_masks[ch]   = ~surface_masks[ch] & (
                retrieval_ds[var_name][i:i+STEP].values > 1
            )

        fig = create_plot(cloud_masks, surface_masks, retrieval_ds,
                          ds_MTG_cached, bad_mask, i)
        plt.savefig(
            f"{FIGURES_PATH}/cloud_filtered_and_MTG_{datetime_str}_{i}_{i+STEP}_with43.png",
            dpi=300, bbox_inches="tight", facecolor="white"
        )
        plt.close(fig)
        print(f"  Saved chunk {i}")

    retrieval_ds.close()

if ds_MTG_cached is not None:
    ds_MTG_cached.close()
