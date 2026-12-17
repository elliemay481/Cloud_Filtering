"""
Find AWS swath segments where MTG sees mostly liquid cloud.

For every AWS L2 file in the chosen month, split the orbit into segments of
STEP scans (same as the comparison script). For each segment inside the MTG
view, take the closest MTG cloud product, select all MTG pixels that fall
inside the AWS swath segment, and count the cloud phases:

    1 = liquid, 2 = ice, 3 = two-layer

Fractions are relative to all MTG cloudy pixels in the segment and are
printed to the terminal. Segments that are mostly liquid with little ice or
two-layer cloud are plotted as two panels of equal size:
  a) MTG cloud phase with low liquid removed
  b) AWS cloud signal

The black outline marks the good-data part of the AWS swath. Bad AWS data
is not shown.

If CASE_FILE is set, only that single hand-picked case is plotted, with the
scan range and longitude limits given in the config.

Also writes (search mode only):
  - a CSV with the statistics of every segment
  - a text file listing MTG times that are needed but not on disk
"""

import os
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm, PowerNorm
from matplotlib.patches import Patch
import cmcrameri as cmcr
import cmocean as cmc

from cloud_filtering.analysis.MTG_utils import parse_sensing_start, get_closest_MTG

try:
    plt.style.use('../plotstyling.mplstyle')
except OSError:
    pass

# -- config -------------------------------------------------------------------

YEAR  = 2025
MONTH = 7

DATA_PATH    = "../../../DataStorage"
FIGURES_PATH = "../figures/retrievals_on_obs/MTG_liquid_segments"

# -- single case (temporary) --------------------------------------------------
# Set CASE_FILE to plot only one hand-picked case; set it to None to run the
# normal search over YEAR/MONTH.
CASE_FILE       = "l2_cloud_signal_20250705062003_20250705075707.nc"
CASE_SCANS      = (1520, 1800)    # scan range (start, end)
CASE_LON_EXTENT = (46.0, 56.0)    # map longitude limits (deg E); None = automatic

CHANNEL         = 33          # AWS channel to plot
STEP            = 300         # scans per segment
MTG_SUBSAMPLE   = 1
BIN_SIZE        = 0.3         # deg, grid used to define "inside the swath"
CLOUD_THRESHOLD = 1.0         # K, for the AWS cloudy fraction in the printout

# AWS cloud signal colour scale
SIG_GAMMA = 0.28
SIG_VMIN  = 0.0
SIG_VMAX  = 10.0
SIG_TICKS = [0, 0.5, 1, 2, 5, 10]

# figure layout (figure fractions)
FIG_SIZE     = (7, 7)
CBAR_OFFSET  = 0.07           # distance from bottom of map to colourbar
CBAR_HEIGHT  = 0.02
OUTLINE_LW   = 0.8            # linewidth of the swath outline
FONT_SIZE    = 12             # used for all text in the figure
BAD_COLOR    = "grey"         # bad AWS data

# only look at segments MTG can see
MAX_VZA_DEG      = 70.0
MIN_FRAC_IN_VIEW = 0.5        # fraction of good AWS pixels inside the MTG view

# liquid with cloud top above this height is counted separately, since
# low liquid gives little or no positive AWS signal. Liquid below this
# height is removed from the MTG panel.
LIQ_HIGH_CTH = 2000.0         # m

# plot criteria
MIN_CLOUDY_MTG     = 2000     # minimum MTG cloudy pixels in the segment
PLOT_LIQ_FRAC_MIN  = 0.7      # liquid / cloudy
PLOT_ICE_FRAC_MAX  = 0.1      # (ice + two-layer) / cloudy

MTG_SAT_LON   = 0.0
MTG_H_SAT     = 35786400.0
R_EARTH       = 6378137.0
MTG_CYCLE_MIN = 10

PHASE_COLORS = ["#DDCC77", "#332288", "#CC6677"]


# -- MTG geolocation (same as the comparison script) --------------------------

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


def parallax_correct(lats, lons, cth_m, sat_lon, h_sat, r_earth=6_371_000.0):
    lat_r  = np.deg2rad(lats)
    dlon_r = np.deg2rad(lons - sat_lon)
    cos_c  = np.clip(np.cos(lat_r) * np.cos(dlon_r), -1.0, 1.0)
    sin_c  = np.sqrt(np.maximum(1.0 - cos_c**2, 0.0))
    c      = np.arccos(cos_c)
    vza    = np.arctan2((r_earth + h_sat) * sin_c,
                        (r_earth + h_sat) * cos_c - r_earth)
    cth     = np.where(np.isfinite(cth_m) & (cth_m > 0), cth_m, 0.0)
    d_angle = (cth * np.tan(vza)) / r_earth
    frac    = np.where(c > 1e-9, d_angle / c, 0.0)
    return lats + frac * (0.0 - lats), lons + frac * (sat_lon - lons)


def load_mtg(ds_MTG):
    """Parallax-corrected 2D lat/lon, phase (NaN if not 1/2/3) and CTH."""
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)

    with np.errstate(invalid="ignore", divide="ignore"):
        lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)

        phase  = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE].astype(float)
        height = ds_MTG["retrieved_cloud_top_height"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE].astype(float)
        height = np.where((height > 0) & (height < 30000), height, np.nan)

        attrs = ds_MTG["mtg_geos_projection"].attrs
        lats, lons = parallax_correct(
            lats, lons, height,
            sat_lon=float(attrs["longitude_of_projection_origin"]),
            h_sat=float(attrs["perspective_point_height"]),
            r_earth=float(attrs["semi_major_axis"]))

    phase = np.where(np.isin(phase, [1, 2, 3]), phase, np.nan)
    return {
        "lat":   lats.astype(np.float32),
        "lon":   lons.astype(np.float32),
        "phase": phase.astype(np.float32),
        "cth":   height.astype(np.float32),
    }


# -- AWS helpers --------------------------------------------------------------

def file_date(fname):
    return datetime.strptime(fname[-32:-24], "%Y%m%d")


def mtg_vza(lats, lons):
    lat_r  = np.deg2rad(lats)
    dlon_r = np.deg2rad(lons - MTG_SAT_LON)
    cos_c  = np.clip(np.cos(lat_r) * np.cos(dlon_r), -1.0, 1.0)
    sin_c  = np.sqrt(np.maximum(1.0 - cos_c**2, 0.0))
    rs     = R_EARTH + MTG_H_SAT
    return np.rad2deg(np.arctan2(rs * sin_c, rs * cos_c - R_EARTH))


def coverage_grid(lons, lats, good, lon_edges, lat_edges):
    """Boolean grid of BIN_SIZE cells that contain good AWS pixels."""
    lon_idx = np.digitize(lons[good], lon_edges) - 1
    lat_idx = np.digitize(lats[good], lat_edges) - 1
    shape = (len(lat_edges) - 1, len(lon_edges) - 1)
    grid  = np.zeros(shape, dtype=bool)
    ok = (lon_idx >= 0) & (lon_idx < shape[1]) & (lat_idx >= 0) & (lat_idx < shape[0])
    grid[lat_idx[ok], lon_idx[ok]] = True
    return grid


# -- statistics ---------------------------------------------------------------

def segment_stats(mtg, lons, lats, good):
    """Count MTG phases inside the AWS swath segment."""
    lon_min, lon_max = np.min(lons[good]), np.max(lons[good])
    lat_min, lat_max = np.min(lats[good]), np.max(lats[good])
    lon_edges = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
    lat_edges = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)
    cov = coverage_grid(lons, lats, good, lon_edges, lat_edges)

    with np.errstate(invalid="ignore"):
        box = ((mtg["lon"] >= lon_min) & (mtg["lon"] <= lon_max) &
               (mtg["lat"] >= lat_min) & (mtg["lat"] <= lat_max))

    m_lon = mtg["lon"][box]
    m_lat = mtg["lat"][box]
    li = np.digitize(m_lon, lon_edges) - 1
    la = np.digitize(m_lat, lat_edges) - 1
    ok = (li >= 0) & (li < cov.shape[1]) & (la >= 0) & (la < cov.shape[0])
    inside = np.zeros(m_lon.size, dtype=bool)
    inside[ok] = cov[la[ok], li[ok]]

    phase = mtg["phase"][box][inside]
    cth   = mtg["cth"][box][inside]

    n_pix   = int(inside.sum())
    n_cloud = int(np.isfinite(phase).sum())
    n_liq   = int((phase == 1).sum())
    n_ice   = int((phase == 2).sum())
    n_two   = int((phase == 3).sum())
    with np.errstate(invalid="ignore"):
        n_liq_hi = int(((phase == 1) & (cth >= LIQ_HIGH_CTH)).sum())

    def frac(n):
        return n / n_cloud if n_cloud > 0 else np.nan

    return {
        "mtg_pixels":     n_pix,
        "mtg_cloudy":     n_cloud,
        "cloud_cover":    n_cloud / n_pix if n_pix > 0 else np.nan,
        "frac_liquid":    frac(n_liq),
        "frac_liquid_hi": frac(n_liq_hi),
        "frac_ice":       frac(n_ice),
        "frac_twolayer":  frac(n_two),
    }, box


# -- plotting -----------------------------------------------------------------

def good_swath_outline(raw_lons, raw_lats, bad):
    """Outline of the good-data part of the swath (first/last good FOV per scan)."""
    valid = np.isfinite(raw_lons) & np.isfinite(raw_lats) & ~bad
    rows  = np.where(valid.any(axis=1))[0]
    if rows.size == 0:
        return np.array([]), np.array([])

    v     = valid[rows]
    first = v.argmax(axis=1)                              # first good FOV per scan
    last  = v.shape[1] - 1 - v[:, ::-1].argmax(axis=1)    # last good FOV per scan

    r0, r1 = rows[0], rows[-1]
    lon = np.concatenate([
        raw_lons[rows, first],                          # left edge, top to bottom
        raw_lons[r1, first[-1]:last[-1] + 1],           # bottom scan line
        raw_lons[rows, last][::-1],                     # right edge, bottom to top
        raw_lons[r0, first[0]:last[0] + 1][::-1],       # top scan line
    ])
    lat = np.concatenate([
        raw_lats[rows, first],
        raw_lats[r1, first[-1]:last[-1] + 1],
        raw_lats[rows, last][::-1],
        raw_lats[r0, first[0]:last[0] + 1][::-1],
    ])
    return lon, lat


def style_ax(ax, extent, left_labels=True):
    ax.set_extent(extent)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, zorder=3)
    ax.add_feature(cfeature.LAND,      facecolor="lightgray", alpha=0.4, zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="white",     zorder=0)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="gray",
                      alpha=0.5, linestyle="--")
    gl.top_labels = gl.right_labels = False
    gl.left_labels = left_labels
    gl.xlabel_style = gl.ylabel_style = {"size": FONT_SIZE}


def plot_segment(raw_lons, raw_lats, sig, bad, mtg, box, rec, out, lon_extent=None):
    lons = np.where(np.isfinite(raw_lons), raw_lons, 0.0)
    lats = np.where(np.isfinite(raw_lats), raw_lats, 0.0)
    extent = [np.nanmin(raw_lons), np.nanmax(raw_lons),
              np.nanmin(raw_lats), np.nanmax(raw_lats)]
    if lon_extent is not None:
        extent[0], extent[1] = lon_extent

    # Two map axes in one gridspec row. Neither has a colourbar attached,
    # so both get exactly the same size. The colourbar and legend are added
    # afterwards as separate axes / anchored below the maps.
    fig = plt.figure(figsize=FIG_SIZE)
    gs  = fig.add_gridspec(1, 2, left=0.06, right=0.98, top=0.90, bottom=0.18,
                           wspace=0.08)
    ax_mtg = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax_sig = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    style_ax(ax_mtg, extent, left_labels=True)
    style_ax(ax_sig, extent, left_labels=False)

    # a) MTG phase with low liquid removed, cropped to the segment box
    rows = np.where(box.any(axis=1))[0]
    cols = np.where(box.any(axis=0))[0]
    if rows.size and cols.size:
        r0, r1 = max(rows[0] - 20, 0), rows[-1] + 21
        c0, c1 = max(cols[0] - 20, 0), cols[-1] + 21
        m_lon = mtg["lon"][r0:r1, c0:c1]
        m_lat = mtg["lat"][r0:r1, c0:c1]
        m_cth = mtg["cth"][r0:r1, c0:c1]
        m_ph  = mtg["phase"][r0:r1, c0:c1].copy()
        bad_c = ~np.isfinite(m_lon) | ~np.isfinite(m_lat)
        m_ph[bad_c] = np.nan

        # remove liquid with cloud top below LIQ_HIGH_CTH (or no valid height)
        with np.errstate(invalid="ignore"):
            low_liq = (m_ph == 1) & ~(m_cth >= LIQ_HIGH_CTH)
        m_ph[low_liq] = np.nan

        ax_mtg.pcolormesh(np.where(bad_c, 0.0, m_lon), np.where(bad_c, 0.0, m_lat),
                          np.ma.masked_invalid(m_ph),
                          transform=ccrs.PlateCarree(),
                          cmap=ListedColormap(PHASE_COLORS),
                          norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], ncolors=3),
                          shading="nearest", rasterized=True)
    ax_mtg.set_title(f"a) MTG, liquid tops above {LIQ_HIGH_CTH/1000:g} km",
                     fontsize=FONT_SIZE, loc="left")

    # b) AWS cloud signal (bad data not plotted)
    sig_cmap = cmcr.cm.batlowW_r
    sig_norm = PowerNorm(gamma=SIG_GAMMA, vmin=SIG_VMIN, vmax=SIG_VMAX)
    # NaN cloud signal without a bad-data flag (e.g. surface-filtered for this
    # channel) is drawn in the first colour of the colourmap
    no_retr  = ~np.isfinite(sig) & ~bad & np.isfinite(raw_lons) & np.isfinite(raw_lats)
    sig_plot = np.where(no_retr, SIG_VMIN, sig)
    sig_plot = np.where(bad, np.nan, sig_plot)
    pcm = ax_sig.pcolormesh(lons, lats, np.ma.masked_invalid(sig_plot),
                            transform=ccrs.PlateCarree(), cmap=sig_cmap, norm=sig_norm)
    # all bad data in grey
    #if bad.any():
    #    ax_sig.pcolormesh(lons, lats,
    #                      np.ma.masked_invalid(np.where(bad, 0.0, np.nan)),
    #                      transform=ccrs.PlateCarree(),
    #                      cmap=ListedColormap([BAD_COLOR]))
    ax_sig.set_title(f"b) AWS{CHANNEL} cloud signal", fontsize=FONT_SIZE, loc="left")

    # outline of the good-data part of the swath
    g_lon, g_lat = good_swath_outline(raw_lons, raw_lats, bad)
    for ax in (ax_mtg, ax_sig):
        ax.plot(g_lon, g_lat, transform=ccrs.PlateCarree(),
                color="k", linewidth=OUTLINE_LW, zorder=5)

    # draw once so cartopy applies the map aspect and the axes positions are final
    fig.canvas.draw()
    pos_sig = ax_sig.get_position()
    pos_mtg = ax_mtg.get_position()
    y_cbar  = pos_sig.y0 - CBAR_OFFSET

    # colourbar: same width as the AWS map, placed below it
    cax = fig.add_axes([pos_sig.x0, y_cbar, pos_sig.width, CBAR_HEIGHT])
    cb  = fig.colorbar(pcm, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks(SIG_TICKS)
    cb.set_ticklabels([f"{t:g}" for t in SIG_TICKS])
    cb.ax.tick_params(labelsize=FONT_SIZE)
    cb.set_label("Cloud signal (K)", fontsize=FONT_SIZE)

    # phase legend: centred below the MTG map, level with the colourbar.
    # Legends fill column by column, so with ncol=2 this order gives
    #   row 1: Ice, Two-layer
    #   row 2: Liquid
    ax_mtg.legend(handles=[
        Patch(facecolor=PHASE_COLORS[1], label="Ice"),
        Patch(facecolor=PHASE_COLORS[0], label="Liquid"),
        Patch(facecolor=PHASE_COLORS[2], label="Two-layer"),
    ], loc="center", ncol=2, frameon=False, fontsize=FONT_SIZE,
       bbox_transform=fig.transFigure,
       bbox_to_anchor=(pos_mtg.x0 + pos_mtg.width / 2, y_cbar + CBAR_HEIGHT / 2))

    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# -- main ---------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(FIGURES_PATH, exist_ok=True)

    # index MTG files by time
    mtg_files = {}
    for nc_file in glob.glob(f"{DATA_PATH}/MTG/**/*.nc", recursive=True):
        t = parse_sensing_start(os.path.dirname(nc_file))
        if t is not None:
            mtg_files[t] = nc_file
    mtg_times_arr = np.array(sorted(mtg_files.keys()))
    print(f"Indexed {len(mtg_files)} MTG files")

    # -- single hand-picked case ----------------------------------------------
    if CASE_FILE is not None:
        fname = os.path.join(DATA_PATH, "AWS", "l2_cloud_signal", CASE_FILE)
        ds = xr.open_dataset(fname)
        sl = slice(*CASE_SCANS)
        sig   = ds[f"Ta_CloudSignal_AWS{CHANNEL}_mean"].values[sl]
        lats  = ds.latitude.values[sl]
        lons  = ds.longitude.values[sl]
        bad   = ds.flag_bad_data.values[sl] != 0
        scans = ds.scan.values[sl]
        ds.close()

        good   = np.isfinite(lats) & np.isfinite(lons) & ~bad
        t0     = pd.Timestamp(scans[0]).floor("s").to_pydatetime()
        t1     = pd.Timestamp(scans[-1]).floor("s").to_pydatetime()
        mid_dt = pd.Timestamp(scans[len(scans) // 2]).floor("s").to_pydatetime()

        mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
        if mtg_file is None:
            raise SystemExit(f"No MTG file near {mid_dt}")
        with xr.open_dataset(mtg_file) as ds_MTG:
            mtg = load_mtg(ds_MTG)

        stats, box = segment_stats(mtg, lons, lats, good)
        rec = {"time_mid": mid_dt, "mtg_time": mtg_t, **stats}

        print(f"AWS scans {CASE_SCANS[0]}-{CASE_SCANS[1]}: "
              f"{t0:%Y-%m-%d %H:%M:%S} to {t1:%H:%M:%S} UTC (mid {mid_dt:%H:%M:%S})")
        print(f"MTG: {mtg_t:%Y-%m-%d %H:%M:%S} UTC  ({os.path.basename(mtg_file)})")
        print(f"liq {stats['frac_liquid']:.2f} (hi {stats['frac_liquid_hi']:.2f})  "
              f"ice {stats['frac_ice']:.2f}  two-layer {stats['frac_twolayer']:.2f}")

        out = os.path.join(
            FIGURES_PATH,
            f"case_{mid_dt:%Y%m%dT%H%M%S}_scans{CASE_SCANS[0]}-{CASE_SCANS[1]}_AWS{CHANNEL}.png")
        plot_segment(lons, lats, sig, bad, mtg, box, rec, out, lon_extent=CASE_LON_EXTENT)
        print(f"Saved {out}")
        raise SystemExit(0)

    # -- search over YEAR / MONTH ---------------------------------------------
    files = sorted(glob.glob(f"{DATA_PATH}/AWS/l2_cloud_signal/l2_cloud_signal_*.nc"))
    files = [f for f in files
             if file_date(f).year == YEAR and file_date(f).month == MONTH]
    print(f"Found {len(files)} AWS files for {YEAR}-{MONTH:02d}")

    var = f"Ta_CloudSignal_AWS{CHANNEL}_mean"
    records = []
    missing_mtg = set()
    current_mtg_file, mtg = None, None

    for fname in files:
        print(f"\n{os.path.basename(fname)}")
        ds = xr.open_dataset(fname)
        sig_all  = ds[var].values
        lats_all = ds.latitude.values
        lons_all = ds.longitude.values
        bad_all  = ds.flag_bad_data.values != 0
        scans    = ds.scan.values
        ds.close()

        for i in range(0, sig_all.shape[0], STEP):
            sl = slice(i, i + STEP)
            lats, lons = lats_all[sl], lons_all[sl]
            sig, bad   = sig_all[sl], bad_all[sl]
            good = np.isfinite(lats) & np.isfinite(lons) & ~bad
            if good.sum() == 0:
                continue

            with np.errstate(invalid="ignore"):
                in_view = mtg_vza(lats[good], lons[good]) < MAX_VZA_DEG
            if in_view.mean() < MIN_FRAC_IN_VIEW:
                continue

            chunk  = scans[sl]
            mid_dt = pd.Timestamp(chunk[len(chunk) // 2]).floor("s").to_pydatetime()

            mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)
            if mtg_file is None:
                slot = pd.Timestamp(mid_dt).round(f"{MTG_CYCLE_MIN}min").to_pydatetime()
                missing_mtg.add(slot)
                print(f"  scans {i:5d}-{i+STEP:5d}  {mid_dt:%H:%M}  no MTG file "
                      f"(need {slot:%Y-%m-%d %H:%M})")
                continue

            if mtg_file != current_mtg_file:
                with xr.open_dataset(mtg_file) as ds_MTG:
                    mtg = load_mtg(ds_MTG)
                current_mtg_file = mtg_file

            stats, box = segment_stats(mtg, lons, lats, good)

            aws_ok = good & np.isfinite(sig)
            frac_aws_cloud = (np.mean(sig[aws_ok] > CLOUD_THRESHOLD)
                              if aws_ok.any() else np.nan)

            rec = {"file": fname, "scan_start": i, "time_mid": mid_dt,
                   "mtg_time": mtg_t, "mtg_file": mtg_file,
                   "frac_aws_cloudy": frac_aws_cloud, **stats}
            records.append(rec)

            print(f"  scans {i:5d}-{i+STEP:5d}  {mid_dt:%H:%M}  MTG {mtg_t:%H:%M}  "
                  f"cloudy px {stats['mtg_cloudy']:7d}  "
                  f"cover {stats['cloud_cover']:.2f}  "
                  f"liq {stats['frac_liquid']:.2f} "
                  f"(hi {stats['frac_liquid_hi']:.2f})  "
                  f"ice {stats['frac_ice']:.2f}  "
                  f"two-layer {stats['frac_twolayer']:.2f}  "
                  f"AWS{CHANNEL} cloudy {frac_aws_cloud:.2f}")

            ice_like = stats["frac_ice"] + stats["frac_twolayer"]
            if (stats["mtg_cloudy"] >= MIN_CLOUDY_MTG
                    and stats["frac_liquid"] >= PLOT_LIQ_FRAC_MIN
                    and ice_like <= PLOT_ICE_FRAC_MAX):
                out = os.path.join(
                    FIGURES_PATH,
                    f"liquid_{mid_dt:%Y%m%dT%H%M%S}_scan{i}_AWS{CHANNEL}.png")
                plot_segment(lons, lats, sig, bad, mtg, box, rec, out)
                print(f"    -> plotted {os.path.basename(out)}")

    if records:
        df = pd.DataFrame(records).sort_values("frac_liquid", ascending=False)
        csv_out = os.path.join(FIGURES_PATH, f"mtg_phase_fractions_{YEAR}{MONTH:02d}.csv")
        df.to_csv(csv_out, index=False)
        print(f"\nWrote statistics for {len(df)} segments to {csv_out}")

    if missing_mtg:
        miss_out = os.path.join(FIGURES_PATH, f"missing_mtg_{YEAR}{MONTH:02d}.txt")
        with open(miss_out, "w") as fh:
            for t in sorted(missing_mtg):
                fh.write(f"{t:%Y-%m-%d %H:%M}\n")
        print(f"{len(missing_mtg)} MTG times needed but not on disk, listed in {miss_out}")