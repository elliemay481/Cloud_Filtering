import os
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr

from cloud_filtering.analysis.MTG_utils import (
    parse_sensing_start, get_closest_MTG, get_mtg_lonlat_bounds
)

# ── config ────────────────────────────────────────────────────────────────────

TARGET_DATE        = datetime(2025, 6, 5)
STEP               = 300
MTG_SUBSAMPLE      = 1
BIN_SIZE           = 0.2
CLOUD_THRESHOLD    = 1.0
COMPARISON_CHANNEL = 31

# geographic region of interest, expressed as a union of rectangular boxes:
# (lon_min, lon_max, lat_min, lat_max)
REGIONS = [
    (-60.0, 60.0, -30.0,  30.0),   # wide equatorial band
    (-30.0, 30.0,  30.0,  60.0),   # northern extension
    (-30.0, 30.0, -60.0, -30.0),   # southern extension
]

# bounding envelope of all regions combined (used for bin edges and for a
# cheap first-pass overlap check before doing the precise per-point test)
LON_MIN = min(r[0] for r in REGIONS)
LON_MAX = max(r[1] for r in REGIONS)
LAT_MIN = min(r[2] for r in REGIONS)
LAT_MAX = max(r[3] for r in REGIONS)

DATA_PATH = "/home/eleanor/Documents/Research/PHD/DataStorage/"

mtg_files_used = set()


# ── region-of-interest helper ─────────────────────────────────────────────────

def in_regions(lons, lats, regions):
    """Boolean mask: True where (lon, lat) falls inside any of the given boxes."""
    mask = np.zeros(np.shape(lons), dtype=bool)
    for lon_min, lon_max, lat_min, lat_max in regions:
        mask |= (
            (lons >= lon_min) & (lons <= lon_max) &
            (lats >= lat_min) & (lats <= lat_max)
        )
    return mask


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


def get_mtg_coverage_and_clouds(ds_MTG, regions):
    """
    Reproject MTG and return flat coordinate arrays within the union of `regions`:
      - coverage: all on-disk pixels (clear or cloudy)
      - cloud   : pixels with any valid phase retrieval (1, 2, or 3)
      - ice     : pixels with ice or two-layer phase (2 or 3)
    Returns (cov_lons, cov_lats, cloud_lons, cloud_lats, ice_lons, ice_lats).
    """
    x = ds_MTG["x"].values[::MTG_SUBSAMPLE][::-1]
    y = ds_MTG["y"].values[::MTG_SUBSAMPLE]
    xx, yy = np.meshgrid(x, y)

    lats, lons = project_scan_angles_to_coords(ds_MTG, xx, yy)
    phase = ds_MTG["retrieved_cloud_phase"].values[::MTG_SUBSAMPLE, ::MTG_SUBSAMPLE]

    on_disk = np.isfinite(lons) & np.isfinite(lats)
    in_box  = on_disk & in_regions(lons, lats, regions)

    cov_lons  = lons[in_box]
    cov_lats  = lats[in_box]
    box_phase = phase[in_box]

    cloud_mask = np.isin(box_phase, [1, 2, 3])
    ice_mask   = np.isin(box_phase, [2, 3])

    return (cov_lons, cov_lats,
            cov_lons[cloud_mask], cov_lats[cloud_mask],
            cov_lons[ice_mask],   cov_lats[ice_mask])


# ── binning ───────────────────────────────────────────────────────────────────

def make_bin_edges(lon_min, lon_max, lat_min, lat_max):
    lon_edges = np.arange(np.floor(lon_min), np.ceil(lon_max) + BIN_SIZE, BIN_SIZE)
    lat_edges = np.arange(np.floor(lat_min), np.ceil(lat_max) + BIN_SIZE, BIN_SIZE)
    return lon_edges, lat_edges


def bin_points(lons, lats, lon_edges, lat_edges):
    """Return boolean 2D grid: True where at least one point falls in that bin."""
    lon_idx = np.digitize(lons, lon_edges) - 1
    lat_idx = np.digitize(lats, lat_edges) - 1

    shape     = (len(lat_edges)-1, len(lon_edges)-1)
    grid      = np.zeros(shape, dtype=bool)
    in_bounds = (
        (lon_idx >= 0) & (lon_idx < shape[1]) &
        (lat_idx >= 0) & (lat_idx < shape[0])
    )
    grid[lat_idx[in_bounds], lon_idx[in_bounds]] = True
    return grid


def bin_aws_cloud(retrieval_ds, i, lon_edges, lat_edges):
    """
    Returns two boolean 2D grids:
      - aws_valid: bins with at least one good AWS pixel
      - aws_cloud: bins where any good pixel has cloud signal > threshold
    """
    lons = retrieval_ds.longitude[i:i+STEP].values.ravel()
    lats = retrieval_ds.latitude[i:i+STEP].values.ravel()
    sig  = retrieval_ds[f"Ta_CloudSignal_AWS{COMPARISON_CHANNEL}_mean"][i:i+STEP].values.ravel()
    bad  = retrieval_ds.flag_bad_data[i:i+STEP].values.ravel() != 0

    good = np.isfinite(lons) & np.isfinite(lats) & np.isfinite(sig) & ~bad

    # restrict to region of interest (union of boxes)
    in_region = good & in_regions(lons, lats, REGIONS)

    aws_valid = bin_points(lons[in_region], lats[in_region], lon_edges, lat_edges)
    aws_cloud = bin_points(
        lons[in_region][sig[in_region] > CLOUD_THRESHOLD],
        lats[in_region][sig[in_region] > CLOUD_THRESHOLD],
        lon_edges, lat_edges
    )
    return aws_valid, aws_cloud


# ── statistics helper ─────────────────────────────────────────────────────────

def cond_prob(n_joint, n_given):
    return n_joint / n_given if n_given > 0 else np.nan


def print_stats(prefix, c):
    """c is a dict of contingency counts."""
    n_aws       = c["yes_ice"] + c["aws_not_ice"]     # bins with AWS cloud
    n_mtg_ice   = c["yes_ice"] + c["ice_not_aws"]     # bins with MTG ice
    n_mtg_cloud = c["yes_cloud"] + c["cloud_not_aws"] # bins with MTG cloud (any phase)

    p1 = cond_prob(c["yes_ice"],   n_aws)
    p2 = cond_prob(c["yes_cloud"], n_aws)
    p3 = cond_prob(c["yes_ice"],   n_mtg_ice)
    p4 = cond_prob(c["yes_cloud"], n_mtg_cloud)

    ch = COMPARISON_CHANNEL
    print(f"{prefix}P(MTG ice   | AWS{ch} cloud) = {p1:.3f}  (n = {n_aws})")
    print(f"{prefix}P(MTG cloud | AWS{ch} cloud) = {p2:.3f}  (n = {n_aws})")
    print(f"{prefix}P(AWS{ch} cloud | MTG ice)   = {p3:.3f}  (n = {n_mtg_ice})")
    print(f"{prefix}P(AWS{ch} cloud | MTG cloud) = {p4:.3f}  (n = {n_mtg_cloud})")


# ── build MTG index ───────────────────────────────────────────────────────────

mtg_files  = {}
mtg_bounds = {}

for nc_file in glob.glob(f"{DATA_PATH}/MTG/OCA/**/*.nc", recursive=True):
    t = parse_sensing_start(os.path.dirname(nc_file))
    if t is None:
        continue
    mtg_files[t]  = nc_file
    bounds = get_mtg_lonlat_bounds(nc_file)
    if bounds:
        mtg_bounds[t] = bounds

mtg_times_arr = np.array(sorted(mtg_files.keys()))

# ── main loop ─────────────────────────────────────────────────────────────────

retrieval_files = sorted(glob.glob(
    f"{DATA_PATH}/AWS/l2_cloud_signal/l2_cloud_signal_*.nc"
))
retrieval_files = [
    f for f in retrieval_files
    if datetime.strptime(f[-32:-24], "%Y%m%d").date() == TARGET_DATE.date()
]

if not retrieval_files:
    print(f"No retrieval files found for {TARGET_DATE.date()}")

# fixed bin edges covering the envelope of all regions
lon_edges, lat_edges = make_bin_edges(LON_MIN, LON_MAX, LAT_MIN, LAT_MAX)

# accumulated contingency counts over all chunks
totals = {
    "yes_ice":       0,  # AWS cloud AND MTG ice
    "aws_not_ice":   0,  # AWS cloud, no MTG ice
    "ice_not_aws":   0,  # MTG ice, no AWS cloud
    "yes_cloud":     0,  # AWS cloud AND MTG cloud (any phase)
    "cloud_not_aws": 0,  # MTG cloud (any phase), no AWS cloud
    "neither":       0,  # covered by both, no cloud in either
    "covered":       0,  # bins covered by both sensors
}

current_mtg_file = None
ds_MTG_cached    = None

for retrieval_filename in retrieval_files:
    print(f"\n{'='*60}\nProcessing: {retrieval_filename}")
    retrieval_ds = xr.open_dataset(retrieval_filename)
    scans        = retrieval_ds.scan.values

    for i in range(0, len(scans), STEP):
        chunk  = scans[i:i+STEP]
        mid_dt = pd.Timestamp(chunk[len(chunk)//2]).floor("s").to_pydatetime()

        # cheap pre-filter: skip if chunk has no overlap with the envelope
        # of all regions (precise per-point filtering happens downstream)
        chunk_lons = retrieval_ds.longitude[i:i+STEP].values
        chunk_lats = retrieval_ds.latitude[i:i+STEP].values
        if (np.nanmax(chunk_lons) < LON_MIN or np.nanmin(chunk_lons) > LON_MAX or
                np.nanmax(chunk_lats) < LAT_MIN or np.nanmin(chunk_lats) > LAT_MAX):
            continue

        mtg_file, mtg_t = get_closest_MTG(mid_dt, mtg_times_arr, mtg_files)

        if mtg_file is None:
            print(f"  Chunk {i}: no MTG within 30 min, skipping")
            continue
        mtg_files_used.add(mtg_file)

        if mtg_file != current_mtg_file:
            if ds_MTG_cached is not None:
                ds_MTG_cached.close()
            ds_MTG_cached    = xr.open_dataset(mtg_file)
            current_mtg_file = mtg_file

        # AWS bins within region
        aws_valid, aws_cloud = bin_aws_cloud(retrieval_ds, i, lon_edges, lat_edges)

        # MTG bins within region
        (mtg_cov_lons, mtg_cov_lats,
         mtg_cloud_lons, mtg_cloud_lats,
         mtg_ice_lons, mtg_ice_lats) = get_mtg_coverage_and_clouds(
            ds_MTG_cached, REGIONS)

        if len(mtg_cov_lons) == 0:
            print(f"  Chunk {i}: no MTG coverage in region, skipping")
            continue

        mtg_valid = bin_points(mtg_cov_lons,   mtg_cov_lats,   lon_edges, lat_edges)
        mtg_cloud = bin_points(mtg_cloud_lons, mtg_cloud_lats, lon_edges, lat_edges)
        mtg_ice   = bin_points(mtg_ice_lons,   mtg_ice_lats,   lon_edges, lat_edges)

        # only bins where both sensors have data
        both_covered = aws_valid & mtg_valid

        chunk_counts = {
            "yes_ice":       (both_covered & aws_cloud  & mtg_ice).sum(),
            "aws_not_ice":   (both_covered & aws_cloud  & ~mtg_ice).sum(),
            "ice_not_aws":   (both_covered & ~aws_cloud & mtg_ice).sum(),
            "yes_cloud":     (both_covered & aws_cloud  & mtg_cloud).sum(),
            "cloud_not_aws": (both_covered & ~aws_cloud & mtg_cloud).sum(),
            "neither":       (both_covered & ~aws_cloud & ~mtg_cloud).sum(),
            "covered":       both_covered.sum(),
        }
        for k in totals:
            totals[k] += chunk_counts[k]

        print(f"  Chunk {i}: {chunk_counts['covered']} valid bins")
        print_stats("    ", chunk_counts)

    retrieval_ds.close()

if ds_MTG_cached is not None:
    ds_MTG_cached.close()

# ── overall result ────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"Overall results for {TARGET_DATE.date()}, AWS{COMPARISON_CHANNEL}")
print(f"  Regions :")
for lon_min, lon_max, lat_min, lat_max in REGIONS:
    print(f"    lon [{lon_min}, {lon_max}], lat [{lat_min}, {lat_max}]")
print(f"  Bin size: {BIN_SIZE} deg")
print(f"  Bins covered by both      : {totals['covered']}")
print(f"  AWS cloud + MTG ice       : {totals['yes_ice']}")
print(f"  AWS cloud + MTG cloud     : {totals['yes_cloud']}")
print(f"  AWS cloud, no MTG ice     : {totals['aws_not_ice']}")
print(f"  MTG ice, no AWS cloud     : {totals['ice_not_aws']}")
print(f"  MTG cloud, no AWS cloud   : {totals['cloud_not_aws']}")
print(f"  Neither                   : {totals['neither']}")
print()
print_stats("  ", totals)

# ── clean up unused MTG files ─────────────────────────────────────────────────

all_mtg_files  = set(mtg_files.values())
unused_mtg_files = all_mtg_files - mtg_files_used

print(f"\n  MTG files total  : {len(all_mtg_files)}")
print(f"  MTG files used   : {len(mtg_files_used)}")
print(f"  MTG files unused : {len(unused_mtg_files)}")

response = input("\nDelete unused MTG files? [y/N]: ").strip().lower()
if response == "y":
    for f in sorted(unused_mtg_files):
        os.remove(f)
        print(f"  Deleted: {f}")
    print("Done.")
else:
    print("No files deleted.")
