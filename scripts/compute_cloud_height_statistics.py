import os
import glob
from datetime import datetime

import numpy as np
import xarray as xr

# ── config ────────────────────────────────────────────────────────────────────

DATA_DIR  = "/scratch/may/aws/L2_cloud_signal/"
SAVE_PATH = "/scratch/may/aws/cloud_signal_distributions/zonal_cloud_type_stats.nc"

THRESHOLD     = 1.0   # K cloud signal threshold
LAT_BIN_SIZE  = 1.0   # degrees
LAT_MIN       = -90.0
LAT_MAX       =  90.0

CHANNEL_PAIRS = [(44, 33), (43, 34), (42, 35), (41, 36)]

# height masks: cloud_chs (OR), nocld_chs (AND not)
HEIGHT_DEFS = [
    {"name": "high",  "cloud_chs": [41],     "nocld_chs": []},
    {"name": "mid",   "cloud_chs": [42, 43], "nocld_chs": [41]},
    {"name": "low",   "cloud_chs": [44],     "nocld_chs": [43, 42, 41]},
]

# ── latitude bin setup ────────────────────────────────────────────────────────

lat_edges   = np.arange(LAT_MIN, LAT_MAX + LAT_BIN_SIZE, LAT_BIN_SIZE)
lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
n_bins      = len(lat_centres)

# accumulators
total_valid   = np.zeros(n_bins, dtype=np.int64)
total_cloudy  = np.zeros(n_bins, dtype=np.int64)
count_high    = np.zeros(n_bins, dtype=np.int64)
count_mid     = np.zeros(n_bins, dtype=np.int64)
count_low     = np.zeros(n_bins, dtype=np.int64)
count_medium  = np.zeros(n_bins, dtype=np.int64)
count_thick   = np.zeros(n_bins, dtype=np.int64)


def accumulate(lats_good, channel_cloud):
    """Add counts for one chunk of good observations to the accumulators."""
    global total_valid, total_cloudy
    global count_high, count_mid, count_low
    global count_medium, count_thick

    lat_idx = np.digitize(lats_good, lat_edges) - 1
    in_range = (lat_idx >= 0) & (lat_idx < n_bins)
    lat_idx  = lat_idx[in_range]

    np.add.at(total_valid, lat_idx, 1)

    # any channel cloudy
    any_cloud = np.zeros(len(lats_good), dtype=bool)
    for ch_vals in channel_cloud.values():
        any_cloud |= ch_vals
    np.add.at(total_cloudy, lat_idx, any_cloud[in_range].astype(np.int64))

    # height masks
    for hd in HEIGHT_DEFS:
        cond = np.zeros(len(lats_good), dtype=bool)
        for ch in hd["cloud_chs"]:
            cond |= channel_cloud[ch]
        for ch in hd["nocld_chs"]:
            cond &= ~channel_cloud[ch]
        cond = cond[in_range]
        if hd["name"] == "high":
            np.add.at(count_high, lat_idx, cond.astype(np.int64))
        elif hd["name"] == "mid":
            np.add.at(count_mid,  lat_idx, cond.astype(np.int64))
        elif hd["name"] == "low":
            np.add.at(count_low,  lat_idx, cond.astype(np.int64))

    # thickness masks (OR across pairs, priority: thick > medium)
    thick  = np.zeros(len(lats_good), dtype=bool)
    medium = np.zeros(len(lats_good), dtype=bool)
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        thick  |= channel_cloud[ch_4x] & channel_cloud[ch_3x]
        medium |= channel_cloud[ch_4x] & ~channel_cloud[ch_3x]
    medium &= ~thick

    np.add.at(count_medium, lat_idx, medium[in_range].astype(np.int64))
    np.add.at(count_thick,  lat_idx, thick[in_range].astype(np.int64))


# ── main loop ─────────────────────────────────────────────────────────────────

retrieval_files = sorted(glob.glob(
    os.path.join(DATA_DIR, "**", "l2_cloud_signal_*.nc"),
    recursive=True
))

if not retrieval_files:
    # also try non-recursive in case files are directly in DATA_DIR
    retrieval_files = sorted(glob.glob(
        os.path.join(DATA_DIR, "l2_cloud_signal_*.nc")
    ))

print(f"Found {len(retrieval_files)} retrieval files")

for retrieval_filename in retrieval_files:
    print(f"Processing: {retrieval_filename}")
    try:
        ds = xr.open_dataset(retrieval_filename)
    except Exception as e:
        print(f"  Failed to open: {e}")
        continue

    lons = ds.longitude.values.ravel()
    lats = ds.latitude.values.ravel()
    bad  = ds.flag_bad_data.values.ravel() != 0
    good = np.isfinite(lons) & np.isfinite(lats) & ~bad

    if not good.any():
        ds.close()
        continue

    # load all needed channels
    all_chs = set()
    for hd in HEIGHT_DEFS:
        all_chs.update(hd["cloud_chs"])
        all_chs.update(hd["nocld_chs"])
    for ch_4x, ch_3x in CHANNEL_PAIRS:
        all_chs.add(ch_4x)
        all_chs.add(ch_3x)

    channel_cloud = {}
    for ch in all_chs:
        var = f"Ta_CloudSignal_AWS{ch}_mean"
        if var not in ds:
            print(f"  Missing variable {var}, skipping file")
            channel_cloud = None
            break
        sig = ds[var].values.ravel()
        channel_cloud[ch] = good & np.isfinite(sig) & (sig > THRESHOLD)

    if channel_cloud is None:
        ds.close()
        continue

    # restrict to good observations
    lats_good     = lats[good]
    channel_cloud = {ch: v[good] for ch, v in channel_cloud.items()}

    accumulate(lats_good, channel_cloud)
    ds.close()

print("\nAccumulation complete. Saving...")

# ── save to netCDF ────────────────────────────────────────────────────────────

ds_out = xr.Dataset(
    {
        "total_valid":  (["latitude"], total_valid,
                         {"long_name": "Total valid observations"}),
        "total_cloudy": (["latitude"], total_cloudy,
                         {"long_name": "Total cloudy observations (any channel > threshold)"}),
        "count_high":   (["latitude"], count_high,
                         {"long_name": "Observations with high cloud top (AWS41 signal)"}),
        "count_mid":    (["latitude"], count_mid,
                         {"long_name": "Observations with mid-level cloud top (AWS42/43, not AWS41)"}),
        "count_low":    (["latitude"], count_low,
                         {"long_name": "Observations with low cloud top (AWS44, not AWS41/42/43)"}),
        "count_medium": (["latitude"], count_medium,
                         {"long_name": "Observations with medium cloud (4X signal, not 3X in same pair)"}),
        "count_thick":  (["latitude"], count_thick,
                         {"long_name": "Observations with thick cloud (both 4X and 3X in same pair)"}),
    },
    coords={
        "latitude": (["latitude"], lat_centres,
                     {"long_name": "Latitude bin centre", "units": "degrees_north"}),
    },
    attrs={
        "description":    "Zonal cloud type statistics from AWS L2 cloud signal",
        "threshold_K":    THRESHOLD,
        "lat_bin_size":   LAT_BIN_SIZE,
        "channel_pairs":  str(CHANNEL_PAIRS),
        "created":        datetime.utcnow().isoformat(),
        "n_files":        len(retrieval_files),
    }
)

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
ds_out.to_netcdf(SAVE_PATH)
print(f"Saved: {SAVE_PATH}")

# quick summary
print(f"\nTotal valid obs    : {total_valid.sum():,}")
print(f"Total cloudy obs   : {total_cloudy.sum():,}")
print(f"Cloud fraction     : {total_cloudy.sum() / max(total_valid.sum(), 1):.3f}")
print(f"High cloud total   : {count_high.sum():,}")
print(f"Mid cloud total    : {count_mid.sum():,}")
print(f"Low cloud total    : {count_low.sum():,}")
print(f"Medium cloud total : {count_medium.sum():,}")
print(f"Thick cloud total  : {count_thick.sum():,}")
