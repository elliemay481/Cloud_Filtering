import xarray as xr
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import re
from collections import Counter

BASE_OUTPUT_VARIABLES = [
    "Ta_CloudSignal_AWS31", "Ta_CloudSignal_AWS32", "Ta_CloudSignal_AWS33",
    "Ta_CloudSignal_AWS34", "Ta_CloudSignal_AWS35", "Ta_CloudSignal_AWS36",
    "Ta_CloudSignal_AWS41", "Ta_CloudSignal_AWS42", "Ta_CloudSignal_AWS43",
    "Ta_CloudSignal_AWS44",
]

CLOUD_THRESHOLD = 1.0

# quantile levels used for the spread statistic (q_high - q_low)
QUANTILE_LOW = 0.16
QUANTILE_HIGH = 0.84

LAT_EDGES   = np.arange(-90,  91, 1.0)
LON_EDGES   = np.arange(-180, 181, 1.0)
LAT_CENTERS = 0.5 * (LAT_EDGES[:-1] + LAT_EDGES[1:])
LON_CENTERS = 0.5 * (LON_EDGES[:-1] + LON_EDGES[1:])
N_LAT = len(LAT_CENTERS)
N_LON = len(LON_CENTERS)


def process_file(filepath):
    # per-bin accumulators
    sums          = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    counts        = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    cloud_sums    = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    cloud_counts  = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    det_counts    = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    qrange_sums   = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    qrange_counts = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    mp_sums       = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    mp_counts     = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}

    try:
        with xr.open_dataset(filepath) as ds:
            lat = ds["latitude"].values
            lon = ds["longitude"].values

            lat_idx = np.digitize(lat, LAT_EDGES) - 1
            lon_idx = np.digitize(lon, LON_EDGES) - 1

            in_bounds = (
                (lat_idx >= 0) & (lat_idx < N_LAT) &
                (lon_idx >= 0) & (lon_idx < N_LON)
            )

            for var in BASE_OUTPUT_VARIABLES:
                data  = ds[f"{var}_mean"].values
                valid = in_bounds & np.isfinite(data)
                cloud = valid & (data > CLOUD_THRESHOLD)

                # all valid observations
                np.add.at(sums[var],   (lat_idx[valid], lon_idx[valid]), data[valid])
                np.add.at(counts[var], (lat_idx[valid], lon_idx[valid]), 1)

                # cloud-only observations
                np.add.at(cloud_sums[var],   (lat_idx[cloud], lon_idx[cloud]), data[cloud])
                np.add.at(cloud_counts[var], (lat_idx[cloud], lon_idx[cloud]), 1)

                # detection count (for frequency)
                np.add.at(det_counts[var], (lat_idx[cloud], lon_idx[cloud]), 1)

                # quantile spread (q_high - q_low), shape (scan, fov, quantile)
                quant_var = f"{var}_quantiles"
                if quant_var in ds:
                    qvals = ds[quant_var]["quantile"].values
                    idx_low  = int(np.argmin(np.abs(qvals - QUANTILE_LOW)))
                    idx_high = int(np.argmin(np.abs(qvals - QUANTILE_HIGH)))

                    q_low  = ds[quant_var].isel(quantile=idx_low).values
                    q_high = ds[quant_var].isel(quantile=idx_high).values

                    with np.errstate(divide="ignore", invalid="ignore"):
                        q_diff = (q_high - q_low)

                    valid_q = in_bounds & np.isfinite(q_diff) & (np.abs(data) > 1)
                    #valid_q = in_bounds & np.isfinite(q_diff)

                    np.add.at(qrange_sums[var],   (lat_idx[valid_q], lon_idx[valid_q]), q_diff[valid_q])
                    np.add.at(qrange_counts[var], (lat_idx[valid_q], lon_idx[valid_q]), 1)

                # most probable value minus mean
                mp_var = f"{var}_most_prob"
                if mp_var in ds:
                    mp_data  = ds[mp_var].values - data
                    valid_mp = in_bounds & np.isfinite(mp_data)

                    np.add.at(mp_sums[var],   (lat_idx[valid_mp], lon_idx[valid_mp]), mp_data[valid_mp])
                    np.add.at(mp_counts[var], (lat_idx[valid_mp], lon_idx[valid_mp]), 1)

    except Exception as e:
        print(f"Skipping {filepath}: {e}")

    return sums, counts, cloud_sums, cloud_counts, det_counts, qrange_sums, qrange_counts, mp_sums, mp_counts


def accumulate_bins(file_list, n_workers=None):
    total_sums          = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    total_counts        = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    total_cloud_sums    = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    total_cloud_counts  = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    total_det_counts    = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    total_qrange_sums   = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    total_qrange_counts = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    total_mp_sums       = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    total_mp_counts     = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}

    n_total = len(file_list)
    n_done  = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for (sums, counts, cloud_sums, cloud_counts, det_counts,
             qrange_sums, qrange_counts, mp_sums, mp_counts) in executor.map(process_file, file_list):
            for v in BASE_OUTPUT_VARIABLES:
                total_sums[v]         += sums[v]
                total_counts[v]       += counts[v]
                total_cloud_sums[v]   += cloud_sums[v]
                total_cloud_counts[v] += cloud_counts[v]
                total_det_counts[v]   += det_counts[v]
                total_qrange_sums[v]   += qrange_sums[v]
                total_qrange_counts[v] += qrange_counts[v]
                total_mp_sums[v]       += mp_sums[v]
                total_mp_counts[v]     += mp_counts[v]
            n_done += 1
            print(f"  Processed {n_done}/{n_total} files", end="\r", flush=True)

    print(f"\nAll {n_total} files processed.")
    return (total_sums, total_counts, total_cloud_sums, total_cloud_counts,
            total_det_counts, total_qrange_sums, total_qrange_counts,
            total_mp_sums, total_mp_counts)


START, END = "20250701", "20260701"   # inclusive, YYYYMMDD

def file_date(path):
    m = re.search(r"(\d{8})", path.name)
    return m.group(1) if m else None

file_list = [
    f for f in sorted(Path("/scratch/may/aws/L2_cloud_signal/").glob("l2_cloud_signal_*.nc"))
    if (d := file_date(f)) is not None and START <= d <= END
]
print(f"Found {len(file_list)} files between {START} and {END}")

# Files per month, including months with no files
month_counts = Counter(file_date(f)[:6] for f in file_list)

year, month = int(START[:4]), int(START[4:6])
end_year, end_month = int(END[:4]), int(END[4:6])
while (year, month) <= (end_year, end_month):
    key = f"{year}{month:02d}"
    print(f"  {year}-{month:02d}: {month_counts.get(key, 0):5d}")
    month += 1
    if month > 12:
        month, year = 1, year + 1


(total_sums, total_counts, total_cloud_sums, total_cloud_counts,
 total_det_counts, total_qrange_sums, total_qrange_counts,
 total_mp_sums, total_mp_counts) = accumulate_bins(file_list, n_workers=4)

# Build dataset
data_vars = {}
coords    = {"latitude": LAT_CENTERS, "longitude": LON_CENTERS}

for var in BASE_OUTPUT_VARIABLES:
    c   = total_counts[var]
    cc  = total_cloud_counts[var]
    qc  = total_qrange_counts[var]
    mpc = total_mp_counts[var]

    # mean cloud signal (all observations)
    mean_signal = np.where(c > 0, total_sums[var] / c, np.nan)

    # cloud detection frequency
    detection_freq = np.where(c > 0, total_det_counts[var] / c, np.nan)

    # mean cloud signal conditional on cloud detection
    mean_signal_cloudy = np.where(cc > 0, total_cloud_sums[var] / cc, np.nan)

    # mean quantile spread (q_high - q_low)
    mean_qrange = np.where(qc > 0, total_qrange_sums[var] / qc, np.nan)

    # mean most-probable value
    mean_most_prob = np.where(mpc > 0, total_mp_sums[var] / mpc, np.nan)

    data_vars[f"{var}_mean"] = xr.DataArray(
        mean_signal.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Mean cloud signal {var}", "units": "K"}
    )
    data_vars[f"{var}_detection_freq"] = xr.DataArray(
        detection_freq.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Cloud detection frequency {var} (cloud signal > {CLOUD_THRESHOLD} K)", "units": "1"}
    )
    data_vars[f"{var}_mean_cloudy"] = xr.DataArray(
        mean_signal_cloudy.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Mean cloud signal conditional on cloud detection {var}", "units": "K"}
    )
    data_vars[f"{var}_count"] = xr.DataArray(
        c.astype(np.int32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Total observation count {var}"}
    )
    data_vars[f"{var}_cloud_count"] = xr.DataArray(
        cc.astype(np.int32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Cloudy observation count {var}"}
    )
    data_vars[f"{var}_quantile_range_84_16_mean"] = xr.DataArray(
        mean_qrange.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={
            "long_name": f"Mean of (q_high - q_low) quantile range for {var}",
            "units": "K",
            "quantile_low": QUANTILE_LOW,
            "quantile_high": QUANTILE_HIGH,
        }
    )
    data_vars[f"{var}_quantile_range_84_16_count"] = xr.DataArray(
        qc.astype(np.int32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Observation count used for quantile range mean {var}"}
    )
    data_vars[f"{var}_most_prob_mean"] = xr.DataArray(
        mean_most_prob.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Mean of (most probable - mean) cloud signal {var}", "units": "K"}
    )
    data_vars[f"{var}_most_prob_count"] = xr.DataArray(
        mpc.astype(np.int32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Observation count used for most probable minus mean average {var}"}
    )

out_ds = xr.Dataset(data_vars, coords=coords)

date = str(np.datetime64("today"))
out_ds.attrs = {
    "description": "Cloud signal statistics in 1x1 degree bins from l2_cloud_signal retrievals.",
    "cloud_threshold_K": CLOUD_THRESHOLD,
    "quantile_low": QUANTILE_LOW,
    "quantile_high": QUANTILE_HIGH,
    "n_files": len(file_list),
    "created": date,
}

out_path = f"/scratch/may/aws/cloud_signal_distributions/cloud_signal_global_map_{date}.nc"
out_ds.to_netcdf(out_path)
print(f"Done. Saved to {out_path}")