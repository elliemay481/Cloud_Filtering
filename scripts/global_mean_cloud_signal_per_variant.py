import xarray as xr
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

BASE_OUTPUT_VARIABLES = [
    "Ta_CloudSignal_AWS31", "Ta_CloudSignal_AWS32", "Ta_CloudSignal_AWS33",
    "Ta_CloudSignal_AWS34", "Ta_CloudSignal_AWS35", "Ta_CloudSignal_AWS36",
    "Ta_CloudSignal_AWS41", "Ta_CloudSignal_AWS42", "Ta_CloudSignal_AWS43",
    "Ta_CloudSignal_AWS44",
]

MODEL_VARIANT = "aws34_36"

QUANTILE_LOW = 0.16
QUANTILE_HIGH = 0.84

LAT_EDGES   = np.arange(-90,  91, 1.0)
LON_EDGES   = np.arange(-180, 181, 1.0)
LAT_CENTERS = 0.5 * (LAT_EDGES[:-1] + LAT_EDGES[1:])
LON_CENTERS = 0.5 * (LON_EDGES[:-1] + LON_EDGES[1:])
N_LAT = len(LAT_CENTERS)
N_LON = len(LON_CENTERS)


def process_file(filepath):
    sums          = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    counts        = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    qrange_sums   = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    qrange_counts = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}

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

            # restrict to the requested model variant
            variant_values = ds["model_variant"].values
            variant_mask = variant_values == MODEL_VARIANT
            n_match = int(variant_mask.sum())

            if n_match == 0:
                uniques = np.unique(variant_values)
                print(f"[{Path(filepath).name}] WARNING: 0/{variant_values.size} points match "
                      f"model_variant='{MODEL_VARIANT}'. Unique values found: {uniques.tolist()}")

            in_bounds = in_bounds & variant_mask

            for var in BASE_OUTPUT_VARIABLES:
                data  = ds[f"{var}_mean"].values
                valid = in_bounds & np.isfinite(data)

                np.add.at(sums[var],   (lat_idx[valid], lon_idx[valid]), data[valid])
                np.add.at(counts[var], (lat_idx[valid], lon_idx[valid]), 1)

                quant_var = f"{var}_quantiles"
                if quant_var in ds:
                    qvals = ds[quant_var]["quantile"].values
                    idx_low  = int(np.argmin(np.abs(qvals - QUANTILE_LOW)))
                    idx_high = int(np.argmin(np.abs(qvals - QUANTILE_HIGH)))

                    q_low  = ds[quant_var].isel(quantile=idx_low).values
                    q_high = ds[quant_var].isel(quantile=idx_high).values
                    q_diff = q_high - q_low

                    valid_q = in_bounds & np.isfinite(q_diff)

                    np.add.at(qrange_sums[var],   (lat_idx[valid_q], lon_idx[valid_q]), q_diff[valid_q])
                    np.add.at(qrange_counts[var], (lat_idx[valid_q], lon_idx[valid_q]), 1)

    except Exception as e:
        print(f"Skipping {filepath}: {e}")
        return sums, counts, qrange_sums, qrange_counts, 0, 0

    return sums, counts, qrange_sums, qrange_counts, n_match, int(variant_values.size)


def accumulate_bins(file_list, n_workers=None):
    total_sums          = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    total_counts        = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}
    total_qrange_sums   = {v: np.zeros((N_LAT, N_LON), dtype=np.float64) for v in BASE_OUTPUT_VARIABLES}
    total_qrange_counts = {v: np.zeros((N_LAT, N_LON), dtype=np.int64)   for v in BASE_OUTPUT_VARIABLES}

    n_total = len(file_list)
    n_done  = 0
    total_match = 0
    total_points = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for sums, counts, qrange_sums, qrange_counts, n_match, n_points in executor.map(process_file, file_list):
            for v in BASE_OUTPUT_VARIABLES:
                total_sums[v]           += sums[v]
                total_counts[v]         += counts[v]
                total_qrange_sums[v]    += qrange_sums[v]
                total_qrange_counts[v]  += qrange_counts[v]
            total_match  += n_match
            total_points += n_points
            n_done += 1
            print(f"  Processed {n_done}/{n_total} files", end="\r", flush=True)

    print(f"\nAll {n_total} files processed.")
    print(f"Total points matching model_variant='{MODEL_VARIANT}': {total_match}/{total_points}")
    return total_sums, total_counts, total_qrange_sums, total_qrange_counts


file_list = sorted(Path("/scratch/may/aws/L2_cloud_signal/").glob("l2_cloud_signal_*.nc"))
print(f"Found {len(file_list)} files")

total_sums, total_counts, total_qrange_sums, total_qrange_counts = \
    accumulate_bins(file_list, n_workers=4)

data_vars = {}
coords    = {"latitude": LAT_CENTERS, "longitude": LON_CENTERS}

for var in BASE_OUTPUT_VARIABLES:
    c  = total_counts[var]
    qc = total_qrange_counts[var]

    mean_signal = np.where(c > 0, total_sums[var] / c, np.nan)
    mean_qrange = np.where(qc > 0, total_qrange_sums[var] / qc, np.nan)

    print(f"{var}: {c.sum()} obs in {np.count_nonzero(c > 0)}/{c.size} bins "
          f"(mean range: {np.nanmin(mean_signal) if np.any(c>0) else 'n/a'} to "
          f"{np.nanmax(mean_signal) if np.any(c>0) else 'n/a'}); "
          f"qrange: {qc.sum()} obs in {np.count_nonzero(qc > 0)}/{qc.size} bins")

    data_vars[f"{var}_mean"] = xr.DataArray(
        mean_signal.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={
            "long_name": f"Mean cloud signal {var} (model_variant={MODEL_VARIANT})",
            "units": "K",
        }
    )
    data_vars[f"{var}_count"] = xr.DataArray(
        c.astype(np.int32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Observation count {var} (model_variant={MODEL_VARIANT})"}
    )
    data_vars[f"{var}_quantile_range_84_16_mean"] = xr.DataArray(
        mean_qrange.astype(np.float32), dims=["latitude", "longitude"], coords=coords,
        attrs={
            "long_name": f"Mean of (P84-P16) quantile range for {var} (model_variant={MODEL_VARIANT})",
            "units": "K",
            "quantile_low": QUANTILE_LOW,
            "quantile_high": QUANTILE_HIGH,
        }
    )
    data_vars[f"{var}_quantile_range_84_16_count"] = xr.DataArray(
        qc.astype(np.int32), dims=["latitude", "longitude"], coords=coords,
        attrs={"long_name": f"Observation count used for quantile range mean {var} (model_variant={MODEL_VARIANT})"}
    )

out_ds = xr.Dataset(data_vars, coords=coords)

date = str(np.datetime64("today"))
out_ds.attrs = {
    "description": f"Cloud signal statistics in 1x1 degree bins, restricted to model_variant='{MODEL_VARIANT}'.",
    "model_variant": MODEL_VARIANT,
    "quantile_low": QUANTILE_LOW,
    "quantile_high": QUANTILE_HIGH,
    "n_files": len(file_list),
    "created": date,
}

out_path = f"/scratch/may/aws/cloud_signal_distributions/cloud_signal_global_map_{MODEL_VARIANT}_{date}.nc"
out_ds.to_netcdf(out_path)
print(f"Done. Saved to {out_path}")