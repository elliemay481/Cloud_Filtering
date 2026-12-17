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

cloud_signal_bins          = np.linspace(-15, 160, 176)
cloud_signal_bins_narrower = np.linspace(-2, 10, 121)
bin_centers                = 0.5 * (cloud_signal_bins[:-1]          + cloud_signal_bins[1:])
bin_centers_narrower       = 0.5 * (cloud_signal_bins_narrower[:-1] + cloud_signal_bins_narrower[1:])

LAT_REGIONS = {
    "all":       lambda lat: np.ones(len(lat), dtype=bool),
    "30S_30N":   lambda lat: np.abs(lat) <= 30,
    "60S_60N":   lambda lat: np.abs(lat) <= 60,
    "only_midlats": lambda lat: (np.abs(lat) > 30) & (np.abs(lat) <= 60),
    "only_highlats": lambda lat: np.abs(lat) > 60,
}


def process_file(filepath):
    """Returns histogram counts for one file, split by latitude region."""
    counts          = {reg: {} for reg in LAT_REGIONS}
    counts_narrower = {reg: {} for reg in LAT_REGIONS}
    try:
        with xr.open_dataset(filepath) as ds:
            lat = ds["latitude"].values
            for reg, mask_fn in LAT_REGIONS.items():
                mask = mask_fn(lat)
                for var in BASE_OUTPUT_VARIABLES:
                    data = ds[f"{var}_mean"].values[mask]
                    data = data[np.isfinite(data)]
                    counts[reg][var],          _ = np.histogram(data, bins=cloud_signal_bins)
                    counts_narrower[reg][var], _ = np.histogram(data, bins=cloud_signal_bins_narrower)
    except Exception as e:
        print(f"Skipping {filepath}: {e}")
    return counts, counts_narrower


def accumulate_histograms(file_list, n_workers=None):
    total          = {reg: {v: np.zeros(len(cloud_signal_bins) - 1)          for v in BASE_OUTPUT_VARIABLES} for reg in LAT_REGIONS}
    total_narrower = {reg: {v: np.zeros(len(cloud_signal_bins_narrower) - 1) for v in BASE_OUTPUT_VARIABLES} for reg in LAT_REGIONS}

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for counts, counts_narrower in executor.map(process_file, file_list):
            for reg in LAT_REGIONS:
                for var in counts[reg]:
                    total[reg][var]          += counts[reg][var]
                    total_narrower[reg][var] += counts_narrower[reg][var]

    return total, total_narrower


def counts_to_density(counts, bins):
    bin_widths = np.diff(bins)
    total = counts.sum()
    return counts / (total * bin_widths) if total > 0 else counts * 0.0


file_list = sorted(Path("/scratch/may/aws/L2_cloud_signal/").glob("l2_cloud_signal_*.nc"))
print(f"Found {len(file_list)} files")

total_counts, total_counts_narrower = accumulate_histograms(file_list, n_workers=4)

# Build dataset — one pair of variables per (var, region)
data_vars = {}
for reg in LAT_REGIONS:
    for var in BASE_OUTPUT_VARIABLES:
        tag = f"_{reg}"
        data_vars[f"{var}_hist{tag}"] = xr.DataArray(
            counts_to_density(total_counts[reg][var], cloud_signal_bins),
            dims=["bin_center"], coords={"bin_center": bin_centers}
        )
        data_vars[f"{var}_hist_narrower{tag}"] = xr.DataArray(
            counts_to_density(total_counts_narrower[reg][var], cloud_signal_bins_narrower),
            dims=["bin_center_narrower"], coords={"bin_center_narrower": bin_centers_narrower}
        )

out_ds = xr.Dataset(data_vars)
date = str(np.datetime64("today"))
out_ds.attrs = {
    "description": "Cloud signal distributions from l2_cloud_signal retrievals: 5th of each month, 2025.",
    "lat_regions": str(list(LAT_REGIONS.keys())),
    "n_files": len(file_list),
    "created": date,
}
out_ds.to_netcdf(f"/scratch/may/aws/cloud_signal_distributions/cloud_signal_distributions_retrievals_on_obs_{date}.nc")
print("Done.")