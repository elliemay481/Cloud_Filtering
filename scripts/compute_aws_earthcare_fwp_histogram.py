import numpy as np
import xarray as xr
import pickle
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
max_deg = 0.5
fwp_bins = np.logspace(-4, 2, 100)

# ============================================================
# FILE PAIRS
# ============================================================

with open("../Cloud_Filtering/earthcare_aws_file_pairs.pkl", "rb") as f:
    file_pairs = pickle.load(f)

print(file_pairs)

# ============================================================
# ACCUMULATORS
# ============================================================
aws_counts = np.zeros(len(fwp_bins) - 1, dtype=np.int64)
ea_counts = np.zeros(len(fwp_bins) - 1, dtype=np.int64)

aws_n = 0
ea_n = 0

# ============================================================
# PROCESS EACH FILE PAIR
# ============================================================
n_pairs = len(file_pairs)
for k, (aws_filepath, ea_filepath) in enumerate(file_pairs, 1):
    print(f"[{k}/{n_pairs}] {Path(aws_filepath).name}", flush=True)
    ds = xr.open_dataset(aws_filepath)
    print(ds)
    ea_data = xr.open_datatree(ea_filepath, engine="h5netcdf")

    start = 0
    end = 400

    # AWS pixels, flattened to 1D (one entry per pixel)
    aws_lon = ds.longitude[start:end, :].values.ravel()
    aws_lat = ds.latitude[start:end, :].values.ravel()
    aws_val = ds.fwp_mean[start:end, :].values.ravel()

    # EarthCARE track
    ea_lon = np.asarray(ea_data["ScienceData"].longitude.values)
    ea_lat = np.asarray(ea_data["ScienceData"].latitude.values)
    ea_iwp = ea_data["ScienceData"]["ice_water_path"].values

    # restrict EarthCARE to the AWS bounding box
    in_box = (
        (ea_lon >= np.nanmin(aws_lon))
        & (ea_lon <= np.nanmax(aws_lon))
        & (ea_lat >= np.nanmin(aws_lat))
        & (ea_lat <= np.nanmax(aws_lat))
    )
    ea_lon_b = ea_lon[in_box]
    ea_lat_b = ea_lat[in_box]
    ea_iwp_b = ea_iwp[in_box]

    # nearest AWS pixel for each in-box EarthCARE point
    aws_coloc_fwp = np.full(ea_lon_b.shape, np.nan)
    ea_coloc_iwp = np.full(ea_lon_b.shape, np.nan)
    for i in range(ea_lon_b.size):
        coslat_i = np.cos(np.deg2rad(ea_lat_b[i]))
        dx = (aws_lon - ea_lon_b[i]) * coslat_i
        dy = aws_lat - ea_lat_b[i]
        d = np.sqrt(dx * dx + dy * dy)
        j = np.nanargmin(d)
        if d[j] <= max_deg:
            aws_coloc_fwp[i] = aws_val[j]
            ea_coloc_iwp[i] = ea_iwp_b[i]

    matched = np.isfinite(aws_coloc_fwp) & np.isfinite(ea_coloc_iwp)

    aws_m = aws_coloc_fwp[matched]
    ea_m = ea_coloc_iwp[matched]
    
    # histogram counts for this granule
    aws_c, _ = np.histogram(aws_m, bins=fwp_bins)
    ea_c, _ = np.histogram(ea_m, bins=fwp_bins)
    
    aws_counts += aws_c
    ea_counts += ea_c
    
    # number of samples that contributed to histogram
    aws_n += aws_c.sum()
    ea_n += ea_c.sum()

    ds.close()
    ea_data.close()

# ============================================================
# COMBINED DISTRIBUTIONS
# ============================================================

bin_widths = np.diff(fwp_bins)

aws_hist_density = aws_counts / (aws_n * bin_widths)
ea_hist_density = ea_counts / (ea_n * bin_widths)

output = {
    "fwp_bins": fwp_bins,
    "aws_counts": aws_counts,
    "ea_counts": ea_counts,
    "aws_n": aws_n,
    "ea_n": ea_n,
    "aws_hist_density": aws_hist_density,
    "ea_hist_density": ea_hist_density,
}

with open("../Cloud_Filtering/aws_earthcare_histograms_jan.pkl", "wb") as f:
    pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)
