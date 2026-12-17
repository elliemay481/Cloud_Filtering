import numpy as np
import xarray as xr
import pickle
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
footprint_radius_km = 5.0   # AWS footprint diameter is 10 km
min_ec_points = 3           # minimum EarthCARE points needed inside a footprint
km_per_deg = 111.2
fwp_bins = np.logspace(-4, 2, 100)

# ============================================================
# FILE PAIRS
# ============================================================

with open("../earthcare_aws_file_pairs_jan.pkl", "rb") as f:
    file_pairs = pickle.load(f)

print(file_pairs)

# ============================================================
# ACCUMULATORS
# ============================================================
aws_counts = np.zeros(len(fwp_bins) - 1, dtype=np.int64)
ea_counts = np.zeros(len(fwp_bins) - 1, dtype=np.int64)

# 2D joint histogram: rows = EarthCARE bins, columns = AWS bins
joint_counts = np.zeros((len(fwp_bins) - 1, len(fwp_bins) - 1), dtype=np.int64)

aws_n = 0
ea_n = 0

# ============================================================
# PROCESS EACH FILE PAIR
# ============================================================
n_pairs = len(file_pairs)
for k, (aws_filepath, ea_filepath) in enumerate(file_pairs, 1):
    print(f"[{k}/{n_pairs}] {Path(aws_filepath).name}", flush=True)
    ds = xr.open_dataset(aws_filepath)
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

    if ea_lon_b.size == 0:
        ds.close()
        ea_data.close()
        continue

    # only check AWS pixels whose latitude is close to the EarthCARE track
    lat_margin = footprint_radius_km / km_per_deg
    candidates = np.flatnonzero(
        (aws_lat >= np.nanmin(ea_lat_b) - lat_margin)
        & (aws_lat <= np.nanmax(ea_lat_b) + lat_margin)
        & np.isfinite(aws_val)
    )

    # loop over AWS pixels: average all EarthCARE points inside the footprint
    aws_coloc_fwp = []
    ea_coloc_iwp = []
    for j in candidates:
        # cheap first cut on latitude
        dlat = ea_lat_b - aws_lat[j]
        near = np.abs(dlat) * km_per_deg <= footprint_radius_km
        if not near.any():
            continue

        # distance in km (dlon wrapped so the dateline is handled)
        dlon = ea_lon_b[near] - aws_lon[j]
        dlon = (dlon + 180.0) % 360.0 - 180.0
        dx = dlon * np.cos(np.deg2rad(aws_lat[j])) * km_per_deg
        dy = dlat[near] * km_per_deg
        inside = np.sqrt(dx * dx + dy * dy) <= footprint_radius_km

        vals = ea_iwp_b[near][inside]
        vals = vals[np.isfinite(vals)]
        if vals.size < min_ec_points:
            continue

        aws_coloc_fwp.append(aws_val[j])
        print(vals)
        ea_coloc_iwp.append(vals.mean())   # zeros (clear profiles) included

    aws_m = np.array(aws_coloc_fwp)
    ea_m = np.array(ea_coloc_iwp)

    # histogram counts for this granule
    aws_c, _ = np.histogram(aws_m, bins=fwp_bins)
    ea_c, _ = np.histogram(ea_m, bins=fwp_bins)

    aws_counts += aws_c
    ea_counts += ea_c

    # 2D joint histogram for this granule (same pairs, so same order)
    jc, _, _ = np.histogram2d(ea_m, aws_m, bins=[fwp_bins, fwp_bins])
    joint_counts += jc.astype(np.int64)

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
    "joint_counts": joint_counts,
    "aws_n": aws_n,
    "ea_n": ea_n,
    "aws_hist_density": aws_hist_density,
    "ea_hist_density": ea_hist_density,
}

with open("aws_earthcare_histograms_jan.pkl", "wb") as f:
    pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)