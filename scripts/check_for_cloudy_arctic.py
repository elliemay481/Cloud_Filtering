from pathlib import Path
import numpy as np
import xarray as xr

BASE_DIR = Path("/data/s6/L1/AWS/L1B_remapped/2025/12")

LON_MIN, LON_MAX = 23.0, 25.0
LAT_MIN, LAT_MAX = 67.0, 69.0
DIFF_THRESHOLD   = 10.0

for nc_file in sorted(BASE_DIR.rglob("level1b_*_all_channels.nc")):
    try:
        ds = xr.open_dataset(nc_file)

        lat = ds.aws_lat.values   # (n_scans, n_fovs)
        lon = ds.aws_lon.values

        region_mask = (
            (lon >= LON_MIN) & (lon <= LON_MAX) &
            (lat >= LAT_MIN) & (lat <= LAT_MAX)
        )

        if not region_mask.any():
            ds.close()
            continue

        tb = ds.aws_toa_brightness_temperature  # (n_scans, n_fovs, n_channels)
        tb33 = tb.sel(n_channels="AWS33").values
        tb44 = tb.sel(n_channels="AWS44").values

        diff = tb33 - tb44

        region_diff = diff[region_mask]
        max_diff    = np.nanmax(np.abs(region_diff))

        if max_diff > DIFF_THRESHOLD:
            print(f"{nc_file.name}  |  max |AWS33-AWS44| = {max_diff:.2f} K")

        ds.close()

    except Exception as e:
        print(f"ERROR reading {nc_file.name}: {e}")
