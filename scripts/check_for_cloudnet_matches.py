"""
Scan a directory (recursively) for .nc swath files and list which files
pass over one or more target sites.

A file "passes over" a site if any (scan, fov) pixel center lies within
RADIUS_KM of the site (great-circle distance).

Edit DATA_DIR, OUT_FILE, and RADIUS_KM below, then run:
    python find_site_overpasses.py
"""

from pathlib import Path

import numpy as np
import xarray as xr

DATA_DIR = "/scratch/may/aws/L2_cloud_signal/"
OUT_FILE = "../cloudnet_overpasses.txt"
RADIUS_KM = 15.0

# Site names kept ASCII-safe to avoid any encoding headaches in the txt file
SITES = {
    "Kenttarova": (67.987, 24.243),
    "Ny-Alesund": (78.923, 11.922),
}

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. lat2/lon2 may be numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def sites_in_swath(nc_path, radius_km):
    """Return list of (site_name, overpass_time) for sites within the swath.

    The time is the scan time of the pixel closest to the site.
    """
    hits = []
    with xr.open_dataset(nc_path) as ds:
        lat = ds["latitude"].values  # (scan, fov)
        lon = ds["longitude"].values  # (scan, fov)
        scan_times = ds["scan"].values  # (scan,) datetime64[ns]

    # Mask out fill values / NaNs (keep 2D shape so we can recover scan index)
    invalid = ~(np.isfinite(lat) & np.isfinite(lon))
    if invalid.all():
        return hits
    lat = np.where(invalid, np.nan, lat)
    lon = np.where(invalid, np.nan, lon)

    for name, (site_lat, site_lon) in SITES.items():
        # Cheap pre-filter: skip the haversine if the site is far outside
        # the swath's bounding box (with a generous margin in degrees).
        margin = radius_km / 111.0 + 0.5
        if not (np.nanmin(lat) - margin <= site_lat <= np.nanmax(lat) + margin):
            continue
        dist = haversine_km(site_lat, site_lon, lat, lon)  # (scan, fov)
        if np.nanmin(dist) <= radius_km:
            # Scan index of the closest pixel -> overpass time
            scan_idx, _ = np.unravel_index(np.nanargmin(dist), dist.shape)
            time_str = np.datetime_as_string(scan_times[scan_idx], unit="s")
            hits.append((name, time_str))
    return hits


def main():
    data_dir = Path(DATA_DIR)
    out_file = Path(OUT_FILE)
    radius_km = RADIUS_KM

    nc_files = sorted(data_dir.rglob("*.nc"))
    print(f"Found {len(nc_files)} .nc files under {data_dir}")

    lines = []
    for i, f in enumerate(nc_files, 1):
        if i % 50 == 0:
            print(f"[{i}/{len(nc_files)}]")
        try:
            hits = sites_in_swath(f, radius_km)
        except Exception as e:
            print(f"[{i}/{len(nc_files)}] ERROR reading {f.name}: {e}")
            continue
        if hits:
            hits_str = ", ".join(f"{name} ({time})" for name, time in hits)
            lines.append(f"{f.name}: {hits_str}")
            print(f"[{i}/{len(nc_files)}] {f.name} -> {hits_str}")
        #else:
        #    print(f"[{i}/{len(nc_files)}] {f.name} -> no overpass")

    out_file.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"\nWrote {len(lines)} matching files to {out_file}")


if __name__ == "__main__":
    main()
