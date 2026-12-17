import xarray as xr
import os
import numpy as np
from datetime import datetime
import pandas as pd
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import glob
import re
from pyproj import Transformer

# ── MTG helpers ───────────────────────────────────────────────────────────────────

# ── pre-compute MTG lat/lon bounding boxes cheaply ───────────────────────────

def get_mtg_lonlat_bounds(nc_file):
    ds = xr.open_dataset(nc_file)
    proj_attrs = ds["mtg_geos_projection"].attrs
    h     = proj_attrs["perspective_point_height"]
    lon_0 = proj_attrs["longitude_of_projection_origin"]
    a     = proj_attrs["semi_major_axis"]
    b     = proj_attrs["semi_minor_axis"]
    x = ds["x"].values
    y = ds["y"].values
    ds.close()

    x_sample = x[np.linspace(0, len(x)-1, 50, dtype=int)]
    y_sample = y[np.linspace(0, len(y)-1, 50, dtype=int)]
    xs, ys = np.meshgrid(np.tan(x_sample) * h, np.tan(y_sample) * h)

    proj_str = (f"+proj=geos +lon_0={lon_0} +h={h} "
                f"+a={a} +b={b} +sweep=y +units=m")
    transformer = Transformer.from_crs(proj_str, "EPSG:4326", always_xy=True)

    lons, lats = transformer.transform(xs.ravel(), ys.ravel())
    valid = np.isfinite(lons) & np.isfinite(lats)

    if not valid.any():
        return None

    return (lons[valid].min(), lons[valid].max(),
            lats[valid].min(), lats[valid].max())
            
def parse_sensing_start(folder_name):
    match = re.search(r'OPE_(\d{14})_\d{14}', folder_name)
    return datetime.strptime(match.group(1), "%Y%m%d%H%M%S") if match else None

def get_closest_MTG(dt, mtg_times_arr, mtg_files, max_delta_minutes=30):
    deltas = np.abs([(t - dt).total_seconds() for t in mtg_times_arr])
    idx = np.argmin(deltas)
    if deltas[idx] > max_delta_minutes * 60:
        return None, None
    return mtg_files[mtg_times_arr[idx]], mtg_times_arr[idx]

"""  
def setup_mtg(ds_MTG):
    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    geo_proj = ccrs.Geostationary(
        satellite_height=proj_attrs["perspective_point_height"],
        central_longitude=proj_attrs["longitude_of_projection_origin"],
        sweep_axis=proj_attrs["sweep_angle_axis"],
        globe=ccrs.Globe(
            semimajor_axis=proj_attrs["semi_major_axis"],
            semiminor_axis=proj_attrs["semi_minor_axis"]
        )
    )
    x = ds_MTG["x"].values[::-1]
    y = ds_MTG["y"].values
    cloud_phase = ds_MTG["retrieved_cloud_phase"].values[::-1, :].astype(float)

    # keep only phases 1, 2, 3 — mask everything else
    phase_data = np.where(np.isin(cloud_phase, [1, 2, 3]), cloud_phase, np.nan)
    masked_phase = np.ma.masked_invalid(phase_data)

    h = proj_attrs["perspective_point_height"]
    extent = [np.tan(x[0])*h, np.tan(x[-1])*h, np.tan(y[0])*h, np.tan(y[-1])*h]

    return masked_phase, extent, geo_proj
"""

def setup_mtg(ds_MTG):
    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    h = proj_attrs["perspective_point_height"]
    geo_proj = ccrs.Geostationary(
        satellite_height=h,
        central_longitude=proj_attrs["longitude_of_projection_origin"],
        sweep_axis=proj_attrs["sweep_angle_axis"],
        globe=ccrs.Globe(
            semimajor_axis=proj_attrs["semi_major_axis"],
            semiminor_axis=proj_attrs["semi_minor_axis"]
        )
    )
    x = ds_MTG["x"].values[::-1]   # reversed, same as before
    y = ds_MTG["y"].values[::-1]   # also reversed so row 0 = y_top
    cloud_phase = ds_MTG["retrieved_cloud_phase"].values[::-1, :].astype(float)

    phase_data   = np.where(np.isin(cloud_phase, [1, 2, 3]), cloud_phase, np.nan)
    masked_phase = np.ma.masked_invalid(phase_data)

    x_m = np.tan(x) * h
    y_m = np.tan(y) * h

    # default meshgrid: xx[i,j]=x_m[j], yy[i,j]=y_m[i]
    # row 0 → y_m[0] = y_top, col 0 → x_m[0] = x_left — matches imshow origin="upper"
    xx, yy = np.meshgrid(x_m, y_m)

    return masked_phase, xx, yy, geo_proj

def project_scan_angles_to_coords(ds_MTG, x, y):

    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    H = proj_attrs["perspective_point_height"]
    r_eq = proj_attrs["semi_major_axis"]
    r_pol = proj_attrs["semi_minor_axis"]
    theta_0 = proj_attrs["longitude_of_projection_origin"]

    a = (np.sin(x))**2 + (np.cos(x))**2 * ( (np.cos(y))**2 + ((r_eq**2 / r_pol**2)*(np.sin(y))**2))
    b = -2*H * np.cos(x) * np.cos(y)
    c = H**2 - r_eq**2

    r_s = (-b - np.sqrt(b**2 - 4*a*c)) / (2*a)

    s_x = r_s * np.cos(x) * np.cos(y)
    s_y = -r_s * np.sin(x)
    s_z = r_s * np.cos(x) * np.sin(y)

    lat = np.arctan( ((r_eq**2)/(r_pol**2)) * (s_z / (np.sqrt(np.square(H - s_x) + s_y**2))) )
    lon = theta_0 - np.arctan(s_y / (H - s_x))

    return lat, lon


