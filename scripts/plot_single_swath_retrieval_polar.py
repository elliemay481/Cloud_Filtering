import xarray as xr
import xarray as xr
import numpy as np
from pathlib import Path
import matplotlib
from datetime import datetime
import cmocean as cmc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from mpl_toolkits.axes_grid1 import make_axes_locatable

#plt.style.use("../plotstyling.mplstyle")

def format_datetime_range(s, ds, start, end):
    import pandas as pd
    start = pd.Timestamp(ds.scan.values[start])
    end   = pd.Timestamp(ds.scan.values[end])
    return f"{start:%Y-%m-%d %H:%M} – {end:%H:%M UTC}"

proj = ccrs.NorthPolarStereo()


date_str = "20251031080906_20251031094556"  # coloc 721
filepath = f"/scratch/may/aws/L2_arctic/l2_arctic_{date_str}_v2.nc"

ea_filepath = "/data/s13/EarthCare/L2b/ACM_CAP_2B/BA/2025/10/31/ECA_EXBA_ACM_CAP_2B_20251031T093916Z_20251031T132710Z_08098C/ECA_EXBA_ACM_CAP_2B_20251031T093916Z_20251031T132710Z_08098C.h5"
ea_data = xr.open_datatree(ea_filepath, engine='h5netcdf')

ds = xr.open_dataset(filepath)

#datetime_str = filepath.name[16:45]
#chipaws_filepath = Path(f"/scratch/may/aws/L2_chip-aws/chip-aws_{date_str}_v0.6.2.nc")
#chipaws_ds = xr.open_dataset(chipaws_filepath) if chipaws_filepath.exists() else None

n_scans = ds.scan.values.shape[0]


start = 0
end = 400


n_axes = 2
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(20, 10), subplot_kw={"projection": proj})

ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=0)
gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 20}
gl.ylabel_style = {'size': 20}

aws_fwp = ds.fwp_mean[start:end,:]
nan_mask_aws33 = np.isnan(aws_fwp.values)
bad_data_mask = ds.flag_bad_data[start:end,:].values != 0

# only show NaNs where flag_bad_data is non-zero
# i.e. these are cases with surface impact for all channels
nan_to_plot_aws33 = nan_mask_aws33 & ~bad_data_mask


im = ax.scatter(
    ds.longitude[start:end, :],
    ds.latitude[start:end, :],
    c=aws_fwp,
    s=0.5,
    norm=LogNorm(vmin=1e-3, vmax=1e1),
    cmap=cmc.cm.dense,
    ec="None",
    zorder=2,
    transform=ccrs.PlateCarree(),
)

ax.plot(ea_data["ScienceData"].longitude, ea_data["ScienceData"].latitude, c="blue", transform=ccrs.PlateCarree(), label="EarthCARE")


#ax.scatter(24.243408, 67.98731, c="orange", s=5, zorder=10, transform=ccrs.PlateCarree())

if nan_mask_aws33.any():
    ax.legend(loc="lower left", markerscale=10)

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size=0.3, pad=0.3, axes_class=plt.Axes)
cbar = fig.colorbar(im, cax=cax)
cbar.set_label("Cloud signal AWS33 [K]")

ax.set_title(f"a) {format_datetime_range(date_str, ds, start, end)}", loc="left")

lon_min = float(ds.longitude[start:end,:].min())
lon_max = float(ds.longitude[start:end,:].max())
lat_min = float(ds.latitude[start:end,:].min())
lat_max = float(ds.latitude[start:end,:].max())

ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

# AWS pixels, flattened
aws_lon = ds.longitude[start:end, :].values.ravel()
aws_lat = ds.latitude[start:end, :].values.ravel()
aws_val = ds.fwp_mean[start:end, :].values.ravel()

# EarthCARE track
ea_lon = np.asarray(ea_data["ScienceData"].longitude.values)
ea_lat = np.asarray(ea_data["ScienceData"].latitude.values)

# keep only the track points inside the AWS bounding box
in_box = (
    (ea_lon >= aws_lon.min()) & (ea_lon <= aws_lon.max())
    & (ea_lat >= aws_lat.min()) & (ea_lat <= aws_lat.max())
)
ea_lon_b = ea_lon[in_box]
ea_lat_b = ea_lat[in_box]

coslat = np.cos(np.deg2rad(aws_lat.mean()))  # longitude scaling
max_deg = 0.25

track_val = np.full(ea_lon_b.shape, np.nan)
sel_idx = []  # indices into the flattened AWS arrays
for i in range(ea_lon_b.size):
    dx = (aws_lon - ea_lon_b[i]) * coslat
    dy = aws_lat - ea_lat_b[i]
    d = np.sqrt(dx * dx + dy * dy)   # pythag distance to all aws pixels
    j = np.argmin(d)
    if d[j] <= max_deg:          # check distance to aws reasonable
        track_val[i] = aws_val[j]
        sel_idx.append(j)

sel_idx = np.unique(sel_idx)  # avoid repitions

ax.scatter(
    aws_lon[sel_idx],
    aws_lat[sel_idx],
    c="red",
    s=2,
    ec="None",
    zorder=4,
    transform=ccrs.PlateCarree(),
    label="Selected",
)

ax2.plot(ea_lat_b, track_val, lw=1, color="blue")
ax2.set_yscale("log")  # matches the LogNorm on the map; drop if you want linear
ax2.set_xlabel("Latitude along EarthCARE track [deg]")
ax2.set_ylabel("Cloud signal AWS33 [K]")
ax2.set_title("b)", loc="left")

fig.tight_layout()


plt.savefig(
    f"earthcare_coloc_{date_str}_start-{start}_end-{end}.png",
    facecolor="white",
    bbox_inches="tight",
    pad_inches=0.1,
    dpi=200,
)

plt.close()
ds.close()

