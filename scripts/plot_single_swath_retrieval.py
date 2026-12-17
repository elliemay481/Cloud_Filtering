import xarray as xr
import numpy as np
from pathlib import Path
import copy
import cmocean as cmc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

plt.style.use("../plotstyling.mplstyle")


def format_datetime_range(s, ds, start, end):
    import pandas as pd
    start = pd.Timestamp(ds.scan.values[start])
    end   = pd.Timestamp(ds.scan.values[end])
    return f"{start:%Y-%m-%d %H:%M} - {end:%H:%M UTC}"


proj = ccrs.PlateCarree()

date_str = "20250605005256_20250605023242"  # 600-1200
filepath = f"/scratch/may/aws/L2_cloud_signal/l2_cloud_signal_{date_str}.nc"
ds = xr.open_dataset(filepath)

chipaws_filepath = Path(f"/scratch/may/aws/L2_chip-aws/chip-aws_{date_str}_v0.6.2.nc")
chipaws_ds = xr.open_dataset(chipaws_filepath) if chipaws_filepath.exists() else None

start = 600
end = 1200

if chipaws_ds is not None:
    batch_scans = ds.scan[start:end].values
    chipaws_scans = chipaws_ds.scan.values
    chipaws_start = np.searchsorted(chipaws_scans, batch_scans[0])
    chipaws_end = np.searchsorted(chipaws_scans, batch_scans[-1], side="right")
    chipaws_batch = chipaws_ds.isel(scan=slice(chipaws_start, chipaws_end))

have_chip = chipaws_ds is not None

# ---- gridspec layout: plots + colorbars + spacers as columns ----
PLOT, SGAP, PGAP, CB = 1.0, 0.05, 0.15, 0.04

if have_chip:
    width_ratios = [PLOT, SGAP, PLOT, SGAP, PLOT, CB, PGAP, PLOT, SGAP, PLOT, CB]
    plot_cols = [0, 2, 4, 7, 9]
    cbar_cols = [5, 10]
else:
    width_ratios = [PLOT, SGAP, PLOT, SGAP, PLOT, CB]
    plot_cols = [0, 2, 4]
    cbar_cols = [5]

fig = plt.figure(figsize=(30, 10))
gs = fig.add_gridspec(1, len(width_ratios), width_ratios=width_ratios, wspace=0.2)

axes = [fig.add_subplot(gs[0, c], projection=proj) for c in plot_cols]
caxes = [fig.add_subplot(gs[0, c]) for c in cbar_cols]
cax_cloud = caxes[0]
cax_fwp = caxes[1] if have_chip else None

for ax in axes:
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=0)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 20, "rotation": 45}
    gl.ylabel_style = {"size": 20}

# ------- a) CLOUD SIGNAL AWS44 -------
data_aws44 = ds.Ta_CloudSignal_AWS44_mean[start:end, :]
nan_mask_aws44 = np.isnan(data_aws44.values)
bad_data_mask = ds.flag_bad_data[start:end, :].values != 0
nan_to_plot_aws44 = nan_mask_aws44 & ~bad_data_mask

axes[0].scatter(
    ds.longitude[start:end, :],
    ds.latitude[start:end, :],
    c=data_aws44,
    s=2,
    vmin=0,
    vmax=8,
    cmap=cmc.cm.dense,
    ec="None",
    zorder=2,
)
axes[0].set_title(f"a) AWS44", loc="left")

# ------- b) CLOUD SIGNAL AWS33 -------
data_aws33 = ds.Ta_CloudSignal_AWS33_mean[start:end, :]
nan_mask_aws33 = np.isnan(data_aws33.values)
bad_data_mask = ds.flag_bad_data[start:end, :].values != 0
nan_to_plot_aws33 = nan_mask_aws33 & ~bad_data_mask

axes[1].scatter(
    ds.longitude[start:end, :],
    ds.latitude[start:end, :],
    c=data_aws33,
    s=2,
    vmin=0,
    vmax=8,
    cmap=cmc.cm.dense,
    ec="None",
    zorder=2,
)
axes[1].set_title(f"b) AWS33", loc="left")
# {format_datetime_range(date_str, ds, start, end)}

# ------- c) CLOUD SIGNAL AWS35 -------
data_aws35 = ds.Ta_CloudSignal_AWS35_mean[start:end, :]
nan_mask_aws35 = np.isnan(data_aws35.values)
bad_data_mask = ds.flag_bad_data[start:end, :].values != 0
nan_to_plot_aws35 = nan_mask_aws35 & ~bad_data_mask

im_cloud = axes[2].scatter(
    ds.longitude[start:end, :],
    ds.latitude[start:end, :],
    c=data_aws35,
    s=2,
    vmin=0,
    vmax=8,
    cmap=cmc.cm.dense,
    ec="None",
    zorder=2,
)
axes[2].set_title("c) AWS35", loc="left")

print(np.max(data_aws44), np.max(data_aws33), np.max(data_aws35))

# ------- d) / e) CHIP-AWS & CCIC FWP -------
if have_chip:
    cmap = copy.copy(cmc.cm.matter_r)
    cmap.set_under("black")

    axes[3].scatter(
        chipaws_batch.longitude,
        chipaws_batch.latitude,
        c=chipaws_batch.fwp_mean,
        s=2,
        norm=LogNorm(vmin=1e-2, vmax=1e2),
        cmap=cmap,
        ec="None",
        zorder=2,
    )
    axes[3].set_title("d) CHIP-AWS", loc="left")

    # black underlayer on axes[4]
    axes[4].scatter(
        chipaws_batch.longitude,
        chipaws_batch.latitude,
        color="black",
        s=2,
        ec="None",
        zorder=1,
    )
    im_fwp = axes[4].scatter(
        chipaws_batch.longitude,
        chipaws_batch.latitude,
        c=chipaws_batch.fwp_ccic,
        s=2,
        norm=LogNorm(vmin=1e-2, vmax=1e2),
        cmap=cmap,
        ec="None",
        zorder=2,
    )
    axes[4].set_title("e) CCIC", loc="left")

# ---- shared extent ----
lon_min = float(ds.longitude[start:end, :].min())
lon_max = float(ds.longitude[start:end, :].max())
lat_min = float(ds.latitude[start:end, :].min())
lat_max = float(ds.latitude[start:end, :].max())
for ax in axes:
    ax.set_extent([lon_min, lon_max, lat_min, 60], crs=proj)

# ---- two colorbars ----
cbar_cloud = fig.colorbar(im_cloud, cax=cax_cloud, extend="both")
cbar_cloud.set_label("Cloud signal [K]", labelpad=15)

if have_chip:
    cbar_fwp = fig.colorbar(im_fwp, cax=cax_fwp, extend="both")
    cbar_fwp.set_label(r"FWP [kg/m$^{2}$]")

# ---- match colorbar boxes to the (aspect-shrunk) cartopy plots ----
fig.canvas.draw()

def place_cbar(cax, ax, pad=0.008):
    p = ax.get_position()
    w = cax.get_position().width
    cax.set_position([p.x1 + pad, p.y0, w, p.height])

place_cbar(cax_cloud, axes[2])
if have_chip:
    place_cbar(cax_fwp, axes[4])

plt.savefig(
    f"../figures/swaths_for_manuscript/cloud_signal_retrieval_{date_str}_start-{start}_end-{end}.png",
    facecolor="white",
    bbox_inches="tight",
    pad_inches=0.1,
    dpi=200,
)

plt.close()
ds.close()
if chipaws_ds is not None:
    chipaws_ds.close()