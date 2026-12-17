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

plt.style.use("../plotstyling.mplstyle")

def format_datetime_range(s):
    print(s)
    start_str, end_str = s.split("_")
    fmt = "%Y%m%d%H%M%S"
    start = datetime.strptime(start_str, fmt)
    end = datetime.strptime(end_str, fmt)
    return f"{start:%Y-%m-%d %H:%M} – {end:%H:%M UTC}"

proj = ccrs.PlateCarree()


date_str = "20260115"
files = sorted(Path("/scratch/may/aws/L2_cloud_signal/").glob(f"*{date_str}*.nc"))

for filepath in files:
    print(filepath)

    ds = xr.open_dataset(filepath)

    datetime_str = filepath.name[16:45]
    chipaws_filepath = Path(f"/scratch/may/aws/L2_chip-aws/chip-aws_{datetime_str}_v0.6.2.nc")
    chipaws_ds = xr.open_dataset(chipaws_filepath) if chipaws_filepath.exists() else None


    n_scans = ds.scan.values.shape[0]
    
    interval = 300
    start = 0
    end = interval
    
    for start in range(0, n_scans, interval):
        
        end += interval
        if end > n_scans:
            end = n_scans

        if end < 1200:
            continue

        if chipaws_ds is not None:
            batch_scans = ds.scan[start:end].values
            chipaws_scans = chipaws_ds.scan.values
            chipaws_start = np.searchsorted(chipaws_scans, batch_scans[0])
            chipaws_end = np.searchsorted(chipaws_scans, batch_scans[-1], side='right')
            chipaws_batch = chipaws_ds.isel(scan=slice(chipaws_start, chipaws_end))
            
        n_axes = 3 if chipaws_ds is not None else 2
        fig, axes = plt.subplots(1, n_axes, figsize=(18, 8), subplot_kw={"projection": proj})
        
        for ax in axes:
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
            ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
            ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=0)
            ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=0)
            gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.5, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            gl.xlabel_style = {'size': 16, 'rotation': 45}
            gl.ylabel_style = {'size': 16}
        
        data_aws33 = ds.Ta_CloudSignal_AWS33_mean[start:end,:]
        nan_mask_aws33 = np.isnan(data_aws33.values)
        bad_data_mask = ds.flag_bad_data[start:end,:].values != 0
        
        # only show NaNs where flag_bad_data is non-zero
        # i.e. these are cases with surface impact for all channels
        nan_to_plot_aws33 = nan_mask_aws33 & ~bad_data_mask

        """
        if nan_to_plot_aws33.any():
            axes[0].scatter(
                ds.longitude[start:end,:].values[nan_to_plot_aws33],
                ds.latitude[start:end,:].values[nan_to_plot_aws33],
                c="red",
                s=1.5,
                ec="None",
                label="Surface impact",
                zorder=1,
            )
        """
        
        im = axes[0].scatter(
            ds.longitude[start:end,:],
            ds.latitude[start:end,:],
            c=data_aws33,
            s=1.5,
            vmin=0,
            vmax=10,
            cmap=cmc.cm.dense,
            ec="None",
            zorder=2,
        )
        """
        if nan_mask_aws33.any():
            axes[0].legend(loc="lower left", fontsize=14, markerscale=10)
        """
        
        divider = make_axes_locatable(axes[0])
        cax = divider.append_axes("right", size=0.2, pad=0.3, axes_class=plt.Axes)
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Cloud signal AWS33 [K]")
    
        axes[0].set_title(f"a) {format_datetime_range(filepath.name[16:45])}", fontsize=20, loc="left")

        # ------- CLOUD SIGNAL AWS35 --------

        data_aws35 = ds.Ta_CloudSignal_AWS35_mean[start:end,:]
        nan_mask_aws35 = np.isnan(data_aws35.values)
        bad_data_mask = ds.flag_bad_data[start:end,:].values != 0
        
        # only show NaNs where flag_bad_data is non-zero
        # i.e. these are cases with surface impact for all channels
        nan_to_plot_aws35 = nan_mask_aws35 & ~bad_data_mask

        """
        if nan_to_plot_aws35.any():
            axes[1].scatter(
                ds.longitude[start:end,:].values[nan_to_plot_aws35],
                ds.latitude[start:end,:].values[nan_to_plot_aws35],
                c="red",
                s=1.5,
                ec="None",
                label="Surface impact",
                zorder=1,
            )
        """
        
        im = axes[1].scatter(
            ds.longitude[start:end,:],
            ds.latitude[start:end,:],
            c=data_aws35,
            s=1.5,
            vmin=0,
            vmax=10,
            cmap=cmc.cm.dense,
            ec="None",
            zorder=2,
        )
        

        divider = make_axes_locatable(axes[1])
        cax = divider.append_axes("right", size=0.2, pad=0.3, axes_class=plt.Axes)
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Cloud signal AWS35 [K]")

        axes[1].set_title(f"b)", fontsize=20, loc="left")
        

        # ------ CHIP-AWS FWP ------ 
        if chipaws_ds is not None:
            im2 = axes[2].scatter(
                chipaws_batch.longitude,
                chipaws_batch.latitude,
                c=chipaws_batch.fwp_mean,
                s=1.5,
                norm=LogNorm(vmin=1e-2, vmax=1e2),
                cmap="magma",
                ec="None",
                zorder=2,
            )
    
            divider2 = make_axes_locatable(axes[2])
            cax2 = divider2.append_axes("right", size=0.2, pad=0.3, axes_class=plt.Axes)
            cbar2 = fig.colorbar(im2, cax=cax2)
            cbar2.set_label(r"FWP [kg/m$^{2}$]")

            axes[2].set_title(f"c) CHIP-AWS", fontsize=20, loc="left")

        lon_min = float(ds.longitude[start:end,:].min())
        lon_max = float(ds.longitude[start:end,:].max())
        lat_min = float(ds.latitude[start:end,:].min())
        lat_max = float(ds.latitude[start:end,:].max())
        
        for ax in axes:
            ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)
            ax.tick_params("x", rotation=45)
    
        fig.tight_layout()
    
        
        plt.savefig(
            f"../figures/retrievals_on_obs/cloud_signal_retrieval_{filepath.name[16:45]}_start-{start}_end-{end}.png",
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.1,
            dpi=200,
        )

        plt.close()
        ds.close()
        if chipaws_ds is not None:
            chipaws_ds.close()
        
