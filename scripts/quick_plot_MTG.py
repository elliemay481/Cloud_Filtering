import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── load one MTG file ─────────────────────────────────────────────────────────

nc_file = "../../../DataStorage/MTG/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-2-OCA--FD--x-x---x_C_EUMT_20250605012717_L2PF_OPE_20250605011000_20250605012000_N__C_0008_0000/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-2-OCA--FD------NC4E_C_EUMT_20250605012438_L2PF_OPE_20250605011000_20250605012000_N__C_0008_0000.nc"   # put your path here
ds_MTG  = xr.open_dataset(nc_file)

# ── reproject ─────────────────────────────────────────────────────────────────

proj_attrs = ds_MTG["mtg_geos_projection"].attrs
h_sat   = proj_attrs["perspective_point_height"]
r_eq    = proj_attrs["semi_major_axis"]
r_pol   = proj_attrs["semi_minor_axis"]
H       = h_sat + r_eq
theta_0 = proj_attrs["longitude_of_projection_origin"]

SUBSAMPLE = 4   # speed up — increase if too slow

x = ds_MTG["x"].values[::SUBSAMPLE][::-1]
y = ds_MTG["y"].values[::SUBSAMPLE]
xx, yy = np.meshgrid(x, y)

a = (np.sin(xx))**2 + (np.cos(xx))**2 * ((np.cos(yy))**2 + ((r_eq**2 / r_pol**2) * (np.sin(yy))**2))
b = -2 * H * np.cos(xx) * np.cos(yy)
c = H**2 - r_eq**2

discriminant = b**2 - 4*a*c
r_s = np.where(discriminant >= 0,
               (-b - np.sqrt(np.maximum(discriminant, 0))) / (2*a),
               np.nan)

s_x = r_s * np.cos(xx) * np.cos(yy)
s_y = -r_s * np.sin(xx)
s_z = r_s * np.cos(xx) * np.sin(yy)

lats = np.rad2deg(np.arctan(((r_eq**2) / (r_pol**2)) *
                             (s_z / np.sqrt(np.square(H - s_x) + s_y**2))))
lons = theta_0 - np.rad2deg(np.arctan(s_y / (H - s_x)))

phase = ds_MTG["retrieved_cloud_phase"].values[::SUBSAMPLE, ::SUBSAMPLE]
has_cloud = np.isin(phase, [1, 2, 3])

# ── plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(12, 8),
                       subplot_kw={"projection": ccrs.PlateCarree()})

ax.set_global()
ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
ax.add_feature(cfeature.LAND,  facecolor="lightgray", alpha=0.8, zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor="white",     zorder=0)

gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray",
                  alpha=0.5, linestyle="--")
gl.top_labels = gl.right_labels = False
gl.xlocator = plt.FixedLocator(range(-180, 181, 30))
gl.ylocator = plt.FixedLocator(range(-90, 91, 30))

lons_plot = np.where(np.isfinite(lons), lons, 0.0)
lats_plot = np.where(np.isfinite(lats), lats, 0.0)
cloud_data = np.where(has_cloud, 1.0, np.nan)

ax.pcolormesh(lons_plot, lats_plot, np.ma.masked_invalid(cloud_data),
              transform=ccrs.PlateCarree(),
              cmap="Blues", vmin=0, vmax=1,
              shading="nearest", rasterized=True)

plt.title("MTG cloud phase coverage (phases 1, 2, 3)")
plt.tight_layout()
plt.show()

ds_MTG.close()
