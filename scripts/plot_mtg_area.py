import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── config ────────────────────────────────────────────────────────────────
MTG_FILE = "../../../DataStorage/MTG/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-2-OCA--FD--x-x---x_C_EUMT_20250605110905_L2PF_OPE_20250605105000_20250605110000_N__C_0066_0000/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-2-OCA--FD------NC4E_C_EUMT_20250605110549_L2PF_OPE_20250605105000_20250605110000_N__C_0066_0000.nc"
SUBSAMPLE = 10  # increase to speed up plotting on lower-res displays

# ── reprojection (same geometry as MTG_utils) ───────────────────────────────
def project_scan_angles_to_coords(ds_MTG, x, y):
    proj_attrs = ds_MTG["mtg_geos_projection"].attrs
    h_sat = proj_attrs["perspective_point_height"]
    r_eq = proj_attrs["semi_major_axis"]
    r_pol = proj_attrs["semi_minor_axis"]
    H = h_sat + r_eq
    theta_0 = proj_attrs["longitude_of_projection_origin"]

    a = ((np.sin(x)) ** 2 +
         (np.cos(x)) ** 2 * ((np.cos(y)) ** 2 + ((r_eq ** 2 / r_pol ** 2) * (np.sin(y)) ** 2)))
    b = -2 * H * np.cos(x) * np.cos(y)
    c = H ** 2 - r_eq ** 2
    discriminant = b ** 2 - 4 * a * c

    r_s = np.where(discriminant >= 0,
                    (-b - np.sqrt(np.maximum(discriminant, 0))) / (2 * a),
                    np.nan)
    s_x = r_s * np.cos(x) * np.cos(y)
    s_y = -r_s * np.sin(x)
    s_z = r_s * np.cos(x) * np.sin(y)

    lat = np.arctan(((r_eq ** 2) / (r_pol ** 2)) *
                     (s_z / np.sqrt(np.square(H - s_x) + s_y ** 2)))
    lon = theta_0 - np.rad2deg(np.arctan(s_y / (H - s_x)))
    return np.rad2deg(lat), lon


# ── load data ────────────────────────────────────────────────────────────
ds = xr.open_dataset(MTG_FILE)

x = ds["x"].values[::SUBSAMPLE][::-1]
y = ds["y"].values[::SUBSAMPLE]
xx, yy = np.meshgrid(x, y)

lats, lons = project_scan_angles_to_coords(ds, xx, yy)
phase = ds["retrieved_cloud_phase"].values[::SUBSAMPLE, ::SUBSAMPLE]

on_disk = np.isfinite(lons) & np.isfinite(lats)

ds.close()

# flatten for scatter plotting
lons_flat = lons[on_disk]
lats_flat = lats[on_disk]
phase_flat = phase[on_disk]

# cloud mask: any valid phase retrieval (1 = liquid, 2 = ice, 3 = mixed/two-layer)
is_cloud = np.isin(phase_flat, [1, 2, 3])

# ── plot ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 7))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_global()

ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)
ax.add_feature(cfeature.LAND, facecolor="0.9")
ax.add_feature(cfeature.OCEAN, facecolor="0.97")
ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", linestyle="--")

# clear-sky pixels in grey
ax.scatter(
    lons_flat[~is_cloud], lats_flat[~is_cloud],
    s=1, color="lightgray", transform=ccrs.PlateCarree(), label="clear"
)

# cloud pixels colored by phase
phase_colors = {1: ("liquid", "royalblue"), 2: ("ice", "orangered"), 3: ("mixed", "purple")}
for code, (name, color) in phase_colors.items():
    mask = phase_flat == code
    if np.any(mask):
        ax.scatter(
            lons_flat[mask], lats_flat[mask],
            s=1, color=color, transform=ccrs.PlateCarree(), label=name
        )

# reference lines at latitude +30 and -30 deg
ax.plot([-180, 180], [30, 30], transform=ccrs.PlateCarree(), color="black", linewidth=1, linestyle=":")
ax.plot([-180, 180], [-30, -30], transform=ccrs.PlateCarree(), color="black", linewidth=1, linestyle=":")

ax.set_title("MTG retrieved cloud phase")
ax.legend(loc="lower left", markerscale=8, fontsize=8)

plt.tight_layout()
plt.savefig("mtg_cloud_plot.png", dpi=200)
plt.show()