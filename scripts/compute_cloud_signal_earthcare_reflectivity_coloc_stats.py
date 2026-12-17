"""Comparison of the AWS cloud signal (Ta_CloudSignal_AWSxx_mean) with EarthCARE CPR reflectivity,
for each AWS channel in AWS_CHANNELS.

EarthCARE reflectivity (CPR_reflectivity_factor, dBZ) is a (along_track, JSG_height)
field. Each profile is reduced to one value in two ways, and statistics are computed
for each:
    max:  the maximum reflectivity over height
    mean: the mean reflectivity over the heights with an echo, averaged in linear
          units (mm^6/m^3) and converted back to dBZ

For each reduction and each AWS channel, computes 1D histograms of all cases, for the
AWS cloud signal and for the EarthCARE column reflectivity, plus a 2D histogram of the
two, i.e. AWS cloud signal vs EarthCARE column reflectivity. The two reductions are
saved to separate files; each file holds the statistics of all channels.

The latitude of every AWS pixel that enters the histograms is also kept, so the
latitude range of the collocations used can be reported.

Output file structure (one per reduction):
    {
        "aws_bins": ..., "ea_bins": ..., "channels": ["AWS31", ...], "config": {...},
        "stats": {
            "AWS31": {"aws_counts", "ea_counts", "joint_counts", "aws_n", "ea_n",
                      "aws_hist_density", "ea_hist_density", "aws_variable",
                      "lat"},
            "AWS32": {...},
            ...
        },
    }
e.g. d["stats"]["AWS33"]["joint_counts"], d["stats"]["AWS33"]["lat"].

Profiles with no valid reflectivity (no echo), and values below NO_ECHO_DBZ, are set
to NO_ECHO_DBZ, so clear-sky profiles are kept and end up in the lowest bin.

The AWS cloud signal uses linear bins of width 0.25, centred on multiples of 0.25,
from -10 to 20.
EarthCARE reflectivity uses linear bins of width 1 dBZ from -40 to 20.

Collocation, as in utils.colocate_pair_nearest_profile: one AWS pixel per fov,
the one closest to the EarthCARE track (within max_dist_km), with EarthCARE averaged
over all profiles within avg_dist_km of that pixel. The average is done in linear
units and converted back to dBZ. This is done separately for each channel, among the
pixels with a valid value in that channel, so each channel gives the same result as
running the single-channel version for it. The AWS cloud signal files are global, so
only AWS pixels north of ARCTIC_MIN_LAT are used.

Reads a list of collocations created by find_collocations.py.
Mirrors the calling of find_collocations.py, i.e. calling with the argument 2025-07
loads the list of collocations created by calling 'python find_collocations.py 2025-07'

To use:
python compute_cloud_signal_earthcare_reflectivity_coloc_stats.py 2025-07                    # one month
python compute_cloud_signal_earthcare_reflectivity_coloc_stats.py 2025-04:2026-03            # range, both months included
python compute_cloud_signal_earthcare_reflectivity_coloc_stats.py 2025-07 2025-08 2026-06    # separate months
python compute_cloud_signal_earthcare_reflectivity_coloc_stats.py 2025-07:2025-08 2026-06    # ranges and months mixed
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# ============================================================
# CONFIG
# ============================================================
max_dist_km = 15.0          # largest distance from the AWS pixel to the EarthCARE track
avg_dist_km = 15.0          # EarthCARE profiles within this distance of the pixel are averaged
min_ec_points = 1           # minimum EarthCARE profiles needed in that average

ARCTIC_MIN_LAT = 60.0       # only AWS pixels north of this latitude are used

# AWS scans used from each file. The cloud signal files are global, so the Arctic
# part of an orbit can be anywhere in the file: use all scans (end=None).
start, end = 0, None

EA_VAR = "CPR_reflectivity_factor"      # EarthCARE reflectivity variable [dBZ]
NO_ECHO_DBZ = -40.0                     # floor: no-echo profiles and weaker values get this
FILL_THRESHOLD = 1e30                   # values above this are fill values (9.96921e+36)

# Ways of reducing a reflectivity profile to one value
REDUCTIONS = ("max", "mean")

# AWS channels, and the cloud signal variable for each in the files
AWS_CHANNELS = ("31", "32", "33", "34", "35", "36", "41", "42", "43", "44")
AWS_VAR_TEMPLATE = "Ta_CloudSignal_AWS{}_mean"
AWS_VARS = {f"AWS{ch}": AWS_VAR_TEMPLATE.format(ch) for ch in AWS_CHANNELS}

# AWS cloud signal: linear bins, width 0.25, centred on multiples of 0.25, -10 to 20
aws_bins = np.arange(-10.125, 20.25, 0.25)
# EarthCARE column reflectivity: linear bins, width 1 dBZ, from -40 to 20
ea_bins = np.arange(-40, 20.25, 1)

data_dir = Path("/home/maye/Cloud_Filtering/data")

KM_PER_DEG = 111.2
EARTH_RADIUS_KM = KM_PER_DEG * 180.0 / np.pi   # consistent with KM_PER_DEG


# ============================================================
# REFLECTIVITY
# ============================================================
def dbz_to_linear(dbz):
    return 10.0 ** (dbz / 10.0)


def linear_to_dbz(z):
    return 10.0 * np.log10(z)


def mean_dbz(dbz):
    """Mean of reflectivities given in dBZ, averaged in linear units."""
    return linear_to_dbz(np.mean(dbz_to_linear(dbz)))


def column_reflectivities(z):
    """Column max and column mean reflectivity [dBZ], one value per profile each.

    z is (along_track, height) in dBZ. Fill values are treated as missing.
    The mean is over the heights with a valid value, in linear units.
    Profiles with no valid value, and values below NO_ECHO_DBZ, get NO_ECHO_DBZ.
    """
    z = np.asarray(z, dtype=np.float64)
    valid = np.isfinite(z) & (z < FILL_THRESHOLD)
    z = np.where(valid, z, np.nan)

    has_echo = valid.any(axis=1)
    zmax = np.full(z.shape[0], NO_ECHO_DBZ)
    zmean = np.full(z.shape[0], NO_ECHO_DBZ)

    ze = z[has_echo]
    zmax[has_echo] = np.nanmax(ze, axis=1)
    zmean[has_echo] = linear_to_dbz(np.nanmean(dbz_to_linear(ze), axis=1))

    return {
        "max": np.maximum(zmax, NO_ECHO_DBZ),
        "mean": np.maximum(zmean, NO_ECHO_DBZ),
    }


# ============================================================
# LOADING
# ============================================================
def load_aws(aws_filepath, start=0, end=None):
    """AWS positions and cloud signal of each channel, one entry per pixel.

    The variables are (scan, fov) arrays; they are flattened, with the scan
    and fov of each pixel kept alongside. The signals are in aws["signal"][name],
    e.g. aws["signal"]["AWS33"]. A channel missing from the file is all NaN.
    """
    signal = {}
    with xr.open_dataset(aws_filepath) as ds:
        lat = ds["latitude"].values[start:end]
        lon = ds["longitude"].values[start:end]
        for name, var in AWS_VARS.items():
            if var in ds:
                signal[name] = ds[var].values[start:end]
            else:
                print(f"    {var} not in file, {name} skipped for this file")
                signal[name] = np.full(lat.shape, np.nan)

    for name, values in signal.items():
        if lat.ndim != 2 or values.shape != lat.shape:
            raise ValueError(f"expected (scan, fov) arrays, got latitude {lat.shape} "
                             f"and {AWS_VARS[name]} {values.shape}")

    n_scan, n_fov = lat.shape
    scan, fov = np.meshgrid(np.arange(start, start + n_scan), np.arange(n_fov),
                            indexing="ij")
    return {
        "lat": lat.ravel(),
        "lon": lon.ravel(),
        "scan": scan.ravel(),
        "fov": fov.ravel(),           # across-track position, 0 to n_fov - 1
        "signal": {name: values.ravel() for name, values in signal.items()},
    }


def load_earthcare(ea_filepath):
    """EarthCARE positions and column reflectivities, one entry per profile.

    The reflectivities are in ea["dbz"]["max"] and ea["dbz"]["mean"].
    """
    with xr.open_datatree(ea_filepath, engine="h5netcdf") as ea_data:
        sci = ea_data["ScienceData"]
        z = sci[EA_VAR]
        if z.ndim != 2 or z.dims[0] != "along_track":
            raise ValueError(f"expected (along_track, height) for {EA_VAR}, got {z.dims}")
        return {
            "lon": np.asarray(sci.longitude.values),
            "lat": np.asarray(sci.latitude.values),
            "dbz": column_reflectivities(z.values),
        }


# ============================================================
# COLLOCATION
# ============================================================
def distance_km(lat1, lon1, lat2, lon2):
    """Distance along the Earth's surface [km] between points given in degrees.

    Haversine formula: exact on a sphere, works across the dateline and near
    the pole, and broadcasts like any numpy operation.
    """
    lat1, lon1, lat2, lon2 = (np.deg2rad(v) for v in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def colocate_nearest_profile(aws, ea, max_dist_km=15.0, avg_dist_km=15.0):
    """Collocate AWS pixels with EarthCARE, one AWS pixel per fov, for each channel.

    For each channel and each fov (across-track position):
    1. Among the pixels in this fov with a valid value in this channel, the one
       closest to the EarthCARE track is kept, if it is within max_dist_km of a
       profile.
    2. Each EarthCARE column reflectivity (max and mean) is averaged over all
       profiles within avg_dist_km of that pixel, in linear units (no-echo
       profiles included at NO_ECHO_DBZ). A pixel with no profile within
       avg_dist_km is dropped.

    The distances are computed once per fov and shared by all channels.
    Only AWS pixels north of ARCTIC_MIN_LAT with a valid position are considered.

    Returns {channel name: collocations}, each with one entry per selected AWS
    pixel, sorted by fov. The EarthCARE reflectivities are in
    out[name]["ea_dbz_max"] and out[name]["ea_dbz_mean"].
    """
    keys = ["lat", "lon", "scan", "fov", "aws_signal", "dist_km", "n_ea_profiles"]
    keys += [f"ea_dbz_{r}" for r in REDUCTIONS]
    out = {name: {key: [] for key in keys} for name in aws["signal"]}

    ea_ok = np.flatnonzero(np.isfinite(ea["lat"]) & np.isfinite(ea["lon"]))
    pos_ok = (np.isfinite(aws["lat"]) & np.isfinite(aws["lon"])
              & (aws["lat"] > ARCTIC_MIN_LAT))
    ea_lat = ea["lat"][ea_ok]
    ea_lon = ea["lon"][ea_ok]

    if ea_ok.size > 0:
        # iterate over AWS fovs, since the EarthCARE track crosses many fovs and fewer scans
        for fov in np.unique(aws["fov"][pos_ok]):
            aws_points = np.flatnonzero(pos_ok & (aws["fov"] == fov))

            # distances [km]: rows = AWS pixels in this fov, columns = EarthCARE profiles
            d = distance_km(aws["lat"][aws_points][:, None], aws["lon"][aws_points][:, None],
                            ea_lat[None, :], ea_lon[None, :])
            nearest = d.min(axis=1)

            for name, signal in aws["signal"].items():
                # pixels in this fov with a valid value in this channel
                ok = np.isfinite(signal[aws_points])
                if not ok.any():
                    continue
                k = np.argmin(np.where(ok, nearest, np.inf))   # closest valid pixel
                if nearest[k] > max_dist_km:    # the track does not pass close to it
                    continue
                j = aws_points[k]

                # EarthCARE profiles within avg_dist_km of the selected pixel
                within = d[k] <= avg_dist_km
                ea_samples = ea_ok[within]
                if ea_samples.size == 0:
                    continue

                o = out[name]
                for r in REDUCTIONS:
                    dbz = ea["dbz"][r][ea_samples]
                    dbz = dbz[np.isfinite(dbz)]
                    o[f"ea_dbz_{r}"].append(mean_dbz(dbz) if dbz.size else np.nan)
                o["n_ea_profiles"].append(ea_samples.size)

                o["lat"].append(aws["lat"][j])
                o["lon"].append(aws["lon"][j])
                o["scan"].append(aws["scan"][j])
                o["fov"].append(aws["fov"][j])
                o["aws_signal"].append(signal[j])
                o["dist_km"].append(nearest[k])

    return {name: {key: np.asarray(val) for key, val in o.items()}
            for name, o in out.items()}


def colocate_pair(aws_filepath, ea_filepath, start=0, end=None,
                  max_dist_km=15.0, avg_dist_km=15.0):
    aws = load_aws(aws_filepath, start=start, end=end)
    ea = load_earthcare(ea_filepath)
    return colocate_nearest_profile(aws, ea, max_dist_km=max_dist_km,
                                    avg_dist_km=avg_dist_km)


# ============================================================
# COLLOCATION PAIRS
# ============================================================
def parse_months():
    """The months to process, and a name for them to use in file names.

    Same as in find_collocations.py, so the same arguments give the same file name.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("months", nargs="+",
                   help="months as YYYY-MM, or ranges as YYYY-MM:YYYY-MM (both included)")
    args = p.parse_args()

    months, names = [], []
    for item in args.months:
        first, _, last = item.partition(":")
        try:
            rng = pd.period_range(first, last or first, freq="M")
        except ValueError as err:
            p.error(f"could not read {item}: {err}")
        if len(rng) == 0:
            p.error(f"{item}: the end month is before the start month")
        months.extend(rng)
        names.append(f"{rng[0]}" if len(rng) == 1 else f"{rng[0]}_to_{rng[-1]}")
    return sorted(set(months)), "_".join(names)


# ============================================================
# HISTOGRAMS
# ============================================================
class HistogramAccumulator:
    """1D histograms of AWS and EarthCARE values, their 2D joint histogram,
    and the latitudes of the AWS pixels that went into them."""

    def __init__(self):
        n_aws_bins = len(aws_bins) - 1
        n_ea_bins = len(ea_bins) - 1
        self.aws_counts = np.zeros(n_aws_bins, dtype=np.int64)
        self.ea_counts = np.zeros(n_ea_bins, dtype=np.int64)
        # rows = EarthCARE reflectivity bins, columns = AWS cloud signal bins
        self.joint_counts = np.zeros((n_ea_bins, n_aws_bins), dtype=np.int64)
        self.aws_n = 0
        self.ea_n = 0
        self.lat = []

    def add(self, aws_values, ea_values, lat):
        aws_c, _ = np.histogram(aws_values, bins=aws_bins)
        ea_c, _ = np.histogram(ea_values, bins=ea_bins)
        self.aws_counts += aws_c
        self.ea_counts += ea_c

        jc, _, _ = np.histogram2d(ea_values, aws_values, bins=[ea_bins, aws_bins])
        self.joint_counts += jc.astype(np.int64)

        # number of samples that contributed to each histogram
        self.aws_n += aws_c.sum()
        self.ea_n += ea_c.sum()

        # latitudes of the pairs that fall inside the joint histogram,
        # so the latitudes describe exactly the data in the figure
        in_joint = ((ea_values >= ea_bins[0]) & (ea_values <= ea_bins[-1])
                    & (aws_values >= aws_bins[0]) & (aws_values <= aws_bins[-1]))
        self.lat.append(np.asarray(lat, dtype=float)[in_joint])

    def latitudes(self):
        return np.concatenate(self.lat) if self.lat else np.array([])

    def output(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            aws_density = self.aws_counts / (self.aws_n * np.diff(aws_bins))
            ea_density = self.ea_counts / (self.ea_n * np.diff(ea_bins))
        return {
            "aws_counts": self.aws_counts,
            "ea_counts": self.ea_counts,
            "joint_counts": self.joint_counts,
            "aws_n": self.aws_n,
            "ea_n": self.ea_n,
            "aws_hist_density": aws_density,
            "ea_hist_density": ea_density,
            "lat": self.latitudes(),
        }


def print_latitudes(label, lat):
    if lat.size == 0:
        print(f"    {label}: no collocations")
        return
    print(f"    {label}: n = {lat.size}, "
          f"range {lat.min():.2f} to {lat.max():.2f} deg N, "
          f"1st-99th percentile {np.percentile(lat, 1):.2f} to "
          f"{np.percentile(lat, 99):.2f} deg N, "
          f"median {np.median(lat):.2f} deg N")


def reduction_output(hists, reduction):
    """Everything saved for one reduction: the bins, config and all channels."""
    return {
        "aws_bins": aws_bins,
        "ea_bins": ea_bins,
        "channels": list(AWS_VARS),
        "stats": {name: {**h.output(), "aws_variable": AWS_VARS[name]}
                  for name, h in hists.items()},
        "config": {
            "max_dist_km": max_dist_km,
            "avg_dist_km": avg_dist_km,
            "min_ec_points": min_ec_points,
            "arctic_min_lat": ARCTIC_MIN_LAT,
            "scans": (start, end),
            "aws_variables": dict(AWS_VARS),
            "ea_variable": EA_VAR,
            "ea_reduction": reduction,
            "ea_reduction_description": {
                "max": "column max over height [dBZ]",
                "mean": "column mean over heights with echo, in linear units [dBZ]",
            }[reduction],
            "no_echo_dbz": NO_ECHO_DBZ,
        },
    }


def main():
    months, span = parse_months()

    pairs_file = data_dir / f"earthcare_aws_file_pairs_{span}.pkl"
    out_files = {
        r: data_dir / f"cloud_signal_earthcare_reflectivity_col{r}_histograms_allchannels_{span}.pkl"
        for r in REDUCTIONS
    }

    with open(pairs_file, "rb") as f:
        file_pairs = pickle.load(f)
    print(f"{len(file_pairs)} file pairs")

    # hists[reduction][channel name]
    hists = {r: {name: HistogramAccumulator() for name in AWS_VARS} for r in REDUCTIONS}

    n_pairs = len(file_pairs)
    for k, (aws_filepath, ea_filepath) in enumerate(file_pairs, 1):
        print(f"[{k}/{n_pairs}] {Path(aws_filepath).name}", flush=True)

        try:
            cols = colocate_pair(aws_filepath, ea_filepath, start=start, end=end,
                                 max_dist_km=max_dist_km, avg_dist_km=avg_dist_km)
        except Exception as err:      # one bad file should not stop the run
            print(f"    failed: {type(err).__name__}: {err}")
            continue

        for name, col in cols.items():
            for r in REDUCTIONS:
                # enough EarthCARE profiles in the average, and both values valid
                ea_values = col[f"ea_dbz_{r}"]
                valid = ((col["n_ea_profiles"] >= min_ec_points)
                         & np.isfinite(col["aws_signal"]) & np.isfinite(ea_values))
                hists[r][name].add(col["aws_signal"][valid], ea_values[valid],
                                   col["lat"][valid])

    data_dir.mkdir(parents=True, exist_ok=True)
    for r in REDUCTIONS:
        print(f"column {r}:")
        for name, h in hists[r].items():
            print(f"    {name}: {h.aws_n} AWS values and {h.ea_n} EarthCARE values "
                  f"in the histograms")
        with open(out_files[r], "wb") as f:
            pickle.dump(reduction_output(hists[r], r), f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved to {out_files[r]}")

    # latitude range of the collocations used (column max, as in the figure)
    print("\nLatitudes of the AWS pixels in the histograms (column max):")
    for name, h in hists["max"].items():
        print_latitudes(name, h.latitudes())
    all_lat = np.concatenate([h.latitudes() for h in hists["max"].values()])
    print_latitudes("all channels", all_lat)


if __name__ == "__main__":
    main()