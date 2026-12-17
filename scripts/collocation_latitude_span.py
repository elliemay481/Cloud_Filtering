"""Latitude and time span of the AWS-EarthCARE collocations.

Uses the loading and collocation functions of
compute_cloud_signal_earthcare_reflectivity_coloc_stats.py, so the collocations are
the same as in the statistics. That script must be in the same directory.

For each channel, saves the latitude, longitude and time of every collocated AWS
pixel, and prints:
    - the min, max and some percentiles of the latitude
    - the first and last collocation time
    - per month: the number of file pairs, and the number of collocations per channel,
      including the requested months with no data at all

The time of a collocation is the start time of the EarthCARE file (frame), taken from
its file name, e.g. ECA_EXBC_ACM_CAP_2B_20260601T013123Z_20260601T032906Z_11407C.h5.
That is accurate to within the length of one file, well within a month.

To use (same arguments as the statistics script):
python collocation_latitude_span.py 2025-04:2026-03
"""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

import compute_cloud_signal_earthcare_reflectivity_coloc_stats as stats

# only collocations that the statistics would use: enough EarthCARE profiles,
# and a valid cloud signal and reflectivity
REDUCTION = "max"     # the reflectivity used to check validity; mean and max are valid together

TIME_PATTERN = re.compile(r"_(\d{8}T\d{6})Z_")


def earthcare_file_time(ea_filepath):
    """Start time of an EarthCARE file, from its name (the first timestamp)."""
    m = TIME_PATTERN.search(Path(ea_filepath).name)
    if m is None:
        return np.datetime64("NaT")
    return np.datetime64(pd.Timestamp(m.group(1)).to_datetime64(), "s")


def main():
    months, span = stats.parse_months()

    pairs_file = stats.data_dir / f"earthcare_aws_file_pairs_{span}.pkl"
    out_file = stats.data_dir / f"collocation_positions_{span}.npz"

    with open(pairs_file, "rb") as f:
        file_pairs = pickle.load(f)
    print(f"{len(file_pairs)} file pairs")

    names = list(stats.AWS_VARS)
    lats = {name: [] for name in names}
    lons = {name: [] for name in names}
    times = {name: [] for name in names}
    pair_times = []          # one per file pair, whether it gave collocations or not

    n_pairs = len(file_pairs)
    for k, (aws_filepath, ea_filepath) in enumerate(file_pairs, 1):
        print(f"[{k}/{n_pairs}] {Path(aws_filepath).name}", flush=True)
        t = earthcare_file_time(ea_filepath)
        if np.isnat(t):
            print(f"    no time in file name {Path(ea_filepath).name}")
        pair_times.append(t)

        try:
            cols = stats.colocate_pair(aws_filepath, ea_filepath,
                                       start=stats.start, end=stats.end,
                                       max_dist_km=stats.max_dist_km,
                                       avg_dist_km=stats.avg_dist_km)
        except Exception as err:      # one bad file should not stop the run
            print(f"    failed: {type(err).__name__}: {err}")
            continue

        for name, col in cols.items():
            valid = ((col["n_ea_profiles"] >= stats.min_ec_points)
                     & np.isfinite(col["aws_signal"])
                     & np.isfinite(col[f"ea_dbz_{REDUCTION}"]))
            lats[name].append(col["lat"][valid])
            lons[name].append(col["lon"][valid])
            times[name].append(np.full(valid.sum(), t, dtype="datetime64[s]"))

    def joined(d, dtype=float):
        return {name: np.concatenate(v) if v else np.array([], dtype=dtype)
                for name, v in d.items()}

    lats = joined(lats)
    lons = joined(lons)
    times = joined(times, dtype="datetime64[s]")
    pair_times = np.array(pair_times, dtype="datetime64[s]")

    # ------------------------------------------------------------
    # latitude
    # ------------------------------------------------------------
    print()
    print(f"{'channel':8s} {'n':>9s} {'min':>7s} {'p1':>7s} {'p50':>7s} {'p99':>7s} {'max':>7s}")
    for name, lat in lats.items():
        if lat.size == 0:
            print(f"{name:8s} {0:9d}   no collocations")
            continue
        p1, p50, p99 = np.percentile(lat, [1, 50, 99])
        print(f"{name:8s} {lat.size:9d} {lat.min():7.2f} {p1:7.2f} {p50:7.2f} "
              f"{p99:7.2f} {lat.max():7.2f}")

    all_lat = np.concatenate([v for v in lats.values() if v.size] or [np.array([])])
    if all_lat.size:
        print(f"\nLatitude, all channels: {all_lat.min():.2f} to {all_lat.max():.2f} deg N")

    # ------------------------------------------------------------
    # time
    # ------------------------------------------------------------
    all_t = np.concatenate([v for v in times.values() if v.size]
                           or [np.array([], dtype="datetime64[s]")])
    all_t = all_t[~np.isnat(all_t)]
    if all_t.size:
        print(f"Time, all channels: first {all_t.min()}, last {all_t.max()}")

    # per month, over all requested months, so months without data show as 0
    month_index = pd.PeriodIndex(months, freq="M")
    table = pd.DataFrame(0, index=month_index, columns=["file_pairs"] + names)

    pt = pair_times[~np.isnat(pair_times)]
    if pt.size:
        table["file_pairs"] = (pd.Series(1, index=pd.DatetimeIndex(pt).to_period("M"))
                               .groupby(level=0).sum()
                               .reindex(month_index, fill_value=0))
    for name, t in times.items():
        t = t[~np.isnat(t)]
        if t.size:
            table[name] = (pd.Series(1, index=pd.DatetimeIndex(t).to_period("M"))
                           .groupby(level=0).sum()
                           .reindex(month_index, fill_value=0))

    print("\nCollocations per month (file_pairs = EarthCARE-AWS file pairs found):")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table)

    no_pairs = table.index[table["file_pairs"] == 0]
    no_colloc = table.index[(table["file_pairs"] > 0) & (table[names].sum(axis=1) == 0)]
    if len(no_pairs):
        print(f"\nMonths with no file pairs: {', '.join(str(m) for m in no_pairs)}")
    if len(no_colloc):
        print(f"Months with file pairs but no collocations: "
              f"{', '.join(str(m) for m in no_colloc)}")

    table_file = stats.data_dir / f"collocations_per_month_{span}.csv"
    table.to_csv(table_file)
    print(f"Saved to {table_file}")

    np.savez(out_file,
             **{f"lat_{name}": v for name, v in lats.items()},
             **{f"lon_{name}": v for name, v in lons.items()},
             **{f"time_{name}": v for name, v in times.items()})
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
