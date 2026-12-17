"""Pair AWS L2 cloud signal files with EarthCARE ACM_CAP_2B files at Arctic collocations.

Reads the collocation times from the database, keeps the Arctic ones (latitude above
ARCTIC_MIN_LAT), finds the AWS and EarthCARE filepaths, and saves a list of unique
(aws_l2_cloud_signal_file, earthcare_file) pairs.

The AWS cloud signal files are global, so each file covers more than the Arctic.
Only the collocation times decide which files are used.

Requires aws_processing repo to run.

To use:
pixi run python ../Cloud_Filtering/scripts/find_collocations.py 2025-07                    # one month
pixi run python ../Cloud_Filtering/scripts/find_collocations.py 2025-12:2026-02            # range, both months included
pixi run python ../Cloud_Filtering/scripts/find_collocations.py 2025-07 2025-08 2026-06    # separate months
pixi run python ../Cloud_Filtering/scripts/find_collocations.py 2025-07:2025-08 2026-06    # ranges and months mixed
"""

import argparse
import pickle
import re
from pathlib import Path

import pandas as pd

import colocation_proc as coloc


CSV_DIR = Path("/home/behrensg/demo_jupyter/colocat_database/true/")
AWS_DIR = Path("/scratch/may/aws/L2_cloud_signal")   # all files in one folder
OUTPUT_DIR = Path("/home/maye/Cloud_Filtering/data/")

EARTHCARE_TIME_DELAY = 1.0

ARCTIC_MIN_LAT = 60.0  # keep collocations north of this latitude

MAX_AWS_DURATION = pd.Timedelta(hours=24)  # removes a few strange looking AWS files

# e.g. l2_cloud_signal_20251205093443_20251205111121.nc
AWS_NAME_PATTERN = re.compile(r"l2_cloud_signal_(\d{14})_(\d{14})")

# variable names in collocation database
TIME_COL = "Earthcare time"
LAT_COL = "col lat AWS swID 68 [°N]"
CORR_COL = "corr coeff AWS33 vs. AWS44 bright. temp"

MONTH_NAMES = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "june",
    7: "july", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}


def parse_months():
    """The months to process, and a name for them to use in file names."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("months", nargs="+",
                   help="months as YYYY-MM, or ranges as YYYY-MM:YYYY-MM (both included)")
    args = p.parse_args()

    months, names = [], []
    for item in args.months:
        start, _, end = item.partition(":")
        try:
            rng = pd.period_range(start, end or start, freq="M")
        except ValueError as err:
            p.error(f"could not read {item}: {err}")
        if len(rng) == 0:
            p.error(f"{item}: the end month is before the start month")
        months.extend(rng)
        names.append(f"{rng[0]}" if len(rng) == 1 else f"{rng[0]}_to_{rng[-1]}")
    return sorted(set(months)), "_".join(names)


def find_csv_files(year, month):
    """Database files for one month.
    Most are named <month>_<year>_..., but some 2025 files
    (e.g. july_..., oct_...) have no year in the name.
    """
    name = MONTH_NAMES[month]
    files = sorted(CSV_DIR.glob(f"{name}_{year}_*_colocations_ext.csv"))
    if files or year != 2025:
        return files
    return [f for f in sorted(CSV_DIR.glob(f"{name}_*_colocations_ext.csv"))
            if not re.fullmatch(r"\d{4}", f.name.split("_")[1])]


def index_aws_files(months):
    """(start, end, path) for every AWS file that overlaps the given months.

    The files are all in one folder, so the times are read from the file names
    and files that do not overlap any of the months are left out. A file that
    starts at the end of one month and covers the start of the next is kept.
    """
    windows = [(m.start_time, m.end_time) for m in months]
    index = []
    for f in sorted(AWS_DIR.glob("l2_cloud_signal_*.nc")):
        match = AWS_NAME_PATTERN.fullmatch(f.stem)
        if match is None:
            print(f"  unexpected file name {f.name}, skipping")
            continue
        try:
            start, end = (pd.to_datetime(t, format="%Y%m%d%H%M%S")
                          for t in match.groups())
        except ValueError:
            print(f"  could not parse times from {f.name}, skipping")
            continue
        if end - start > MAX_AWS_DURATION:
            continue
        if any(start <= w_end and end >= w_start for w_start, w_end in windows):
            index.append((start, end, f))
    return index


def find_aws_file(time, aws_index):
    """The first AWS file whose time span contains the given time."""
    return next((f for start, end, f in aws_index if start <= time <= end), None)


def find_earthcare_file(time):
    """The EarthCARE file for a collocation."""
    try:
        _, filename = coloc.earthcare_load(time, EARTHCARE_TIME_DELAY, "Arctic",
                                           product_type="/L2b/ACM_CAP_2B/")
    except Exception as err:      # one bad lookup should not stop the run
        print(f"    EarthCARE lookup failed at {time}: {type(err).__name__}: {err}")
        return None
    return filename


def read_times(csv_file, year, month):
    """Times of the Arctic collocations in one database file, within the month."""
    try:
        df = pd.read_csv(csv_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as err:
        print(f"    could not read {csv_file.name} ({err}), skipping")
        return []

    needed = [TIME_COL, LAT_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"    {csv_file.name} is missing columns {missing}, skipping")
        return []

    df = df[df[LAT_COL] > ARCTIC_MIN_LAT]              # Arctic only

    # to be able to compare with the AWS file times:
    times = pd.to_datetime(df[TIME_COL], errors="coerce", utc=True)
    times = times.dt.tz_localize(None).dropna()
    return times[(times.dt.year == year) & (times.dt.month == month)]


def process_month(period, aws_index):
    """(aws_file, earthcare_file) for each collocation in one month."""
    print(f"\n===== {period} =====", flush=True)
    csv_files = find_csv_files(period.year, period.month)
    print(f"  {len(csv_files)} database files")

    times = []
    for csv_file in csv_files:
        times.extend(read_times(csv_file, period.year, period.month))

    pairs = []
    n_no_aws = n_no_ec = 0
    for time in sorted(times):
        aws_file = find_aws_file(time, aws_index)
        if aws_file is None:
            n_no_aws += 1
            continue
        earthcare_file = find_earthcare_file(time)
        if earthcare_file is None:
            n_no_ec += 1
            continue
        pairs.append((aws_file, earthcare_file))

    print(f"  {len(times)} Arctic collocations: {n_no_aws} without AWS file, "
          f"{n_no_ec} without EarthCARE file, {len(pairs)} file pairs")
    return pairs


def main():
    months, span = parse_months()
    aws_index = index_aws_files(months)
    print(f"Processing {len(months)} months: {', '.join(str(m) for m in months)}, "
          f"{len(aws_index)} AWS files indexed")

    pairs = []
    for period in months:
        pairs += process_month(period, aws_index)

    # many collocations share the same two files; keep each pair once, in order
    pairs = list(dict.fromkeys(pairs))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / f"earthcare_aws_file_pairs_{span}.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(pairs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nSaved {len(pairs)} file pairs to {output_file}")


if __name__ == "__main__":
    main()