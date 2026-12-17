from pathlib import Path
import pandas as pd
import colocation_proc as coloc
import pickle

# ============================================================
# CONFIG
# ============================================================
csv_dir = Path("/home/behrensg/demo_jupyter/colocat_database/true/")
aws_root = Path("/scratch/may/aws/L2_arctic")        # contains YYYY/MM/ folders
output_dir = Path("../Cloud_Filtering")

lat_col = "col lat AWS swID 68 [°N]"
corr_col = "corr coeff AWS33 vs. AWS44 bright. temp"

# month names as used in the database filenames
MONTH_NAMES = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "june",
    7: "july", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}


# ============================================================
# HELPERS
# ============================================================
def find_csv_files(year, month):
    """Database files for one month.
    Most files are named <month>_<year>_..., but some 2025 files
    (e.g. july_..., oct_...) have no year in the name."""
    name = MONTH_NAMES[month]
    files = sorted(csv_dir.glob(f"{name}_{year}_*_colocations_ext.csv"))

    if not files and year == 2025:
        files = []
        for f in sorted(csv_dir.glob(f"{name}_*_colocations_ext.csv")):
            second = f.name.split("_")[1]
            is_year = second.isdigit() and len(second) == 4
            if not is_year:
                files.append(f)
    return files


def index_aws_files(folders):
    """List (start, end, path) for all AWS files in the given folders."""
    index = []
    for folder in folders:
        if not folder.is_dir():
            continue
        for f in sorted(folder.rglob("l2_arctic_*_v2.nc")):
            parts = f.stem.split("_")
            try:
                start = pd.to_datetime(parts[2], format="%Y%m%d%H%M%S")
                end = pd.to_datetime(parts[3], format="%Y%m%d%H%M%S")
            except (IndexError, ValueError):
                print(f"  could not parse times from {f.name}, skipping")
                continue
            if (end - start) > pd.Timedelta(hours=24):   # skip catch-all files
                continue
            index.append((start, end, f))
    return index


def find_aws_file(colocation_time, aws_index):
    for start, end, f in aws_index:
        if start <= colocation_time <= end:
            return f
    return None


def find_earthcare_file(colocation_time):
    df, filename = coloc.earthcare_load(colocation_time, 1.0, "Arctic",
                                        product_type="/L2b/ACM_CAP_2B/")
    return filename


def to_naive_utc(times):
    """Drop timezone info (after converting to UTC) so comparisons work."""
    if times.dt.tz is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return times


# ============================================================
# LOOP OVER ALL MONTH FOLDERS
# ============================================================
month_dirs = sorted(d for d in aws_root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]")
                    if d.is_dir())

for month_dir in month_dirs:
    year = int(month_dir.parent.name)
    month = int(month_dir.name)
    print(f"\n===== {year}-{month:02d} =====", flush=True)

    csv_files = find_csv_files(year, month)
    if not csv_files:
        print("  no database files for this month, skipping")
        continue
    print(f"  {len(csv_files)} database files")

    # also index the previous month, for collocations just after a month change
    first_day = pd.Timestamp(year=year, month=month, day=1)
    prev = first_day - pd.Timedelta(days=1)
    prev_dir = aws_root / f"{prev.year:04d}" / f"{prev.month:02d}"
    aws_index = index_aws_files([month_dir, prev_dir])
    print(f"  {len(aws_index)} AWS files indexed")
    if not aws_index:
        continue

    file_pairs = []
    seen_pairs = set()
    seen_times = set()
    n_no_aws = 0
    n_no_ec = 0

    for csv_file in csv_files:
        print(f"  Processing {csv_file.name}", flush=True)
        df = pd.read_csv(csv_file)

        # only want Arctic, not Antarctica
        df = df[df[lat_col] > 0]

        # only want low-correlation cases
        # df = df[pd.to_numeric(df[corr_col], errors="coerce") < 0.8]

        times = pd.to_datetime(df["Earthcare time"], errors="coerce")
        times = to_naive_utc(times).dropna()

        # keep only collocations that really fall in this month
        times = times[(times.dt.year == year) & (times.dt.month == month)]

        for coloc_time in times:
            # the same collocation can appear in overlapping database files
            if coloc_time in seen_times:
                continue
            seen_times.add(coloc_time)

            aws_file = find_aws_file(coloc_time, aws_index)
            if aws_file is None:
                n_no_aws += 1
                continue

            earthcare_file = find_earthcare_file(coloc_time)
            if earthcare_file is None:
                n_no_ec += 1
                continue

            pair = (aws_file, earthcare_file)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                file_pairs.append(pair)

    print(f"  collocations without AWS file: {n_no_aws}")
    print(f"  collocations without EarthCARE file: {n_no_ec}")

    # ========================================================
    # SAVE (one file per month)
    # ========================================================
    output_file = output_dir / f"earthcare_aws_file_pairs_{year}_{month:02d}.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(file_pairs, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  Saved {len(file_pairs)} file pairs to {output_file}")