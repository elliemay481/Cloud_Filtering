from pathlib import Path
import pandas as pd
import colocation_proc as coloc
import pickle

# ============================================================
# CONFIG
# ============================================================
csv_dir = Path("/home/behrensg/demo_jupyter/colocat_database/true/")
output_file = "../Cloud_Filtering/earthcare_aws_file_pairs_feb.pkl"
aws_dir = Path("/scratch/may/aws/L2_arctic/2026/02/")
cutoff = pd.Timestamp("2026-02-09T23:59:00")

corr_col = "corr coeff AWS33 vs. AWS44 bright. temp"


def find_aws_file(colocation_time):
    colocation_time = pd.to_datetime(colocation_time)
    for f in sorted(aws_dir.glob("l2_arctic_*_v2.nc")):
        parts = f.stem.split("_")
        start = pd.to_datetime(parts[2], format="%Y%m%d%H%M%S")
        end = pd.to_datetime(parts[3], format="%Y%m%d%H%M%S")
        if (end - start) > pd.Timedelta(hours=24):   # skip catch-all files
            continue
        if start <= colocation_time <= end:
            return f
    return None


def find_earthcare_file(colocation_time):
    df, filename = coloc.earthcare_load(colocation_time, 1.0, "Arctic",
                                        product_type="/L2b/ACM_CAP_2B/")
    return filename


# ============================================================
# BUILD FILE PAIRS
# ============================================================
file_pairs = []
seen_pairs = set()
for csv_file in sorted(csv_dir.glob("feb_2026_*_colocations_ext.csv")):
    print(f"Processing {csv_file.name}")
    df = pd.read_csv(csv_file)

    # only want Arctic, not Antarctica
    df = df[df["col lat AWS swID 68 [°N]"] > 0]

    # only want low-correlation cases
    #df = df[pd.to_numeric(df[corr_col], errors="coerce") < 0.8]

    # Extract valid EarthCARE times
    times = pd.to_datetime(
        df["Earthcare time"],
        errors="coerce",
    ).dropna()

    if times.empty:
        continue

    print(times.max())
    if times.max() > cutoff:
        print(f"Reached cutoff at {csv_file.name} (latest time {times.max()}), stopping")
        break

    for coloc_time in times:
        aws_file = find_aws_file(coloc_time)
        earthcare_file = find_earthcare_file(coloc_time)

        if aws_file is None or earthcare_file is None:
            continue

        pair = (aws_file, earthcare_file)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            file_pairs.append(pair)

print(file_pairs)

# ============================================================
# SAVE
# ============================================================
with open(output_file, "wb") as f:
    pickle.dump(file_pairs, f, protocol=pickle.HIGHEST_PROTOCOL)

print(f"Saved {len(file_pairs)} file pairs to {output_file}")