import pandas as pd
from pathlib import Path

directory = Path('/home/behrensg/demo_jupyter/colocat_database/true/')

corr_col = 'corr coeff AWS33 vs. AWS44 bright. temp'
time_col = 'Earthcare time'
lat_col = 'col lat AWS swID 68 [°N]'

for csv_path in sorted(directory.glob('july_*_colocations_ext.csv')):
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        print(f"\n=== {csv_path.name} === SKIPPED (empty file)")
        continue

    try:
        result = df[[time_col, lat_col, corr_col]].dropna(subset=[corr_col])
    except KeyError as e:
        print(f"\n=== {csv_path.name} === SKIPPED (missing column: {e})")
        continue

    result = result.sort_values(by=corr_col, ascending=True)
    print(f"\n=== {csv_path.name} ===")
    print(result.head(2).to_string(index=False))
