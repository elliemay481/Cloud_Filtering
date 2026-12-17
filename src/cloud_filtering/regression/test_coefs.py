"""
test_csv_vs_predict.py

Quick check: does the CSV give the same cloud signal as predict_regression.py?

For one variant and a handful of test cases:
  A) the predict_regression.py route: prepare_data (scales MirrorAngle) -> model.predict
  B) the CSV route: raw inputs from the test file -> intercept + sum(coef * input)
The same noise is added to the TA inputs in both routes.
"""

import pickle
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

import cloud_filtering.training.config as config
import cloud_filtering.regression.regression_preprocessing as rp

AWS_TEST_SET = Path("../../../../../DataStorage/AWS/for_cloud_filtering/training_splits/"
                    "aws_database_2026-02-27_test.nc")
CSV_PATH = Path("supplement/regression_coefficients.csv")

TAG = "aws31_36"
N_CASES = 5

np.random.seed(config.SEED)

# ---------------------------------------------------------------------------
# A) As in predict_regression.py
# ---------------------------------------------------------------------------
with open(config.REGRESSION_MODELS[TAG]["path_model"], "rb") as f:
    models = pickle.load(f)
with open(config.REGRESSION_MODELS[TAG]["path_scalers"], "rb") as f:
    scalers = pickle.load(f)

input_variables = config.get_input_variables(TAG)
output_variables = config.get_output_variables(TAG)

surface_masks_test = rp.surface_mask(filename=AWS_TEST_SET)
x_test, y_test, _, mask = rp.prepare_data(
    TAG, AWS_TEST_SET, input_variables, output_variables,
    surface_masks_test, train=False, scalers=scalers,
)

X_scaled = np.vstack([x_test[v] for v in input_variables]).T[:N_CASES].astype(np.float64)

# Same noise for both routes (TA channels only, MirrorAngle is last)
noise = np.zeros_like(X_scaled)
for i, ch in enumerate(input_variables[:-1]):
    noise[:, i] = np.random.normal(0, config.AWS_CHANNEL_NOISE[ch], N_CASES)
X_scaled += noise

# ---------------------------------------------------------------------------
# B) From the CSV, using raw inputs straight from the test file
# ---------------------------------------------------------------------------
ds = xr.open_dataset(AWS_TEST_SET)
X_raw = np.column_stack(
    [ds[v].values[mask][:N_CASES] for v in input_variables]
).astype(np.float64)
ds.close()
X_raw += noise

coefs = pd.read_csv(CSV_PATH)
coefs = coefs[coefs["variant"] == TAG]
input_names = [v.replace("Ta_Allsky_", "") for v in input_variables]

# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------
print(f"Variant {TAG}, first {N_CASES} test cases")
print(f"MirrorAngle raw:    {X_raw[:, -1]}")
print(f"MirrorAngle scaled: {X_scaled[:, -1]}\n")

worst = 0.0
for out_var in output_variables:
    ch = out_var.replace("CloudSignal_", "")
    row = coefs[coefs["output_channel"] == ch].iloc[0]
    coef = row[[f"coef_{n}" for n in input_names]].to_numpy(dtype=np.float64)

    pred_model = models[out_var].predict(X_scaled)
    pred_csv = row["intercept"] + X_raw @ coef
    diff = np.max(np.abs(pred_model - pred_csv))
    worst = max(worst, diff)

    print(f"{ch}")
    print(f"  model: {np.array2string(pred_model, precision=4)}")
    print(f"  CSV:   {np.array2string(pred_csv, precision=4)}")
    print(f"  max |diff| = {diff:.2e} K")

print(f"\nLargest difference over all channels: {worst:.2e} K")