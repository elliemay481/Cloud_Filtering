"""
predict_regression.py

Runs regression models on the test set and saves results to netCDF,
mirroring the structure of the NN prediction script.
"""

import pickle
import numpy as np
import xarray as xr
from datetime import datetime
import time
from pathlib import Path

import cloud_filtering.training.config as config
import cloud_filtering.regression.regression_preprocessing as rp


DATA_DIR = Path("../../DataStorage/AWS/for_cloud_filtering/training_splits/")
AWS_TEST_SET = DATA_DIR / "aws_database_2026-02-27_test.nc"

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_model(tag):
    model_path  = config.REGRESSION_MODELS[tag]["path_model"]
    scaler_path = config.REGRESSION_MODELS[tag]["path_scalers"]

    with open(model_path, "rb") as f:
        models = pickle.load(f)          # dict {out_var: Ridge}

    with open(scaler_path, "rb") as f:
        scalers = pickle.load(f)

    return models, scalers


# ---------------------------------------------------------------------------
# Dataset builder  (mirrors create_dataset_of_retrievals)
# ---------------------------------------------------------------------------

def create_dataset_of_retrievals(
    filename,
    input_variables,
    output_variables,
    tag,
    y_prediction,
    y_test,
    x_test,
    N_samples,
    mask,
):
    ds = xr.open_dataset(filename)

    ds_out = xr.Dataset(
        coords={
            "number":          np.arange(N_samples),
            "number_test_set": np.arange(ds["Latitude"].shape[0]),
        }
    )

    ds_out["Latitude"]          = xr.DataArray(ds["Latitude"][mask],          dims=("number",))
    ds_out["Longitude"]         = xr.DataArray(ds["Longitude"][mask],         dims=("number",))
    ds_out["CloudSat_Datetime"] = xr.DataArray(ds["CloudSat_Datetime"][mask], dims=("number",))
    ds_out["Fwp"]               = xr.DataArray(ds["Fwp"][mask],               dims=("number",))

    for var in input_variables:
        ds_out[var] = xr.DataArray(x_test[var], dims=("number",))

    for var in output_variables:
        ds_out[f"{var}_true"]       = xr.DataArray(y_test[var],       dims=("number",))
        ds_out[f"{var}_prediction"] = xr.DataArray(y_prediction[var], dims=("number",))

    ds_out["surface_mask"] = xr.DataArray(mask.astype(bool), dims=("number_test_set",))

    ds_out.attrs["model_type"] = f"regression_{tag}"

    ds.close()
    return ds_out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(config.SEED)

    surface_masks_test = rp.surface_mask(filename=AWS_TEST_SET)

    for tag in config.VARIANTS.keys():
        print(f"-------\n{tag}")

        input_variables  = config.get_input_variables(tag)
        output_variables = config.get_output_variables(tag)
        print(output_variables)

        DROP_CHANNEL = None   # set to None to disable

        input_variables  = config.get_input_variables(tag)
        output_variables = config.get_output_variables(tag)

        if DROP_CHANNEL:
            input_variables  = [v for v in input_variables  if v != DROP_CHANNEL]
            output_variables = [v for v in output_variables if f"AWS{DROP_CHANNEL[-2:]}" not in v]

        models, scalers = load_model(tag)
        t0 = time.time()
        x_test, y_test, scalers, mask = rp.prepare_data(
            tag,
            AWS_TEST_SET,
            input_variables,
            output_variables,
            surface_masks_test,
            train=False,
            scalers=scalers,
        )
        print(f"Data loading: {time.time()-t0:.1f}s")

        X_test = np.vstack([x_test[v] for v in input_variables]).T

        # Add noise to TA channels (mirrors NN script, all except MirrorAngle)
        for i, ch in enumerate(input_variables[:-1]):
            X_test[:, i] += np.random.normal(
                0, config.AWS_CHANNEL_NOISE[ch], X_test.shape[0]
            )

        print(f"Test samples: {X_test.shape[0]:,}  features: {X_test.shape[1]}")

        # Predict
        t0 = time.time()
        y_prediction = {}
        for var in output_variables:
            y_prediction[var] = models[var].predict(X_test).astype(np.float32)
        print(f"Prediction:   {time.time()-t0:.1f}s")

        # Build and save dataset
        t0 = time.time()
        ds_retrievals = create_dataset_of_retrievals(
            AWS_TEST_SET,
            input_variables,
            output_variables,
            tag,
            y_prediction,
            y_test,
            x_test,
            X_test.shape[0],
            mask,
        )
        print(ds_retrievals)


        today = datetime.today().strftime("%Y%m%d")
        out_path = f"../../DataStorage/AWS/for_cloud_filtering/regression/cloud_signal_test_set_retrievals_regression_{tag}_{today}.pkl"
        
        #ds_retrievals.to_netcdf(out_path, format="NETCDF4_CLASSIC")
        with open(out_path, "wb") as f:
            pickle.dump(ds_retrievals, f)

        print(f"Writing:      {time.time()-t0:.1f}s")
        print(f"Saved: {out_path}")
