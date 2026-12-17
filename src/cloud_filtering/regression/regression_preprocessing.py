"""
regression_preprocessing.py
"""

import numpy as np
import xarray as xr
from sklearn.preprocessing import MinMaxScaler

import cloud_filtering.training.config as config
from cloud_filtering.training.surface_algorithm import surface_mask_simulations


# ---------------------------------------------------------------------------
# Surface masks  (copied from retrieval_preprocessing.py unchanged)
# ---------------------------------------------------------------------------

def surface_filtering(filename):
    """Mask for training."""
    ds = xr.open_dataset(filename)
    surface_masks = surface_mask_simulations(ds)

    m31, m32, m33 = surface_masks[31], surface_masks[32], surface_masks[33]
    m34, m35, m36 = surface_masks[34], surface_masks[35], surface_masks[36]

    return {
        "aws31_36": (~m32),
        "aws32_36": (~m33),
        "aws33_36": ( m31) & (~m34),
        "aws34_36": ( m32) & (~m35),
        "aws35_36": ( m33) & (~m36),
    }


def surface_mask(filename):
    """Mask for test set."""
    ds = xr.open_dataset(filename)
    surface_masks = surface_mask_simulations(ds)

    m31, m32, m33 = surface_masks[31], surface_masks[32], surface_masks[33]
    m34, m35, m36 = surface_masks[34], surface_masks[35], surface_masks[36]

    return {
        "aws31_36": (~m31),
        "aws32_36": ( m31 & ~m32),
        "aws33_36": ( m32 & ~m33),
        "aws34_36": ( m33 & ~m34),
        "aws35_36": ( m34 & ~m35),
    }


# ---------------------------------------------------------------------------
# Scaling  (mirrors retrieval_preprocessing.scale_x)
# ---------------------------------------------------------------------------

def scale_x(x, train=True, scalers=None):
    variables_to_scale = ["MirrorAngle"]

    if train:
        scalers = {}

    for var in variables_to_scale:
        data = x[var].reshape(-1, 1)

        if train:
            data_scaler = MinMaxScaler(feature_range=(80, 320))
            data_scaler.fit(data)
            scalers[f"{var}_scaler"] = data_scaler
        else:
            data_scaler = scalers[f"{var}_scaler"]

        x[var] = data_scaler.transform(data).flatten()

    return x, scalers


# ---------------------------------------------------------------------------
# Per-file data preparation
# ---------------------------------------------------------------------------

def prepare_data(tag, filename, input_variables, output_variables, surface_masks,
                 train=True, scalers=None):
    ds = xr.open_dataset(filename)
    mask = surface_masks[tag]

    x, y = {}, {}

    for var in output_variables:
        channel_id = var[-2:]
        cloud_signal = (ds[f"Ta_Clearsky_AWS{channel_id}"]
                        - ds[f"Ta_Allsky_AWS{channel_id}"])
        y[var] = cloud_signal.values[mask]

    for var in input_variables:
        x[var] = ds[var].values[mask]

    x, scalers = scale_x(x, train=train, scalers=scalers)
    ds.close()

    return x, y, scalers, mask

def prep_for_training(tag, input_variables, output_variables,
                      surface_masks_training, surface_masks_validation, training_path, validation_path):
    print(f"Loading training data:   {training_path}")
    x_train, y_train, scalers, _ = prepare_data(
        tag, training_path,
        input_variables, output_variables,
        surface_masks_training, train=True, scalers=None,
    )

    print(f"Loading validation data: {validation_path}")
    x_val, y_val, _, _ = prepare_data(
        tag, validation_path,
        input_variables, output_variables,
        surface_masks_validation, train=False, scalers=scalers,
    )

    X_train = np.vstack(list(x_train.values())).T
    X_val   = np.vstack(list(x_val.values())).T

    return X_train, y_train, X_val, y_val, scalers