# config_cloudsignal.py
import numpy as np
from pathlib import Path
from datetime import datetime

SEED = 0

#DATA_DIR = Path("/cephyr/users/maye/Vera/data/AWS/")
DATA_DIR = Path("/home/eleanor/Documents/Research/PHD/DataStorage/AWS/for_cloud_filtering/training_splits/")

# Where trained models/scalers go
MODEL_DIR = Path("/cephyr/users/maye/Vera/data/models/cloud_signal/")
REGRESSION_MODEL_DIR = Path("/home/eleanor/Documents/Research/PHD/DataStorage/AWS/for_cloud_filtering/models/regression/")

today = datetime.today().strftime("%Y%m%d")
MODEL_TEMPLATE   = MODEL_DIR / "MRNN_AWS_cloudsignal_{tag}_{today}.pt"
SCALER_TEMPLATE  = MODEL_DIR / "MRNN_AWS_cloudsignal_scalers_{tag}_{today}.pkl"

AWS_TRAINING_SET = DATA_DIR / "aws_database_2026-02-27_training.nc"
AWS_VALIDATION_SET = DATA_DIR / "aws_database_2026-02-27_validation.nc"
AWS_TEST_SET = DATA_DIR / "aws_database_2026-02-27_test.nc"





# -------------------------------------------------
# Inputs / outputs
# -------------------------------------------------

BASE_INPUT_VARIABLES = [
    "Ta_Allsky_AWS31",
    "Ta_Allsky_AWS32",
    "Ta_Allsky_AWS33",
    "Ta_Allsky_AWS34",
    "Ta_Allsky_AWS35",
    "Ta_Allsky_AWS36",
    "Ta_Allsky_AWS41",
    "Ta_Allsky_AWS42",
    "Ta_Allsky_AWS43",
    "Ta_Allsky_AWS44",
    "MirrorAngle",
]

BASE_OUTPUT_VARIABLES = [
    "CloudSignal_AWS31",
    "CloudSignal_AWS32",
    "CloudSignal_AWS33",
    "CloudSignal_AWS34",
    "CloudSignal_AWS35",
    "CloudSignal_AWS36",
    "CloudSignal_AWS41",
    "CloudSignal_AWS42",
    "CloudSignal_AWS43",
    "CloudSignal_AWS44",
]

# -------------------------------------------------
# 5 models
# progressively remove channels based on surface filtering
# note: never train if only AWS36/AWS41 remains
# -------------------------------------------------

VARIANTS = {
    "aws31_36": [],
    "aws32_36": ["Ta_Allsky_AWS31"],
    "aws33_36": ["Ta_Allsky_AWS31", "Ta_Allsky_AWS32"],
    "aws34_36": ["Ta_Allsky_AWS31", "Ta_Allsky_AWS32", "Ta_Allsky_AWS33", "Ta_Allsky_AWS44"],
    "aws35_36": ["Ta_Allsky_AWS31", "Ta_Allsky_AWS32", "Ta_Allsky_AWS33", "Ta_Allsky_AWS44", "Ta_Allsky_AWS34", "Ta_Allsky_AWS43"],
}


def get_input_variables(tag):
    """Return input list for a given variant."""
    drop = set(VARIANTS[tag])
    inputs = [v for v in BASE_INPUT_VARIABLES if v not in drop]

    # never train if only AWS36 remains from AWS3x
    #aws3x = [v for v in inputs if v.startswith("Ta_Allsky_AWS3")]
    #if aws3x == ["Ta_Allsky_AWS36"]:
    #    raise ValueError("Invalid variant: only AWS36 remaining.")

    return inputs

def get_output_variables(tag):
    """Return input list for a given variant."""
    drop = set(VARIANTS[tag])
    outputs = []
    for var in BASE_OUTPUT_VARIABLES:
        var_allsky = f"Ta_Allsky_AWS{var[-2:]}"
        if var_allsky not in drop:
            outputs.append(var)

    return outputs

CHANNEL_IDS = {
    "Ta_Allsky_AWS31": 31,
    "Ta_Allsky_AWS32": 32,
    "Ta_Allsky_AWS33": 33,
    "Ta_Allsky_AWS34": 34,
    "Ta_Allsky_AWS35": 35,
    "Ta_Allsky_AWS36": 36,
    "Ta_Allsky_AWS41": 41,
    "Ta_Allsky_AWS42": 42,
    "Ta_Allsky_AWS43": 43,
    "Ta_Allsky_AWS44": 44,
}


# -------------------------------------------------
# Quantiles / losses
# -------------------------------------------------

N_QUANTS = 99
QUANTILES = np.linspace(0.01, 0.99, N_QUANTS)

# -------------------------------------------------
# Model parameters
# -------------------------------------------------

MODEL = {
    "n_layers": 12,
    "width": 512,
    "batch_norm": True,
}

# -------------------------------------------------
# Training parameters
# -------------------------------------------------

TRAINING_STAGES = [
    {"lr": 1e-2, "epochs": 30},
#    {"lr": 1e-3, "epochs": 10},
]

BATCH_SIZE = 512
DEVICE = "cpu"
ADVERSARIAL_TRAINING = 0.05

"""
AWS_CHANNEL_NOISE = {
    "Ta_Allsky_AWS31": 0.6,
    "Ta_Allsky_AWS32": 0.7,
    "Ta_Allsky_AWS33": 0.7,
    "Ta_Allsky_AWS34": 1.0,
    "Ta_Allsky_AWS35": 1.0,
    "Ta_Allsky_AWS36": 1.3,
    "Ta_Allsky_AWS41": 1.7,
    "Ta_Allsky_AWS42": 1.4,
    "Ta_Allsky_AWS43": 1.2,
    "Ta_Allsky_AWS44": 1.0,
}
"""

AWS_CHANNEL_NOISE = {
    "Ta_Allsky_AWS31": 0.36,
    "Ta_Allsky_AWS32": 0.50,
    "Ta_Allsky_AWS33": 0.56,
    "Ta_Allsky_AWS34": 0.79,
    "Ta_Allsky_AWS35": 0.84,
    "Ta_Allsky_AWS36": 1.0,
    "Ta_Allsky_AWS41": 1.60,
    "Ta_Allsky_AWS42": 1.53,
    "Ta_Allsky_AWS43": 1.05,
    "Ta_Allsky_AWS44": 0.91,
}


MODEL_DATE = "20260307"
MODELS = {
    "aws31_36": {
        "path_model":   MODEL_DIR / f"MRNN_AWS_cloudsignal_aws31_36_{MODEL_DATE}.pt",
        "md5_model":    "8f206334d81f959226035bf9dfd8743d",
        "path_scalers": MODEL_DIR / f"MRNN_AWS_cloudsignal_scalers_aws31_36_{MODEL_DATE}.pkl",
        "md5_scalers":  "5e9d7f6a69815554c4dadfdf6465ec62",
    },
    "aws32_36": {
        "path_model":   MODEL_DIR / f"MRNN_AWS_cloudsignal_aws32_36_{MODEL_DATE}.pt",
        "md5_model":    "....",
        "path_scalers": MODEL_DIR / f"MRNN_AWS_cloudsignal_scalers_aws32_36_{MODEL_DATE}.pkl",
        "md5_scalers":  "....",
    },
    "aws33_36": {
        "path_model":   MODEL_DIR / f"MRNN_AWS_cloudsignal_aws33_36_{MODEL_DATE}.pt",
        "md5_model":    "....",
        "path_scalers": MODEL_DIR / f"MRNN_AWS_cloudsignal_scalers_aws33_36_{MODEL_DATE}.pkl",
        "md5_scalers":  "....",
    },
    "aws34_36": {
        "path_model":   MODEL_DIR / f"MRNN_AWS_cloudsignal_aws34_36_{MODEL_DATE}.pt",
        "md5_model":    "....",
        "path_scalers": MODEL_DIR / f"MRNN_AWS_cloudsignal_scalers_aws34_36_{MODEL_DATE}.pkl",
        "md5_scalers":  "....",
    },
    "aws35_36": {
        "path_model":   MODEL_DIR / f"MRNN_AWS_cloudsignal_aws35_36_{MODEL_DATE}.pt",
        "md5_model":    "....",
        "path_scalers": MODEL_DIR / f"MRNN_AWS_cloudsignal_scalers_aws35_36_{MODEL_DATE}.pkl",
        "md5_scalers":  "....",
    },
}

MODEL_DATE = "20260701"
REGRESSION_MODELS = {
    "aws31_36": {
        "path_model":   REGRESSION_MODEL_DIR / f"regression_aws31_36_{MODEL_DATE}.pkl",
        "path_scalers": REGRESSION_MODEL_DIR / f"regression_scaler_aws31_36_{MODEL_DATE}.pkl",
        "path_input_std": REGRESSION_MODEL_DIR / f"regression_input_std_aws31_36_{MODEL_DATE}.pkl",
        "path_output_std": REGRESSION_MODEL_DIR / f"regression_output_std_aws31_36_{MODEL_DATE}.pkl",
        "path_importance": REGRESSION_MODEL_DIR / f"regression_importance_cloudy_aws31_36_{MODEL_DATE}.pkl",
    },
    "aws32_36": {
        "path_model":   REGRESSION_MODEL_DIR / f"regression_aws32_36_{MODEL_DATE}.pkl",
        "path_scalers": REGRESSION_MODEL_DIR / f"regression_scaler_aws32_36_{MODEL_DATE}.pkl",
        "path_input_std": REGRESSION_MODEL_DIR / f"regression_input_std_aws32_36_{MODEL_DATE}.pkl",
        "path_output_std": REGRESSION_MODEL_DIR / f"regression_output_std_aws32_36_{MODEL_DATE}.pkl",
        "path_importance": REGRESSION_MODEL_DIR / f"regression_importance_cloudy_aws32_36_{MODEL_DATE}.pkl",
    },
    "aws33_36": {
        "path_model":   REGRESSION_MODEL_DIR / f"regression_aws33_36_{MODEL_DATE}.pkl",
        "path_scalers": REGRESSION_MODEL_DIR / f"regression_scaler_aws33_36_{MODEL_DATE}.pkl",
        "path_input_std": REGRESSION_MODEL_DIR / f"regression_input_std_aws33_36_{MODEL_DATE}.pkl",
        "path_output_std": REGRESSION_MODEL_DIR / f"regression_output_std_aws33_36_{MODEL_DATE}.pkl",
        "path_importance": REGRESSION_MODEL_DIR / f"regression_importance_cloudy_aws33_36_{MODEL_DATE}.pkl",
    },
    "aws34_36": {
        "path_model":   REGRESSION_MODEL_DIR / f"regression_aws34_36_{MODEL_DATE}.pkl",
        "path_scalers": REGRESSION_MODEL_DIR / f"regression_scaler_aws34_36_{MODEL_DATE}.pkl",
        "path_input_std": REGRESSION_MODEL_DIR / f"regression_input_std_aws34_36_{MODEL_DATE}.pkl",
        "path_output_std": REGRESSION_MODEL_DIR / f"regression_output_std_aws34_36_{MODEL_DATE}.pkl",
        "path_importance": REGRESSION_MODEL_DIR / f"regression_importance_cloudy_aws34_36_{MODEL_DATE}.pkl",
    },
    "aws35_36": {
        "path_model":   REGRESSION_MODEL_DIR / f"regression_aws35_36_{MODEL_DATE}.pkl",
        "path_scalers": REGRESSION_MODEL_DIR / f"regression_scaler_aws35_36_{MODEL_DATE}.pkl",
        "path_input_std": REGRESSION_MODEL_DIR / f"regression_input_std_aws35_36_{MODEL_DATE}.pkl",
        "path_output_std": REGRESSION_MODEL_DIR / f"regression_output_std_aws35_36_{MODEL_DATE}.pkl",
        "path_importance": REGRESSION_MODEL_DIR / f"regression_importance_cloudy_aws35_36_{MODEL_DATE}.pkl",
    },
}
