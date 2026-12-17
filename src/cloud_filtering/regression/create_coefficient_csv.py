"""
export_regression_coefficients.py

Exports the Ridge regression models to a single CSV file for publication.

The models were fitted with MirrorAngle MinMax-scaled to (80, 320) and all
other inputs unscaled. That scaling is folded into the exported coefficients,
so each row is one equation that applies directly to raw inputs:

    CloudSignal = intercept + sum_i coef_i * input_i

with antenna temperatures in K and MirrorAngle as stored in the database.

Writes:
    supplement/regression_coefficients.csv
    supplement/README_regression_coefficients.md   (template: fill in TODOs)

Then reloads the CSV and checks that it reproduces the pickled models on the
test set.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import cloud_filtering.training.config as config
import cloud_filtering.regression.regression_preprocessing as rp

AWS_TEST_SET = config.AWS_TEST_SET
OUT_DIR = Path("supplement")
CSV_PATH = OUT_DIR / "regression_coefficients.csv"
README_PATH = OUT_DIR / "README_regression_coefficients.md"

# 17 significant digits round-trips float64 exactly
FLOAT_FORMAT = "%.17g"
TOLERANCE_K = 1e-6


def short(var):
    """Ta_Allsky_AWS31 -> AWS31, CloudSignal_AWS31 -> AWS31, MirrorAngle unchanged."""
    return var.replace("Ta_Allsky_", "").replace("CloudSignal_", "")


INPUT_NAMES = [short(v) for v in config.BASE_INPUT_VARIABLES]
COEF_COLS = [f"coef_{name}" for name in INPUT_NAMES]


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_variant(tag):
    paths = config.REGRESSION_MODELS[tag]
    return load_pickle(paths["path_model"]), load_pickle(paths["path_scalers"])


# ---------------------------------------------------------------------------
# Fold the input scaling into the coefficients
# ---------------------------------------------------------------------------

def fold_scaling(model, scalers, input_variables):
    """
    sklearn MinMaxScaler: x_scaled = x * scale_ + min_
    So   b * x_scaled = (b * scale_) * x + b * min_
    """
    coef = np.asarray(model.coef_, dtype=np.float64).copy()
    intercept = float(model.intercept_)

    if coef.shape != (len(input_variables),):
        raise ValueError(f"coef_ shape {coef.shape} does not match "
                         f"{len(input_variables)} inputs")

    for i, var in enumerate(input_variables):
        key = f"{var}_scaler"
        if key in scalers:
            s = scalers[key]
            intercept += coef[i] * float(s.min_[0])
            coef[i] *= float(s.scale_[0])

    unused = set(scalers) - {f"{v}_scaler" for v in input_variables}
    if unused:
        raise ValueError(f"Scalers not matched to any input: {unused}")

    return intercept, coef


def build_table():
    rows = []
    for tag in config.VARIANTS:
        models, scalers = load_variant(tag)
        input_variables = config.get_input_variables(tag)

        for out_var in config.get_output_variables(tag):
            model = models[out_var]
            intercept, coef = fold_scaling(model, scalers, input_variables)

            row = {
                "variant": tag,
                "output_channel": short(out_var),
                "intercept": intercept,
            }
            row.update({col: np.nan for col in COEF_COLS})
            for var, c in zip(input_variables, coef):
                row[f"coef_{short(var)}"] = c
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Check: CSV on raw inputs vs pickled model on scaled inputs
# ---------------------------------------------------------------------------

def check_against_models(csv_path):
    df = pd.read_csv(csv_path)          # test the file itself, not the DataFrame
    masks = rp.surface_mask(AWS_TEST_SET)
    ds = xr.open_dataset(AWS_TEST_SET)

    worst = 0.0
    print(f"\n{'variant':10s} {'channel':8s} {'n_test':>10s} {'max |diff| [K]':>16s}")

    for tag in config.VARIANTS:
        models, scalers = load_variant(tag)
        input_variables = config.get_input_variables(tag)
        mask = np.asarray(masks[tag], dtype=bool)

        X_raw = np.column_stack(
            [ds[v].values[mask] for v in input_variables]
        ).astype(np.float64)

        # Reproduce the training-time scaling (in float64)
        X_scaled = X_raw.copy()
        for i, var in enumerate(input_variables):
            key = f"{var}_scaler"
            if key in scalers:
                X_scaled[:, i] = scalers[key].transform(X_raw[:, [i]]).ravel()

        for out_var in config.get_output_variables(tag):
            row = df[(df["variant"] == tag)
                     & (df["output_channel"] == short(out_var))]
            if len(row) != 1:
                raise ValueError(f"Expected one row for {tag} {out_var}, got {len(row)}")
            row = row.iloc[0]

            coef = np.array([row[f"coef_{short(v)}"] for v in input_variables])
            if np.isnan(coef).any():
                raise ValueError(f"Missing coefficient for a used input: {tag} {out_var}")

            pred_csv = row["intercept"] + X_raw @ coef
            pred_model = models[out_var].predict(X_scaled)
            diff = float(np.max(np.abs(pred_csv - pred_model)))
            worst = max(worst, diff)
            print(f"{tag:10s} {short(out_var):8s} {mask.sum():>10,d} {diff:>16.2e}")

    ds.close()
    status = "OK" if worst < TOLERANCE_K else "FAILED"
    print(f"\nLargest difference: {worst:.2e} K  ({status}, tolerance {TOLERANCE_K:.0e} K)")
    return worst < TOLERANCE_K


# ---------------------------------------------------------------------------
# README template
# ---------------------------------------------------------------------------

def variant_table():
    lines = ["| Variant | Use where | Inputs | Output channels |",
             "|---|---|---|---|"]
    use_where = {
        "aws31_36": "AWS31 not surface-affected",
        "aws32_36": "AWS31 surface-affected, AWS32 not",
        "aws33_36": "AWS32 surface-affected, AWS33 not",
        "aws34_36": "AWS33 surface-affected, AWS34 not",
        "aws35_36": "AWS34 surface-affected, AWS35 not",
    }
    for tag in config.VARIANTS:
        ins = ", ".join(short(v) for v in config.get_input_variables(tag))
        outs = ", ".join(short(v) for v in config.get_output_variables(tag))
        lines.append(f"| {tag} | {use_where.get(tag, 'TODO')} | {ins} | {outs} |")
    return "\n".join(lines)


README_TEMPLATE = """# Regression coefficients for AWS cloud signal retrieval

Supplement to: TODO (authors, title, journal, DOI)

This file explains how to apply the regression coefficients in
`regression_coefficients.csv` to AWS observations. See the paper for how the
models were developed and evaluated.

## Model

The models are ridge regression models, one for each surface variant and
output channel. Each row of the CSV file holds one model. A trained ridge
regression model is a linear equation in the inputs. For output channel c, the
predicted cloud signal is

    CS_c = b + w_AWS31 * Ta_AWS31 + w_AWS32 * Ta_AWS32 + ... + w_AWS44 * Ta_AWS44
             + w_MirrorAngle * MirrorAngle

where

- CS_c is the predicted cloud signal of channel c [K], defined as the
  clear-sky minus the all-sky antenna temperature. It is positive when cloud
  lowers the observed antenna temperature.
- b is the intercept [K], from column `intercept`.
- w_X is the coefficient for input X, from column `coef_X`.
- Ta_X is the observed antenna temperature of channel X [K].
- MirrorAngle is the mirror angle [degrees], see below.

A variant uses only some of the inputs. Inputs with an empty coefficient cell
are left out of the equation.

Example: for variant aws35_36 and output channel AWS36, take the row with
variant = aws35_36 and output_channel = AWS36. Its equation is

    CS_AWS36 = b + w_AWS35 * Ta_AWS35 + w_AWS36 * Ta_AWS36
                 + w_AWS41 * Ta_AWS41 + w_AWS42 * Ta_AWS42
                 + w_MirrorAngle * MirrorAngle

An observation is classified as cloudy in channel c when CS_c exceeds 1 K.

## Mirror angle

The mirror angle is not the true scan mirror angle of AWS. It is the angle from
nadir, at the satellite, that would give the observed zenith angle at the
surface if the scan had passed through nadir. It is calculated from the
satellite zenith angle at the surface, theta_z, given in the AWS L1b files
(variable `aws_satellite_zenith_angle`):

    MirrorAngle = arcsin( R / (R + h) * sin(theta_z) )

where R is the Earth radius (6371 km) and h is the satellite altitude
(nominally 599 km). Both angles are in degrees.

## File: regression_coefficients.csv

One row per variant and output channel. Columns:

| Column | Description |
|---|---|
| variant | Surface variant (see below) |
| output_channel | Channel c whose cloud signal is predicted |
| intercept | Intercept b [K] |
| coef_AWS31 ... coef_AWS44 | Coefficient w for each input channel [K/K] |
| coef_MirrorAngle | Coefficient w for MirrorAngle [K/degree] |

Coefficients are stored at full double precision. Do not round them: the inputs
are highly correlated and the coefficients alternate in sign, so the prediction
results from large terms partly cancelling. Rounding changes predictions by
amounts comparable to the 1 K classification threshold.

## Surface variants

Channels whose weighting functions reach the surface are removed, together with
their outputs, as the atmosphere becomes drier or the surface higher.

To choose the variant for an observation:

1. Apply the surface algorithm described in TODO (paper section) to the
   observation. It identifies which channels are surface-affected.
2. Use the variant whose inputs exclude all surface-affected channels, as listed
   in the table below.

Observations where AWS35 is surface-affected are not retrieved.

{variant_table}

If surface impact is not a concern for the application, for example when cold
surfaces such as high mountains and polar regions are not of interest, the
surface handling can be skipped and the aws31_36 variant used for all
observations. Over cold surfaces, the retrieved cloud signal from aws31_36 may
then include surface contributions in the surface-affected channels.

## Example (Python)

```python
import numpy as np
import pandas as pd

R_EARTH = 6371.0      # km
ALTITUDE = 599.0      # km

def mirror_angle(zenith_angle_deg, altitude=ALTITUDE):
    \"\"\"Mirror angle [deg] from the satellite zenith angle at the surface [deg].\"\"\"
    s = R_EARTH / (R_EARTH + altitude) * np.sin(np.deg2rad(zenith_angle_deg))
    return np.rad2deg(np.arcsin(s))

coefs = pd.read_csv("regression_coefficients.csv")
INPUTS = {inputs}

def predict_cloud_signal(obs, variant):
    \"\"\"obs: dict mapping input names (e.g. 'AWS31', 'MirrorAngle') to arrays.\"\"\"
    out = {{}}
    for _, row in coefs[coefs["variant"] == variant].iterrows():
        cs = row["intercept"]
        for name in INPUTS:
            c = row[f"coef_{{name}}"]
            if not np.isnan(c):
                cs = cs + c * np.asarray(obs[name], dtype=np.float64)
        out[row["output_channel"]] = cs
    return out

# obs = {{"AWS31": ..., ..., "AWS44": ...,
#         "MirrorAngle": mirror_angle(l1b["aws_satellite_zenith_angle"])}}
# cloud_signal = predict_cloud_signal(obs, "aws31_36")
# cloudy = {{ch: cs > 1.0 for ch, cs in cloud_signal.items()}}
```

## Licence and citation

TODO (e.g. CC BY 4.0; cite the paper and this dataset's DOI)
"""


def write_readme(path):
    text = README_TEMPLATE.format(
        variant_table=variant_table(),
        inputs=repr(INPUT_NAMES),
    )
    path.write_text(text)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_table()
    df.to_csv(CSV_PATH, index=False, float_format=FLOAT_FORMAT)
    print(f"Wrote {len(df)} equations -> {CSV_PATH}")

    write_readme(README_PATH)
    print(f"Wrote README template -> {README_PATH}")

    check_against_models(CSV_PATH)