# Regression coefficients for AWS cloud signal retrieval

Supplement to: TODO (authors, title, journal, DOI)

This file explains how to apply the regression coefficients in
`regression_coefficients.csv` to AWS observations. See the paper for how the
models were trained.

## Model

The models are ridge regression models, one for each surface variant and
output channel. Each row of the CSV file holds one model. A trained ridge
regression model is a linear equation in the inputs. For output channel c, the
predicted cloud signal is

    CS_c = b + w_AWS31 * Ta_AWS31 + w_AWS32 * Ta_AWS32 + ... + w_AWS44 * Ta_AWS44
             + w_MirrorAngle * MirrorAngle

where

- CS_c is the predicted cloud signal of channel c [K], defined as the
  clear-sky minus the all-sky antenna temperature. An observation is
  classified as cloud-impacted in channel c when CS_c exceeds a threshold,
  e.g. 1 K.
- b is the intercept [K], from column `intercept`.
- w_X is the coefficient for input X, from column `coef_X`.
- Ta_X is the antenna temperature of channel X [K].
- MirrorAngle is the mirror angle [degrees], see below.

A model variant may use only some of the inputs. Inputs with an empty coefficient cell
are left out of the equation.

Example: for variant aws35_36 and output channel AWS36, take the row with
variant = aws35_36 and output_channel = AWS36. Its equation is

    CS_AWS36 = b + w_AWS35 * Ta_AWS35 + w_AWS36 * Ta_AWS36
                 + w_AWS41 * Ta_AWS41 + w_AWS42 * Ta_AWS42
                 + w_MirrorAngle * MirrorAngle

## Mirror angle

The mirror angle (the rotation angle of the scan mirror from nadir) is not
provided in the AWS L1b files. Instead, approximate it from the satellite zenith
angle, theta_z, which is provided:

    MirrorAngle = arcsin( R / (R + h) * sin(theta_z) )

where R is the Earth radius (6371 km) and h is the satellite altitude. Both angles are in degrees.

## File: regression_coefficients.csv

One row per variant and output channel. Columns:

| Column | Description |
|---|---|
| variant | Surface variant (see below) |
| output_channel | Channel c whose cloud signal is predicted |
| intercept | Intercept b [K] |
| coef_AWS31 ... coef_AWS44 | Coefficient w for each input channel [K/K] |
| coef_MirrorAngle | Coefficient w for MirrorAngle [K/degree] |

Coefficients are stored at full double precision. They should not be rounded.

## Surface variants

If surface impact is not a concern for the application, for example when cold
surfaces such as high mountains and polar regions are not of interest, the
surface handling can be skipped and the aws31_36 variant used for all
observations. Users should note that predicted cloud signals may be less reliable if
the aws31_36 variant is applied over surfaces such as snow or sea ice, and such
cases should be interpreted carefully.

Channels that are deemed surface-impacted are removed as inputs or outputs.

To choose the variant for an observation:

1. Apply the surface algorithm described in TODO (paper section) to the
   observation. It identifies which channels are surface-impacted.
2. Use the variant whose inputs exclude all surface-impacted channels, as listed
   in the table below.

Observations where AWS35 is surface-impacted are not retrieved.

| Variant | Use where | Inputs | Output channels |
|---|---|---|---|
| aws31_36 | AWS31 not surface-impacted| AWS31, AWS32, AWS33, AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, AWS44, MirrorAngle | AWS31, AWS32, AWS33, AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, AWS44 |
| aws32_36 | AWS31 surface-impacted, AWS32 not | AWS32, AWS33, AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, AWS44, MirrorAngle | AWS32, AWS33, AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, AWS44 |
| aws33_36 | AWS32 surface-impacted, AWS33 not | AWS33, AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, AWS44, MirrorAngle | AWS33, AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, AWS44 |
| aws34_36 | AWS33 surface-impacted, AWS34 not | AWS34, AWS35, AWS36, AWS41, AWS42, AWS43, MirrorAngle | AWS34, AWS35, AWS36, AWS41, AWS42, AWS43 |
| aws35_36 | AWS34 surface-impacted, AWS35 not | AWS35, AWS36, AWS41, AWS42, MirrorAngle | AWS35, AWS36, AWS41, AWS42 |

## Example (Python)

```python
import numpy as np
import pandas as pd

R_EARTH = 6371.0      # km
ALTITUDE = 599.0      # km

def mirror_angle(zenith_angle_deg, altitude=ALTITUDE):
    """Mirror angle [deg] from the satellite zenith angle at the surface [deg]."""
    s = R_EARTH / (R_EARTH + altitude) * np.sin(np.deg2rad(zenith_angle_deg))
    return np.rad2deg(np.arcsin(s))

coefs = pd.read_csv("regression_coefficients.csv")
INPUTS = ['AWS31', 'AWS32', 'AWS33', 'AWS34', 'AWS35', 'AWS36', 'AWS41', 'AWS42', 'AWS43', 'AWS44', 'MirrorAngle']

def predict_cloud_signal(obs, variant):
    """obs: dict mapping input names (e.g. 'AWS31', 'MirrorAngle') to arrays."""
    out = {}
    for _, row in coefs[coefs["variant"] == variant].iterrows():
        cs = row["intercept"]
        for name in INPUTS:
            c = row[f"coef_{name}"]
            if not np.isnan(c):
                cs = cs + c * np.asarray(obs[name], dtype=np.float64)
        out[row["output_channel"]] = cs
    return out
```

## Licence and citation

TODO (e.g. CC BY 4.0; cite the paper and this dataset's DOI)
