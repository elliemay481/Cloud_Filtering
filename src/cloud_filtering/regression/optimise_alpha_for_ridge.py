"""
tune_ridge_alpha.py

Find a good Ridge regression alpha for each variant using RidgeCV.
Noise is added to inputs to match inference conditions.
"""

import numpy as np
from sklearn.linear_model import RidgeCV

import cloud_filtering.training.config as config
import regression_preprocessing as rp

DATA_DIR           = config.DATA_DIR
AWS_TRAINING_SET   = DATA_DIR / "aws_database_2026-02-27_training.nc"
AWS_VALIDATION_SET = DATA_DIR / "aws_database_2026-02-27_validation.nc"

ALPHAS = np.logspace(-2, 4, 25)   # 0.01 to 10000, log-spaced


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def add_noise(X, input_variables):
    X_noisy = X.copy()
    for i, var in enumerate(input_variables):
        if var in config.AWS_CHANNEL_NOISE:
            X_noisy[:, i] += np.random.normal(
                0, config.AWS_CHANNEL_NOISE[var], X.shape[0]
            )
    return X_noisy


# ---------------------------------------------------------------------------
# Tune per variant
# ---------------------------------------------------------------------------

def tune_variant(tag, surface_masks_training, surface_masks_validation):
    print(f"\n===== Tuning alpha: {tag} =====")

    np.random.seed(config.SEED)

    input_variables  = config.get_input_variables(tag)
    output_variables = config.get_output_variables(tag)

    X_train, y_train, X_val, y_val, _ = rp.prep_for_training(
        tag, input_variables, output_variables,
        surface_masks_training, surface_masks_validation,
        AWS_TRAINING_SET, AWS_VALIDATION_SET
    )

    X_train_noisy = add_noise(X_train, input_variables)

    best_alphas = {}

    print(f"  {'Output variable':25s}  {'Best alpha':>12s}")
    for out_var in output_variables:
        model = RidgeCV(alphas=ALPHAS, scoring="neg_mean_squared_error")
        model.fit(X_train_noisy, y_train[out_var])
        best_alphas[out_var] = model.alpha_
        print(f"  {out_var:25s}  {model.alpha_:12.4f}")

    alphas_arr = np.array(list(best_alphas.values()))
    print(f"\n  Mean best alpha: {alphas_arr.mean():.4f}")
    print(f"  Min  best alpha: {alphas_arr.min():.4f}")
    print(f"  Max  best alpha: {alphas_arr.max():.4f}")

    return best_alphas


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    surface_masks_training   = rp.surface_filtering(AWS_TRAINING_SET)
    surface_masks_validation = rp.surface_mask(AWS_VALIDATION_SET)

    print(f"Alpha search range: {ALPHAS[0]:.4f} to {ALPHAS[-1]:.1f} ({len(ALPHAS)} values)")

    all_best_alphas = {}
    for tag in config.VARIANTS.keys():
        #if tag == "aws31_36":
        #    continue
        all_best_alphas[tag] = tune_variant(tag, surface_masks_training, surface_masks_validation)

    print("\n===== Summary: mean best alpha per variant =====")
    for tag, best_alphas in all_best_alphas.items():
        mean_alpha = np.mean(list(best_alphas.values()))
        print(f"  {tag:15s}  mean alpha = {mean_alpha:.4f}")