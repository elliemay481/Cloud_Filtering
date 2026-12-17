"""
train_regression.py

Trains one Ridge regression model per output variable per surface variant,
mirroring the structure of train_cloudsignal.py so results are comparable.

Noise augmentation is applied to TA channels (not MirrorAngle) during
training and importance evaluation, matching config.AWS_CHANNEL_NOISE.

Saved artefacts:
  regression_{tag}_{today}.pkl
  regression_scaler_{tag}_{today}.pkl
  regression_input_std_{tag}_{today}.pkl
  regression_output_std_{tag}_{today}.pkl
  regression_importance_cloudy_{tag}_{today}.pkl
"""

import pickle
import numpy as np
import xarray as xr
from datetime import datetime
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

import cloud_filtering.training.config as config
import regression_preprocessing as rp

DATA_DIR          = Path("../../DataStorage/AWS/for_cloud_filtering/training_splits/")
AWS_TRAINING_SET  = DATA_DIR / "aws_database_2026-02-27_training.nc"
AWS_VALIDATION_SET = DATA_DIR / "aws_database_2026-02-27_validation.nc"
AWS_TEST_SET      = DATA_DIR / "aws_database_2026-02-27_test.nc"

# from RidgeCV
BEST_ALPHAS = {
    "aws31_36": {
        "CloudSignal_AWS31": 562.3413,
        "CloudSignal_AWS32": 562.3413,
        "CloudSignal_AWS33": 316.2278,
        "CloudSignal_AWS34": 177.8279,
        "CloudSignal_AWS35": 177.8279,
        "CloudSignal_AWS36": 316.2278,
        "CloudSignal_AWS41":   0.0100,
        "CloudSignal_AWS42":   0.0100,
        "CloudSignal_AWS43": 316.2278,
        "CloudSignal_AWS44": 562.3413,
    },
    "aws32_36": {
        "CloudSignal_AWS32": 316.2278,
        "CloudSignal_AWS33": 316.2278,
        "CloudSignal_AWS34": 177.8279,
        "CloudSignal_AWS35": 316.2278,
        "CloudSignal_AWS36": 316.2278,
        "CloudSignal_AWS41":   0.0100,
        "CloudSignal_AWS42":  56.2341,
        "CloudSignal_AWS43": 562.3413,
        "CloudSignal_AWS44": 1000.0000,
    },
    "aws33_36": {
        "CloudSignal_AWS33":  562.3413,
        "CloudSignal_AWS34": 1000.0000,
        "CloudSignal_AWS35": 1000.0000,
        "CloudSignal_AWS36": 1000.0000,
        "CloudSignal_AWS41":  316.2278,
        "CloudSignal_AWS42":  177.8279,
        "CloudSignal_AWS43":   56.2341,
        "CloudSignal_AWS44":   56.2341,
    },
    "aws34_36": {
        "CloudSignal_AWS34": 562.3413,
        "CloudSignal_AWS35": 562.3413,
        "CloudSignal_AWS36": 562.3413,
        "CloudSignal_AWS41": 177.8279,
        "CloudSignal_AWS42": 177.8279,
        "CloudSignal_AWS43": 100.0000,
    },
    "aws35_36": {
        "CloudSignal_AWS35": 1778.2794,
        "CloudSignal_AWS36": 1000.0000,
        "CloudSignal_AWS41":  562.3413,
        "CloudSignal_AWS42":  562.3413,
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_pickle(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def add_noise(X, input_variables):
    """Add Gaussian noise to TA channels (not MirrorAngle), matching AWS_CHANNEL_NOISE."""
    X_noisy = X.copy()
    for i, var in enumerate(input_variables):
        if var in config.AWS_CHANNEL_NOISE:
            X_noisy[:, i] += np.random.normal(
                0, config.AWS_CHANNEL_NOISE[var], X.shape[0]
            )
    return X_noisy


# ---------------------------------------------------------------------------
# Per-variant training
# ---------------------------------------------------------------------------

def train_variant(tag, surface_masks_training, surface_masks_validation):
    print(f"\n===== Training regression: {tag} =====")

    np.random.seed(config.SEED)

    input_variables  = config.get_input_variables(tag)
    feat_labels      = [v.replace("Ta_Allsky_", "") for v in input_variables]
    output_variables = config.get_output_variables(tag)

    X_train, y_train, X_val, y_val, scalers = rp.prep_for_training(
        tag, input_variables, output_variables,
        surface_masks_training, surface_masks_validation,
        AWS_TRAINING_SET, AWS_VALIDATION_SET
    )

    print(f"  Training samples:   {X_train.shape[0]:,}")
    print(f"  Validation samples: {X_val.shape[0]:,}")
    print(f"  Input features:     {X_train.shape[1]}  {input_variables}")
    print(f"  Output variables:   {output_variables}")

    # Add noise to training inputs
    X_train_noisy = add_noise(X_train, input_variables)
    X_val_noisy   = add_noise(X_val,   input_variables)

    models  = {}
    results = {}

    for out_var in output_variables:
        y_train_var = y_train[out_var]
        y_val_var   = y_val[out_var]

        alpha = BEST_ALPHAS[tag][out_var]
        model = Ridge(alpha=alpha)
        model.fit(X_train_noisy, y_train_var)

        y_pred_val = model.predict(X_val_noisy)
        mse_ridge  = mean_squared_error(y_val_var, y_pred_val)
        r2_ridge   = r2_score(y_val_var, y_pred_val)

        print(f"  {out_var:20s}  MSE={mse_ridge:.4f}  R²={r2_ridge:.4f}")

        models[out_var] = model

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    today     = datetime.today().strftime("%Y%m%d")
    model_dir = config.REGRESSION_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path  = model_dir / f"regression_{tag}_{today}.pkl"
    scaler_path = model_dir / f"regression_scaler_{tag}_{today}.pkl"

    save_pickle(models,  model_path)
    save_pickle(scalers, scaler_path)

    save_pickle(
        X_train_noisy.std(axis=0),
        model_dir / f"regression_input_std_{tag}_{today}.pkl"
    )
    save_pickle(
        {out_var[-5:]: y_train[out_var].std() for out_var in output_variables},
        model_dir / f"regression_output_std_{tag}_{today}.pkl"
    )

    print(f"  Saved models  -> {model_path}")
    print(f"  Saved scalers -> {scaler_path}")
    print(f"\n  Add to config.py REGRESSION_MODELS['{tag}']:")
    print(f"    'path_model':   Path('{model_path}'),")
    print(f"    'path_scalers': Path('{scaler_path}'),")

    # ------------------------------------------------------------------
    # Importance on cloudy test scenes
    # ------------------------------------------------------------------
    surface_masks_test = rp.surface_mask(AWS_TEST_SET)
    x_test, y_test, _, mask_test = rp.prepare_data(
        tag, AWS_TEST_SET, input_variables, output_variables,
        surface_masks_test, train=False, scalers=scalers,
    )
    X_test = np.vstack([x_test[v] for v in input_variables]).T
    X_test_noisy = add_noise(X_test, input_variables)

    ds_test  = xr.open_dataset(AWS_TEST_SET)
    fwp_test = ds_test["Fwp"].values[mask_test]
    ds_test.close()

    alpha = BEST_ALPHAS[tag][out_var]
    importance = compute_drop_one_importance(
        X_train_noisy, X_test_noisy, y_train, y_test, feat_labels, output_variables,
        fwp=fwp_test, fwp_lower=-1, fwp_upper=1000, alpha=alpha
    )
    save_pickle(importance, model_dir / f"regression_importance_cloudy_{tag}_{today}.pkl")

    return models, results, scalers


# ---------------------------------------------------------------------------
# Drop-one-out importance
# ---------------------------------------------------------------------------

def compute_drop_one_importance(X_train, X_test, y_train, y_test, feat_labels,
                                output_variables, fwp, fwp_lower=0.01, fwp_upper=0.3, alpha=100.0):
    """
    Train on all data, evaluate importance only on cloudy scenes (fwp > threshold).
    Noise already applied to X_train and X_test before calling this function.
    """
    cloud_mask = (fwp > fwp_lower) & (fwp < fwp_upper)
    X_test_cloudy = X_test[cloud_mask]
    print(f"  Cloudy test samples: {cloud_mask.sum():,} / {len(cloud_mask):,}")

    importance = {}

    for out_var in output_variables:
        y_tr = y_train[out_var]
        y_te = y_test[out_var][cloud_mask]

        baseline          = Ridge(alpha=alpha).fit(X_train, y_tr)
        y_pred_baseline   = baseline.predict(X_test_cloudy)
        residuals_baseline = y_pred_baseline - y_te

        baseline_stats = {
            "rmse": np.sqrt(mean_squared_error(y_te, y_pred_baseline)),
            "mae":  np.mean(np.abs(residuals_baseline)),
            "r2":   r2_score(y_te, y_pred_baseline),
            "bias": residuals_baseline.mean(),
            "std":  residuals_baseline.std(),
        }
        importance[out_var] = {"_baseline": baseline_stats}

        for i, feat in enumerate(feat_labels):
            X_tr_drop   = np.delete(X_train,       i, axis=1)
            X_te_drop   = np.delete(X_test_cloudy, i, axis=1)
            model_drop  = Ridge(alpha=alpha).fit(X_tr_drop, y_tr)
            y_pred_drop = model_drop.predict(X_te_drop)
            residuals_drop = y_pred_drop - y_te

            importance[out_var][feat] = {
                "delta_rmse": np.sqrt(mean_squared_error(y_te, y_pred_drop)) - baseline_stats["rmse"],
                "delta_mae":  np.mean(np.abs(residuals_drop))                - baseline_stats["mae"],
                "delta_r2":   r2_score(y_te, y_pred_drop)                   - baseline_stats["r2"],
                "delta_bias": residuals_drop.mean()                          - baseline_stats["bias"],
                "delta_std":  residuals_drop.std()                           - baseline_stats["std"],
            }

        print(f"  {out_var} importance:")
        print(f"    {'feature':30s} {'ΔRMSE':>8} {'ΔMAE':>8} {'ΔR²':>8} {'Δbias':>8} {'Δstd':>8}")
        for feat in feat_labels:
            s = importance[out_var][feat]
            print(f"    {feat:30s} "
                  f"{s['delta_rmse']:>8.4f} "
                  f"{s['delta_mae']:>8.4f} "
                  f"{s['delta_r2']:>8.4f} "
                  f"{s['delta_bias']:>8.4f} "
                  f"{s['delta_std']:>8.4f}")

    return importance


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    surface_masks_training   = rp.surface_filtering(AWS_TRAINING_SET)
    surface_masks_validation = rp.surface_mask(AWS_VALIDATION_SET)

    all_results = {}

    for tag in config.VARIANTS.keys():
        models, results, _ = train_variant(
            tag, surface_masks_training, surface_masks_validation
        )
        all_results[tag] = results

    # ------------------------------------------------------------------
    # Summary table across all variants
    # ------------------------------------------------------------------
    print("\n===== Summary (validation RMSE [K]) =====")
    header_tags = list(config.VARIANTS.keys())
    print(f"{'Channel':12s}", end="")
    for tag in header_tags:
        print(f"  {tag:>12s}", end="")
    print()

    all_out_vars = []
    for tag in header_tags:
        for v in all_results[tag]:
            if v not in all_out_vars:
                all_out_vars.append(v)

    for out_var in all_out_vars:
        print(f"{out_var:12s}", end="")
        for tag in header_tags:
            rmse = all_results[tag].get(out_var, {}).get("rmse_val", float("nan"))
            print(f"  {rmse:12.4f}", end="")
        print()
