"""
Trains the models of configs/predictors.yaml on the whole TRAIN split, saves them (one .pkl per model) and evaluates
them ONCE on the TEST split, which neither the CV of the predictors nor the CV of the optimizers have used.

Outputs (results_dir of predictors.yaml):
    results.csv            every metric per model on the whole test split
    results_no_twin.csv    the same, only on the test rows with no identical feature vector in train
    test_bootstrap.csv     MAE with a 95% bootstrap interval, and the paired difference with the best model
    test_predictions.csv   one row per test listing: true price, has_twin, prediction of every model
    duplicates.json        how many test rows have an identical feature vector in train (possible leakage)

The test split is used only to report: do not change the models or their hyperparameters after looking at it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from airbnb_requirements_optimizer import (
    PREDICTOR_REGISTRY,
    compare_predictors,
    load_data,
    load_predictors_config,
    model_path,
    save_predictor,
    split_data,
)

CONFIG_PATH = 'configs/predictors.yaml'
DATA_CONFIG_PATH = 'configs/data.yaml'
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42


def find_twins(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[np.ndarray, dict]:
    """
    Test rows whose feature vector is exactly equal to some train row (duplicated listings, or the same flat
    published several times). A model can "remember" their price, so their error is not the error on a new listing.

    Returns
    -------
    tuple[np.ndarray, dict]
        Boolean mask over the test rows, and a summary of the duplicates.
    """
    h_train = pd.util.hash_pandas_object(X_train, index=False).to_numpy()
    h_test = pd.util.hash_pandas_object(X_test, index=False).to_numpy()

    train_prices = pd.Series(y_train.to_numpy()).groupby(h_train).agg(set)
    has_twin = np.isin(h_test, h_train)
    same_price = np.array([bool(twin) and price in train_prices[h] for twin, h, price in zip(has_twin, h_test, y_test.to_numpy())])

    summary = {
        "train_rows": int(len(X_train)),  # noqa: RUF046
        "train_rows_duplicated_inside_train": int(pd.Series(h_train).duplicated(keep=False).sum()),
        "test_rows": int(len(X_test)),  # noqa: RUF046
        "test_rows_with_twin_in_train": int(has_twin.sum()),
        "fraction_test_with_twin": float(has_twin.mean()),
        "test_rows_with_twin_and_same_price": int(same_price.sum()),
    }

    return has_twin, summary


def bootstrap_mae(errors: pd.DataFrame, n: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """
    MAE of every model with a 95% percentile bootstrap interval. The same resamples are used for every model, so the
    difference with the best model is paired (it is the interval that says if two models really differ on test).

    Parameters
    ----------
    errors: pd.DataFrame
        Absolute errors, one column per model, one row per test listing.
    """
    rng = np.random.default_rng(seed)
    values = errors.to_numpy()
    samples = np.stack([values[rng.integers(0, len(values), len(values))].mean(axis=0) for _ in range(n)])

    mae = values.mean(axis=0)
    best = int(np.argmin(mae))
    difference = samples - samples[:, [best]]

    return pd.DataFrame({
        "mae": mae,
        "mae_low": np.percentile(samples, 2.5, axis=0),
        "mae_high": np.percentile(samples, 97.5, axis=0),
        "diff_vs_best": mae - mae[best],
        "diff_low": np.percentile(difference, 2.5, axis=0),
        "diff_high": np.percentile(difference, 97.5, axis=0),
    }, index=errors.columns).assign(best_model=errors.columns[best])


def main():
    with open(DATA_CONFIG_PATH, 'r', encoding = 'utf-8') as f:
        data_config = yaml.safe_load(f)

    config = load_predictors_config(CONFIG_PATH)
    specs = config['models']

    unknown_classes = {spec['class'] for spec in specs.values()} - set(PREDICTOR_REGISTRY)

    if unknown_classes:
        raise ValueError(f"There are classes in 'predictors.yaml' that are not in 'PREDICTOR_REGISTRY': {sorted(unknown_classes)}.")

    data_path = data_config['processed_path'] + "/" + data_config['processed_filename']
    df = load_data(path = data_path)
    features, target = data_config['feature_columns'], data_config['target_column']

    train, test = split_data(df = df, **config['split'])
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    trained = {}

    for name, spec in specs.items():
        print(f"Training {name} ({spec['class']}, {spec['params']})...")

        model = PREDICTOR_REGISTRY[spec['class']](**spec['params']).fit(X_train, y_train)
        save_predictor(model = model, path = model_path(config, name))
        trained[name] = model

    results_dir = Path(config['results_dir'])
    results_dir.mkdir(parents = True, exist_ok = True)

    # The models are trained with the whole train set and evaluated only with the test set.
    results = compare_predictors(models = trained, X = X_test, y = y_test)
    results['params'] = {name: str(spec['params']) for name, spec in specs.items()}
    results.to_csv(results_dir / "results.csv")

    has_twin, duplicates = find_twins(X_train, y_train, X_test, y_test)
    (results_dir / "duplicates.json").write_text(json.dumps(duplicates, indent=2), encoding="utf-8")

    results_no_twin = None

    if has_twin.any() and (~has_twin).any():
        results_no_twin = compare_predictors(models = trained, X = X_test[~has_twin], y = y_test[~has_twin])
        results_no_twin.to_csv(results_dir / "results_no_twin.csv")

    predictions = pd.DataFrame({"y_true": y_test.to_numpy(), "has_twin": has_twin}, index = X_test.index)

    for name, model in trained.items():
        predictions[f"pred_{name}"] = np.asarray(model.predict(X_test), dtype=float)

    predictions.to_csv(results_dir / "test_predictions.csv")

    errors = pd.DataFrame({name: (predictions[f"pred_{name}"] - predictions["y_true"]).abs() for name in trained})
    bootstrap = bootstrap_mae(errors)
    bootstrap.to_csv(results_dir / "test_bootstrap.csv")

    pd.set_option("display.width", 200)
    print("\nTest metrics:")
    print(results.round(3))
    print("\nMAE with 95% bootstrap interval (diff: paired difference with the best model):")
    print(bootstrap.round(2))
    print(f"\nTest rows with an identical feature vector in train: {duplicates['test_rows_with_twin_in_train']} of {duplicates['test_rows']} "
          f"({duplicates['fraction_test_with_twin']:.1%}); {duplicates['test_rows_with_twin_and_same_price']} of them with the same price.")

    if results_no_twin is not None:
        print("\nTest metrics without those rows:")
        print(results_no_twin.round(3))

    return results


if __name__ == '__main__':

    main()