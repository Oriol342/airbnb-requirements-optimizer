import copy
import itertools
import json
import os
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from airbnb_requirements_optimizer import (
    METRICS,
    PREDICTOR_REGISTRY,
    clean_data,
    feature_engineering,
    kfold_indices,
    load_data,
    split_data,
)

GLOBAL_SEED = 42
NUMBER_OF_FOLDS = 5
RESULTS_DIR = Path("results/2-Data_CV")
FOLDS_PATH = RESULTS_DIR / "all_models_all_folds.csv"
AGG_PATH = RESULTS_DIR / "all_models_agregated_folds.csv"

FE_PARAMETERS = {
    "min_count_property": [10, 20, 50, 100],
    "min_count_amenity": [10, 20, 50, 100, 200]
}

MODELS_DONE = {
    "mean": [{}],
    "median": [{}],
    "ridge_log": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)],
    "knn_log": [{"k": k} for k in range(1, 41, 1)],
    "rf_log": [
        {"n_trees": nt, "max_depth": md, "min_samples_leaf": msl, "seed": GLOBAL_SEED}
        for nt, md, msl in itertools.product((25, 50, 100), (4, 6, 8, 12), (1, 3, 5, 7, 10))
    ],
    "gb_log": [
        {"n_estimators": ne, "learning_rate": lr, "max_depth": md, "subsample": ss, "seed": GLOBAL_SEED}
        for ne, lr, md, ss in itertools.product((100, 300), (0.05, 0.1, 0.2), (3, 4, 5, 6), (0.75, 0.9))
    ]  

}
MODELS = {}
    

KEY_COLS = ["min_count_property", "min_count_amenity", "model", "parameters"]

_G = {}

def _init_worker(df_train, folds, base_config):
    _G.update(df_train=df_train, folds=folds, base_config=base_config, key=None)

def _run_task(task):
    prop, amen, name, parameters = task
    if _G["key"] != (prop, amen):  # cada worker guarda només el X de l'última FE
        cfg = copy.deepcopy(_G["base_config"])
        cfg["min_count_property"], cfg["min_count_amenity"] = prop, amen
        _G["X"], _G["y"] = build_Xy(_G["df_train"], cfg)
        _G["key"] = (prop, amen)
    X, y = _G["X"], _G["y"]
    rows = cross_validate(name, parameters, X, y, _G["folds"])
    return [
        {"min_count_property": prop, "min_count_amenity": amen,
         "n_features": X.shape[1], "model": name,
         "parameters": params_key(parameters), "fold": fold, **m}
        for fold, m in enumerate(rows)
    ]


def params_key(parameters: dict) -> str:
    """
    Deterministic text for the parameters column.
    """
    return json.dumps(parameters, sort_keys=True)

def preflight() -> None:
    """
    Checks before starting that all configurations can be initializated.
    """
    errors = []
    for name, plist in MODELS.items():
        if name not in PREDICTOR_REGISTRY:
            errors.append(f"'{name}' no és a PREDICTOR_REGISTRY")
            continue
        for parameters in plist:
            try:
                PREDICTOR_REGISTRY[name](**parameters)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name} {parameters}: {type(e).__name__}: {e}")
    if errors:
        shown = "\n  ".join(errors[:10])
        raise SystemExit(f"Preflight fallit ({len(errors)} errors, els 10 primers):\n  {shown}")


def create_configs(base_config) -> list[dict]:
    """ 
    Creates all configurations for the data CV.

    Parameters
    ----------
    base_config: dict
        The base configuration.

    Returns
    -------
    list[dict]
        List of all configurations
    """ 
    configs = []
    combinations = list(itertools.product(FE_PARAMETERS["min_count_property"], FE_PARAMETERS["min_count_amenity"]))
    
    for count_property, count_amenity in combinations:
        cfg = copy.deepcopy(base_config)
        cfg["min_count_property"] = count_property
        cfg["min_count_amenity"] = count_amenity

        configs.append(cfg)

    return configs

def build_Xy(df_train, config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ 
    Builds the X and y dataframes

    Parameters
    ----------
    df_train: pd.DataFrame
        The train dataframe.
    config: dict
        The configuration

    Returns
    tuple[pd.DataFrame, pd.DataFrame]
        The X and y dataframes.
    """ 
    
    df, _ = feature_engineering(df = copy.deepcopy(df_train), config = config, report = {})
    assert len(df) == len(df_train), "feature_engineering no hauria de canviar el nombre de files"
    
    y = df[config["target_column"]]
    X = df.drop(columns = [config['id_column'], config["target_column"]])

    return X.to_numpy(dtype = float), y.to_numpy(dtype = float)

def compute_metrics(y, p) -> dict[str, float]:

    return {name: float(fn(y, p)) for name, fn in METRICS.items()}

def load_done(n_folds: int) -> set:
    """
    Retorna les configuracions ja completades (amb tots els folds) del CSV.
    Les files de configuracions incompletes (execució interrompuda) es descarten.
    """
    if not FOLDS_PATH.exists() or FOLDS_PATH.stat().st_size == 0:
        return set()

    df = pd.read_csv(FOLDS_PATH, on_bad_lines="skip")
    counts = df.groupby(KEY_COLS)["fold"].nunique()
    complete = counts[counts == n_folds].index

    mask = pd.MultiIndex.from_frame(df[KEY_COLS]).isin(complete)
    if not mask.all():
        df[mask].to_csv(FOLDS_PATH, index=False)

    return set(complete)

def append_rows(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    write_header = not FOLDS_PATH.exists() or FOLDS_PATH.stat().st_size == 0
    df.to_csv(FOLDS_PATH, mode="a", header=write_header, index=False)


def summarize_fe(prop: int, amen: int) -> None:
    """Imprimeix el millor MAE de cada model per a una combinació de FE."""
    df = pd.read_csv(FOLDS_PATH)
    df = df[(df["min_count_property"] == prop) & (df["min_count_amenity"] == amen)]
    best = (df.groupby(["model", "parameters"])["mae"].mean().reset_index()
              .sort_values("mae").groupby("model").head(1))
    tqdm.write("  Millor MAE per model:\n" + best.to_string(index=False))


def aggregate_results() -> None:
    """Genera el CSV agregat (mitjana, std amb ddof=1 i SE entre folds)."""
    df = pd.read_csv(FOLDS_PATH)
    n_folds = df["fold"].nunique()

    group_cols = ["min_count_property", "min_count_amenity", "n_features", "model", "parameters"]
    agg = df.groupby(group_cols)[list(METRICS)].agg(["mean", "std"])  # std de pandas: ddof=1
    agg.columns = [f"{stat}_{metric}" for metric, stat in agg.columns]
    agg = agg.reset_index()
    agg["se_mae"] = agg["std_mae"] / np.sqrt(n_folds)

    agg.to_csv(AGG_PATH, index=False)
    print(f"Agregat desat a {AGG_PATH} ({len(agg)} configuracions)")


def cross_validate(model_name, parameters, X, y, folds):

    rows = []
    for tr, va in folds:
        model = PREDICTOR_REGISTRY[model_name](**parameters)
        model.fit(X[tr], y[tr])
        pred = np.asarray(model.predict(X[va]), dtype=float).ravel()
        rows.append(compute_metrics(y[va], pred))

    return rows

def run_data_CV(df_train, configs, folds):
    n_folds = len(folds)
    done = load_done(n_folds)

    n_total = sum(len(plist) for plist in MODELS.values()) * len(configs)
    print(f"Configuracions de model: {n_total} | ja fetes: {len(done)} | "
          f"fits pendents: {(n_total - len(done)) * n_folds}")

    for config in tqdm(configs, desc="Configs de FE", unit="cfg"):
        prop, amen = config["min_count_property"], config["min_count_amenity"]

        pending = [
            (name, parameters)
            for name, plist in MODELS.items()
            for parameters in plist
            if (prop, amen, name, params_key(parameters)) not in done
        ]
        if not pending:
            continue

        X, y = build_Xy(df_train=df_train, config=config)
        tqdm.write(f"FE: min_count_property={prop}, min_count_amenity={amen} "
                   f"-> {X.shape[1]} features | {len(pending)} configuracions pendents")

        bar = tqdm(pending, desc="  Models", leave=False, unit="cfg")
        for name, parameters in bar:
            bar.set_postfix_str(f"{name} {params_key(parameters)}")

            rows = cross_validate(name, parameters, X, y, folds)

            append_rows([
                {
                    "min_count_property": prop,
                    "min_count_amenity": amen,
                    "n_features": X.shape[1],
                    "model": name,
                    "parameters": params_key(parameters),
                    "fold": fold,
                    **m,
                }
                for fold, m in enumerate(rows)
            ])

        summarize_fe(prop, amen)

def run_data_CV_par(df_train, base_config, configs, folds, n_workers):
    done = load_done(len(folds))
    tasks = [
        (c["min_count_property"], c["min_count_amenity"], name, p)
        for c in configs
        for name, plist in MODELS.items()
        for p in plist
        if (c["min_count_property"], c["min_count_amenity"], name, params_key(p)) not in done
    ]
    print(f"Configuracions pendents: {len(tasks)} | workers: {n_workers}")

    failed = []
    with ProcessPoolExecutor(n_workers, initializer=_init_worker,
                            initargs=(df_train, folds, base_config)) as ex:
        futures = {ex.submit(_run_task, t): t for t in tasks}
        try:
            for fut in tqdm(as_completed(futures), total=len(futures), unit="cfg"):
                try:
                    append_rows(fut.result())  # només el procés principal escriu
                except Exception as e:  # noqa: BLE001
                    prop, amen, name, p = futures[fut]
                    failed.append((prop, amen, name, params_key(p)))
                    tqdm.write(f"ERROR {name} {params_key(p)} (FE {prop}/{amen}): "
                            f"{type(e).__name__}: {e}")
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)
            raise

    if failed:
        print(f"{len(failed)} configuracions han fallat; en tornar a executar es reintenten.")

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preflight()

    # Load config
    with open('configs/data.yaml') as f:
        base_config = yaml.safe_load(f)

    # Load and clean initial dataframe
    raw_file_path = Path(base_config['raw_path']) / Path(base_config['raw_filename'])
    initial_df = load_data(path=raw_file_path)

    clean_df, _ = clean_data(df=initial_df, config=base_config)

    # Split data
    df_train, _df_test = split_data(df=clean_df, test_size=0.2, seed=GLOBAL_SEED)
    folds = list(kfold_indices(len(df_train), k=NUMBER_OF_FOLDS, seed=GLOBAL_SEED))

    print(f"Mida del dataframe: {clean_df.shape[0]} files, {clean_df.shape[1]} columnes.")
    print(f"Mida del train: {df_train.shape[0]} files, {df_train.shape[1]} columnes.")
    print(f"Nombre de folds: {NUMBER_OF_FOLDS}.")

    # Create configs
    configs = create_configs(base_config)

    # Run CV (desa de manera incremental) i agrega al final
    # run_data_CV(df_train, configs, folds)
    n_workers = max(1, os.cpu_count() - 1)
    run_data_CV_par(df_train, base_config, configs, folds, n_workers)
    aggregate_results()

if __name__ == "__main__":
    main()
