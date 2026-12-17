"""
CV dels predictors: selecció d'hiperparàmetres amb els llindars de FE ja fixats.

Flux
----
1. Graella (paral·lela): per cada configuració de model, CV de k folds. Cada
   configuració acabada s'afegeix a `cv_folds.csv` (només escriu el procés principal).
   És reprenedor: en tornar a executar, es salten les configuracions ja completes.
2. Selecció: per cada model amb la graella COMPLETA al CSV, regla de l'1-SE aparellada
   sobre el criteri triat (per defecte MAE): entre les configuracions dins d'1 SE de la
   millor (diferència fold a fold), es tria la més simple (COMPLEXITY).
3. OOF: per a la configuració escollida de cada model es tornen a calcular les
   prediccions out-of-fold i es desen a `oof/<model>.csv`
   (row_idx, id, fold, y_true, y_pred, log_resid), per a Duan / quantil / heteroscedasticitat.

`mean` i `median` són referències: s'avaluen però no es trien ni tenen OOF.

Tandes
------
Pots executar-ho per models (`--models gb_log`) i en diverses sessions. La selecció i els
OOF només es fan per als models amb la graella completa. NO executis dues instàncies a
la vegada (el reinici pot reescriure el CSV).

Si canvies dades, seed, nombre de folds o la graella d'un model, esborra el CSV o
accepta que els resultats antics de configuracions que ja no són a la graella s'ignoren.

Ús
--
    uv run python predictor_cv_experiments.py --min-count-property 20 --min-count-amenity 50
    uv run python predictor_cv_experiments.py --models rf_log --workers 4
    uv run python predictor_cv_experiments.py --criterion median_ae
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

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

RESULTS_DIR = Path("results/3-Predictors_CV")
FOLDS_PATH = RESULTS_DIR / "cv_folds.csv"
SUMMARY_PATH = RESULTS_DIR / "cv_summary.csv"
CHOSEN_PATH = RESULTS_DIR / "chosen_configs.json"
OOF_DIR = RESULTS_DIR / "oof"

FE_KEYS = ["min_count_property", "min_count_amenity"]
KEY_COLS = [*FE_KEYS, "model", "parameters"]

ALL_MODELS = {
    "mean": [{}],
    "median": [{}],
    "ridge_log": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 5000.0, 10000.0)],
    "knn_log": [{"k": k} for k in range(1, 41, 1)],
    "rf_log": [
        {"n_trees": nt, "max_depth": md, "min_samples_leaf": msl, "seed": GLOBAL_SEED}
        for nt, md, msl in itertools.product((2, 3, 5, 10, 12, 25, 50, 100), (4, 6, 8, 12, 14, 16), (1, 3, 5, 7, 10))
    ],
    "gb_log": [
        {"n_estimators": ne, "learning_rate": lr, "max_depth": md, "subsample": ss, "seed": GLOBAL_SEED}
        for ne, lr, md, ss in itertools.product((100, 200, 300, 400), (0.05, 0.1, 0.2, 0.3, 0.4), (3, 4, 5, 6, 7), (0.25, 0.35, 0.45, 0.5, 0.65, 0.75, 0.85, 0.9)) 
    ],
}

REFERENCE_MODELS = {"mean", "median"} 

# Ordre de complexitat per desempatar dins d'1 SE: tupla més petita = més simple.
COMPLEXITY = {
    "ridge_log": lambda p: (-p["alpha"],),
    "knn_log": lambda p: (-p["k"],),
    "rf_log": lambda p: (p["max_depth"], p["n_trees"], -p["min_samples_leaf"]),
    "gb_log": lambda p: (p["max_depth"], p["n_estimators"], p["learning_rate"]),
}

# Cost RELATIU aproximat d'una configuració (només per ordenar les tasques i per a l'ETA).
# La unitat 1.0 és el GB mesurat (100 arbres, profunditat 7, subsample 0.75). Els valors de
# rf_log i knn_log són estimacions: ajusta'ls amb els teus temps reals.
COST = {
    "gb_log": lambda p: (p["n_estimators"] / 100) * (p["max_depth"] / 7) * (p["subsample"] / 0.75),
    "rf_log": lambda p: p["n_trees"] * p["max_depth"] / 2000,
    "knn_log": lambda p: 0.05,
    "ridge_log": lambda p: 0.01,
}


def cost(name: str, parameters: dict) -> float:
    return float(COST.get(name, lambda p: 0.005)(parameters))


def params_key(parameters: dict) -> str:
    """Text determinista dels paràmetres (és el que es desa a la columna 'parameters')."""
    return json.dumps(parameters, sort_keys=True)


def preflight() -> None:
    """Comprova abans de començar que totes les configuracions es poden instanciar."""
    errors = []
    for name, plist in ALL_MODELS.items():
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


def build_Xy(df_train, config) -> tuple[np.ndarray, np.ndarray]:
    """
    Builds the X and y arrays.

    Parameters
    ----------
    df_train: pd.DataFrame
        The train dataframe.
    config: dict
        The configuration.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The X and y arrays.
    """
    df, _ = feature_engineering(df=copy.deepcopy(df_train), config=config, report={})
    assert len(df) == len(df_train), "feature_engineering no hauria de canviar el nombre de files"

    y = df[config["target_column"]]
    X = df.drop(columns=[config["target_column"]])

    return X.to_numpy(dtype=float), y.to_numpy(dtype=float)


def compute_metrics(y, p) -> dict[str, float]:
    return {name: float(fn(y, p)) for name, fn in METRICS.items()}


def cross_validate(model_name, parameters, X, y, folds):
    """Retorna (mètriques per fold, prediccions OOF en euros)."""
    rows = []
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        model = PREDICTOR_REGISTRY[model_name](**parameters)
        model.fit(X[tr], y[tr])
        pred = np.asarray(model.predict(X[va]), dtype=float).ravel()
        oof[va] = pred
        rows.append(compute_metrics(y[va], pred))
    return rows, oof


# ----------------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------------
_G = {}


def _init_worker(X, y, folds):
    _G.update(X=X, y=y, folds=folds)


def _cv_task(task):
    name, parameters = task
    rows, _ = cross_validate(name, parameters, _G["X"], _G["y"], _G["folds"])
    return rows


def _oof_task(task):
    name, parameters = task
    _, oof = cross_validate(name, parameters, _G["X"], _G["y"], _G["folds"])
    return oof


# ----------------------------------------------------------------------------
# Desat incremental
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Etapa 1: graella paral·lela
# ----------------------------------------------------------------------------
def run_grid(ex, tasks, fe: dict, n_features: int) -> list:
    """Executa les tasques en paral·lel; retorna la llista de configuracions que han fallat."""
    if not tasks:
        print("Cap configuració pendent.")
        return []

    tasks = sorted(tasks, key=lambda t: -cost(*t))  # les més cares primer: millor repartiment
    total = sum(cost(*t) for t in tasks)
    futures = {ex.submit(_cv_task, t): t for t in tasks}
    failed = []
    n_done = 0

    bar = tqdm(total=total, desc="CV", bar_format="{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}")
    try:
        for fut in as_completed(futures):
            name, parameters = futures[fut]
            try:
                rows = fut.result()
            except Exception as e:  # noqa: BLE001
                failed.append((name, params_key(parameters)))
                tqdm.write(f"ERROR {name} {params_key(parameters)}: {type(e).__name__}: {e}")
            else:
                append_rows([
                    {**fe, "n_features": n_features, "model": name,
                     "parameters": params_key(parameters), "fold": fold, **m}
                    for fold, m in enumerate(rows)
                ])
            n_done += 1
            bar.update(cost(name, parameters))
            bar.set_postfix_str(f"{n_done}/{len(tasks)} configuracions")
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        bar.close()

    return failed


# ----------------------------------------------------------------------------
# Etapa 2: selecció (1-SE aparellada)
# ----------------------------------------------------------------------------
def paired_one_se(scores: np.ndarray) -> np.ndarray:
    """
    scores: (n_configs, n_folds), com més petit millor. Una configuració és "dins d'1 SE"
    si la diferència mitjana amb la millor (fold a fold) és <= l'SE d'aquesta diferència.
    """
    k = scores.shape[1]
    best = int(np.argmin(scores.mean(axis=1)))
    diff = scores - scores[best]
    se = diff.std(axis=1, ddof=1) / np.sqrt(k)
    within = diff.mean(axis=1) <= se
    within[best] = True
    return within


def select_all(df_fe: pd.DataFrame, criterion: str) -> dict:
    """Retorna {model: (clau_escollida, {parametres: dins_1se})} per als models amb graella completa."""
    selected = {}
    for name, plist in ALL_MODELS.items():
        if name in REFERENCE_MODELS:
            continue
        expected = {params_key(p) for p in plist}
        g = df_fe[df_fe["model"] == name].pivot(index="parameters", columns="fold", values=criterion)
        g = g[g.index.isin(expected)]
        if len(g) < len(expected):
            print(f"  {name}: graella incompleta ({len(g)}/{len(expected)}), no se selecciona")
            continue
        within = paired_one_se(g.to_numpy())
        within_map = dict(zip(g.index, within))
        cand = [s for s in g.index if within_map[s]]
        cand.sort(key=lambda s: (COMPLEXITY[name](json.loads(s)), g.loc[s].mean()))
        selected[name] = (cand[0], within_map)
    return selected


def build_summary(df_fe: pd.DataFrame, selected: dict, criterion: str, n_folds: int) -> pd.DataFrame:
    group_cols = [*FE_KEYS, "n_features", "model", "parameters"]
    agg = df_fe.groupby(group_cols)[list(METRICS)].agg(["mean", "std"])  # std de pandas: ddof=1
    agg.columns = [f"{stat}_{metric}" for metric, stat in agg.columns]
    summary = agg.reset_index()
    summary[f"se_{criterion}"] = summary[f"std_{criterion}"] / np.sqrt(n_folds)
    summary["role"] = np.where(summary["model"].isin(REFERENCE_MODELS), "reference", "tuned")
    summary["within_1se"] = False
    summary["chosen"] = False
    for name, (best_key, within_map) in selected.items():
        m = summary["model"] == name
        summary.loc[m, "within_1se"] = summary.loc[m, "parameters"].map(within_map).fillna(False).astype(bool)
        summary.loc[m & (summary["parameters"] == best_key), "chosen"] = True
    return summary.sort_values(["role", "model", f"mean_{criterion}"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Etapa 3: OOF de les configuracions escollides
# ----------------------------------------------------------------------------
def compute_oof(ex, chosen: dict, fe: dict, criterion: str, y, ids, fold_of) -> None:
    prev = json.loads(CHOSEN_PATH.read_text()) if CHOSEN_PATH.exists() else {}
    prev_models = prev.get("models", {}) if prev.get("fe") == fe else {}

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(n, p) for n, p in chosen.items()
            if prev_models.get(n) != p or not (OOF_DIR / f"{n}.csv").exists()]

    merged = dict(prev_models)
    futures = {ex.submit(_oof_task, t): t for t in todo}
    for fut in tqdm(as_completed(futures), total=len(futures), desc="OOF"):
        name, parameters = futures[fut]
        try:
            oof = fut.result()
        except Exception as e:  # noqa: BLE001
            tqdm.write(f"ERROR OOF {name}: {type(e).__name__}: {e}")
            continue
        pd.DataFrame({
            "row_idx": np.arange(len(y)),
            "id": ids,
            "fold": fold_of,
            "y_true": y,
            "y_pred": oof,
            "log_resid": np.log(y) - np.log(np.clip(oof, 1e-6, None)),
        }).to_csv(OOF_DIR / f"{name}.csv", index=False)
        merged[name] = parameters

    for name, parameters in chosen.items():  # models ja al dia
        merged.setdefault(name, parameters)
    CHOSEN_PATH.write_text(json.dumps({"fe": fe, "criterion": criterion, "models": merged}, indent=2))


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--models", default=None, help="p. ex. rf_log,knn_log (per defecte, tots)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--criterion", default="mae", choices=["mae", "median_ae", "rmse", "mape"],
                    help="Mètrica (com més petita millor) per a la regla de l'1-SE")
    ap.add_argument("--min-count-property", type=int, default=None,
                    help="Llindar de FE (per defecte, el del config yaml)")
    ap.add_argument("--min-count-amenity", type=int, default=None)
    args = ap.parse_args()

    selected_names = args.models.split(",") if args.models else list(ALL_MODELS)
    unknown = set(selected_names) - set(ALL_MODELS)
    if unknown:
        raise SystemExit(f"Models desconeguts: {unknown}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preflight()

    # Config i llindars de FE (fixos per a tot el script)
    with open(args.config) as f:
        base_config = yaml.safe_load(f)
    fe = {
        "min_count_property": args.min_count_property if args.min_count_property is not None
        else base_config["min_count_property"],
        "min_count_amenity": args.min_count_amenity if args.min_count_amenity is not None
        else base_config["min_count_amenity"],
    }
    cfg = copy.deepcopy(base_config)
    cfg.update(fe)

    # Dades i split (mateixa seed que la CV de dades i l'entrenament final)
    raw_file_path = Path(base_config["raw_path"]) / Path(base_config["raw_filename"])
    clean_df, _ = clean_data(df=load_data(path=raw_file_path), config=base_config)
    df_train, _df_test = split_data(df=clean_df, test_size=0.2, seed=GLOBAL_SEED)
    folds = list(kfold_indices(len(df_train), k=NUMBER_OF_FOLDS, seed=GLOBAL_SEED))

    X, y = build_Xy(df_train, cfg)
    id_col = cfg.get("id_column")
    ids = df_train[id_col].to_numpy() if id_col in df_train.columns else np.arange(len(y))
    fold_of = np.empty(len(y), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_of[va] = k

    print(f"FE: {fe} -> {X.shape[1]} features | train {len(y)} files | {NUMBER_OF_FOLDS} folds")

    done = load_done(NUMBER_OF_FOLDS)
    tasks = [
        (name, p)
        for name in selected_names
        for p in ALL_MODELS[name]
        if (fe["min_count_property"], fe["min_count_amenity"], name, params_key(p)) not in done
    ]
    n_all = sum(len(ALL_MODELS[n]) for n in selected_names)
    print(f"Configuracions: {n_all} | pendents: {len(tasks)} | workers: {args.workers}")

    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(X, y, folds)) as ex:
        failed = run_grid(ex, tasks, fe, X.shape[1])
        if failed:
            raise SystemExit(f"{len(failed)} configuracions han fallat: no s'ha fet la selecció. "
                             "Torna a executar per reintentar-les.")

        # Selecció amb tot el que hi ha al CSV per a aquests llindars de FE
        df = pd.read_csv(FOLDS_PATH)
        df_fe = df[(df["min_count_property"] == fe["min_count_property"])
                   & (df["min_count_amenity"] == fe["min_count_amenity"])]

        print(f"\n=== Selecció (1-SE aparellada sobre {args.criterion}) ===")
        selected = select_all(df_fe, args.criterion)
        summary = build_summary(df_fe, selected, args.criterion, NUMBER_OF_FOLDS)
        summary.to_csv(SUMMARY_PATH, index=False)

        chosen = {name: json.loads(key) for name, (key, _) in selected.items()}
        if chosen:
            compute_oof(ex, chosen, fe, args.criterion, y, ids, fold_of)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = list(dict.fromkeys([
        "model", "parameters", f"mean_{args.criterion}", f"se_{args.criterion}", "mean_mae",
        "mean_median_ae", "mean_within_20pct", "mean_under_rate", "mean_median_log_residue",
    ]))
    print("\n=== Configuració escollida per model ===")
    print(summary[summary["chosen"]][show].to_string(index=False))
    print("\n=== Referències ===")
    print(summary[summary["role"] == "reference"][show].to_string(index=False))
    print(f"\nResultats a {RESULTS_DIR}/ (cv_folds.csv, cv_summary.csv, chosen_configs.json, oof/)")


if __name__ == "__main__":
    main()