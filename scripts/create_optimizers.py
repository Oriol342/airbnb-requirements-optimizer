"""
Creates and saves the optimizers, ready to solve requests with a chosen predictor. Run from the project root:

    python scripts/create_optimizers.py                                  # every optimizer, with gb_log
    python scripts/create_optimizers.py --predictor knn_log              # every optimizer, with knn_log
    python scripts/create_optimizers.py --optimizers genetic_algorithm   # only one optimizer
    python scripts/create_optimizers.py --params per-predictor           # hyperparameters chosen for that predictor

Hyperparameters (--params):
    global         configs/optimizers.yaml: the configuration with the best loss averaged over every predictor.
    per-predictor  the configuration with the best loss for the chosen predictor in the optimizer CV
                   (results/6-Optimizers_CV/cv_summary.csv, column loss__<predictor>), as in the final experiment.

Each optimizer is saved to trained_models/optimizers/<optimizer>__<predictor>.pkl and, unless --no-check, solved once
on a listing of the test split to check that it works. To use one:

    from airbnb_requirements_optimizer import load_trained_optimizer
    optimizer = load_trained_optimizer("genetic_algorithm", "gb_log")
    result = optimizer.optimize(values, budget = 120.0)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from airbnb_requirements_optimizer import (
    TrainedOptimizer,
    build_spec,
    load_data,
    load_optimizer,
    load_optimizers_config,
    load_predictors_config,
    load_trained_predictor,
    make_request,
    optimizer_path,
    save_optimizer,
    split_data,
)

DATA_CONFIG_PATH = Path("configs/data.yaml")
PREDICTORS_CONFIG_PATH = Path("configs/predictors.yaml")
SPEC_CONFIG_PATH = Path("configs/spec.yaml")
OPTIMIZERS_CONFIG_PATH = Path("configs/optimizers.yaml")
MATRIX_PATH = Path("data/processed/bcn_distance_matrix.csv")
CV_SUMMARY_PATH = Path("results/6-Optimizers_CV/cv_summary.csv")
OUTPUT_DIR = Path("trained_models/optimizers")

DEFAULT_PREDICTOR = "gb_log"
CONSTANT_PREDICTORS = {"mean", "median"}

# Same query allowance as the optimizer benchmark (configs/optimizer_benchmark.yaml).
DEFAULT_MAX_EVALUATIONS = 150


def per_predictor_params(optimizer_class: str, predictor: str, summary_path: Path = CV_SUMMARY_PATH) -> tuple[dict, float]:
    """
    Hyperparameters of an optimizer with the lowest CV loss for one predictor (same rule as the final experiment:
    complete configurations only, ties broken by fewer evaluations and then by the parameters text).

    Returns
    -------
    tuple[dict, float]
        The parameters and their CV loss for that predictor.
    """
    if not summary_path.exists():
        raise FileNotFoundError(f"No optimizer CV summary on {summary_path}. Run experiments/optimizer_cv_experiments.py or use --params global.")

    summary = pd.read_csv(summary_path)
    column = f"loss__{predictor}"

    if column not in summary.columns:
        raise ValueError(f"The optimizer CV was not run with predictor '{predictor}' (no column {column}). Use --params global.")

    candidates = summary[(summary["optimizer"] == optimizer_class) & summary["complete"]].dropna(subset = [column])

    if candidates.empty:
        raise ValueError(f"No complete CV configuration of '{optimizer_class}' for '{predictor}'.")

    best = candidates.sort_values([column, "evaluations", "parameters"]).iloc[0]

    return json.loads(best["parameters"]), float(best[column])


def check_listing(spec, data_config: dict, split_config: dict, predictor, seed: int) -> tuple[dict, float, str]:
    """
    A listing of the test split that makes a valid request, with a budget of 75% of its predicted price
    (so it always needs some relaxation).

    Returns
    -------
    tuple[dict, float, str]
        Feature values, budget and listing id.
    """
    df = load_data(Path(data_config["processed_path"]) / data_config["processed_filename"])
    features = data_config["feature_columns"]
    _, test = split_data(df, **split_config)

    for _, row in test.sample(frac = 1.0, random_state = seed).iterrows():
        x0 = row[features].to_numpy(dtype = float)
        values = {name: float(x0[i]) if name in spec.numeric_rules else int(round(x0[i])) for i, name in enumerate(features)}  # noqa: RUF046

        try:
            make_request(spec, values, budget = 1.0)
        except (ValueError, TypeError):
            continue

        price = float(np.asarray(predictor.predict(x0)).item())
        listing_id = str(row[data_config["id_column"]]) if data_config.get("id_column") in test.columns else str(row.name)

        return values, 0.75 * price, listing_id

    raise RuntimeError("No valid listing found in the test split to check the optimizers.")


def main(argv = None) -> list[Path]:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictor", default = DEFAULT_PREDICTOR, help = f"predictor of predictors.yaml used by the optimizers (default: {DEFAULT_PREDICTOR})")
    parser.add_argument("--optimizers", nargs = "+", default = None, help = "optimizers of optimizers.yaml to create (default: all)")
    parser.add_argument("--params", choices = ("global", "per-predictor"), default = "global", help = "where the hyperparameters come from (default: global)")
    parser.add_argument("--max-evaluations", type = int, default = DEFAULT_MAX_EVALUATIONS, help = f"price queries per request (default: {DEFAULT_MAX_EVALUATIONS})")
    parser.add_argument("--time-limit", type = float, default = None, help = "seconds per request (default: no limit)")
    parser.add_argument("--seed", type = int, default = None, help = "seed stored in the optimizers (default: random runs)")
    parser.add_argument("--output-dir", type = Path, default = OUTPUT_DIR)
    parser.add_argument("--no-check", action = "store_true", help = "do not solve a test request after saving")
    args = parser.parse_args(argv)

    with open(DATA_CONFIG_PATH, "r", encoding = "utf-8") as f:
        data_config = yaml.safe_load(f)

    predictors_config = load_predictors_config(PREDICTORS_CONFIG_PATH)

    if args.predictor not in predictors_config["models"]:
        parser.error(f"Unknown predictor '{args.predictor}'. Available: {sorted(predictors_config['models'])}.")

    if args.predictor in CONSTANT_PREDICTORS:
        parser.error(f"'{args.predictor}' gives the same price for every listing: no relaxation can change it.")

    optimizers_config = load_optimizers_config(OPTIMIZERS_CONFIG_PATH)
    names = args.optimizers or list(optimizers_config)
    unknown = [n for n in names if n not in optimizers_config]

    if unknown:
        parser.error(f"Unknown optimizers {unknown}. Available: {sorted(optimizers_config)}.")

    spec = build_spec(SPEC_CONFIG_PATH, DATA_CONFIG_PATH, MATRIX_PATH)
    predictor = load_trained_predictor(args.predictor, config_path = PREDICTORS_CONFIG_PATH, data_config_path = DATA_CONFIG_PATH)

    limits = {"max_evaluations": args.max_evaluations, "time_limit": args.time_limit}
    saved = []

    for name in names:
        entry = optimizers_config[name]

        if args.params == "global":
            params = entry["params"]
            origin = {"source": str(OPTIMIZERS_CONFIG_PATH), "cv": entry.get("cv")}
        else:
            params, cv_loss = per_predictor_params(entry["class"], args.predictor)
            origin = {"source": str(CV_SUMMARY_PATH), "cv_loss": cv_loss}

        optimizer = TrainedOptimizer(
            name = name, optimizer_class = entry["class"], params = params, predictor_name = args.predictor,
            spec = spec, limits = limits, seed = args.seed, metadata = {"params_mode": args.params, **origin},
        )

        path = save_optimizer(optimizer, optimizer_path(name, args.predictor, args.output_dir))
        saved.append(path)
        print(f"{name} + {args.predictor}: {params}\n  -> {path}")

    if not args.no_check:
        values, budget, listing_id = check_listing(spec, data_config, predictors_config["split"], predictor, seed = 0)
        print(f"\nCheck: listing {listing_id} of the test split, budget {budget:.2f} (75% of its predicted price).")

        for path in saved:
            optimizer = load_optimizer(path, predictor = predictor)
            request = optimizer.make_request(values, budget)
            result = optimizer.build(request, seed = 0).optimize()
            changes = optimizer.describe(result, request)

            print(f"  {optimizer.name}: success={result.success}, price={result.prediction:.2f}, cost={result.relaxation_cost:.3f}, "
                  f"{result.n_evaluations} queries, {result.elapsed_time:.2f}s, {len(changes)} changes, stop={result.termination_reason}")

    return saved


if __name__ == "__main__":
    main()
