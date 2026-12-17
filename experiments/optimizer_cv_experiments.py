"""
Optimizer hyperparameter CV. Run from the project root:

    python experiments/optimizer_cv_experiments.py              # whole grid (resumes the finished tasks)
    python experiments/optimizer_cv_experiments.py --smoke      # 1 configuration per optimizer, 2 listings
    python experiments/optimizer_cv_experiments.py --report     # only recompute the report from the checkpoints

Every configuration of the grid (configs/optimizer_benchmark.yaml, cv.grid) is run on every predictor of the protocol,
on the same requests (listings of the VALIDATION subset) and with the same seeds. The configurations are global: the
chosen one of each optimizer is the one with the best mean criterion over all the predictors (each predictor weighs
the same). The folds are groups of listings, only used to give a standard error of those means.

Outputs (results dir): runs.csv, cv_folds.csv, cv_summary.csv and optimizers.yaml (ready to copy to configs/).
"""
import argparse
import itertools
import json
import multiprocessing as mp
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from airbnb_requirements_optimizer import (  # noqa: I001
    HIGHER_IS_BETTER,
    OPT_METRICS,
    evaluate_optimizer,
)

# pyrefly: ignore[missing-import]
from optimizer_problems import (
    OPTIMIZER_CLASSES,
    RESERVED_PARAMS,
    add_reference,
    benchmark_manifest,
    build_listings,
    check_manifest,
    config_id,  # noqa: F401
    init_worker,
    load_common,
    params_key,  # noqa: F401
    progress,
    run_task,
    select_predictors,
)


def expand_grid(grid: dict) -> list[tuple[str, str, dict]]:
    """ Configurations of the grid: for every optimizer, the product of its list-valued parameters. """
    configs = []

    for name, params in grid.items():
        if name not in OPTIMIZER_CLASSES:
            raise ValueError(f"Unknown optimizer '{name}' in the grid. Available: {sorted(OPTIMIZER_CLASSES)}.")

        reserved = set(params) & RESERVED_PARAMS

        if reserved:
            raise ValueError(f"Grid of '{name}' sets {sorted(reserved)}: they are set by the protocol.")

        keys = sorted(params)
        values = [v if isinstance(v, list) else [v] for v in (params[k] for k in keys)]

        for combination in itertools.product(*values):
            configs.append((name, name, dict(zip(keys, combination))))

    return configs


def checkpoint_path(directory: Path, predictor: str, position: int) -> Path:
    return directory / "checkpoints" / f"{predictor}--{position:04d}.csv"


def report(directory: Path, configs: list[tuple[str, str, dict]], predictor_names: list[str], criterion: str, protocol: dict, n_folds: int) -> None:
    """ Metrics per fold, summary per configuration, chosen configuration of every optimizer. """
    paths = sorted((directory / "checkpoints").glob("*.csv"))

    if not paths:
        print("No finished tasks yet.")
        return

    runs = add_reference(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))
    runs.to_csv(directory / "runs.csv", index=False)

    errors = runs[runs["status"] != "ok"]

    if len(errors):
        print(f"WARNING: {len(errors)} runs failed (configurations with errors are not chosen):")
        print(errors.groupby(["config_id", "error"]).size().head(10).to_string())

    ok = runs[runs["status"] == "ok"]

    # Difficulty of the problems: if a factor has (almost) no solvable request it gives no signal.
    print("\nSolvable requests (some run fits the budget) per budget factor:")
    print(ok.groupby(["budget_factor", "predictor"])["solvable"].mean().unstack().round(2).to_string())

    cells = ["optimizer", "config_id", "parameters", "predictor", "fold"]
    folds = pd.DataFrame([{**dict(zip(cells, key)), **evaluate_optimizer(part)} for key, part in ok.groupby(cells)])
    folds.to_csv(directory / "cv_folds.csv", index=False)

    # Global score: mean over predictors (each predictor weighs the same) of the mean over folds.
    # Standard error: over the folds of the predictor-averaged value.
    config_cols = ["optimizer", "config_id", "parameters"]
    by_fold = folds.groupby(config_cols + ["fold"])[list(OPT_METRICS)].mean()
    summary = by_fold.groupby(config_cols).mean()
    summary["se_" + criterion] = by_fold[criterion].groupby(config_cols).std() / np.sqrt(by_fold[criterion].groupby(config_cols).count())

    per_predictor = folds.groupby(config_cols + ["predictor"])[criterion].mean().unstack("predictor")
    per_predictor.columns = [f"{criterion}__{c}" for c in per_predictor.columns]
    summary = summary.join(per_predictor)

    expected_cells = len(predictor_names) * n_folds
    n_cells = folds.groupby(config_cols).size().rename("n_cells")
    n_errors = errors.groupby(config_cols).size().rename("n_errors")
    summary = summary.join(n_cells).join(n_errors).fillna({"n_errors": 0}).reset_index()
    summary["complete"] = (summary["n_cells"] == expected_cells) & (summary["n_errors"] == 0)

    higher = HIGHER_IS_BETTER[criterion]

    # Best mean first; ties broken by fewer evaluations, then by the text of the parameters (deterministic).
    # Incomplete configurations (missing cells or errors) go last and are never chosen.
    summary["_score"] = summary[criterion] * (-1 if higher else 1)
    summary = summary.sort_values(["optimizer", "complete", "_score", "evaluations", "parameters"], ascending=[True, False, True, True, True]).drop(columns="_score")
    summary["rank"] = summary.groupby("optimizer").cumcount() + 1
    summary["chosen"] = (summary["rank"] == 1) & summary["complete"]

    chosen = {row["optimizer"]: row for _, row in summary[summary["chosen"]].iterrows()}

    missing = sorted({c[0] for c in configs} - set(chosen))

    if missing:
        print(f"\nNo complete configuration yet for: {missing} (the report is partial).")

    # Only the parameters that change inside the grid of each optimizer, to keep the table readable.
    def varying(part):
        params = part["parameters"].map(json.loads)
        keys = [k for k in params.iloc[0] if params.map(lambda d: json.dumps(d.get(k))).nunique() > 1]  # noqa: B023
        return params.map(lambda d: ", ".join(f"{k}={d[k]}" for k in keys) or "(single configuration)")

    summary["varying"] = summary.groupby("optimizer", group_keys=False)[["parameters"]].apply(varying)

    show = ["optimizer", "varying", criterion, "se_" + criterion, "success", "cost_gap", "anytime_auc", "evaluations"]
    summary.to_csv(directory / "cv_summary.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(f"\nTop 3 per optimizer by {criterion} ({'higher' if higher else 'lower'} is better):")
    print(summary[summary["rank"] <= 3][show].round(4).to_string(index=False))

    # optimizers.yaml ready to be copied to configs/ (format read by the final experiment).
    out = {"optimizers": {}}

    for name, winner in chosen.items():
        out["optimizers"][name] = {
            "class": name,
            "params": json.loads(winner["parameters"]),
            "cv": {
                "criterion": criterion, "value": round(float(winner[criterion]), 6),
                "se": round(float(winner["se_" + criterion]), 6) if pd.notna(winner["se_" + criterion]) else None,
                "n_configurations": int((summary["optimizer"] == name).sum()),
                "predictors": list(predictor_names), "max_evaluations": int(protocol["max_evaluations"]),
                "date": date.today().isoformat(),
            },
        }

    if out["optimizers"]:
        header = "# Chosen by optimizer_cv_experiments.py. Copy to configs/optimizers.yaml for the final experiment.\n"
        (directory / "optimizers.yaml").write_text(header + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
        print(f"\nChosen configurations: {directory / 'optimizers.yaml'}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="1 configuration per optimizer, 2 listings, 1 repeat, 30 queries")
    parser.add_argument("--fresh", action="store_true", help="delete the previous results of the results dir")
    parser.add_argument("--report", action="store_true", help="only recompute the report")
    args = parser.parse_args(argv)

    data_config, predictors_config, benchmark, spec = load_common()
    protocol, cv = dict(benchmark["protocol"]), dict(benchmark["cv"])
    criterion = cv.get("criterion", "loss")

    if criterion not in OPT_METRICS:
        parser.error(f"cv.criterion must be one of {list(OPT_METRICS)}.")

    configs = expand_grid(cv["grid"])

    if args.smoke:
        configs = [next(c for c in configs if c[0] == name) for name in dict.fromkeys(c[0] for c in configs)]
        cv.update(n_listings = min(2, cv["n_listings"]), repeats = 1, n_folds = min(2, cv.get("n_folds", 5)))
        protocol["max_evaluations"] = min(30, int(protocol["max_evaluations"]))

    directory = args.results_dir or Path("results/optimizer_cv_smoke" if args.smoke else "results/6-Optimizers_CV")

    if args.fresh and directory.exists():
        shutil.rmtree(directory)

    (directory / "checkpoints").mkdir(parents=True, exist_ok=True)

    predictor_names = select_predictors(protocol, predictors_config)
    n_folds = int(cv.get("n_folds", 5))

    check_manifest(directory / "manifest.json", benchmark_manifest(protocol, cv, predictor_names, predictors_config, configs))

    if not args.report:
        listings, info = build_listings(spec, data_config, predictors_config["split"], "validation", int(cv["n_listings"]), int(cv["seed"]), int(protocol["n_strata"]), float(protocol.get("validation_fraction", 0.2)))
        print(f"{info['listings']} listings of the validation subset ({info['pool_rows']} rows, {info['invalid_rows_seen']} invalid rows skipped).")
        print(f"{len(configs)} configurations x {len(predictor_names)} predictors x {len(listings)} listings x {len(protocol['budget_factors'])} budgets x {cv['repeats']} repeats "
              f"= {len(configs) * len(predictor_names) * len(listings) * len(protocol['budget_factors']) * int(cv['repeats'])} runs.")

        tasks = [dict(predictor=p, listing=l, configs=configs, protocol=protocol, repeats=int(cv["repeats"]), n_folds=n_folds)  # noqa: C408
                 for p in predictor_names for l in listings if not checkpoint_path(directory, p, l.position).exists()]
        print(f"{len(tasks)} (predictor, listing) tasks to do.", flush=True)

        def save(task, records):
            path = checkpoint_path(directory, task["predictor"], task["listing"].position)
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(records).to_csv(tmp, index=False)
            tmp.replace(path)

        try:
            if args.workers <= 1:
                init_worker(data_config)
                for task, records in progress(map(run_task, tasks), len(tasks)):
                    save(task, records)
            elif tasks:
                with mp.get_context("spawn").Pool(args.workers, init_worker, (data_config,)) as pool:
                    for task, records in progress(pool.imap_unordered(run_task, tasks), len(tasks)):
                        save(task, records)
        except KeyboardInterrupt:
            print("Interrupted. The finished tasks are kept; run the same command to resume.")
            raise SystemExit(130)

    report(directory, configs, predictor_names, criterion, protocol, n_folds)
    print(f"Results: {directory}")


if __name__ == "__main__":
    main()