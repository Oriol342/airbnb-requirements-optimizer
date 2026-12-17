"""
Final comparison of the optimizers on every predictor of the protocol.
For each predictor, every optimizer uses its best configuration for that predictor in the CV
(results/6-Optimizers_CV/cv_summary.csv, column `loss__<predictor>`; ties broken by evaluations and parameters).
Run from the project root, after the CV:

    python experiments/optimizer_final_experiment.py              # resumes the finished tasks
    python experiments/optimizer_final_experiment.py --smoke      # 2 listings, 1 repeat, 30 queries
    python experiments/optimizer_final_experiment.py --report     # only recompute the report

Same protocol as the CV (configs/optimizer_benchmark.yaml, `protocol`), but on listings of the TEST split
(`final` section), which neither the predictors nor the CV have used.

Outputs (results dir):
    runs.csv                    one row per run
    summary.csv                 every metric per (predictor, optimizer)
    <metric>_pivot.csv          optimizer x predictor tables (loss, success, cost_gap, anytime_auc, best_known_rate)
    loss_by_factor.csv          optimizer x budget factor (how the difficulty changes the ranking)
    ranks.csv                   rank of every optimizer on every predictor (does the best optimizer depend on the predictor?)
    tests.csv                   Friedman and pairwise Wilcoxon (Holm) per predictor and over all predictors
"""
import argparse
import itertools
import json
import multiprocessing as mp
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from airbnb_requirements_optimizer import (  # noqa: I001
    HIGHER_IS_BETTER,
    evaluate_optimizer,
)
from airbnb_requirements_optimizer import (
    OPT_METRICS as METRICS,
)

# pyrefly: ignore[missing-import]
from optimizer_problems import (
    add_reference,
    benchmark_manifest,
    build_listings,
    check_manifest,
    init_worker,
    load_common,
    progress,
    run_task,
    select_predictors,
)

PIVOT_METRICS = ("loss", "success", "cost_gap", "anytime_auc", "best_known_rate")


def checkpoint_path(directory: Path, predictor: str, position: int) -> Path:
    return directory / "checkpoints" / f"{predictor}--{position:04d}.csv"


def holm(p_values: list[float]) -> list[float]:
    """ Holm-Bonferroni adjusted p-values. """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0

    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running

    return adjusted.tolist()


def paired_tests(blocks: pd.DataFrame, scope: str) -> list[dict]:
    """
    blocks: one row per block (a listing, or a (predictor, listing)), one column per optimizer, with the mean loss.
    Friedman over all the optimizers (if 3 or more) and Wilcoxon signed-rank for every pair, Holm-adjusted.
    """
    blocks = blocks.dropna()
    rows = []

    if blocks.shape[1] >= 3 and len(blocks) >= 2:
        statistic, p = stats.friedmanchisquare(*[blocks[c] for c in blocks.columns])
        rows.append(dict(scope=scope, test="friedman", a="all", b="", n_blocks=len(blocks), statistic=statistic, p_value=p, p_holm=np.nan, mean_difference=np.nan))  # noqa: C408

    pairs = list(itertools.combinations(blocks.columns, 2))
    pair_rows = []

    for a, b in pairs:
        difference = blocks[a] - blocks[b]

        if len(blocks) < 2 or np.allclose(difference, 0):
            statistic, p = np.nan, 1.0
        else:
            statistic, p = stats.wilcoxon(blocks[a], blocks[b], zero_method="zsplit")

        pair_rows.append(dict(scope=scope, test="wilcoxon", a=a, b=b, n_blocks=len(blocks), statistic=statistic, p_value=p, mean_difference=float(difference.mean())))  # noqa: C408

    for row, adjusted in zip(pair_rows, holm([r["p_value"] for r in pair_rows])):
        row["p_holm"] = adjusted

    return rows + pair_rows


def report(directory: Path) -> None:
    paths = sorted((directory / "checkpoints").glob("*.csv"))

    if not paths:
        print("No finished tasks yet.")
        return

    runs = add_reference(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))
    runs.to_csv(directory / "runs.csv", index=False)

    errors = runs[runs["status"] != "ok"]

    if len(errors):
        print(f"WARNING: {len(errors)} runs failed:")
        print(errors.groupby(["optimizer", "error"]).size().head(10).to_string())

    ok = runs[runs["status"] == "ok"]

    # Every metric per (predictor, optimizer), and over all predictors (each predictor weighs the same).
    rows = [{"predictor": p, "optimizer": o, **evaluate_optimizer(part)} for (p, o), part in ok.groupby(["predictor", "optimizer"])]
    summary = pd.DataFrame(rows)

    # Loss per listing (mean over budget factors and repeats): the unit of the standard errors and of the tests.
    per_listing = pd.DataFrame([{"predictor": p, "optimizer": o, "listing_id": l, "loss": METRICS["loss"](part)}
                                for (p, o, l), part in ok.groupby(["predictor", "optimizer", "listing_id"])])
    se = per_listing.groupby(["predictor", "optimizer"])["loss"].agg(lambda x: x.std() / np.sqrt(len(x))).rename("se_loss")
    summary = summary.join(se, on=["predictor", "optimizer"])

    overall = summary.groupby("optimizer")[list(METRICS)].mean().assign(predictor="ALL").reset_index()
    summary = pd.concat([summary, overall], ignore_index=True)
    summary.to_csv(directory / "summary.csv", index=False)

    pd.set_option("display.width", 250)

    for metric in PIVOT_METRICS:
        pivot = summary.pivot(index="optimizer", columns="predictor", values=metric)
        pivot.to_csv(directory / f"{metric}_pivot.csv")

        if metric in ("loss", "success"):
            print(f"\n{metric} ({'higher' if HIGHER_IS_BETTER[metric] else 'lower'} is better):")
            print(pivot.round(4).to_string())

    by_factor = pd.DataFrame([{"optimizer": o, "budget_factor": f, "loss": METRICS["loss"](part), "success": METRICS["success"](part)}
                              for (o, f), part in ok.groupby(["optimizer", "budget_factor"])])
    by_factor.pivot(index="optimizer", columns="budget_factor", values="loss").to_csv(directory / "loss_by_factor.csv")

    ranks = summary[summary["predictor"] != "ALL"].pivot(index="optimizer", columns="predictor", values="loss").rank(ascending=True)
    ranks.to_csv(directory / "ranks.csv")
    print("\nRank by loss on each predictor (1 = best):")
    print(ranks.to_string())

    # Paired tests on the loss per listing.
    tests = []

    for predictor, part in per_listing.groupby("predictor"):
        tests += paired_tests(part.pivot(index="listing_id", columns="optimizer", values="loss"), predictor)

    tests += paired_tests(per_listing.pivot_table(index=["predictor", "listing_id"], columns="optimizer", values="loss"), "ALL")
    tests = pd.DataFrame(tests)
    tests.to_csv(directory / "tests.csv", index=False)

    print("\nPaired tests on the loss per listing (mean_difference = a - b, negative: a is better):")
    print(tests[["scope", "test", "a", "b", "n_blocks", "mean_difference", "p_value", "p_holm"]].round(4).to_string(index=False))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="2 listings, 1 repeat, 30 queries")
    parser.add_argument("--fresh", action="store_true", help="delete the previous results of the results dir")
    parser.add_argument("--report", action="store_true", help="only recompute the report")
    args = parser.parse_args(argv)

    data_config, predictors_config, benchmark, spec = load_common()
    protocol, final = dict(benchmark["protocol"]), dict(benchmark["final"])
    predictor_names = select_predictors(protocol, predictors_config)
    cv_summary = pd.read_csv("results/6-Optimizers_CV/cv_summary.csv")
    complete = cv_summary.loc[cv_summary["complete"]].copy()

    configs_by_predictor = {}

    for predictor in predictor_names:
        loss_column = f"loss__{predictor}"

        winners = (
            complete.dropna(subset=[loss_column])
            .sort_values([loss_column, "evaluations", "parameters"])
            .drop_duplicates(subset="optimizer")
        )

        if set(winners["optimizer"]) != set(benchmark["cv"]["grid"]):
            raise ValueError(f"Falta una configuració de CV vàlida per a {predictor}")

        configs_by_predictor[predictor] = [
            (row.optimizer, row.optimizer, json.loads(row.parameters))
            for row in winners.itertuples()
        ]

    if args.smoke:
        final.update(n_listings = min(2, final["n_listings"]), repeats = 1)
        protocol["max_evaluations"] = min(30, int(protocol["max_evaluations"]))

    directory = args.results_dir or Path("results/optimizer_final_smoke" if args.smoke else "results/7-Optimizers_VS_Predictors")

    if args.fresh and directory.exists():
        shutil.rmtree(directory)

    (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
    manifest_configs = [
        (f"{predictor}/{label}", class_key, params)
        for predictor, selected in configs_by_predictor.items()
        for label, class_key, params in selected
    ]

    check_manifest(
        directory / "manifest.json",
        benchmark_manifest(protocol, final, predictor_names, predictors_config, manifest_configs),
    )
    

    if not args.report:
        listings, info = build_listings(spec, data_config, predictors_config["split"], "test", int(final["n_listings"]), int(final["seed"]), int(protocol["n_strata"]), float(protocol.get("validation_fraction", 0.2)))
        print(f"{info['listings']} listings of the test split ({info['pool_rows']} rows, {info['invalid_rows_seen']} invalid rows skipped).")
        for predictor, selected in configs_by_predictor.items():
            print(f"{predictor}: {[(label, params) for label, _, params in selected]}")

        tasks = [dict(predictor=p, listing=l, configs=configs_by_predictor[p], protocol=protocol, repeats=int(final["repeats"]))  # noqa: C408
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

    report(directory)
    print(f"\nResults: {directory}")


if __name__ == "__main__":
    main()