"""
Shared machinery of the optimizer benchmark: the optimizer hyperparameter CV (optimizer_cv_experiments.py) and the
final comparison (optimizer_final_experiment.py) build and solve the problems with exactly this code, so the only
differences between them are the ones chosen on purpose (which listings, which configurations).

    * Problems:   `build_listings` chooses listings of the VALIDATION subset (CV) or of the TEST split (final),
                  stratified by price. Every listing gives one request per budget factor (and per predictor when
                  the budget is relative to the predicted price).
    * Budget:     every optimizer gets the same number of price queries (hard limit, see `HardQueryBudget`).
    * Speed:      a task is (predictor, listing): it runs every optimizer configuration on that listing sharing a
                  prediction cache, so a candidate already predicted by any configuration is not predicted again.
                  The cache does not change what is charged to the optimizers.
    * Reference:  there is no exhaustive enumeration (the problem can be big), so the reference cost of a request is
                  the best cost found by ANY run on it (`add_reference`).

Run from the project root (configs/ and data/ are read with relative paths).
"""
import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from airbnb_requirements_optimizer import (
    BayesianOptimizer,
    GeneticAlgorithm,
    OptimizationLimitReached,
    SimulatedAnnealingOptimizer,
    build_spec,
    is_feasible_by_definition,
    load_data,
    load_predictors_config,
    load_trained_predictor,
    make_request,
    split_data,
)

GLOBAL_SEED = 2026
DATA_CONFIG = Path("configs/data.yaml")
PREDICTORS_CONFIG = Path("configs/predictors.yaml")
SPEC_CONFIG = Path("configs/spec.yaml")
BENCHMARK_CONFIG = Path("configs/optimizer_benchmark.yaml")
OPTIMIZERS_CONFIG = Path("configs/optimizers.yaml")
MATRIX_PATH = Path("data/processed/bcn_distance_matrix.csv")

class HardQueryBudget:
    """
    The project checks the limits between iterations (soft limits), so a GA generation can go over max_evaluations.
    For the benchmark every method must receive exactly the same allowance: stop before the next price query.
    Safe for all three algorithms: they update the best candidate after every evaluation.
    """
    def _predict(self, X):
        if self.n_evaluations >= self.max_evaluations:
            raise OptimizationLimitReached("max_evaluations")

        return super()._predict(X)


class CappedBayesian(HardQueryBudget, BayesianOptimizer):
    pass


class CappedAnnealing(HardQueryBudget, SimulatedAnnealingOptimizer):
    pass


class CappedGenetic(HardQueryBudget, GeneticAlgorithm):
    pass


OPTIMIZER_CLASSES = {"bayesian": CappedBayesian, "simulated_annealing": CappedAnnealing, "genetic_algorithm": CappedGenetic}

# Set by the benchmark, never by a configuration.
RESERVED_PARAMS = {"spec", "request", "predictor", "seed", "max_evaluations", "max_iterations", "time_limit"}


def params_key(params: dict) -> str:
    """ Canonical text of a configuration (used as its identifier). """
    return json.dumps(params, sort_keys=True)


def config_id(optimizer: str, params: dict) -> str:
    """ Short stable identifier of (optimizer, configuration). """
    return optimizer + "-" + hashlib.sha256(params_key(params).encode()).hexdigest()[:10]

def read_yaml(path: Path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"No config found on {path}")

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_benchmark_config(path: Path = BENCHMARK_CONFIG) -> dict:
    """ Reads and validates configs/optimizer_benchmark.yaml. """
    config = read_yaml(path)

    for section in ("protocol", "cv", "final"):
        if section not in config:
            raise ValueError(f"{path} has no '{section}' section.")

    protocol = config["protocol"]

    for key in ("predictors", "budget_reference", "budget_factors", "max_evaluations", "max_iterations", "n_strata"):
        if key not in protocol:
            raise ValueError(f"'protocol' of {path} has no '{key}'.")

    if protocol["budget_reference"] not in ("predicted_price", "true_price"):
        raise ValueError("budget_reference must be 'predicted_price' or 'true_price'.")

    factors = [float(f) for f in protocol["budget_factors"]]

    if not factors or any(not 0 < f for f in factors) or len(set(factors)) != len(factors):
        raise ValueError("budget_factors must be distinct positive numbers.")

    if protocol["budget_reference"] == "predicted_price" and any(f >= 1 for f in factors):
        warnings.warn("A budget factor >= 1 relative to the predicted price makes the request trivial (x0 already fits).", stacklevel=2)

    for key in ("max_evaluations", "max_iterations", "n_strata"):
        if int(protocol[key]) < 1:
            raise ValueError(f"protocol.{key} must be positive.")

    for section in ("cv", "final"):
        for key in ("n_listings", "repeats", "seed"):
            if key not in config[section]:
                raise ValueError(f"'{section}' of {path} has no '{key}'.")

    if config["cv"]["seed"] == config["final"]["seed"]:
        warnings.warn("cv.seed and final.seed are equal: use different seeds for the CV and the final experiment.", stacklevel=2)

    return config


def select_predictors(protocol: dict, predictors_config: dict) -> list[str]:
    """ Predictors of the benchmark: `protocol.predictors` ("all" = every model of predictors.yaml) minus `exclude_predictors`. """
    available = list(predictors_config["models"])
    names = available if protocol["predictors"] == "all" else list(protocol["predictors"])
    unknown = [n for n in names if n not in available]

    if unknown:
        raise ValueError(f"Unknown predictors {unknown}. predictors.yaml has {available}.")

    names = [n for n in names if n not in set(protocol.get("exclude_predictors") or [])]

    if not names:
        raise ValueError("No predictors left for the benchmark.")

    return names


@dataclass(frozen=True)
class Listing:
    """ A row of the dataset that is the base of the requests. """
    position: int        # position inside the chosen listings (used for the seeds and the folds)
    id: str
    x0: np.ndarray
    true_price: float
    stratum: int


def values_from_x0(spec, x0: np.ndarray) -> dict:
    """ Dictionary for make_request: floats for the numeric features and ints for the binary ones. """
    return {name: float(x0[i]) if name in spec.numeric_rules else int(round(x0[i])) for i, name in enumerate(spec.feature_columns)}  # noqa: RUF046


def make_listing_request(spec, listing: Listing, budget: float):
    """ Request that asks for all the features of the listing (default weights of make_request). """
    return make_request(spec, values_from_x0(spec, listing.x0), budget = budget)


def _validation_rows(n_train: int, fraction: float) -> np.ndarray:
    """ Positions of the validation subset inside the train split (always the same rows). """
    return np.sort(np.random.default_rng(GLOBAL_SEED).permutation(n_train)[:int(n_train * fraction)])


def build_listings(spec, data_config: dict, split_config: dict, subset: str, n_listings: int, seed: int, n_strata: int, validation_fraction: float = 0.2) -> tuple[list[Listing], dict]:
    """
    Chooses the listings that are the base of the requests.

    * subset = "validation": rows of a fixed part of the TRAIN split (CV of the optimizers). The predictors have seen
      them, so their predictions are a bit optimistic, but the test split stays untouched for the final comparison.
    * subset = "test": rows of the test split (final experiment).

    The rows are stratified by true price (`n_strata` quantile bins, the same number of listings in each), so cheap
    and expensive listings are both represented, and only rows that make a valid request are kept.

    Returns
    -------
    tuple[list[Listing], dict]
        The listings (shuffled) and some counts about the selection.
    """
    if subset not in ("validation", "test"):
        raise ValueError("subset must be 'validation' or 'test'.")

    df = load_data(Path(data_config["processed_path"]) / data_config["processed_filename"])
    features, target, id_column = data_config["feature_columns"], data_config["target_column"], data_config.get("id_column")

    if list(features) != list(spec.feature_columns):
        raise ValueError("feature_columns of data.yaml and of the spec are different.")

    train, test = split_data(df, **split_config)
    pool = test if subset == "test" else train.iloc[_validation_rows(len(train), validation_fraction)]

    rng = np.random.default_rng(seed)
    strata = pd.qcut(pool[target].rank(method="first"), q=n_strata, labels=False).to_numpy()
    order = rng.permutation(len(pool))

    quota = np.full(n_strata, n_listings // n_strata)
    quota[:n_listings % n_strata] += 1

    chosen, invalid = [], 0
    taken = np.zeros(n_strata, dtype=int)

    for i in order:
        stratum = int(strata[i])

        if taken[stratum] >= quota[stratum]:
            continue

        row = pool.iloc[i]
        x0 = row[features].to_numpy(dtype=float)

        try:
            request = make_request(spec, values_from_x0(spec, x0), budget = 1.0)
            valid = is_feasible_by_definition(request.x0, spec, request)
        except (ValueError, TypeError):
            valid = False

        if not valid:
            invalid += 1
            continue

        listing_id = str(row[id_column]) if id_column in pool.columns else str(pool.index[i])
        chosen.append((listing_id, x0, float(row[target]), stratum))

        taken[stratum] += 1

        if taken.sum() >= n_listings:
            break

    if len(chosen) < n_listings:
        warnings.warn(f"Only {len(chosen)} valid listings found in the {subset} subset (asked {n_listings}).", stacklevel=2)

    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    listings = [Listing(position=p, id=c[0], x0=c[1], true_price=c[2], stratum=c[3]) for p, c in enumerate(chosen)]

    return listings, {"subset": subset, "pool_rows": len(pool), "invalid_rows_seen": invalid, "listings": len(listings)}


def budget_for(listing: Listing, initial_price: float, factor: float, reference: str) -> float:
    """ budget = factor * reference price (predicted price of x0, or true price of the listing). """
    return float(factor) * (initial_price if reference == "predicted_price" else listing.true_price)


def run_seed(listing: Listing, factor_index: int, repeat: int) -> int:
    """
    Seed of a run. It does not depend on the predictor, the optimizer or the configuration, so all of them are compared
    on the same random numbers (paired comparisons).
    """
    return int(np.random.SeedSequence([GLOBAL_SEED, listing.position, factor_index, repeat]).generate_state(1)[0])

class TrackedPredictor:
    """
    Wraps the real predictor for one run: it counts the queries, records when the first price inside the budget
    appeared and the lowest price seen, and shares a cache of predictions with the other runs of the same task.
    """
    def __init__(self, model, cache: dict, budget: float):
        self.model = model
        self.cache = cache
        self.budget = budget
        self.count = 0
        self.first_hit = None
        self.lowest = float("inf")

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        key = X.tobytes()

        if key not in self.cache:
            self.cache[key] = float(np.asarray(self.model.predict(X)).item())

        price = self.cache[key]
        self.count += 1
        self.lowest = min(self.lowest, price)

        if self.first_hit is None and price <= self.budget:
            self.first_hit = self.count

        return price


# ---------------------------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------------------------

def run_listing(spec, model, predictor_name: str, listing: Listing, configs: list[tuple[str, str, dict]], protocol: dict, repeats: int, n_folds: int | None = None) -> list[dict]:
    """
    Runs every configuration on every request of one (predictor, listing).

    Parameters
    ----------
    spec: Spec
        Problem specification.
    model: Predictor
        Trained predictor.
    predictor_name: str
        Name of the predictor in predictors.yaml.
    listing: Listing
        Base listing.
    configs: list[tuple[str, str, dict]]
        (optimizer label, class key of OPTIMIZER_CLASSES, params) to run.
    protocol: dict
        `protocol` section of optimizer_benchmark.yaml.
    repeats: int
        Runs of each configuration on each request (different seeds).
    n_folds: int | None
        If given, the listing is assigned to fold `position % n_folds`.

    Returns
    -------
    list[dict]
        One record per run.
    """
    cache = {}
    initial_price = float(np.asarray(model.predict(listing.x0)).item())
    cache[np.asarray(listing.x0, dtype=float).tobytes()] = initial_price

    max_evaluations, max_iterations = int(protocol["max_evaluations"]), int(protocol["max_iterations"])
    records = []

    for factor_index, factor in enumerate(protocol["budget_factors"]):
        budget = budget_for(listing, initial_price, factor, protocol["budget_reference"])
        request = make_listing_request(spec, listing, budget)

        for optimizer_name, class_key, params in configs:
            for repeat in range(repeats):
                seed = run_seed(listing, factor_index, repeat)
                tracked = TrackedPredictor(model, cache, budget)

                record = dict(  # noqa: C408
                    predictor = predictor_name, optimizer = optimizer_name, config_id = config_id(optimizer_name, params),
                    parameters = params_key(params), listing_id = listing.id, listing_position = listing.position,
                    stratum = listing.stratum, fold = (listing.position % n_folds) if n_folds else -1,
                    budget_factor = float(factor), repeat = repeat, seed = seed, budget = budget,
                    true_price = listing.true_price, initial_price = initial_price, query_limit = max_evaluations,
                    status = "ok", error = "",
                )

                try:
                    optimizer = OPTIMIZER_CLASSES[class_key](spec = spec, request = request, predictor = tracked, seed = seed, max_evaluations = max_evaluations, max_iterations = max_iterations, **params)
                    result = optimizer.optimize()

                    if tracked.count != result.n_evaluations or tracked.count > max_evaluations:
                        raise RuntimeError("Query accounting is inconsistent.")

                    if bool(result.success) != (tracked.first_hit is not None):
                        raise RuntimeError("Optimizer success disagrees with the observed prices.")

                    record.update(
                        success = int(result.success),
                        cost = float(result.relaxation_cost) if result.success else np.nan,
                        best_cost_any = float(result.relaxation_cost) if result.relaxation_cost is not None else np.nan,
                        final_price = result.prediction,
                        violation = max(0.0, (result.prediction - budget) / budget) if result.prediction is not None else np.nan,
                        max_cost = float(optimizer.moves.max_relaxation_cost()),
                        n_changes = int(np.sum(result.best_candidate != request.x0)) if result.best_candidate is not None else np.nan,
                        first_hit = tracked.first_hit, lowest_price = tracked.lowest,
                        n_evaluations = result.n_evaluations, n_iterations = result.n_iterations,
                        termination = result.termination_reason,
                    )

                except Exception as exc:  # noqa: BLE001
                    record.update(status = "error", error = f"{type(exc).__name__}: {exc}"[:300])

                records.append(record)

    return records


_WORKER: dict = {}


def init_worker(data_config: dict) -> None:
    """ Loads in each process what is shared by all its tasks. """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    _WORKER.clear()
    _WORKER["spec"] = build_spec(SPEC_CONFIG, DATA_CONFIG, MATRIX_PATH)
    _WORKER["models"] = {}


def run_task(task: dict) -> tuple[dict, list[dict]]:
    """ Worker entry point: task = {predictor, listing, configs, protocol, repeats, n_folds}. """
    name = task["predictor"]

    if name not in _WORKER["models"]:
        _WORKER["models"][name] = load_trained_predictor(name, config_path=PREDICTORS_CONFIG, data_config_path=DATA_CONFIG)

    records = run_listing(_WORKER["spec"], _WORKER["models"][name], name, task["listing"], task["configs"], task["protocol"], task["repeats"], task.get("n_folds"))

    return task, records


# ---------------------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------------------

REQUEST_KEY = ["predictor", "listing_id", "budget_factor"]


def add_reference(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Adds, for every request (predictor, listing, budget factor), what is known about it from ALL the runs:

    * solvable:  1 if some run found a candidate inside the budget (0 does not prove that there is none).
    * best_known: the lowest cost found by any run (reference for the cost gap; not a proven optimum).
    """
    runs = runs.copy()
    ok = runs[runs["status"] == "ok"]
    reference = ok.groupby(REQUEST_KEY).agg(solvable = ("success", "max"), best_known = ("cost", "min"))

    return runs.drop(columns=[c for c in ("solvable", "best_known") if c in runs], errors="ignore").join(reference, on=REQUEST_KEY)


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_manifest(path: Path, content: dict) -> None:
    """ Stops if the inputs of an existing results directory changed (the runs could not be mixed). """
    content = json.loads(json.dumps(content, sort_keys=True, default=str))

    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != content:
        raise SystemExit(f"{path}: the inputs changed since these results were computed. Use another --results-dir or --fresh.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, sort_keys=True), encoding="utf-8")


def benchmark_manifest(protocol: dict, section: dict, predictor_names: list[str], predictors_config: dict, configs: list[tuple[str, str, dict]]) -> dict:
    """
    What the results depend on: protocol, problems, predictors (their trained files) and configurations.
    Only the files that matter are hashed, so editing unrelated code does not invalidate the results.
    """
    model_files = {n: Path(predictors_config["models_dir"]) / f"{n}.pkl" for n in predictor_names}

    return dict(  # noqa: C408
        protocol = protocol, section = section, split = predictors_config["split"],
        predictors = {n: {"entry": predictors_config["models"][n], "pkl_sha256": file_digest(p) if p.exists() else None} for n, p in model_files.items()},
        configs = sorted(f"{label}:{config_id(c, p)}" for label, c, p in configs),
        files = {str(p): file_digest(p) for p in (DATA_CONFIG, SPEC_CONFIG) if p.exists()},
    )


def load_common() -> tuple[dict, dict, dict, object]:
    """ data.yaml, predictors.yaml, optimizer_benchmark.yaml and the spec. """
    data_config = read_yaml(DATA_CONFIG)
    predictors_config = load_predictors_config(PREDICTORS_CONFIG)
    benchmark = load_benchmark_config(BENCHMARK_CONFIG)
    spec = build_spec(SPEC_CONFIG, DATA_CONFIG, MATRIX_PATH)

    return data_config, predictors_config, benchmark, spec


def progress(iterable, total: int):
    """ tqdm if it is installed, a plain counter otherwise. """
    try:
        from tqdm import tqdm
        yield from tqdm(iterable, total=total)
    except ImportError:
        for i, item in enumerate(iterable, start=1):
            if i % max(1, total // 20) == 0 or i == total:
                print(f"  {i}/{total} tasks", flush=True)
            yield item