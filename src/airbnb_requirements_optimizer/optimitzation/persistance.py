"""
Saving and loading of ready-to-use optimizers.

An optimizer object depends on the request (x0, budget, weights), so what is saved is not an `Optimizer` but a
`TrainedOptimizer`: the algorithm, its hyperparameters, the stopping limits, the problem specification and the NAME of
the predictor it works with. It builds a new `Optimizer` for every request.

The predictor is not copied inside the file (a knn_log is ~20 MB): it is loaded from `trained_models/predictors` with
`load_trained_predictor` when the optimizer is loaded, and its columns are checked against the spec.
"""
import inspect
import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import yaml

from ..prediction import Predictor, load_trained_predictor
from ..prediction.persistance import DEFAULT_DATA_CONFIG, DEFAULT_PREDICTORS_CONFIG
from .algorithms import BayesianOptimizer, GeneticAlgorithm, SimulatedAnnealingOptimizer
from .base import OptimizationLimitReached, Optimizer
from .problem_definition import Request, Spec, make_request
from .result import OptimizationResult

DEFAULT_OPTIMIZERS_CONFIG = "configs/optimizers.yaml"
DEFAULT_OPTIMIZERS_DIR = "trained_models/optimizers"

OPTIMIZER_REGISTRY: dict[str, type[Optimizer]] = {
    "simulated_annealing": SimulatedAnnealingOptimizer,
    "genetic_algorithm": GeneticAlgorithm,
    "bayesian": BayesianOptimizer,
}


class _HardQueryBudget:
    """
    Makes max_evaluations a hard limit: the optimizer stops just before the query that would exceed it (the limits of
    `Optimizer` are soft, so a whole GA generation could go over). Same rule as the optimizer benchmark. Safe for the
    three algorithms: they update the best candidate after every evaluation.
    """
    def _predict(self, X):
        if self.max_evaluations is not None and self.n_evaluations >= self.max_evaluations:
            raise OptimizationLimitReached("max_evaluations")

        return super()._predict(X)


_HARD_LIMIT_CLASSES: dict[str, type[Optimizer]] = {
    key: type(f"HardLimit{cls.__name__}", (_HardQueryBudget, cls), {}) for key, cls in OPTIMIZER_REGISTRY.items()
}

# Set when the optimizer is built for a request, never stored as a hyperparameter.
_RESERVED_PARAMS = {"spec", "request", "predictor", "seed", "max_evaluations", "max_iterations", "time_limit"}

_LIMIT_KEYS = ("max_evaluations", "max_iterations", "time_limit")

_FILE_VERSION = 1


def _check_params(optimizer_class: str, params: Mapping) -> dict:
    """ Checks that the hyperparameters exist in the constructor of the class and that the required ones are given. """
    if optimizer_class not in OPTIMIZER_REGISTRY:
        raise ValueError(f"Unknown optimizer class '{optimizer_class}'. Available: {sorted(OPTIMIZER_REGISTRY)}.")

    if not isinstance(params, Mapping):
        raise TypeError("params must be a mapping.")

    params = dict(params)

    reserved = set(params) & _RESERVED_PARAMS

    if reserved:
        raise ValueError(f"{sorted(reserved)} cannot be hyperparameters: they are set for every request.")

    signature = inspect.signature(OPTIMIZER_REGISTRY[optimizer_class].__init__)
    accepted = {name for name in signature.parameters if name != "self"}

    unknown = set(params) - accepted

    if unknown:
        raise ValueError(f"Unknown hyperparameters for '{optimizer_class}': {sorted(unknown)}.")

    required = {
        name for name, p in signature.parameters.items()
        if name != "self" and p.default is inspect.Parameter.empty and name not in _RESERVED_PARAMS
    }

    missing = required - set(params)

    if missing:
        raise ValueError(f"Missing hyperparameters for '{optimizer_class}': {sorted(missing)}.")

    return params


def _check_limits(limits: Mapping) -> dict:
    """ Stopping limits: only max_evaluations, max_iterations and time_limit, and at least one of them. """
    limits = {key: value for key, value in dict(limits).items() if value is not None}

    unknown = set(limits) - set(_LIMIT_KEYS)

    if unknown:
        raise ValueError(f"Unknown limits {sorted(unknown)}. Available: {list(_LIMIT_KEYS)}.")

    if not limits:
        raise ValueError(f"At least one limit is needed: {list(_LIMIT_KEYS)}.")

    return limits


def _check_predictor_columns(predictor: Predictor, spec: Spec, predictor_name: str) -> None:
    """ The optimizer passes plain arrays in the order of spec.feature_columns: the predictor must use the same order. """
    names = getattr(predictor, "feature_names", None)

    if names is not None and list(names) != list(spec.feature_columns):
        raise ValueError(f"Predictor '{predictor_name}' was trained with other columns (name or order) than the spec. Train it again or rebuild the optimizer.")


@dataclass(eq=False)
class TrainedOptimizer:
    """
    An optimizer ready to solve requests: algorithm + hyperparameters + limits + spec + predictor.

    With `hard_limit` (default), max_evaluations is never exceeded, as in the optimizer benchmark.

    Use `optimize(values, budget, weights)` to solve a request given as a dictionary of feature values, or
    `build(request)` to get the `Optimizer` object itself.
    """
    name: str
    optimizer_class: str
    params: dict
    predictor_name: str
    spec: Spec
    limits: dict = field(default_factory = lambda: {"max_evaluations": 150})
    seed: int | None = None
    hard_limit: bool = True
    metadata: dict = field(default_factory = dict)

    # Loaded at runtime, never pickled.
    predictor: Predictor | None = field(default = None, repr = False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")

        if not isinstance(self.spec, Spec):
            raise TypeError("spec must be a Spec.")

        self.params = _check_params(self.optimizer_class, self.params)
        self.limits = _check_limits(self.limits)

        if self.predictor is not None:
            if not isinstance(self.predictor, Predictor):
                raise TypeError("predictor must be a Predictor.")

            _check_predictor_columns(self.predictor, self.spec, self.predictor_name)

    def __getstate__(self) -> dict:
        # The Spec holds read-only mappings (not picklable): it is stored as its plain fields and rebuilt
        # (and validated again) when loaded. The predictor is referenced by name.
        state = self.__dict__.copy()
        state["predictor"] = None
        state["spec"] = {
            f.name: dict(value) if isinstance(value, Mapping) else value
            for f in fields(Spec)
            for value in [getattr(self.spec, f.name)]
        }
        state["spec"]["neighbourhood_cost_matrix"] = np.array(self.spec.neighbourhood_cost_matrix)
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        state["spec"] = Spec(**state["spec"])
        self.__dict__.update(state)

    def attach_predictor(self, predictor: Predictor) -> TrainedOptimizer:
        """ Sets the predictor (after checking its columns) and returns self. """
        if not isinstance(predictor, Predictor):
            raise TypeError("predictor must be a Predictor.")

        _check_predictor_columns(predictor, self.spec, self.predictor_name)
        self.predictor = predictor

        return self

    def build(self, request: Request, seed: int | None = None) -> Optimizer:
        """
        Builds the optimizer for a request.

        Parameters
        ----------
        request: Request
            The request (from `make_request`).
        seed: int | None
            Seed of the run. None uses the stored seed.

        Returns
        -------
        Optimizer
            A new optimizer, not run yet.
        """
        if self.predictor is None:
            raise RuntimeError("No predictor attached. Load the optimizer with load_optimizer / load_trained_optimizer, or call attach_predictor().")

        classes = _HARD_LIMIT_CLASSES if self.hard_limit else OPTIMIZER_REGISTRY

        return classes[self.optimizer_class](
            spec = self.spec, request = request, predictor = self.predictor,
            seed = self.seed if seed is None else seed, **self.limits, **self.params,
        )

    def make_request(self, values: Mapping[str, object], budget: float, weights: Mapping[str, float] | None = None) -> Request:
        """ Request for this optimizer's spec (see `make_request`). """
        return make_request(self.spec, values, budget = budget, weights = weights)

    def optimize(self, values: Mapping[str, object], budget: float, weights: Mapping[str, float] | None = None, seed: int | None = None) -> OptimizationResult:
        """
        Solves a request.

        Parameters
        ----------
        values: Mapping[str, object]
            Value of every feature column of the spec (the listing the user asks for).
        budget: float
            Maximum price.
        weights: Mapping[str, float] | None
            Importance of each feature (1 if not given).
        seed: int | None
            Seed of the run. None uses the stored seed.

        Returns
        -------
        OptimizationResult
            The result.
        """
        return self.build(self.make_request(values, budget, weights), seed = seed).optimize()

    def describe(self, result: OptimizationResult, request: Request) -> dict[str, tuple]:
        """ Features that the solution changes with respect to the request: {column: (requested, proposed)}. """
        if result.best_candidate is None:
            return {}

        changed = np.flatnonzero(~np.isclose(result.best_candidate, request.x0))

        return {self.spec.feature_columns[i]: (float(request.x0[i]), float(result.best_candidate[i])) for i in changed}


def optimizer_path(optimizer_name: str, predictor_name: str, directory: str | Path = DEFAULT_OPTIMIZERS_DIR) -> Path:
    """ Path of the file of an (optimizer, predictor) pair. """
    return Path(directory) / f"{optimizer_name}__{predictor_name}.pkl"


def save_optimizer(optimizer: TrainedOptimizer, path: str | Path) -> Path:
    """
    Saves a TrainedOptimizer (without the predictor, which is referenced by name).
    Creates all necessary directories in the process.
    """
    if not isinstance(optimizer, TrainedOptimizer):
        raise TypeError(f"Expected a TrainedOptimizer, got {type(optimizer).__name__}")

    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)

    with open(path, "wb") as f:
        pickle.dump({"version": _FILE_VERSION, "optimizer": optimizer}, f, protocol = pickle.HIGHEST_PROTOCOL)

    return path


def load_optimizer(path: str | Path, predictor: Predictor | None = None, predictors_config_path: str | Path = DEFAULT_PREDICTORS_CONFIG, data_config_path: str | Path | None = DEFAULT_DATA_CONFIG) -> TrainedOptimizer:
    """
    Loads a TrainedOptimizer and attaches its predictor. It only loads from trusted files.

    Parameters
    ----------
    path: str | Path
        Path of the file.
    predictor: Predictor | None
        Predictor to attach. None loads the trained predictor named in the file (predictors.yaml).
    predictors_config_path, data_config_path:
        Passed to `load_trained_predictor`.

    Returns
    -------
    TrainedOptimizer
        Ready to use.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No optimizer found on {path}")

    with open(path, "rb") as f:
        content = pickle.load(f)

    if not isinstance(content, dict) or not isinstance(content.get("optimizer"), TrainedOptimizer):
        raise TypeError(f"{path} does not contain a TrainedOptimizer.")

    if content.get("version") != _FILE_VERSION:
        raise ValueError(f"{path} has file version {content.get('version')}, expected {_FILE_VERSION}. Create it again.")

    optimizer = content["optimizer"]

    if predictor is None:
        predictor = load_trained_predictor(optimizer.predictor_name, config_path = predictors_config_path, data_config_path = data_config_path)

    return optimizer.attach_predictor(predictor)


def load_trained_optimizer(optimizer_name: str, predictor_name: str = "gb_log", directory: str | Path = DEFAULT_OPTIMIZERS_DIR, **kwargs) -> TrainedOptimizer:
    """ Loads the saved optimizer of an (optimizer, predictor) pair. kwargs go to `load_optimizer`. """
    return load_optimizer(optimizer_path(optimizer_name, predictor_name, directory), **kwargs)


def load_optimizers_config(path: str | Path = DEFAULT_OPTIMIZERS_CONFIG) -> dict[str, dict]:
    """
    Reads and validates optimizers.yaml. Every entry is normalized to {"class": str, "params": dict, "cv": dict | None}
    (the class is the name of the entry if it is not given).

    Returns
    -------
    dict[str, dict]
        Name -> entry.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No optimizers config found on {path}")

    config = yaml.safe_load(path.read_text(encoding = "utf-8"))

    if not isinstance(config, dict) or not isinstance(config.get("optimizers"), dict) or not config["optimizers"]:
        raise ValueError(f"{path} must have a non-empty 'optimizers' mapping.")

    optimizers = {}

    for name, entry in config["optimizers"].items():
        entry = entry or {}

        if not isinstance(entry, dict):
            raise TypeError(f"Optimizer '{name}' must be a mapping.")

        unknown_keys = set(entry) - {"class", "params", "cv"}

        if unknown_keys:
            raise ValueError(f"Optimizer '{name}' has unknown keys {sorted(unknown_keys)}. Hyperparameters go inside 'params'.")

        optimizer_class = str(entry.get("class", name))
        params = _check_params(optimizer_class, entry.get("params") or {})

        optimizers[str(name)] = {"class": optimizer_class, "params": params, "cv": entry.get("cv")}

    return optimizers
