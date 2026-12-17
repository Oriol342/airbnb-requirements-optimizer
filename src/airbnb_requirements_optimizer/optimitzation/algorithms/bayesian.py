import warnings

import numpy as np
import optuna

from ...prediction import Predictor
from ..base import OptimizationLimitReached, Optimizer
from ..problem_definition import Request, Spec

_VIOLATION_KEY = "budget_violation"

_STEP_TOLERANCE = 1e-9

_MAX_CONSECUTIVE_INVALID = 1000

_MAX_CONSECUTIVE_REPEATS = 500


class BayesianOptimizer(Optimizer):
    """
    Bayesian optimization with a Tree-structured Parzen Estimator (TPE, through Optuna).

    TPE models p(x | good) and p(x | bad) with density estimators instead of modelling the price with a
    Gaussian process, so it handles this mixed space (integers, categories, many binaries) without encoding X.

    Search space (always relative to the initial candidate, so the relaxation rules hold by construction):
    - numeric feature: `steps:<name>`, integer number of steps from x0 towards its limit (the limit is clipped to numeric_ranges).
    - choice group: `choice:<group>`, categorical over its columns.
    - remove group: `keep:<column>`, 0/1 for each column that is active in x0 (the others stay 0).
    - independent feature: `keep:<column>`, its value (0/1).

    What is not guaranteed by construction (`min_active`/`max_active` of a remove group, numeric relations) is checked
    with `_check_definition`. A suggestion that fails is reported to Optuna as a failed trial (TPE ignores it) and does
    not count as an iteration. It costs nothing, as the predictor is not called.

    The sampler minimizes the relaxation cost (exact and cheap, only the price is the black box) with the relative
    budget violation as a constraint, so the infeasible trials are ranked by how close they are to the budget.
    The best candidate is chosen with the common criterion of the optimizers (`_try_update_best`).

    Every evaluated candidate is cached: if the sampler proposes it again, the predictor is not called again
    (it still counts as an iteration).

    An iteration is one valid suggestion. The first one is always the initial candidate (already evaluated, so it is free).
    At least one of max_iterations, max_evaluations and time_limit is needed.
    """

    def __init__(self, spec: Spec, request: Request, predictor: Predictor, n_startup_trials: int = 10, multivariate: bool = False, max_iterations: int | None = 200, max_evaluations: int | None = None, time_limit: float | None = None, seed: int | None = None, neighbourhood_scale: float = 0.2) -> None:
        super().__init__(spec=spec, request=request, predictor=predictor, max_iterations=max_iterations, max_evaluations=max_evaluations, time_limit=time_limit, seed=seed, neighbourhood_scale=neighbourhood_scale)

        if max_iterations is None and max_evaluations is None and time_limit is None:
            raise ValueError("At least one of max_iterations, max_evaluations and time_limit is needed.")

        if isinstance(n_startup_trials, (bool, np.bool_)) or not isinstance(n_startup_trials, (int, np.integer)) or n_startup_trials < 0:
            raise ValueError("n_startup_trials must be a non-negative integer.")

        if not isinstance(multivariate, (bool, np.bool_)):
            raise TypeError("multivariate must be a bool.")

        self.n_startup_trials = int(n_startup_trials)
        self.multivariate = bool(multivariate)

        self.numeric_params, self.choice_params, self.keep_params = self._build_search_space()

    def _build_search_space(self) -> tuple[list[tuple], list[tuple], list[tuple]]:
        """
        Builds the parameters of the search space from the spec and the request.

        Returns
        -------
        tuple[list[tuple], list[tuple], list[tuple]]
            - Numeric: (name, index, initial value, sign, step, max_steps, bound).
            - Choice: (group, columns, indices).
            - Keep: (column, index).
        """
        x0 = self.request.x0

        numeric, choice, keep = [], [], []

        for name, rule in self.spec.numeric_rules.items():
            idx = self._column_index(name)
            lower, upper = self.spec.numeric_ranges[name]

            bound = rule.limit

            if rule.direction == "down":
                bound = max(bound, lower)

            elif upper is not None:
                bound = min(bound, upper)

            initial_value = float(x0[idx])
            max_steps = int(np.floor(abs(bound - initial_value) / rule.step + _STEP_TOLERANCE))

            if max_steps > 0:
                numeric.append((name, idx, initial_value, rule.sign, float(rule.step), max_steps, float(bound)))

        for group, rule in self.spec.binary_groups.items():
            indices = [self._column_index(c) for c in rule.columns]

            if rule.mode == "choice":
                choice.append((group, tuple(rule.columns), indices))

            elif rule.mode == "remove":
                keep.extend((c, i) for c, i in zip(rule.columns, indices) if x0[i] == 1)

            elif rule.mode == "independent":
                keep.append((rule.columns[0], indices[0]))

        return numeric, choice, keep

    def _candidate(self, trial) -> np.ndarray:
        """
        Builds the candidate that a trial suggests.

        Parameters
        ----------
        trial: optuna.trial.Trial
            The trial.

        Returns
        -------
        np.ndarray
            The candidate. It may not be feasible by definition.
        """
        x = self.request.x0.copy()

        for name, idx, initial_value, sign, step, max_steps, bound in self.numeric_params:
            steps = trial.suggest_int(f"steps:{name}", 0, max_steps)

            value = initial_value + sign * steps * step

            if steps == max_steps and np.isclose(value, bound):
                value = bound

            x[idx] = value

        for group, columns, indices in self.choice_params:
            selected = trial.suggest_categorical(f"choice:{group}", columns)

            for column, idx in zip(columns, indices):
                x[idx] = int(column == selected)

        for column, idx in self.keep_params:
            x[idx] = trial.suggest_int(f"keep:{column}", 0, 1)

        return x

    def _params_from_candidate(self, X: np.ndarray) -> dict:
        """
        Parameters of the search space that produce a given candidate (used to enqueue the initial one).

        Parameters
        ----------
        X: np.ndarray
            A candidate of the search space.

        Returns
        -------
        dict
            The parameters.
        """
        params = {}

        for name, idx, initial_value, sign, step, _, _ in self.numeric_params:
            params[f"steps:{name}"] = int(round((X[idx] - initial_value) / (sign * step)))  # noqa: RUF046

        for group, columns, indices in self.choice_params:
            params[f"choice:{group}"] = columns[int(np.argmax(X[indices]))]

        for column, idx in self.keep_params:
            params[f"keep:{column}"] = int(X[idx])

        return params

    @staticmethod
    def _violation_constraint(frozen_trial) -> tuple[float]:
        """ Constraint of a finished trial for the sampler: <= 0 means that it fits the budget. """
        return (float(frozen_trial.user_attrs[_VIOLATION_KEY]),)

    def _optimize(self) -> None:
        """
        Implements the optimization process for the Bayesian optimization (TPE).
        It stops by a limit (iterations, evaluations or time), when the initial candidate is already
        optimal, or when the sampler can only propose candidates that were already evaluated.
        """
        if not (self.numeric_params or self.choice_params or self.keep_params):
            raise OptimizationLimitReached("no_available_moves")

        with warnings.catch_warnings():
            for category in (FutureWarning, optuna.exceptions.ExperimentalWarning):
                warnings.filterwarnings("ignore", message = ".*(constraints_func|multivariate).*", category = category)

            sampler = optuna.samplers.TPESampler(
                seed = self.seed,
                n_startup_trials = self.n_startup_trials,
                multivariate = self.multivariate,
                constraints_func = self._violation_constraint,
            )

        previous_verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        try:
            study = optuna.create_study(direction = "minimize", sampler = sampler)

            study.enqueue_trial(self._params_from_candidate(self.best_candidate))

            cache = {self.best_candidate.tobytes(): (self.best_relaxation_cost, self.best_prediction)}

            consecutive_invalid = 0
            consecutive_repeats = 0

            while True:

                self._raise_if_should_stop()

                if self.best_relaxation_cost == 0 and self._budget_violation(self.best_prediction) == 0.0:
                    return

                trial = study.ask()
                candidate = self._candidate(trial)

                if not self._check_definition(candidate):
                    study.tell(trial, state = optuna.trial.TrialState.FAIL)

                    consecutive_invalid += 1

                    if consecutive_invalid >= _MAX_CONSECUTIVE_INVALID:
                        raise OptimizationLimitReached("no_valid_candidates")

                    continue

                consecutive_invalid = 0

                key = candidate.tobytes()
                known = cache.get(key)

                if known is None:
                    prediction = self._predict(candidate)
                    cost = self._relaxation_cost(candidate)

                    cache[key] = (cost, prediction)
                    consecutive_repeats = 0

                else:
                    cost, prediction = known

                    consecutive_repeats += 1

                    if consecutive_repeats >= _MAX_CONSECUTIVE_REPEATS:
                        raise OptimizationLimitReached("no_new_candidates")

                trial.set_user_attr(_VIOLATION_KEY, self._budget_violation(prediction))
                study.tell(trial, cost)

                self._try_update_best(candidate, cost, prediction)

                self.n_iterations += 1

        finally:
            optuna.logging.set_verbosity(previous_verbosity)