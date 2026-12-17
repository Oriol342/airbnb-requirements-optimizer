import time
from abc import ABC, abstractmethod

import numpy as np

from ..prediction import Predictor
from .constraints import is_feasible_by_budget, is_feasible_by_definition
from .moves import MoveSet
from .objective import relaxation_cost
from .problem_definition import Request, Spec
from .result import OptimizationResult


class OptimizationLimitReached(Exception):
    """Raised when an optimization stopping limit is reached."""
    def __init__(self, limit_reached) -> None:
        self.limit = limit_reached
        super().__init__(f"Optimization limit reached: {limit_reached}")


class Optimizer(ABC):
    """ Common interface for all optimizators """ 

    def __init__(self, spec: Spec, request: Request, predictor: Predictor, max_iterations: int | None = None, max_evaluations: int | None = None, time_limit: float | None = None, seed: int | None = None, neighbourhood_scale: float = 0.2) -> None:

        self.spec = spec
        self.request = request 
        self.predictor = predictor 
        
        if max_iterations is not None:
            if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer)):
                raise TypeError("'max_iterations' must be an integer")

            if max_iterations <= 0:
                raise ValueError("'max_iterations' must be positive")

            max_iterations = int(max_iterations)

        if max_evaluations is not None:
            if isinstance(max_evaluations, (bool, np.bool_)) or not isinstance(max_evaluations, (int, np.integer)):
                raise TypeError("'max_evaluations' must be an integer")

            if max_evaluations <= 0:
                raise ValueError("'max_evaluations' must be positive")

            max_evaluations = int(max_evaluations)

        if time_limit is not None:
            if isinstance(time_limit, (bool, np.bool_)) or not isinstance(
                time_limit, (int, float, np.integer, np.floating)
            ):
                raise TypeError("'time_limit' must be numeric")

            if not np.isfinite(time_limit):
                raise ValueError("'time_limit' must be finite")

            if time_limit <= 0:
                raise ValueError("'time_limit' must be positive")

            time_limit = float(time_limit)

        if seed is not None:
            if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
                raise TypeError("'seed' must be an integer or None")

            if seed < 0:
                raise ValueError("'seed' must be non-negative")

            seed = int(seed)

        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations
        self.time_limit = time_limit
        self.seed = seed

        # Every random decision of every optimizer must go through self.rng.
        self.rng = np.random.default_rng(self.seed)

        # The moves between candidates, shared by all the optimizers (they receive self.rng when they are used).
        self.moves = MoveSet(spec = spec, request = request, neighbourhood_scale = neighbourhood_scale)

        self.n_evaluations: int = 0
        self.n_iterations: int = 0
        self.n_candidates_generated: int = 0
        self.n_candidates_feasible: int = 0

        self.best_candidate = None
        self.best_relaxation_cost = None
        self.best_prediction = None

        self.start_time = 0.0

    def _column_index(self, column: str) -> int:
        """ 
        Returns the column index of a given column.
        Uses the Spec dictionary (constant time).

        Parameters
        ----------
        column: str
            The column name.

        Returns
        -------
        int
            Its index.
        """ 
        return self.spec.col_index[column]

    def _reset(self) -> None:
        """ 
        Restes all the optimizer hiperparameters for a new execution
        """ 

        self.rng = np.random.default_rng(self.seed)
        
        self.n_evaluations = 0
        self.n_iterations = 0
        self.n_candidates_generated = 0
        self.n_candidates_feasible = 0

        self.best_candidate = None
        self.best_relaxation_cost = None
        self.best_prediction = None

    def _budget_violation(self, predicted_price: float) -> float:
        """
        Relative amount by which a predicted price exceeds the budget.

        Parameters
        ----------
        predicted_price: float
            The predicted price.

        Returns
        -------
        float
            0.0 if the price fits the budget, (price - budget) / budget otherwise.
        """
        if is_feasible_by_budget(request = self.request, predicted_price = predicted_price):
            return 0.0

        return float((predicted_price - self.request.budget) / self.request.budget)

    def _sort_key(self, cost: float, predicted_price: float) -> tuple[int, float, float]:
        """
        Sorting key of a candidate (lower is better), following the feasibility rules:
        1. Feasible by budget beats infeasible by budget.
        2. Between two feasible candidates, the lower relaxation cost wins.
        3. Between two infeasible candidates, the lower budget violation wins
           (the relaxation cost only breaks ties).

        Parameters
        ----------
        cost: float
            Relaxation cost of the candidate.
        predicted_price: float
            Predicted price of the candidate.

        Returns
        -------
        tuple[int, float, float]
            The key.
        """
        violation = self._budget_violation(predicted_price)

        if violation == 0.0:
            return (0, float(cost), 0.0)

        return (1, violation, float(cost))

    def _is_better(self, cost_a: float, price_a: float, cost_b: float, price_b: float) -> bool:
        """
        Whether candidate A is strictly better than candidate B.

        Both must be feasible by definition. Parameters are the relaxation cost
        and the predicted price of each candidate.
        """
        return self._sort_key(cost_a, price_a) < self._sort_key(cost_b, price_b)

    def _is_better_than_best(self, cost: float, prediction: float) -> bool:
        """
        Whether a candidate is strictly better than the current best one.
        Any candidate is better than "no best candidate".
        """
        if self.best_candidate is None:
            return True

        return self._is_better(cost, prediction, self.best_relaxation_cost, self.best_prediction)

    def _ranking(self, costs: np.ndarray, prices: np.ndarray) -> np.ndarray:
        """
        Indices that sort a set of candidates from best to worst with the same
        criterion as `_sort_key` (useful to sort populations, elites, ...).

        Parameters
        ----------
        costs: np.ndarray
            Relaxation costs.
        prices: np.ndarray
            Predicted prices.

        Returns
        -------
        np.ndarray
            The indices, best first. The sort is stable.
        """
        costs = np.asarray(costs, dtype = float)
        prices = np.asarray(prices, dtype = float)

        violations = np.maximum(0.0, (prices - self.request.budget) / self.request.budget)
        infeasible = violations > 0

        # np.lexsort: the last key is the primary one.
        return np.lexsort((costs, violations, infeasible))

    def _check_definition(self, X: np.ndarray) -> bool:
        """
        Checks that a candidate is feasible by definition. It is cheap: it never calls the predictor.

        Every checked candidate counts as generated.

        Parameters
        ----------
        X: np.ndarray
            The candidate.

        Returns
        -------
        bool
            True if the candidate is feasible by definition.
        """
        self.n_candidates_generated += 1

        return is_feasible_by_definition(X = X, spec = self.spec, request = self.request)

    def _predict(self, X: np.ndarray) -> float:
        """
        Predicts the price of a candidate. It is the expensive call (the black box).

        It counts as one evaluation, and as a feasible candidate if it fits the budget.
        The candidate must have been checked by `_check_definition`.

        Parameters
        ----------
        X: np.ndarray
            The candidate.

        Returns
        -------
        float
            The predicted price.
        """
        self.n_evaluations += 1

        predicted_price = np.asarray(self.predictor.predict(X=X)).item()

        if is_feasible_by_budget(request = self.request, predicted_price = predicted_price):
            self.n_candidates_feasible += 1

        return predicted_price

    def _relaxation_cost(self, X: np.ndarray) -> float:
        """
        Relaxation cost of a candidate feasible by definition. It is cheap: it never calls the predictor.

        Parameters
        ----------
        X: np.ndarray
            The candidate.

        Returns
        -------
        float
            Its relaxation cost.
        """
        return relaxation_cost(X = X, spec = self.spec, request = self.request)

    def _evaluate_candidate(self, X: np.ndarray) -> tuple[bool, bool | None, float | None, float | None]:
        """ 
        Evaluates a candidate, checking that it is feasible by definition and that it fits the budget.
        The predictor is only called if the candidate is feasible by definition.

        Parameters
        ----------
        X: np.ndarray
            The candidate.

        Returns
        -------
        tuple[bool, bool | None, float | None, float | None]
            - Whether the candidate is feasible by definition.
            - Whether it is feasible by budget (None if not checked).
            - Its relaxation cost (None if not definition feasible).
            - The predicted cost (None if not computed).
        """
        if not self._check_definition(X):

            return False, None, None, None

        predicted_price = self._predict(X)

        budget_feasible = is_feasible_by_budget(request = self.request, predicted_price = predicted_price)

        return True, budget_feasible, self._relaxation_cost(X), predicted_price

    def _update_best_candidate(self, candidate: np.ndarray, cost: float, prediction: float) -> None:
        """
        Update the global best candidate.

        Parameters
        ----------
        candidate: np.ndarray
            The possible candidate.
        cost: float 
            Its relaxation cost.
        prediction: float
            Its predicted price.
        """
        self.best_candidate = candidate.copy()
        self.best_relaxation_cost = cost
        self.best_prediction = prediction

    def _try_update_best(self, candidate: np.ndarray, cost: float, prediction: float) -> bool:
        """
        Sets the candidate as the global best only if it is strictly better
        according to the common criterion (`_sort_key`).

        Parameters
        ----------
        candidate: np.ndarray
            The candidate.
        cost: float 
            Its relaxation cost.
        prediction: float
            Its predicted price.

        Returns
        -------
        bool
            True if the best candidate has been updated.
        """
        if not self._is_better_than_best(cost, prediction):
            return False

        self._update_best_candidate(candidate = candidate, cost = cost, prediction = prediction)

        return True

    def _initialize_solution(self) -> bool:
        """
        Find an initial feasible solution.

        A choice group without an initial preference (all zeros in request.x0)
        is initialized by activating one randomly selected category.

        Returns
        -------
        bool 
            True if the initial candidate already fits the budget (and, as it has no
            relaxation, it is optimal), False elsecase.
        """
        candidate = self.request.x0.copy()

        definition_feasible, budget_feasible, cost, prediction = self._evaluate_candidate(X = candidate)

        if not definition_feasible:

            for rule in self.spec.binary_groups.values():

                if rule.mode == "choice":

                    indices = [
                        self._column_index(c)
                        for c in rule.columns
                    ]

                    if not np.any(candidate[indices]):
                        selected = int(self.rng.integers(len(indices)))

                        candidate[indices] = 0
                        candidate[indices[selected]] = 1

            definition_feasible, budget_feasible, cost, prediction = self._evaluate_candidate(X = candidate)

            if not definition_feasible:

                raise RuntimeError("Initial candidate is not feasible.")

        self._update_best_candidate(candidate = candidate, cost = cost, prediction = prediction) 
            
        return budget_feasible

    def _should_stop(self) -> str | None:
        """ 
        Checks if the optimization process should stop by one of its hiperparameters:
        - `self.max_iterations`
        - `self.max_evaluations`
        - `self.time_limit`

        The limits are soft: the algorithms check them between iterations (a generation, for the genetic
        algorithm), so an iteration that crosses a limit is completed and the next one is not started.
        `n_evaluations` and `elapsed_time` can therefore exceed their limits by up to one iteration.

        Returns
        -------
        str | None
            The name of the limit reached or None if no limit has been reached.
        """ 

        if (self.max_iterations is not None) and (self.n_iterations >= self.max_iterations):
            return "max_iterations"

        if (self.max_evaluations is not None) and (self.n_evaluations >= self.max_evaluations):
            return "max_evaluations"

        if (self.time_limit is not None) and (time.perf_counter() - self.start_time >= self.time_limit):
            return "time_limit"

        return None

    def _raise_if_should_stop(self) -> None:
        """
        Raises OptimizationLimitReached if any stopping limit has been reached.
        Meant to be called by the algorithms at the start of each iteration, never inside it
        (the limits are soft, see `_should_stop`).
        """
        reason = self._should_stop()

        if reason is not None:
            raise OptimizationLimitReached(reason)

    def _prepare_result(self, termination_reason: str) -> OptimizationResult:
        """ 
        Formats the result of the optimization.

        `success` is True if and only if the best candidate found fits the budget,
        whatever the reason why the process stopped (that is in `termination_reason`).

        Parameters
        ----------
        termination_reason: str
            The reason, converged, time limit...

        Returns
        -------
        OptimizationResult
            The result of the optimization.
        """ 

        elapsed = time.perf_counter() - self.start_time

        is_feasible = (
            is_feasible_by_budget(
                request=self.request,
                predicted_price=self.best_prediction
            )
            if self.best_candidate is not None
            else None
        )

        return OptimizationResult(
            best_candidate = self.best_candidate,
            is_feasible = is_feasible,
            relaxation_cost=self.best_relaxation_cost,
            prediction=self.best_prediction,
            success = bool(is_feasible),
            n_iterations = self.n_iterations,
            n_evaluations = self.n_evaluations,
            n_candidates_generated = self.n_candidates_generated,
            n_candidates_feasible = self.n_candidates_feasible,
            elapsed_time = elapsed,
            termination_reason = termination_reason
        )

    def optimize(self) -> OptimizationResult:
        """
        Executes the optimization process.
        """
        self._reset()

        self.start_time = time.perf_counter()

        termination_reason = "converged"

        try:
            already_optimal = self._initialize_solution()

            if not already_optimal:
                self._optimize()

        except OptimizationLimitReached as e:
            termination_reason = e.limit
        
        return self._prepare_result(termination_reason=termination_reason)

    @abstractmethod
    def _optimize(self) -> None:
        """
        Implements the algorithm-specific optimization process.
        """