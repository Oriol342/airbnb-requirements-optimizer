from numbers import Real

import numpy as np

from ...prediction import Predictor
from ..base import OptimizationLimitReached, Optimizer
from ..problem_definition import Request, Spec

# Consecutive calls to `MoveSet.neighbour` that found no move at all (every call already tries several families).
_MAX_EMPTY_PROPOSALS = 10

# Default violation weight = this factor * relaxation cost of the most relaxed candidate.
_DEFAULT_VIOLATION_FACTOR = 5.0


class SimulatedAnnealingOptimizer(Optimizer):
    """
    Simulated annealing over the relaxations of the request.

    The neighbours come from `self.moves` (see `MoveSet`). All the moves are reversible
    (a numeric feature can go back towards x0, a removed service can be restored, ...),
    so the search is not forced to keep relaxing.

    The energy is E = relaxation_cost + violation_weight * relative_budget_violation.
    For candidates that fit the budget E is just the relaxation cost, and for the ones
    that do not the violation term dominates, which pushes the search towards the budget.

    If `violation_weight` is None it is 5 times the relaxation cost of the most relaxed candidate,
    so it follows the scale of the weights of the request. Too small, and the search does not
    reach the budget when it is only met after relaxing almost everything; too big, and the energy
    landscape becomes rugged.

    The best candidate is not chosen by the energy: every candidate feasible by definition
    that is evaluated goes through `_try_update_best`, which applies the common criterion.
    """

    def __init__(self, spec: Spec, request: Request, predictor: Predictor, initial_temperature: float, cooling_rate: float, min_temperature: float, max_iterations: int | None = None, max_evaluations: int | None = None, time_limit: float | None = None, seed: int | None = None, violation_weight: float | None = None, neighbourhood_scale: float = 0.2) -> None:
        super().__init__(spec=spec, request=request, predictor=predictor, max_iterations=max_iterations, max_evaluations=max_evaluations, time_limit=time_limit, seed=seed, neighbourhood_scale=neighbourhood_scale)

        if (isinstance(initial_temperature, (bool, np.bool_)) or not isinstance(initial_temperature, Real) or not np.isfinite(initial_temperature) or initial_temperature <= 0):
            raise ValueError("initial_temperature must be a finite positive number.")

        if (isinstance(cooling_rate, (bool, np.bool_)) or not isinstance(cooling_rate, Real) or not np.isfinite(cooling_rate) or not 0 < cooling_rate < 1):
            raise ValueError("cooling_rate must be a finite number between 0 and 1.")

        if (isinstance(min_temperature, (bool, np.bool_)) or not isinstance(min_temperature, Real) or not np.isfinite(min_temperature) or not 0 < min_temperature < initial_temperature):
            raise ValueError("min_temperature must be positive and lower than initial_temperature.")

        if violation_weight is not None and (isinstance(violation_weight, (bool, np.bool_)) or not isinstance(violation_weight, Real) or not np.isfinite(violation_weight) or violation_weight <= 0):
            raise ValueError("violation_weight must be None or a finite positive number.")

        self.initial_temperature = float(initial_temperature)
        self.cooling_rate = float(cooling_rate)
        self.min_temperature = float(min_temperature)

        if violation_weight is None:
            max_cost = self.moves.max_relaxation_cost()
            violation_weight = _DEFAULT_VIOLATION_FACTOR * max_cost if max_cost > 0 else 1.0

        self.violation_weight = float(violation_weight)

        self.temperature = self.initial_temperature

        self.current_candidate = None
        self.current_energy = None

    def _reset(self) -> None: # OK
        super()._reset()

        self.temperature = self.initial_temperature

        self.current_candidate = None
        self.current_energy = None

    def _should_stop(self) -> str | None: # OK
        """ 
        Checks if the optimization process should stop by one of its hiperparameters:
        - `self.max_iterations`
        - `self.max_evaluations`
        - `self.time_limit`
        - `self.min_temperature`

        Returns
        -------
        str | None
            The name of the limit reached or None if no limit has been reached.
        """ 
        reason = super()._should_stop()

        if reason is not None:
            return reason

        if self.temperature <= self.min_temperature:
            return "min_temperature"

        return None

    def _cool_down(self) -> None: # OK
        """ 
        Cools down the temperature by multiplying by the cooling rate.
        """ 
        self.temperature *= self.cooling_rate

    def _energy(self, cost: float, prediction: float) -> float:
        """
        Energy of a candidate: relaxation cost plus the weighted relative budget violation.

        Parameters
        ----------
        cost: float
            Relaxation cost.
        prediction: float
            Predicted price.

        Returns
        -------
        float
            The energy.
        """
        return float(cost) + self.violation_weight * self._budget_violation(prediction)

    def _accept_candidate(self, candidate_energy: float) -> bool: # OK
        """ 
        Decides to accept a candidate: always if it does not worsen the energy, 
        and with probability exp(-delta / temperature) if it does.

        Parameters
        ----------
        candidate_energy: float
            The energy of the candidate.

        Returns
        -------
        bool
            If it accepts the candidate or not.
        """ 
        delta = candidate_energy - self.current_energy

        if delta <= 0:
            return True

        return bool(self.rng.random() < np.exp(-delta / self.temperature))

    def _optimize(self) -> None:
        """ 
        Implements the optimization process for the Simulated Anneling algorithm.
        It stops only by a limit (iterations, evaluations, time or minimum temperature).
        """ 
        if self.moves.n_families == 0:
            raise OptimizationLimitReached("no_available_moves")

        self.current_candidate = self.best_candidate.copy()
        self.current_energy = self._energy(self.best_relaxation_cost, self.best_prediction)

        empty_proposals = 0

        while True:

            self._raise_if_should_stop()

            candidate = self.moves.neighbour(self.current_candidate, self.rng)

            # No family can move from the current candidate.
            if candidate is None:
                empty_proposals += 1

                if empty_proposals >= _MAX_EMPTY_PROPOSALS:
                    raise OptimizationLimitReached("no_available_moves")

                continue

            empty_proposals = 0

            definition_feasible, _, cost, prediction = self._evaluate_candidate(candidate)

            if definition_feasible:

                # The best candidate does not depend on the acceptance.
                self._try_update_best(candidate, cost, prediction)

                candidate_energy = self._energy(cost, prediction)

                if self._accept_candidate(candidate_energy):
                    self.current_candidate = candidate
                    self.current_energy = candidate_energy

            # Cool down after every iteration, accepted or rejected.
            self.n_iterations += 1
            self._cool_down()