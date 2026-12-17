from numbers import Real

import numpy as np

from ...prediction import Predictor
from ..base import OptimizationLimitReached, Optimizer
from ..problem_definition import Request, Spec


def _as_int(name: str, value, minimum: int) -> int:
    """ Validates an integer parameter (bools are not accepted) and returns it as int. """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")

    return int(value)


def _as_float(name: str, value, minimum: float | None = None, maximum: float | None = None, strict_minimum: bool = False) -> float:
    """ Validates a real parameter (ints are accepted, bools are not) and returns it as float. """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")

    value = float(value)

    if minimum is not None and (value < minimum or (strict_minimum and value == minimum)):
        raise ValueError(f"{name} must be {'greater than' if strict_minimum else 'at least'} {minimum}.")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")

    return value


class GeneticAlgorithm(Optimizer):
    """
    Genetic algorithm over the relaxations of the request.

    The genetic operators are built on the moves of `self.moves` (see `MoveSet`):
    - crossover: uniform by families (a whole group or feature is copied from one parent).
    - mutation: each family mutates with probability `mutation_probability`. A numeric feature moves
      max(1, Poisson(mutation_lambda)) steps, in any direction inside [x0, limit].
    - If the child is a copy of one of its parents, one more move is applied to it.

    Individuals are ranked with the common criterion of the optimizers (`_ranking`): the ones that fit the
    budget go first, ordered by relaxation cost, and the rest are ordered by their budget violation.
    Tournament selection and elitism use that ranking, so the population is pushed towards the budget
    and, once it fits, towards lower relaxation costs.

    A candidate is predicted at most once per generation: the ones that are already in the population
    (or already created in the generation being built) are skipped without calling the predictor.

    Immigrants are a fallback, used only when `max_offspring_attempts` attempts do not give a new offspring.
    They are generated from the initial candidate with an increasing mutation lambda, and only the most diverse
    of `n_immigrant_candidates` feasible ones is predicted.

    It stops by the base limits (checked between generations, so a generation is always completed)
    or when the best candidate does not improve for `patience` generations.
    """

    def __init__(self, spec: Spec, request: Request, predictor: Predictor, population_size: int, elite_size: int, tournament_size: int, mutation_probability: float, mutation_lambda: float, patience: int, max_offspring_attempts: int, n_immigrant_candidates: int, immigrant_lambda_increase: float, immigrant_lambda_max: float, max_iterations: int | None = None, max_evaluations: int | None = None, time_limit: float | None = None, seed: int | None = None, neighbourhood_scale: float = 0.2) -> None:
        super().__init__(spec=spec, request=request, predictor=predictor, max_iterations=max_iterations, max_evaluations=max_evaluations, time_limit=time_limit, seed=seed, neighbourhood_scale=neighbourhood_scale)

        population_size = _as_int("population_size", population_size, 1)
        elite_size = _as_int("elite_size", elite_size, 0)

        if elite_size >= population_size:
            raise ValueError("The elite_size cannot be bigger than the population_size")

        tournament_size = _as_int("tournament_size", tournament_size, 1)

        if tournament_size > population_size:
            raise ValueError("The tournament_size cannot be bigger than the population_size")

        mutation_probability = _as_float("mutation_probability", mutation_probability, minimum=0.0, maximum=1.0)
        mutation_lambda = _as_float("mutation_lambda", mutation_lambda, minimum=0.0, strict_minimum=True)
        immigrant_lambda_increase = _as_float("immigrant_lambda_increase", immigrant_lambda_increase, minimum=0.0)
        immigrant_lambda_max = _as_float("immigrant_lambda_max", immigrant_lambda_max, minimum=0.0, strict_minimum=True)

        if immigrant_lambda_max < mutation_lambda:
            raise ValueError("immigrant_lambda_max must be equal or bigger than the mutation_lambda")

        self.population_size = population_size
        self.elite_size = elite_size
        self.tournament_size = tournament_size

        self.mutation_probability = mutation_probability
        self.mutation_lambda = mutation_lambda

        self.patience = _as_int("patience", patience, 1)
        self.max_offspring_attempts = _as_int("max_offspring_attempts", max_offspring_attempts, 1)

        self.n_immigrant_candidates = _as_int("n_immigrant_candidates", n_immigrant_candidates, 1)
        self.immigrant_lambda_increase = immigrant_lambda_increase
        self.immigrant_lambda_max = immigrant_lambda_max

        self.generation_number: int = 0
        self.generations_without_improvement: int = 0

        self.initial_candidate = None
        self._improved = False

        self.dtype_population = np.dtype([
            ("candidate", float, self.request.x0.shape[0]), 
            ("relaxation_cost", float),
            ("predicted_price", float)
        ])

        self.current_population = np.empty(self.population_size, dtype = self.dtype_population)
        self.next_population = np.empty(self.population_size, dtype = self.dtype_population)

        self._MAX_CANDIDATE_ATTEMPTS = max(100, 10 * self.moves.n_families)

    def _reset(self) -> None:
        super()._reset()

        self.generation_number = 0
        self.generations_without_improvement = 0

        self.current_population = np.empty(self.population_size, dtype = self.dtype_population)
        self.next_population = np.empty(self.population_size, dtype = self.dtype_population)

        self.initial_candidate = None
        self._improved = False

    def _should_stop(self) -> str | None:
        """ 
        Checks if the optimization process should stop by one of its hiperparameters:
        - `self.max_iterations` (generations)
        - `self.max_evaluations`
        - `self.time_limit`
        - `self.patience`

        Returns
        -------
        str | None
            The name of the limit reached or None if no limit has been reached.
        """ 
        reason = super()._should_stop()

        if reason is not None:
            return reason

        if self.generations_without_improvement >= self.patience:
            return "max_generations_without_improvement"

        return None

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _offer(self, candidate: np.ndarray, cost: float, prediction: float) -> None:
        """
        Offers an evaluated candidate to the global best, and remembers if it was an improvement
        (it is what the patience counts).

        Parameters
        ----------
        candidate: np.ndarray
            The evaluated candidate.
        cost: float
            Its relaxation cost.
        prediction: float
            Its predicted price.
        """
        if self._try_update_best(candidate, cost, prediction):
            self._improved = True

    def _evaluate_new(self, candidate: np.ndarray, known: set[bytes]) -> tuple[float, float] | None:
        """
        Evaluates a candidate only if it is feasible by definition and it is not known yet.
        The predictor is not called otherwise.

        Parameters
        ----------
        candidate: np.ndarray
            The candidate.
        known: set[bytes]
            The candidates already evaluated (as bytes). The new one is added.

        Returns
        -------
        tuple[float, float] | None
            Its relaxation cost and predicted price, or None if it was not evaluated.
        """
        if not self._check_definition(candidate):
            return None

        key = candidate.tobytes()

        if key in known:
            return None

        prediction = self._predict(candidate)
        cost = self._relaxation_cost(candidate)

        known.add(key)
        self._offer(candidate, cost, prediction)

        return cost, prediction

    def _sorted(self, population: np.ndarray) -> np.ndarray:
        """
        Copy of a population sorted from best to worst with the common criterion.

        Parameters
        ----------
        population: np.ndarray
            The population.

        Returns
        -------
        np.ndarray
            The sorted copy.
        """
        return population[self._ranking(population["relaxation_cost"], population["predicted_price"])]

    # ------------------------------------------------------------------
    # Candidate generation
    # ------------------------------------------------------------------

    def _mutate_family(self, candidate: np.ndarray, family_index: int, mutation_lambda: float) -> np.ndarray:
        """
        Applies one move of a family. A numeric feature moves max(1, Poisson(lambda)) steps.

        Parameters
        ----------
        candidate: np.ndarray
            The candidate.
        family_index: int
            The family to move.
        mutation_lambda: float
            The lambda of the Poisson that rules the size of the numeric moves.

        Returns
        -------
        np.ndarray
            The moved candidate, or the same one if the family has no valid move.
        """
        n_steps = max(1, int(self.rng.poisson(mutation_lambda)))

        moved = self.moves.propose_in_family(candidate, family_index, self.rng, n_steps = n_steps)

        return candidate if moved is None else moved

    def _perturb(self, candidate: np.ndarray, mutation_lambda: float) -> np.ndarray:
        """
        Random candidate around another one: max(1, Poisson(lambda)) moves in random families.
        It may not be feasible.

        Parameters
        ----------
        candidate: np.ndarray
            The start candidate.
        mutation_lambda: float
            The lambda of the Poisson that rules the number of moves and the size of the numeric ones.

        Returns
        -------
        np.ndarray
            The new candidate.
        """
        n_moves = max(1, int(self.rng.poisson(mutation_lambda)))

        for _ in range(n_moves):
            family_index = int(self.rng.choice(self.moves.n_families, p = self.moves.family_probabilities))

            candidate = self._mutate_family(candidate, family_index, mutation_lambda)

        return candidate.copy()

    def _mutate(self, candidate: np.ndarray) -> np.ndarray:
        """
        Applies mutation independently to each family, with probability `mutation_probability`.

        Parameters
        ----------
        candidate: np.ndarray
            The offspring to mutate.

        Returns
        -------
        np.ndarray
            The mutated offspring.
        """
        mutated = candidate.copy()

        for family_index in np.flatnonzero(self.rng.random(self.moves.n_families) < self.mutation_probability):
            mutated = self._mutate_family(mutated, int(family_index), self.mutation_lambda)

        return mutated

    def _select_parent(self) -> np.void:
        """
        Selects one parent using tournament selection.
        The population is sorted from best to worst, so the winner is the lowest index of the tournament.

        Returns
        -------
        np.void
            The selected parent.
        """
        indices = self.rng.choice(self.population_size, size = self.tournament_size, replace = False)

        return self.current_population[int(indices.min())]

    def _generate_offspring(self) -> np.ndarray:
        """
        Generates one offspring using selection, crossover and mutation.
        If it is a copy of one of its parents, one more move is applied.

        Returns
        -------
        np.ndarray
            The offspring, may not be feasible.
        """
        parent_a = self._select_parent()["candidate"]
        parent_b = self._select_parent()["candidate"]

        offspring = self.moves.crossover(parent_a, parent_b, self.rng)
        offspring = self._mutate(offspring)

        if np.array_equal(offspring, parent_a) or np.array_equal(offspring, parent_b):
            moved = self.moves.neighbour(offspring, self.rng)

            if moved is not None:
                offspring = moved

        return offspring

    # ------------------------------------------------------------------
    # Immigrants
    # ------------------------------------------------------------------

    def _diversity(self, candidate: np.ndarray) -> float:
        """
        Average distance from a candidate to the current population.

        Parameters
        ----------
        candidate: np.ndarray
            The candidate.

        Returns
        -------
        float
            Its diversity.
        """
        return float(np.mean([self.moves.distance(candidate, individual) for individual in self.current_population["candidate"]]))

    def _generate_immigrant(self, known: set[bytes]) -> tuple[np.ndarray, float, float]:
        """ 
        Generates an immigrant based on the initial candidate, but mutated.

        It looks for `n_immigrant_candidates` candidates that are feasible by definition and new (it does not
        call the predictor), and only predicts the most diverse one. If it finds none, it returns the best candidate.

        Parameters
        ----------
        known: set[bytes]
            The candidates already evaluated (as bytes). The immigrant is added.

        Returns
        -------
        tuple[np.ndarray, float, float]
            The immigrant, its relaxation cost and predicted price
        """ 
        valid_immigrants = []
        keys = set()

        for attempt in range(self._MAX_CANDIDATE_ATTEMPTS):

            mutation_lambda = min(self.mutation_lambda + attempt * self.immigrant_lambda_increase, self.immigrant_lambda_max)

            candidate = self._perturb(self.initial_candidate, mutation_lambda)

            if not self._check_definition(candidate):
                continue

            key = candidate.tobytes()

            if key in known or key in keys:
                continue

            keys.add(key)
            valid_immigrants.append(candidate)

            if len(valid_immigrants) >= self.n_immigrant_candidates:
                break

        if not valid_immigrants:
            return self.best_candidate.copy(), self.best_relaxation_cost, self.best_prediction

        immigrant = max(valid_immigrants, key = self._diversity)

        prediction = self._predict(immigrant)
        cost = self._relaxation_cost(immigrant)

        known.add(immigrant.tobytes())
        self._offer(immigrant, cost, prediction)

        return immigrant, cost, prediction

    # ------------------------------------------------------------------
    # Generations
    # ------------------------------------------------------------------

    def _initialize_population(self) -> None:
        """ 
        Initializes the population, constructing generation 0.
        It has the initial candidate and candidates generated around it.
        """ 
        self.initial_candidate = self.best_candidate.copy()

        self.current_population[0] = (self.initial_candidate, self.best_relaxation_cost, self.best_prediction)

        known = {self.initial_candidate.tobytes()}

        for idx in range(1, self.population_size):

            for _ in range(self._MAX_CANDIDATE_ATTEMPTS):

                candidate = self._perturb(self.initial_candidate, self.mutation_lambda)

                result = self._evaluate_new(candidate, known)

                if result is not None:
                    self.current_population[idx] = (candidate, result[0], result[1])
                    break

            else:
                immigrant, cost, prediction = self._generate_immigrant(known)

                self.current_population[idx] = (immigrant, cost, prediction)

        self.current_population = self._sorted(self.current_population)

    def _build_next_gen(self) -> None:
        """ 
        Builds the next generation: the elite of the current one and new offspring.
        """ 
        self.next_population[:self.elite_size] = self.current_population[:self.elite_size]

        known = {candidate.tobytes() for candidate in self.current_population["candidate"]}

        next_idx = self.elite_size

        while next_idx < self.population_size:

            for _ in range(self.max_offspring_attempts):

                offspring = self._generate_offspring()

                result = self._evaluate_new(offspring, known)

                if result is not None:
                    self.next_population[next_idx] = (offspring, result[0], result[1])
                    break

            else:
                immigrant, cost, prediction = self._generate_immigrant(known)

                self.next_population[next_idx] = (immigrant, cost, prediction)

            next_idx += 1

    def _optimize(self) -> None:
        """ 
        Implements the optimization process for the Genetic Algorithm.
        It stops by a limit (generations, evaluations, time), or by patience.
        """ 
        if self.moves.n_families == 0:
            raise OptimizationLimitReached("no_available_moves")

        self._initialize_population()

        while True:

            self._raise_if_should_stop()

            self._improved = False

            self._build_next_gen()

            self.current_population = self._sorted(self.next_population)

            self.generation_number += 1
            self.n_iterations += 1

            if self._improved:
                self.generations_without_improvement = 0
            else:
                self.generations_without_improvement += 1