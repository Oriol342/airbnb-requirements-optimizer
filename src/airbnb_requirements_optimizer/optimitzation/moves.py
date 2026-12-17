from typing import NamedTuple

import numpy as np

from .problem_definition import Request, Spec

# Consecutive samples of a family without a valid move before giving up.
_MAX_RESAMPLES = 50

# Tolerance used to count the numeric steps that fit up to a limit.
_STEP_TOLERANCE = 1e-9


class _NumericFamily(NamedTuple):
    """ A numeric feature: it moves in steps inside [x0, bound] (the bound is the limit of the rule). """
    index: int
    initial_value: float
    sign: int
    step: float
    max_steps: int
    bound: float


class _ChoiceFamily(NamedTuple):
    """ A choice group: it jumps to another category. """
    indices: np.ndarray
    proposal_probabilities: np.ndarray | None   # (n, n), row = current position. None = uniform.


class _RemoveFamily(NamedTuple):
    """ A remove group: the columns active in x0 can be removed and restored. """
    indices: np.ndarray     # Only the columns that are active in x0.
    min_active: int


class _IndependentFamily(NamedTuple):
    """ An independent feature: it is flipped. """
    index: int


class MoveSet:
    """
    The moves that connect the candidates of the problem. Shared by all the optimizers.

    It only depends on the spec and the request (not on the optimizer state), and it never
    owns a random generator: every method that is random receives the `rng` of the optimizer,
    so the reproducibility rules of the optimizer are kept.

    A move changes one family of the problem:
    - numeric feature: it goes some steps towards the limit or back towards x0 (always inside [x0, limit]).
    - choice group: it jumps to another category (the neighbourhood group prefers close categories).
    - remove group: it removes an active column or restores a removed one (only the ones active in x0).
    - independent feature: it is flipped.

    All the moves are reversible. A numeric value is always computed as x0 + sign * k * step,
    with k an integer, so there is no accumulated floating point error.

    The moves keep the structure of each group, but not the numeric relations of the spec,
    so a neighbour is not guaranteed to be feasible by definition. The caller evaluates it.

    The families are chosen with these probabilities: numeric, choice and independent families
    weigh 1 and a remove family weighs sqrt(number of columns). Choosing the family first and
    the column afterwards avoids that the big groups (amenities) take almost all the moves.
    """

    def __init__(self, spec: Spec, request: Request, neighbourhood_scale: float = 0.2) -> None:
        """
        Parameters
        ----------
        spec: Spec
            The problem specification.
        request: Request
            The initial user request.
        neighbourhood_scale: float
            How local the neighbourhood jumps are. The probability of jumping to a neighbourhood decreases
            as exp(-cost / neighbourhood_scale), with the cost of the normalized cost matrix.
        """
        if isinstance(neighbourhood_scale, (bool, np.bool_)) or not isinstance(neighbourhood_scale, (int, float, np.integer, np.floating)) or not np.isfinite(neighbourhood_scale) or neighbourhood_scale <= 0:
            raise ValueError("neighbourhood_scale must be a finite positive number.")

        self.spec = spec
        self.request = request
        self.neighbourhood_scale = float(neighbourhood_scale)

        self.families, self.family_probabilities = self._build_families()

        # Columns that each family controls (for the crossover).
        self._family_columns = [self._columns_of(family) for family in self.families]

    @property
    def n_families(self) -> int:
        """ Number of families that can move. """
        return len(self.families)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _column_index(self, column: str) -> int:
        return self.spec.col_index[column]

    @staticmethod
    def _columns_of(family) -> np.ndarray:
        """ Indices of the columns that a family controls. """
        if isinstance(family, (_NumericFamily, _IndependentFamily)):
            return np.array([family.index], dtype=int)

        return family.indices

    def _build_families(self) -> tuple[list, np.ndarray]:
        """
        Builds the move families and the probability of choosing each one.

        Returns
        -------
        tuple[list, np.ndarray]
            The families and their probabilities.
        """
        x0 = self.request.x0

        families = []
        weights = []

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

            if max_steps <= 0:
                continue

            families.append(_NumericFamily(
                index = idx,
                initial_value = initial_value,
                sign = 1 if rule.direction == "up" else -1,
                step = float(rule.step),
                max_steps = max_steps,
                bound = float(bound),
            ))
            weights.append(1.0)

        for group_name, rule in self.spec.binary_groups.items():
            indices = np.array([self._column_index(c) for c in rule.columns], dtype=int)

            if rule.mode == "choice":
                if len(indices) < 2:
                    continue

                families.append(_ChoiceFamily(
                    indices = indices,
                    proposal_probabilities = self._choice_probabilities(group_name, rule),
                ))
                weights.append(1.0)

            elif rule.mode == "remove":
                active = indices[x0[indices] == 1]

                # Nothing can be removed.
                if active.size <= rule.min_active:
                    continue

                families.append(_RemoveFamily(indices = active, min_active = int(rule.min_active)))
                weights.append(float(np.sqrt(active.size)))

            elif rule.mode == "independent":
                families.append(_IndependentFamily(index = int(indices[0])))
                weights.append(1.0)

        probabilities = np.asarray(weights, dtype=float)

        if probabilities.size > 0:
            probabilities = probabilities / probabilities.sum()

        return families, probabilities

    def _choice_probabilities(self, group_name: str, rule) -> np.ndarray | None:
        """
        Probability of jumping from each category of a choice group to every other one.

        For the neighbourhood group the probability decreases with the cost of the
        cost matrix, so close neighbourhoods are proposed more often. The rest of the
        groups are uniform (None).

        Parameters
        ----------
        group_name: str
            Name of the group.
        rule: BinaryRule
            Its rule.

        Returns
        -------
        np.ndarray | None
            Matrix (n, n) whose rows sum 1 and whose diagonal is 0, or None if uniform.
        """
        if group_name != "neighbourhood":
            return None

        # The group columns and the matrix columns are the same set, maybe in another order.
        positions = [self.spec.neighbourhood_columns.index(c) for c in rule.columns]

        costs = np.asarray(self.spec.neighbourhood_cost_matrix, dtype=float)[np.ix_(positions, positions)].copy()
        np.fill_diagonal(costs, np.inf)

        # Subtracting the row minimum keeps the closest category at 1 and avoids underflows.
        weights = np.exp(-(costs - costs.min(axis=1, keepdims=True)) / self.neighbourhood_scale)

        return weights / weights.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------
    # Moves
    # ------------------------------------------------------------------

    def neighbour(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
        """
        Generates a neighbour of X by applying one move in a random family.

        Parameters
        ----------
        X: np.ndarray
            The current candidate.
        rng: np.random.Generator
            The random generator of the optimizer.

        Returns
        -------
        np.ndarray | None
            A new array, or None if there is no move at all (no families, or no family can move from X).
        """
        if not self.families:
            return None

        for _ in range(_MAX_RESAMPLES):
            family_index = int(rng.choice(len(self.families), p=self.family_probabilities))

            candidate = self.propose_in_family(X, family_index, rng)

            if candidate is not None:
                return candidate

        return None

    def propose_in_family(self, X: np.ndarray, family_index: int, rng: np.random.Generator, n_steps: int = 1) -> np.ndarray | None:
        """
        Applies one move of a given family (for the operators that choose the family themselves, like a mutation).

        Parameters
        ----------
        X: np.ndarray
            The current candidate. It is not modified.
        family_index: int
            Index of the family, in [0, n_families).
        rng: np.random.Generator
            The random generator of the optimizer.
        n_steps: int
            Only for numeric families, the size of the move in steps (it is clipped to [x0, limit]).

        Returns
        -------
        np.ndarray | None
            A new array, or None if this family has no valid move from X.
        """
        family = self.families[family_index]
        candidate = X.copy()

        if isinstance(family, _NumericFamily):
            return self._move_numeric(candidate, family, rng, n_steps)

        if isinstance(family, _ChoiceFamily):
            return self._move_choice(candidate, family, rng)

        if isinstance(family, _RemoveFamily):
            return self._move_remove(candidate, family, rng)

        candidate[family.index] = 1 - candidate[family.index]

        return candidate

    def apply_moves(self, X: np.ndarray, rng: np.random.Generator, n_moves: int) -> np.ndarray:
        """
        Applies several successive moves (a random walk from X).

        Useful to build random candidates around a start point (initial populations, immigrants,
        random samples for an acquisition function...).

        Parameters
        ----------
        X: np.ndarray
            The start candidate. It is not modified.
        rng: np.random.Generator
            The random generator of the optimizer.
        n_moves: int
            Number of moves. It stops earlier if there is no move available.

        Returns
        -------
        np.ndarray
            A new array.
        """
        current = X.copy()

        for _ in range(n_moves):
            candidate = self.neighbour(current, rng)

            if candidate is None:
                break

            current = candidate

        return current

    def crossover(self, X_a: np.ndarray, X_b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Uniform crossover by families: each family is copied whole from X_b with probability 0.5,
        and from X_a otherwise.

        Copying a whole family keeps the structure of the groups (exactly one active category in a choice
        group, `min_active` in a remove group, the step lattice of a numeric feature), so the child is
        only infeasible if a numeric relation of the spec is violated.

        Parameters
        ----------
        X_a: np.ndarray
            One parent.
        X_b: np.ndarray
            The other parent.
        rng: np.random.Generator
            The random generator of the optimizer.

        Returns
        -------
        np.ndarray
            A new array.
        """
        child = X_a.copy()

        take_from_b = rng.random(len(self.families)) < 0.5

        for columns, take in zip(self._family_columns, take_from_b):
            if take:
                child[columns] = X_b[columns]

        return child

    def _move_numeric(self, candidate: np.ndarray, family: _NumericFamily, rng: np.random.Generator, n_steps: int) -> np.ndarray:
        """ Moves a numeric feature n_steps towards its limit or back towards x0. """
        current_steps = int(round((candidate[family.index] - family.initial_value) / (family.sign * family.step)))  # noqa: RUF046
        current_steps = min(max(current_steps, 0), family.max_steps)

        if current_steps == 0:
            direction = 1

        elif current_steps == family.max_steps:
            direction = -1

        else:
            direction = 1 if rng.random() < 0.5 else -1

        new_steps = min(max(current_steps + direction * int(n_steps), 0), family.max_steps)

        # The value is always computed from x0 with an integer number of steps (no accumulated error).
        value = family.initial_value + family.sign * new_steps * family.step

        # The last step must land exactly on the limit.
        if new_steps == family.max_steps and np.isclose(value, family.bound):
            value = family.bound

        candidate[family.index] = value

        return candidate

    def _move_choice(self, candidate: np.ndarray, family: _ChoiceFamily, rng: np.random.Generator) -> np.ndarray:
        """ Changes the active category of a choice group. """
        active = np.flatnonzero(candidate[family.indices])

        # A choice group must have exactly one active category.
        if active.size != 1:
            raise RuntimeError("Invalid state for a choice group.")

        current = int(active[0])
        n_categories = len(family.indices)

        if family.proposal_probabilities is None:
            new = int(rng.integers(n_categories - 1))

            if new >= current:
                new += 1

        else:
            new = int(rng.choice(n_categories, p=family.proposal_probabilities[current]))

        candidate[family.indices] = 0
        candidate[family.indices[new]] = 1

        return candidate

    def _move_remove(self, candidate: np.ndarray, family: _RemoveFamily, rng: np.random.Generator) -> np.ndarray | None:
        """ Removes an active column or restores a removed one (only the ones active in x0). """
        state = candidate[family.indices]

        restorable = family.indices[state == 0]

        # Removing is only possible while the minimum is not reached.
        if int(state.sum()) > family.min_active:
            options = np.concatenate((family.indices[state == 1], restorable))
        else:
            options = restorable

        if options.size == 0:
            return None

        column = options[int(rng.integers(options.size))]
        candidate[column] = 1 - candidate[column]

        return candidate

    # ------------------------------------------------------------------
    # Other tools
    # ------------------------------------------------------------------

    def distance(self, X_a: np.ndarray, X_b: np.ndarray) -> float:
        """
        Normalized distance between two candidates, in [0, 1].

        It is the mean over the families of the distance in each family:
        numeric = difference / the full range [x0, limit], choice and independent = 0 or 1,
        remove = fraction of columns that differ. Every family weighs the same,
        so the big groups (amenities) do not dominate.

        Parameters
        ----------
        X_a: np.ndarray
            One candidate.
        X_b: np.ndarray
            The other candidate.

        Returns
        -------
        float
            Their distance.
        """
        if not self.families:
            return 0.0

        distances = []

        for family in self.families:

            if isinstance(family, _NumericFamily):
                distances.append(abs(X_a[family.index] - X_b[family.index]) / (family.step * family.max_steps))

            elif isinstance(family, _ChoiceFamily):
                distances.append(float(np.argmax(X_a[family.indices]) != np.argmax(X_b[family.indices])))

            elif isinstance(family, _RemoveFamily):
                distances.append(float(np.mean(X_a[family.indices] != X_b[family.indices])))

            else:
                distances.append(float(X_a[family.index] != X_b[family.index]))

        return float(np.mean(distances))

    def max_relaxation_cost(self) -> float:
        """
        Upper bound of the relaxation cost: the cost of relaxing everything as much as allowed.
        Useful to give a scale to the cost (for example to weigh the budget violation).

        Returns
        -------
        float
            The cost.
        """
        x0 = self.request.x0
        weights = self.request.weights

        total = 0.0

        # A numeric feature relaxed to its limit costs exactly its weight (rho + (1 - rho) * 1).
        for name, rule in self.spec.numeric_rules.items():
            if x0[self._column_index(name)] != rule.limit:
                total += weights[name]

        for rule in self.spec.binary_groups.values():
            active = [c for c in rule.columns if x0[self._column_index(c)] == 1]

            if rule.mode == "choice":
                if len(active) == 1:
                    if rule.name == "neighbourhood":
                        row = self.spec.neighbourhood_columns.index(active[0])
                        total += weights[active[0]] * float(np.max(self.spec.neighbourhood_cost_matrix[row]))
                    else:
                        total += weights[active[0]]

            elif rule.mode == "remove":
                removable = max(len(active) - rule.min_active, 0)
                total += sum(sorted((weights[c] for c in active), reverse=True)[:removable])

            elif rule.mode == "independent":
                total += weights[rule.columns[0]]

        return float(total)