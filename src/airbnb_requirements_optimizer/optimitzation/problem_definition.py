from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from ..helpers import _as_number

OPS = (">=", "<=", ">", "<", "==")

@dataclass(frozen=True)
class NumericRule:
    """Defines the allowed relaxation of a numeric feature."""

    step: float
    direction: Literal["down", "up"]
    limit: float

    def __post_init__(self):
        for name, value in (("step", self.step), ("limit", self.limit)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"{name} must be numeric (received {value!r})")

            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite (received {value!r})")

        if self.step <= 0:
            raise ValueError(f"step must be > 0 (received {self.step!r})")

        if self.direction not in ("down", "up"):
            raise ValueError(f"direction must be 'down' or 'up' (received {self.direction!r})")

        object.__setattr__(self, "step", float(self.step))
        object.__setattr__(self, "limit", float(self.limit))

    @property
    def sign(self) -> int:
        return -1 if self.direction == "down" else 1

@dataclass(frozen=True)
class BinaryRule:
    """Defines the constraints of a binary feature group."""

    name: str
    columns: tuple[str]
    mode: Literal["choice", "remove", "independent"]
    min_active: int | None = None
    max_active: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Group name must be a non-empty string")

        if isinstance(self.columns, str):
            raise TypeError("columns must be a sequence of names, not a string")

        columns = tuple(self.columns)
        object.__setattr__(self, "columns", columns)

        if not columns:
            raise ValueError(f"Group {self.name!r} must contain columns")

        if not all(isinstance(c, str) and c.strip() for c in columns):
            raise ValueError("Column names must be non-empty strings")

        if len(set(columns)) != len(columns):
            raise ValueError(f"Group {self.name!r} contains duplicate columns")

        if self.mode not in ("choice", "remove", "independent"):
            raise ValueError(f"Unknown group mode: {self.mode!r}")

        if self.mode == "choice":
            if len(columns) < 2:
                raise ValueError("A choice group needs at least two columns")

            if self.min_active not in (None, 1) or self.max_active not in (None, 1):
                raise ValueError("A choice group must have min_active=max_active=1")

            object.__setattr__(self, "min_active", 1)
            object.__setattr__(self, "max_active", 1)
            return

        elif self.mode == "remove":
            min_active = 0 if self.min_active is None else self.min_active
            max_active = self.max_active

            for name, value in (("min_active", min_active), ("max_active", max_active)):
                if (value is not None) and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))):
                    raise TypeError(f"{name} must be an integer or None")

            if (min_active < 0) or (min_active > len(columns)):
                raise ValueError("min_active is outside the valid range")

            if (max_active is not None) and (max_active < min_active or max_active > len(columns)):
                raise ValueError("max_active is outside the valid range")

            object.__setattr__(self, "min_active", int(min_active))

        elif self.mode == "independent":

            if len(columns) != 1:
                raise ValueError("An 'independent' BinaryRule must contain exactly one column.")

            object.__setattr__(self, "min_active", 0)
            object.__setattr__(self, "max_active", 1)


@dataclass(frozen=True, eq=False)
class Spec:
    feature_columns: tuple[str, ...]        # Name of all feature columns.
    numeric_rules: dict[str, NumericRule]   # Numeric variables relaxation info
    binary_groups: dict[str, BinaryRule]    # Binary variables restrictions

    neighbourhood_columns: tuple[str, ...]
    neighbourhood_cost_matrix: np.ndarray
    numeric_ranges: dict[str, list]
    numeric_relations: tuple[tuple, ...] = ()  # Relations between numeric variables, must have format (lhs, op, rhs).
    
    rho: float = 0.5

    def __post_init__(self):
        """
        Strong validation of the specification. Everything that depends only on the spec is checked here,
        so the rest of the code (variables, objective, constraints) can assume it holds.
        """
        # feature_columns
        if isinstance(self.feature_columns, str):
            raise TypeError("'feature_columns' must be a sequence of column names, not a string.")

        try:
            feature_columns = tuple(self.feature_columns)
        except TypeError as exc:
            raise TypeError("'feature_columns' must be an iterable of column names.") from exc

        if not feature_columns:
            raise ValueError("'feature_columns' cannot be empty.")

        if not all(isinstance(col, str) and col and col == col.strip() for col in feature_columns):
            raise ValueError("All feature column names must be non-empty strings without leading or trailing whitespace.")

        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError("'feature_columns' contains duplicate names.")

        object.__setattr__(self, "feature_columns", feature_columns)
        object.__setattr__(self, "col_index", MappingProxyType({name: index for index, name in enumerate(feature_columns)}),)

        # numeric_rules
        if not isinstance(self.numeric_rules, Mapping):
            raise TypeError("'numeric_rules' must be a mapping.")

        numeric_rules = dict(self.numeric_rules)

        for col, rule in numeric_rules.items():
            if not isinstance(col, str) or not col or col != col.strip():
                raise ValueError("All numeric_rules keys must be non-empty strings without leading or trailing whitespace.")

            if not isinstance(rule, NumericRule):
                raise TypeError(f"Rule for numeric column '{col}' must be a NumericRule.")

        # binary_groups
        if not isinstance(self.binary_groups, Mapping):
            raise TypeError("'binary_groups' must be a mapping.")

        binary_groups = dict(self.binary_groups)

        for name, rule in binary_groups.items():
            if not isinstance(name, str) or not name or name != name.strip():
                raise ValueError("All binary_groups keys must be non-empty strings without leading or trailing whitespace.")

            if not isinstance(rule, BinaryRule):
                raise TypeError(f"Binary group '{name}' must be a BinaryRule.")

            if name != rule.name:
                raise ValueError(f"Binary group key '{name}' does not match its rule name '{rule.name}'.")

        # Coverage and overlap validation
        feature_set = set(feature_columns)
        numeric_set = set(numeric_rules)

        binary_columns = [
            col
            for rule in binary_groups.values()
            for col in rule.columns
        ]
        binary_set = set(binary_columns)

        if len(binary_columns) != len(binary_set):
            raise ValueError("A binary column cannot belong to more than one BinaryRule.")

        overlap = numeric_set & binary_set
        if overlap:
            raise ValueError(f"Columns cannot be both numeric and binary: {sorted(overlap)}.")

        unknown_numeric = numeric_set - feature_set
        if unknown_numeric:
            raise ValueError(f"Numeric rules reference unknown feature columns: {sorted(unknown_numeric)}.")

        unknown_binary = binary_set - feature_set
        if unknown_binary:
            raise ValueError(f"Binary rules reference unknown feature columns: {sorted(unknown_binary)}.")

        covered = numeric_set | binary_set
        missing = feature_set - covered

        if missing:
            raise ValueError(f"Feature columns without a rule: {sorted(missing)}.")

        object.__setattr__(self, "numeric_rules", MappingProxyType(numeric_rules))
        object.__setattr__(self, "binary_groups", MappingProxyType(binary_groups))

        # numeric_ranges
        if not isinstance(self.numeric_ranges, Mapping):
            raise TypeError("'numeric_ranges' must be a mapping.")

        numeric_ranges = dict(self.numeric_ranges)

        if set(numeric_ranges) != set(numeric_rules):
            missing = set(numeric_rules) - set(numeric_ranges)
            extra = set(numeric_ranges) - set(numeric_rules)

            raise ValueError(f"'numeric_ranges' must contain exactly the numeric feature columns. Missing: {sorted(missing)}. Extra: {sorted(extra)}.")

        validated_ranges = {}

        for col, bounds in numeric_ranges.items():
            if isinstance(bounds, (str, bytes)):
                raise TypeError(f"Range for '{col}' must be a sequence of two numeric bounds.")

            try:
                bounds = tuple(bounds)
            except TypeError as exc:
                raise TypeError(f"Range for '{col}' must be a sequence of two numeric bounds.") from exc

            if len(bounds) != 2:
                raise ValueError(f"Range for '{col}' must contain exactly (lower, upper).")

            lower, upper = bounds

            lower = _as_number(col, lower)

            if upper is not None:
                upper = _as_number(col, upper)

            if upper is not None and lower > upper:
                raise ValueError(f"Invalid range for '{col}': lower bound exceeds upper bound.")

            rule = numeric_rules[col]

            if rule.direction == "down" and rule.limit < lower:
                raise ValueError(f"Relaxation limit for '{col}' is below its admissible lower bound.")

            if rule.direction == "up" and upper is not None and rule.limit > upper:
                raise ValueError(f"Relaxation limit for '{col}' exceeds its admissible upper bound.")

            validated_ranges[col] = (lower, upper)

        object.__setattr__(self, "numeric_ranges", MappingProxyType(validated_ranges))

        relations = []

        for relation in self.numeric_relations:
            if isinstance(relation, (str, bytes)):
                raise TypeError("Each numeric relation must be a tuple (lhs, op, rhs).")

            try:
                lhs, op, rhs = relation
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric relation: {relation!r}. Expected (lhs, op, rhs).") from exc

            if not isinstance(lhs, str) or not isinstance(rhs, str):
                raise TypeError(f"Relation operands must be column names: {relation!r}.")

            if op not in OPS:
                raise ValueError(f"Unknown operator in numeric relation: {op!r}.")

            if lhs not in numeric_rules or rhs not in numeric_rules:
                raise KeyError(f"Relation {relation!r} must reference columns defined in numeric_rules.")

            relations.append((lhs, op, rhs))

        object.__setattr__(self, "numeric_relations", tuple(relations))


        # neighbourhood_columns
        if isinstance(self.neighbourhood_columns, str):
            raise TypeError("'neighbourhood_columns' must be a sequence.")

        try:
            neighbourhood_columns = tuple(self.neighbourhood_columns)
        except TypeError as exc:
            raise TypeError("'neighbourhood_columns' must be iterable.") from exc

        if not neighbourhood_columns:
            raise ValueError("'neighbourhood_columns' cannot be empty.")

        if not all(isinstance(col, str) and col and col == col.strip() for col in neighbourhood_columns):
            raise ValueError("Neighbourhood column names must be non-empty strings without leading or trailing whitespace.")

        if len(set(neighbourhood_columns)) != len(neighbourhood_columns):
            raise ValueError("'neighbourhood_columns' contains duplicates.")

        if "neighbourhood" not in binary_groups:
            raise ValueError("A BinaryRule named 'neighbourhood' must be defined.")

        neighbourhood_rule = binary_groups["neighbourhood"]

        if (neighbourhood_rule.mode != "choice" or set(neighbourhood_rule.columns) != set(neighbourhood_columns)):
            raise ValueError("'neighbourhood_columns' must match the columns of the 'neighbourhood' choice group.")

        object.__setattr__(self, "neighbourhood_columns", neighbourhood_columns)

        # neighbourhood_cost_matrix
        matrix = self.neighbourhood_cost_matrix

        if not isinstance(matrix, np.ndarray):
            raise TypeError("'neighbourhood_distance_matrix' must be a numpy array.")

        if matrix.ndim != 2:
            raise ValueError("Neighbourhood distance matrix must be two-dimensional.")

        n = len(neighbourhood_columns)

        if matrix.shape != (n, n):
            raise ValueError(f"Neighbourhood distance matrix must have shape {(n, n)}, but got {matrix.shape}.")

        if not np.issubdtype(matrix.dtype, np.number) or not np.isrealobj(matrix):
            raise TypeError("Neighbourhood distance matrix must contain real numbers.")

        matrix = np.array(matrix, dtype=float, copy=True)

        if not np.isfinite(matrix).all():
            raise ValueError("Neighbourhood distance matrix contains non-finite values.")

        if np.any(matrix < 0):
            raise ValueError("Neighbourhood costs cannot be negative.")

        tol = 1e-10

        if not np.allclose(np.diag(matrix), 0.0, atol=tol, rtol=0):
            raise ValueError("Neighbourhood cost matrix must have a zero diagonal.")

        if np.any(matrix > 1):
            raise ValueError("Neighbourhood costs must be normalized to [0, 1].")

        if not np.isclose(matrix.max(), 1.0, atol=tol, rtol=tol):
            raise ValueError("Neighbourhood cost matrix must be normalized so that its maximum value is 1.")

        matrix.setflags(write=False)

        object.__setattr__( self, "neighbourhood_cost_matrix", matrix)

        # rho
        if (isinstance(self.rho, (bool, np.bool_)) or not isinstance(self.rho, (int, float, np.integer, np.floating))):
            raise TypeError("'rho' must be a numeric value.")

        if not np.isfinite(self.rho) or not 0 <= self.rho <= 1:
            raise ValueError("'rho' must be finite and between 0 and 1.")

        object.__setattr__(self, "rho", float(self.rho))

@dataclass(frozen=True, eq=False)
class Request:
    x0: np.ndarray
    budget: float
    weights: Mapping[str, float]

    def __post_init__(self):
        """
        Semi-strong validation of the specification. Everything that depends only on the request is checked here, 
        except that the weigths match the problem specification, this is checked in the `make_request()` function, as it needs Spec.
        The rest of the code (variables, objective, constraints) can assume it holds.
        """
        # x0
        if not isinstance(self.x0, np.ndarray):
            raise TypeError("x0 must be a numpy.ndarray.")

        if self.x0.ndim != 1:
            raise ValueError("x0 must be a one-dimensional array.")

        if not np.issubdtype(self.x0.dtype, np.number) or not np.isrealobj(self.x0):
            raise TypeError("x0 must contain real numeric values.")

        x0 = np.array(self.x0, dtype=float, copy=True)

        if not np.isfinite(x0).all():
            raise ValueError("x0 must contain only finite values.")

        x0.setflags(write=False)
        object.__setattr__(self, "x0", x0)

        # budget
        if isinstance(self.budget, (bool, np.bool_)) or not isinstance(self.budget, (int, float, np.integer, np.floating)):
            raise TypeError("budget must be a numeric value.")

        budget = float(self.budget)

        if not np.isfinite(budget):
            raise ValueError("budget must be finite.")

        if budget <= 0:
            raise ValueError("budget must be strictly positive.")

        object.__setattr__(self, "budget", budget)

        # weights
        if not isinstance(self.weights, Mapping):
            raise TypeError("weights must be a mapping.")

        weights = {}

        for name, value in self.weights.items():
            if not isinstance(name, str):
                raise TypeError("Weight names must be strings.")

            if not name or name != name.strip():
                raise ValueError(f"Invalid weight name {name!r}: names must be non-empty and must not contain leading or trailing whitespace.")

            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"Weight for {name!r} must be numeric.")

            weight = float(value)

            if not np.isfinite(weight):
                raise ValueError(f"Weight for {name!r} must be finite.")

            if weight < 0:
                raise ValueError(f"Weight for {name!r} cannot be negative.")

            weights[name] = weight

        object.__setattr__(self, "weights", MappingProxyType(weights))

def make_request(spec: Spec, values: Mapping[str, object], budget: float, weights: Mapping[str, float] | None = None) -> Request:

    # validates values
    if not isinstance(values, Mapping):
        raise TypeError("values must be a mapping.")

    expected_columns = set(spec.feature_columns)
    provided_columns = set(values)

    missing = expected_columns - provided_columns
    unknown = provided_columns - expected_columns

    if missing:
        raise ValueError(f"Missing feature values: {sorted(missing)}.")

    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}.")

    # validates weigths
    if weights is None:
        weights = {}

    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping.")

    unknown_weights = set(weights) - expected_columns

    if unknown_weights:
        raise ValueError(f"Unknown features in weights: {sorted(unknown_weights)}.")

    # build x0
    x0 = np.empty(len(spec.feature_columns), dtype=float)

    for idx, name in enumerate(spec.feature_columns):
        value = values[name]

        if name in spec.numeric_rules:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"Numeric feature {name!r} must have a numeric value.")

            value = float(value)

            if not np.isfinite(value):
                raise ValueError(f"Numeric feature {name!r} must be finite.")

        else:
            if isinstance(value, (bool, np.bool_)) or (isinstance(value, (int, np.integer)) and value in (0, 1)):
                value = int(value)

            else:
                raise ValueError(f"Binary feature {name!r} must be 0 or 1.")

        x0[idx] = value

    # build final weigths
    final_weights = {}

    for name in spec.feature_columns:
        final_weights[name] = weights.get(name, 1.0)

    for group_name, rule in spec.binary_groups.items():
        if rule.mode != "choice":
            continue

        indices = [spec.col_index[col] for col in rule.columns]
        active_count = int(x0[indices].sum())

        if active_count > 1:
            raise ValueError(f"Choice group {group_name!r} can have at most ""one active feature in the request.")

        if active_count == 0:
            for col in rule.columns:
                final_weights[col] = 0.0

    # validates initial numeric values
    for name, rule in spec.numeric_rules.items():
        idx = spec.col_index[name]
        lower, upper = spec.numeric_ranges[name]
        value = x0[idx]

        if value < lower or (upper is not None and value > upper):
            raise ValueError(f"Initial value of {name!r} ({value}) is outside its admissible range [{lower}, {upper}].")

    # validates binary 'remove' groups, 'choice' groups do not need validation 
    for group_name, rule in spec.binary_groups.items():
        if rule.mode != "remove":
            continue

        indices = [spec.col_index[col] for col in rule.columns]
        active_count = int(x0[indices].sum())

        if active_count < rule.min_active:
            raise ValueError(f"Group {group_name!r} has fewer active features than min_active ({rule.min_active}).")

        if rule.max_active is not None and active_count > rule.max_active:
            raise ValueError(f"Group {group_name!r} has more active features than max_active ({rule.max_active}).")

    return Request(x0=x0, budget=budget, weights=final_weights)