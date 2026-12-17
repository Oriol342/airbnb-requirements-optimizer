import numpy as np

from .problem_definition import Request, Spec


def relaxation_cost(X: np.ndarray, spec: Spec, request: Request) -> float:
    """
    Computes the relaxation cost from the initial request to X.

    X must be a feasible candidate according to the problem definition.

    Parameters
    ----------
    X : np.ndarray
        Candidate whose relaxation cost is computed.
    spec : Spec
        Problem specification.
    request : Request
        Initial user request.

    Returns
    -------
    float
        Total relaxation cost.
    """

    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a numpy.ndarray.")

    x0 = request.x0

    if X.ndim != 1 or X.shape != x0.shape:
        raise ValueError("X and request.x0 must have the same one-dimensional shape.")

    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise TypeError("X must contain real numeric values.")

    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")

    cost = 0.0
    idx_dict = spec.col_index

    for name, rule in spec.numeric_rules.items():
        idx = idx_dict[name]

        initial_value = x0[idx]
        final_value = X[idx]

        if initial_value == final_value:
            continue

        denominator = abs(rule.limit - initial_value)

        if denominator == 0:
            raise ValueError(f"Cannot relax {name}: the initial value already coincides with its relaxation limit.")

        d = abs(final_value - initial_value) / denominator

        cost += request.weights[name] * (spec.rho + (1 - spec.rho) * d)

    for group_name, rule in spec.binary_groups.items():

        group_idx = np.fromiter((idx_dict[name] for name in rule.columns), dtype=int, count=len(rule.columns))

        original_values = x0[group_idx]
        final_values = X[group_idx]

        if rule.mode == "choice":

            original_idx = np.flatnonzero(original_values == 1)
            current_idx = np.flatnonzero(final_values == 1)

            if original_idx.size == 0:
                # No initial preference: selecting a category has no cost.
                continue

            if original_idx.size != 1 or current_idx.size != 1:
                raise ValueError(f"Invalid active category count in choice group {group_name}.")

            if original_idx[0] == current_idx[0]:
                continue

            original_name = rule.columns[original_idx[0]]

            if group_name == "neighbourhood":
                current_name = rule.columns[current_idx[0]]

                original_matrix_idx = spec.neighbourhood_columns.index(original_name)
                current_matrix_idx = spec.neighbourhood_columns.index(current_name)

                d = spec.neighbourhood_cost_matrix[
                    original_matrix_idx,
                    current_matrix_idx,
                ]

                cost += request.weights[original_name] * d

            else:
                cost += request.weights[original_name]

        elif rule.mode == "remove":

            if np.any((original_values == 0) & (final_values == 1)):
                raise ValueError(f"The remove group {group_name} contains added services.")

            for i, name in enumerate(rule.columns):
                if original_values[i] == 1 and final_values[i] == 0:
                    cost += request.weights[name]

        elif rule.mode == "independent":

            for i, name in enumerate(rule.columns):
                if original_values[i] != final_values[i]:
                    cost += request.weights[name]

    return float(cost)
