import numpy as np

from .problem_definition import Request, Spec


def _candidate_violation(X: np.ndarray, spec: Spec, request: Request) -> bool:
    """ 
    Checks if there is a definition violation.
    It should not happen, as it would mean that the optimizator is not working with the specifications correctly.

    Parameters
    ----------
    X: np.ndarray
        The current state.
    spec: Spec
        The problem specification.
    request: Request
        The initial user request.

    Returns
    -------
    bool
        True if it violates the definition, False if it does not.
    """ 

    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a numpy.ndarray.")
    x0 = request.x0

    # Structural validation
    if X.ndim != 1 or X.shape != x0.shape:
        return True

    if not np.issubdtype(X.dtype, np.number):
        return True

    if np.iscomplexobj(X) or not np.isfinite(X).all():
        return True

    idx_dict = spec.col_index

    # Numeric variables
    for col, rule in spec.numeric_rules.items():
        idx = idx_dict[col]
        value = X[idx]
        initial_value = x0[idx]

        lower, upper = spec.numeric_ranges[col]

        # Admissible problem-domain range
        if value < lower:
            return True

        if upper is not None and value > upper:
            return True

        # Relaxation direction and limit
        if (rule.direction == "down") and (not rule.limit <= value <= initial_value):  # noqa: SIM114
            return True

        elif (rule.direction == "up") and (not initial_value <= value <= rule.limit):
            return True

        # Step lattice relative to the initial value
        steps = (value - initial_value) / rule.step

        if not np.isclose(steps, round(steps)):
            return True

    # Binary variables
    for rule in spec.binary_groups.values():
        group_idx = [idx_dict[col] for col in rule.columns]

        original_values = x0[group_idx]
        candidate_values = X[group_idx]

        # Binary domain
        if not np.isin(candidate_values, [0, 1]).all():
            return True

        active_count = int(np.sum(candidate_values))

        if rule.mode == "choice":
            if active_count != 1:
                return True

        elif rule.mode == "remove":
            if active_count < rule.min_active:
                return True

            if (rule.max_active is not None and active_count > rule.max_active):
                return True

            # Removed variables cannot be activated again
            if np.any(candidate_values > original_values):
                return True

        elif rule.mode == "independent":
            pass

    return False


def _relation_violation(X: np.ndarray, spec: Spec) -> bool:
    """
    Checks whether X violates any numerical relation defined in Spec.

    Parameters
    ----------
    X: np.ndarray
        The current state.
    spec: Spec
        The problem specification.

    Returns
    -------
    bool
        True if it violates the relations, False if it does not.
    """
    idx_dict = spec.col_index

    for lhs, op, rhs in spec.numeric_relations:
        lhs_value = X[idx_dict[lhs]]
        rhs_value = X[idx_dict[rhs]]

        if op == ">=" and not lhs_value >= rhs_value:  # noqa: SIM114
            return True

        elif op == "<=" and not lhs_value <= rhs_value: # noqa: SIM114
            return True

        elif op == ">" and not lhs_value > rhs_value: # noqa: SIM114
            return True

        elif op == "<" and not lhs_value < rhs_value: # noqa: SIM114
            return True

        elif op == "==" and not np.isclose(lhs_value, rhs_value):
            return True

    return False

def _budget_violation(request: Request, predicted_price: float) -> bool:
    """ 
    Checks if there is a budget violation.

    Parameters
    ----------
    request: Request
        The initial user request.
    predicted_price: float
        The predicted price by the predictors.

    Returns
    -------
    bool
        True if it violates the budget, False if it does not.

    """ 
    if isinstance(predicted_price, (bool, np.bool_)) or not isinstance(predicted_price, (int, float, np.integer, np.floating)):
        raise TypeError("predicted_price must be numeric.")

    if not np.isfinite(predicted_price):
        raise ValueError("predicted_price must be finite.")

    return predicted_price > request.budget

def is_feasible_by_definition(X: np.ndarray, spec: Spec, request: Request) -> bool:
    """ 
    Checks if the current state of the caracteristics is feasible according to the problem definition.

    Parameters
    ----------
    X: np.ndarray
        The current state.
    spec: Spec
        The problem specification.
    request: Request
        The initial user request.

    Returns
    -------
    bool
        True if its feasible, False if its not.
    """ 

    if _candidate_violation(X = X, spec = spec, request = request):
        return False

    if _relation_violation(X = X, spec = spec):  # noqa: SIM103
        return False 

    return True 

def is_feasible_by_budget(request: Request, predicted_price: float) -> bool:
    """ 
    Checks if the current state of the caracteristics fits the specified budget.

    Parameters
    ----------
    request: Request
        The initial user request.
    predicted_price: float
        The predicted price.

    Returns
    -------
    bool
        True if its feasible, False if its not.
    """ 
    return not _budget_violation(request = request, predicted_price = predicted_price)