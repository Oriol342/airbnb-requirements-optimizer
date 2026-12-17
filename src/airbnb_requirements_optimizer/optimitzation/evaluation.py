"""
Metrics of an optimizer over a set of runs (one row per run).

There is no exhaustive enumeration of the search space, so two columns come from all the runs on the same request
(see `optimizer_problems.add_reference`):
    * solvable:   1 if ANY run found a candidate inside the budget (0 does not prove that none exists).
    * best_known: lowest cost found by any run (a reference, not a proven optimum).

Costs are divided by `max_cost` (cost of relaxing everything allowed in that request), so requests with many or few
relaxable features weigh the same.

Columns used: success, cost, max_cost, violation, solvable, best_known, first_hit, query_limit, n_evaluations.
"""
import numpy as np
import pandas as pd


def _normalized_cost(r: pd.DataFrame) -> pd.Series:
    return r.cost / r.max_cost.where(r.max_cost > 0)


def penalized_loss(r: pd.DataFrame) -> float:
    """
    Main criterion (lower is better). A success costs its normalized cost, in [0, 1]. A failure costs
    1 + its relative budget violation (capped at 1), so it is always worse than any success and a closer miss is
    better: the same order as the common criterion of base.py.
    """
    success = r.success == 1
    loss = np.where(success, _normalized_cost(r), 1.0 + np.minimum(r.violation.fillna(1.0), 1.0))
    return float(np.nanmean(loss)) if len(r) else np.nan


def success_rate(r: pd.DataFrame) -> float:
    """ Fraction of runs that return a profile inside the budget (higher is better). """
    return float(r.success.mean())


def solve_rate(r: pd.DataFrame) -> float:
    """ Success among the requests that some run solved (higher is better). """
    return float(r.loc[r.solvable == 1, "success"].mean())


def cost_gap(r: pd.DataFrame) -> float:
    """ Mean normalized excess over the best known cost, among successful runs (lower is better). """
    ok = r[r.success == 1]
    return float(((ok.cost - ok.best_known) / ok.max_cost.where(ok.max_cost > 0)).mean())


def best_known_rate(r: pd.DataFrame) -> float:
    """ Fraction of runs on solvable requests that reach the best known cost (higher is better). """
    solvable = r[r.solvable == 1]
    return float((np.isclose(solvable.cost, solvable.best_known) & (solvable.success == 1)).mean())


def feasible_cost(r: pd.DataFrame) -> float:
    """
    Mean normalized cost among successes only (lower is better). Careful: every optimizer averages over a different
    set of successes, so it is descriptive, not a fair comparison (use loss or cost_gap).
    """
    return float(_normalized_cost(r[r.success == 1]).mean())


def anytime_auc(r: pd.DataFrame) -> float:
    """
    Mean discrete area under "success vs query allowance" (queries 1..B). A first hit at query h contributes
    (B - h + 1) / B, no hit contributes 0 (higher is better). It rewards finding a solution early.
    """
    return float(((r.query_limit - r.first_hit + 1) / r.query_limit).fillna(0).mean())


def prevalence(r: pd.DataFrame) -> float:
    """ Fraction of runs on requests that some run solved: how hard the problems are (not a quality of the optimizer). """
    return float(r.solvable.mean())


def evaluations(r: pd.DataFrame) -> float:
    """ Mean number of price queries charged to the optimizer, including the initial profile. """
    return float(r.n_evaluations.mean())


METRICS = dict(loss=penalized_loss, success=success_rate, solve_rate=solve_rate, cost_gap=cost_gap,  # noqa: C408
               best_known_rate=best_known_rate, feasible_cost=feasible_cost, anytime_auc=anytime_auc,
               prevalence=prevalence, evaluations=evaluations)

# True when a higher value is better.
HIGHER_IS_BETTER = dict(loss=False, success=True, solve_rate=True, cost_gap=False, best_known_rate=True,  # noqa: C408
                        feasible_cost=False, anytime_auc=True, prevalence=True, evaluations=False)


def evaluate_optimizer(runs: pd.DataFrame) -> dict:
    """ All the metrics of a set of runs (with `solvable` and `best_known` already added). """
    with np.errstate(invalid="ignore", divide="ignore"):
        return {name: fn(runs) for name, fn in METRICS.items()}