from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class OptimizationResult:
    best_candidate: np.ndarray | None
    is_feasible: bool | None
    relaxation_cost: float | None
    prediction: float | None
    success: bool

    n_iterations: int
    n_evaluations: int
    n_candidates_generated: int
    n_candidates_feasible: int
    elapsed_time: float

    termination_reason: str

    def __post_init__(self):
        """
        Class validations
        """ 
        if self.best_candidate is None:
            if any(value is not None for value in (self.is_feasible, self.relaxation_cost, self.prediction)):
                raise ValueError("If best_candidate is None, is_feasible, relaxation_cost and prediction must also be None.")

        else:
            if not isinstance(self.is_feasible, bool):
                raise TypeError("is_feasible must be a bool.")

            if self.relaxation_cost is None:
                raise ValueError("relaxation_cost cannot be None when best_candidate is provided.")

            if self.prediction is None:
                raise ValueError("prediction cannot be None when best_candidate is provided.")

            if not isinstance(self.best_candidate, np.ndarray):
                raise TypeError("best_candidate must be a numpy.ndarray.")

            if self.best_candidate.ndim != 1:
                raise ValueError("best_candidate must be one-dimensional.")

            if not np.issubdtype(self.best_candidate.dtype, np.number) or not np.isrealobj(self.best_candidate):
                raise TypeError("best_candidate must contain real numeric values.")

            candidate = np.array(self.best_candidate, dtype=float, copy=True)

            if not np.isfinite(candidate).all():
                raise ValueError("best_candidate must contain finite values.")

            candidate.setflags(write=False)
            object.__setattr__(self, "best_candidate", candidate)

        for name in ("relaxation_cost", "prediction"):
            value = getattr(self, name)

            if value is None:
                continue

            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"{name} must be numeric.")

            value = float(value)

            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

            if name == "relaxation_cost" and value < 0:
                raise ValueError("relaxation_cost cannot be negative.")

            object.__setattr__(self, name, value)

        if not isinstance(self.success, bool):
            raise TypeError("success must be a bool.")

        for name in ("n_iterations", "n_evaluations", "n_candidates_generated", "n_candidates_feasible"):
            value = getattr(self, name)

            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer.")

            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if self.n_candidates_feasible > self.n_candidates_generated:
            raise ValueError("n_candidates_feasible cannot exceed n_candidates_generated.")

        if isinstance(self.elapsed_time, (bool, np.bool_)) or not isinstance(self.elapsed_time, (int, float, np.integer, np.floating)):
            raise TypeError("elapsed_time must be numeric.")

        elapsed_time = float(self.elapsed_time)

        if not np.isfinite(elapsed_time) or elapsed_time < 0:
            raise ValueError("elapsed_time must be finite and non-negative.")

        object.__setattr__(self, "elapsed_time", elapsed_time)

        if not isinstance(self.termination_reason, str) or not self.termination_reason:
            raise ValueError("termination_reason must be a non-empty string.")