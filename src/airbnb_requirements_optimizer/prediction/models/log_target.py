import numpy as np

from ..base import Predictor


class LogTarget(Predictor):
    """
    Wraps a predictor, training over log(y).
    """ 
    def __init__(self, model: Predictor):
        super().__init__()
        self.model = model

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if (y <= 0).any():
            raise ValueError("To wrap using log it's mandatory to have y > 0")

        log_y = np.log(y)

        self.model.fit(X, log_y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        log_pred = self.model.predict(X)
        return np.exp(log_pred)

    def __repr__(self) -> str:
        return f"LogTarget({self.model!r})"