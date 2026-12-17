import numpy as np

from ..base import Predictor


class Ridge(Predictor):
    """ 
    Linear regression with L2 penalization.
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()

        if alpha < 0:
            raise ValueError("The alpha value for Ridge Regression has to be positive on zero.")

        self.alpha = alpha

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:

        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0)

        self.sigma[self.sigma == 0] = 1.0

        Z = (X - self.mu) / self.sigma
        self.y_mean = y.mean()
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (y - self.y_mean))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu) / self.sigma) @ self.w + self.y_mean