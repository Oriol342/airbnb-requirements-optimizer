import numpy as np

from ..base import Predictor


class KNNPredictor(Predictor):
    def __init__(self, k=10, weights="uniform", chunk=512):
        super().__init__()

        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")

        self.k, self.weights, self.chunk = k, weights, chunk

    def _fit(self, X, y):
        self.numeric_variables = ~np.all(np.isin(X, (0, 1)), axis=0)

        self.mu = X[:, self.numeric_variables].mean(0)
        self.sd = X[:, self.numeric_variables].std(0) + 1e-12
        self.X, self.y = self._scale(X), y
        self.square_sum = (self.X ** 2).sum(1)

    def _scale(self, X):
        Z = X.copy()
        Z[:, self.numeric_variables] = (Z[:, self.numeric_variables] - self.mu) / self.sd
        return Z

    def _predict_uniform(self, indices: np.ndarray) -> np.ndarray:

        return self.y[indices].mean(axis=1)

    def _predict_weighted(self, indices: np.ndarray, distances: np.ndarray) -> np.ndarray:

        y_neighbors = self.y[indices]

        weights = 1.0 / np.maximum(distances, np.finfo(float).eps)

        predictions = ((y_neighbors * weights).sum(axis=1) / weights.sum(axis=1))

        return predictions

    def _predict(self, X: np.ndarray) -> np.ndarray:

        X_scaled = self._scale(X)
        predictions = np.empty(len(X_scaled))

        for start in range(0, len(X_scaled), self.chunk):

            query = X_scaled[start:start + self.chunk]

            query_sq = (query ** 2).sum(axis=1, keepdims=True)

            distances_sq = (query_sq + self.square_sum[None, :] - 2 * query @ self.X.T)
            distances_sq = np.maximum(distances_sq, 0)

            indices = np.argpartition(distances_sq, self.k - 1, axis=1)[:, :self.k]
            neighbors_distances = np.sqrt(np.take_along_axis(distances_sq, indices, axis=1))

            if self.weights == "uniform":
                batch_predictions = self._predict_uniform(indices)

            else:
                batch_predictions = self._predict_weighted(indices, neighbors_distances)

            predictions[start:start + self.chunk] = batch_predictions

        return predictions