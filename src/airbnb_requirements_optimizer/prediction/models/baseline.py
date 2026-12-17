import numpy as np

from ..base import Predictor


class MeanPredictor(Predictor):
    """
    Simple predictor that predicts the average of the training data.
    Serves as a quality baseline.
    """
    def _fit(self, X, y):
        self.mean = float(y.mean())

    def _predict(self, X):
        return np.full(len(X), self.mean) 

class MedianPredictor(Predictor):
    def _fit(self, X, y):
        self.median = float(np.median(y))

    def _predict(self, X):
        return np.full(len(X), self.median)