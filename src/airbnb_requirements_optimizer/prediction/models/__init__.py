from .baseline import MeanPredictor, MedianPredictor
from .forest import RandomForestPredictor
from .grad_boost import GradientBoostingPredictor
from .knn import KNNPredictor
from .log_target import LogTarget
from .ridge import Ridge

PREDICTOR_REGISTRY = {
    "mean": MeanPredictor,
    "median": MedianPredictor,
    "ridge": Ridge,
    "ridge_log": lambda **p: LogTarget(Ridge(**p)),
    "random_forest": RandomForestPredictor,
    "rf_log": lambda **p: LogTarget(RandomForestPredictor(**p)),
    "gradient_boosting": GradientBoostingPredictor,
    "gb_log": lambda **p: LogTarget(GradientBoostingPredictor(**p)),
    "knn": KNNPredictor,
    "knn_log": lambda **p: LogTarget(KNNPredictor(**p))
}

__all__ = [
    'LogTarget',
    'MeanPredictor',
    'MedianPredictor',
    'Ridge'
]