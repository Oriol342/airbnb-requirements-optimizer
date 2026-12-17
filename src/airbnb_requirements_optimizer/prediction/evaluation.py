import numpy as np
import pandas as pd

from .base import Predictor


def mae(y, p) -> float:
    """ 
    Computes the Mean Absolute Error.

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The MAE.
    """ 
    return float(np.mean(np.abs(y - p)))

def rmse(y, p) -> float:
    """ 
    Computes the Root Mean Squared Error.

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The RMSE.
    """    
    return float(np.sqrt(np.mean((y - p) ** 2)))

def median_ae(y, p) -> float:
    """ 
    Computes the Median Absolute Error.

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The Median AE.
    """  
    return float(np.median(np.abs(y - p)))

def mape(y, p) -> float: 
    """ 
    Computes the Mean Absolute Percentage Error.

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The MAPE.
    """   
    return float(np.mean(np.abs(y - p) / y))

def r2(y, p):
    """ 
    Computes the R²

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The R².
    """ 
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot)

def within_tolerance(y, p, tol=0.2):
    """
    Fraction of predictions with relative error smaller than a tolerance.
    
    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    tol: float, default = 0.2
        The tolerance

    Returns
    -------
    float
        The fraction of predictions within tolerance.
    """
    return float(np.mean(np.abs(y - p) / y <= tol))

def under_rate(y, p):
    """ 
    Proportion of the predictions under the true value

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The fraction of predictions under the true value.
    """
    return float(np.mean(p < y))

def median_log_residue(y, p):
    """ 
    The residue.

    Parameters
    ----------
    y: numpy.ndarray
        True values

    p: numpy.ndarray
        Predicted values 

    Returns
    -------
    float
        The median log residue.
    """
    return float(np.median(np.log(y) - np.log(p)))


METRICS = {
    "mae": mae, 
    "rmse": rmse, 
    "median_ae": median_ae,
    "mape": mape, 
    "r2": r2, 
    "within_20pct": within_tolerance,
    "under_rate": under_rate,
    "median_log_residue": median_log_residue
}

def evaluate_predictor(model: Predictor, X, y, metrics=METRICS) -> dict[str, float]:
    """ 
    Evaluates a prediction model with all the metrics given.

    Parameters
    ----------
    model: Predictor
        The predictor model.
    X: numpy.ndarray
       Features. 
    y: numpy.ndarray
        Target.
    metrics: dict, default = METRICS dict (declared in this file)
        Dictionary with the name of the metric and its function.

    Returns
    -------
    dict[str, float]
        Dictionary of the metric name and its value.
    """
    y = np.asarray(y, dtype=np.float64)
    pred = model.predict(X)
    return {name: fn(y, pred) for name, fn in metrics.items()}

def compare_predictors(models: dict[str, Predictor], X, y, sort_by="mae") -> pd.DataFrame:
    """ 
    Generates a pandas dataframe with a comparison of different prediction models.

    Parameters
    ----------
    models: dict[str, Predictor]
        Dictionary with the name of the models and the models.
    X: numpy.ndarray 
        Features.
    y: numpy.ndarray
        Target.
    sort_by: str, default = "mae" 
        Sort criterion for the dataframe.

    Returns
    -------
    pd.Dataframe
        A dataframe with the comparison.
    """ 
    rows = {name: evaluate_predictor(m, X, y) for name, m in models.items()}
    return pd.DataFrame(rows).T.sort_values(sort_by)
