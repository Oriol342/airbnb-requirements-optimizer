import pickle
import warnings
from pathlib import Path

import yaml

from .base import Predictor

DEFAULT_PREDICTORS_CONFIG = "configs/predictors.yaml"
DEFAULT_DATA_CONFIG = "configs/data.yaml"

_MODEL_ENTRY_KEYS = {"class", "params"}


def save_predictor(model: Predictor, path: str | Path) -> Path:
    """
    Saves a trained predictor model.
    Creates all necessary directories in the process.

    Parameters
    ----------
    model: Predictor
        The model to be saved.
    path: str | Path
        The path where to save the model.
    """
    if not isinstance(model, Predictor):
        raise TypeError(f"Expected a predictor, got {type(model).__name__}")

    if not model.is_fitted:
        raise RuntimeError("Cannot save a not trained model")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_predictor(path: str | Path) -> Predictor:
    """
    Loads a predictor model from memory.
    It only loads from trusted files.

    Parameters
    ----------
    path: str | Path
        Path of the model.

    Returns
    -------
    Predictor
        The model.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No model found on {path}")

    with open(path, "rb") as f:
        model = pickle.load(f)

    if not isinstance(model, Predictor):
        raise TypeError(f"Model at {path} does not contain a Predictor, contains {type(model).__name__}.")

    return model


def load_predictors_config(path: str | Path = DEFAULT_PREDICTORS_CONFIG) -> dict:
    """
    Reads and validates predictors.yaml.

    Every entry of `models` is normalized to {"class": str, "params": dict}
    (the class is the name of the entry if it is not given).
    The classes are not checked against PREDICTOR_REGISTRY here (the training script does it).

    Parameters
    ----------
    path: str | Path, default = "configs/predictors.yaml"
        Path of the yaml file.

    Returns
    -------
    dict
        The config, with `models` normalized.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No predictors config found on {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise TypeError(f"{path} must contain a mapping.")

    for key in ("split", "models_dir", "results_dir", "models"):
        if key not in config:
            raise ValueError(f"{path} has no '{key}'.")

    if not isinstance(config["models"], dict) or not config["models"]:
        raise ValueError("'models' must be a non-empty mapping.")

    models = {}

    for name, entry in config["models"].items():

        if entry is None:
            entry = {}

        if not isinstance(entry, dict):
            raise TypeError(f"Model '{name}' must be a mapping (or empty).")

        unknown_keys = set(entry) - _MODEL_ENTRY_KEYS

        if unknown_keys:
            raise ValueError(f"Model '{name}' has unknown keys {sorted(unknown_keys)}. Hyperparameters go inside 'params'.")

        params = entry.get("params") or {}

        if not isinstance(params, dict):
            raise TypeError(f"'params' of model '{name}' must be a mapping.")

        models[str(name)] = {"class": str(entry.get("class", name)), "params": dict(params)}

    default_model = config.get("default_model")

    if default_model is not None and default_model not in models:
        raise ValueError(f"default_model '{default_model}' is not in 'models': {sorted(models)}.")

    return {**config, "models": models}


def model_path(config: dict, name: str) -> Path:
    """ Path of the pkl of a model of the config. """
    return Path(config["models_dir"]) / f"{name}.pkl"


def load_trained_predictor(name: str | None = None, config_path: str | Path = DEFAULT_PREDICTORS_CONFIG, data_config_path: str | Path | None = DEFAULT_DATA_CONFIG) -> Predictor:
    """
    Loads a trained model listed in predictors.yaml.

    The optimizers pass X as a plain array (in the order of `feature_columns`), so the
    model cannot check the names itself. This function checks that the columns the model was
    trained with are exactly the `feature_columns` of data.yaml, in the same order.

    Parameters
    ----------
    name: str | None, default = None
        Name of the model in predictors.yaml. If None, the `default_model` is loaded.
    config_path: str | Path, default = "configs/predictors.yaml"
        Path of predictors.yaml.
    data_config_path: str | Path | None, default = "configs/data.yaml"
        Path of data.yaml, to check the columns. None skips the check.

    Returns
    -------
    Predictor
        The trained model.
    """
    config = load_predictors_config(config_path)

    if name is None:
        name = config.get("default_model")

        if name is None:
            raise ValueError("No model name given and predictors.yaml has no 'default_model'.")

    if name not in config["models"]:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(config['models'])}.")

    model = load_predictor(model_path(config, name))

    if data_config_path is not None:

        with open(data_config_path, "r", encoding="utf-8") as f:
            feature_columns = list(yaml.safe_load(f)["feature_columns"])

        if model.feature_names is None:
            warnings.warn(f"Model '{name}' has no feature names, the order of the columns could not be checked.", stacklevel=2)

        elif list(model.feature_names) != feature_columns:
            raise ValueError(f"Model '{name}' was trained with other columns (name or order) than the feature_columns of {data_config_path}. Train it again.")

    return model