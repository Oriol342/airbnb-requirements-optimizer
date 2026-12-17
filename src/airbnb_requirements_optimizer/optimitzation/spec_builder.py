from pathlib import Path
from typing import Any

import yaml

from .neighbourhood_matrix import load_neighbourhood_matrix
from .problem_definition import BinaryRule, NumericRule, Spec


def _load_yaml(path: str | Path) -> dict[str, Any]:
    """ 
    Loads the dict from the yaml.

    Parameters
    ----------
    path: str | Path
        Path to the file.

    Returns
    -------
    dict[str, Any]
        The dictionary
    """ 
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existeix el fitxer de configuració: {path}")

    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg

def build_spec(spec_path: str | Path, data_path: str | Path, matrix_path: str | Path) -> Spec:
    """
    Reads spec.yaml and data.yaml, builds the Spec.

    Parameters
    ----------
    spec_path: str | Path
        Path to the spec.yaml file
    data_path: str | Path
        Path to the data.yaml file
    matrix_path: str | Path
        Path to the neighbourhood matrix file

    Returns
    -------
    Spec
        The specification object
    """
    spec_cfg = _load_yaml(spec_path)
    data_cfg = _load_yaml(data_path)

    feature_columns = data_cfg['feature_columns'] 

    numeric_rules = {
        col: NumericRule(**params)
        for col, params in spec_cfg["numeric_rules"].items()
    }
    numeric_ranges = {col: data_cfg["ranges"][col] for col in numeric_rules}

    binary_groups = {}
    for name, params in spec_cfg["binary_groups"].items():
        cols = tuple(col for col in feature_columns if col.startswith(params["prefix"]))
        binary_groups[name] = BinaryRule(
            name=name,
            columns=cols,
            mode=params["mode"],
            min_active=params.get("min_active"),
            max_active=params.get("max_active"),
        )

    neighbourhood_columns = binary_groups["neighbourhood"].columns
    neighbourhood_cost_matrix, _ = load_neighbourhood_matrix(path=matrix_path, columns=list(neighbourhood_columns))

    numeric_relations = tuple(
        (rel["left"], rel["op"], rel["right"])
        for rel in spec_cfg.get("numeric_relations", [])
    )

    return Spec(
        feature_columns=feature_columns,
        numeric_rules=numeric_rules,
        binary_groups=binary_groups,
        neighbourhood_columns=neighbourhood_columns,
        neighbourhood_cost_matrix=neighbourhood_cost_matrix,
        numeric_ranges=numeric_ranges,
        numeric_relations=numeric_relations,
        rho=float(spec_cfg["rho"]),
    )