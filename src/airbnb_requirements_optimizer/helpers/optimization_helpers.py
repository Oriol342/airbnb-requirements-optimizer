import numpy as np


def _as_number(col: str, value, allow_bool: bool = False) -> float:
    if isinstance(value, bool):
        if not allow_bool:
            raise ValueError(f"El valor de '{col}' ha de ser numèric (rebut {value!r})")
        return float(value)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"El valor de '{col}' ha de ser numèric (rebut {value!r})")
    if not np.isfinite(value):
        raise ValueError(f"El valor de '{col}' ha de ser finit (rebut {value!r})")
    return float(value)
