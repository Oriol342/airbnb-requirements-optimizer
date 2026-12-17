from pathlib import Path

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """ 
    Loads the CSV file into a pandas dataframe.

    Parameters
    ----------
    path : str
        Path to the CSV file as a string

    Returns
    -------
    pd.Dataframe
        The dataframe
    """ 

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Raw data file not found at path {path}.")

    file_ext = file_path.suffix.lower()

    if file_ext != '.csv':
        raise ValueError(f"Expected CSV file, got instead {file_ext}.")

    return pd.read_csv(file_path)
