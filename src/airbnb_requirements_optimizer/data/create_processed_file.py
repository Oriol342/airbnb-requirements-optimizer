from pathlib import Path

import pandas as pd


def create_processed_file(df: pd.DataFrame, path: Path) -> None:
    """ 
    Creates a CSV file with the processed data.

    Parameters
    ----------
    df: pd.Dataframe
        The processed dataframe.
    path: Path
        Path where to save the file.
    """ 

    path.parent.mkdir(parents = True, exist_ok = True)

    df.to_csv(path, index = False, encoding = 'utf-8')