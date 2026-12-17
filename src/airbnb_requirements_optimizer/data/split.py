from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ 
    Splits a dataframe in 2 parts, train and test.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe to split.
    test_size: float, default = 0.2
        Proportion of test size.
    seed: int, default = 42
        Seed to reproduce result.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The train and test dataframes
    """ 
    train, test = train_test_split(df, test_size = test_size, random_state = seed)
    return train.reset_index(drop = True), test.reset_index(drop = True)

def kfold_indices(n: int, k: int = 5, seed: int = 42)-> Iterator[tuple[np.ndarray, np.ndarray]]:
    """ 
    Splits a dataframe in k parts, using Kfold split methods.

    Parameters
    ----------
    n: int
        Rows of the dataframe
    k: int, default = 5
        Number of splits.
    seed: int, default = 42
        Seed to reproduce result

    Returns
    -------
    Iterator
        Split index generator.
    """ 
    yield from KFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n))