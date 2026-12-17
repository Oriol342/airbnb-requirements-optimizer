import ast

import pandas as pd

from ..helpers import clean_price


def clean_cols_and_rows(df: pd.DataFrame, unused_columns: list[str], id_column: str) -> tuple[pd.DataFrame, dict]:
    """ 
    Cleans the original dataframe of all the unused columns and any row with a null value.
    It also checks for duplicates by id or duplicated columns, deleting one of the copies.

    Parameters
    ----------
    df: pd.Dataframe
        The raw dataframe.
    unused_columns: list[str]
        List of unused columns.
    id_column: str
        Name of the ID column.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        The cleaned dataframe and a sub-report stating step by step shape.
    """ 
    sub_report = {}
    df = df.drop(columns = unused_columns)

    sub_report['drop_unused_columns'] = df.shape

    df = df.loc[:, ~df.columns.duplicated()]

    sub_report['delete_duplicated_columns'] = df.shape

    if not df['amenities'].notna().all():
        raise ValueError("There are null values in the amenities column.")

    df['amenities'] = df['amenities'].apply(ast.literal_eval)
    df = df[df['amenities'].apply(lambda x: len(x) > 0 and x != [''])]

    sub_report['delete_empty_amenities'] = df.shape
    
    df = df.drop_duplicates(subset = id_column)

    sub_report['delete_duplicated_rows_by_id'] = df.shape

    return df.dropna().copy(), sub_report

def type_conversion(df: pd.DataFrame) -> pd.DataFrame:
    """ 
    Converts the type of the columns where it's needed.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe.

    Returns
    -------
    df: pd.DataFrame
        The clean dataframe with the type conversion.
    """ 
    df = df.copy()

    df['price'] = df['price'].apply(clean_price)

    assert (df['bedrooms'] == df['bedrooms'].round()).all(), "There are decimal values on the column 'bedrooms'."
    df['bedrooms'] = df['bedrooms'].astype(int) 

    assert (df['beds'] == df['beds'].round()).all(), "There are decimal values on the column 'beds'."
    df['beds'] = df['beds'].astype(int)

    df['host_is_superhost'] = df['host_is_superhost'].map({'f': 0, 't': 1})

    return df

def filter_values(df: pd.DataFrame, ranges: dict[str, tuple]) -> tuple[pd.DataFrame, dict]:
    """ 
    Filters several columns to make sure that all its values are in the defined range.
    It deletes the row of the value outside the range.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe.
    ranges: dict[str, tuple]
        Dictionary with the column name and its possible range.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        The dataframe and a dictionary with the dropped rows.
    """ 
    mask = pd.Series(True, index=df.index)
    dropped = {}

    for col, (min_val, max_val) in ranges.items():
        ok = pd.Series(True, index = df.index)

        if min_val is not None:
            ok &= df[col] >= min_val

        if max_val is not None:
            ok &= df[col] <= max_val
        dropped[col] = int((~ok).sum())
        mask &= ok

    return df.loc[mask].copy(), dropped

def clean_data(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """ 
    Cleans all data, it removes IDs, administrative columns, fixes impossible values and handles type conversion

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe
    config: dict
        The configuration dictiorany, expected from the YAML file.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        The processed dataframe and a dictionary containing a report of the evolution of the dataframe.
    """ 
    report = {
        'original_shape': df.shape
    }

    df, sub_report = clean_cols_and_rows(df = df, unused_columns = config['unused_columns'], id_column = config['id_column'])

    report.update(sub_report)
    report['deleted_rows_by_null'] = df.shape 

    df = type_conversion(df = df)

    report['type_conversion'] = df.shape 

    df, dropped = filter_values(df = df, ranges = config['ranges'])

    report['filtered_values_by_row'] = dropped
    report['filter_values'] = df.shape

    return df, report