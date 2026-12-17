import numpy as np
import pandas as pd

from ..helpers import (
    clean_amenities,
    clean_neighbourhood_name,
    clean_property_name,
    clean_room_name,
    normalize_amenities_name,
)


def create_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """ 
    Creates dummies for the 'neighbourhood', 'amenities', 'property' and 'room' columns.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe.

    Returns
    -------
    pd.DataFrame
        The new dataframe with the dummies.
    """ 
    df = df.copy()

    df['neighbourhood'] = df['neighbourhood'].apply(clean_neighbourhood_name)
    df = pd.get_dummies(df, columns = ['neighbourhood'], prefix = 'neighbourhood', dtype = np.int8)
 
    df['property_type'] = df['property_type'].apply(clean_property_name)
    df = pd.get_dummies(df, columns = ['property_type'], prefix = 'property', dtype = np.int8)

    df['room_type'] = df['room_type'].apply(clean_room_name)
    df = pd.get_dummies(df, columns = ['room_type'], prefix = 'room', dtype = np.int8)

    df['amenities'] = df['amenities'].apply(lambda x: [clean_amenities(item) for item in x])
    amenities_dummies = pd.get_dummies(df['amenities'].explode(), prefix = 'amenity', dtype = np.int8).groupby(level = 0).max()
    df = df.drop(columns = ['amenities'])
    df = pd.concat([df, amenities_dummies], axis = 1)

    return df

def group_redundant_amenities(df: pd.DataFrame, redundant: dict[str, list[str]], unused_amenities: list[str]) -> pd.DataFrame:
    """ 
    Groups redundant amenities in a single column.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe.
    redundant: dict[str, list[str]]
        Dictionary containing the name of the column that will group the list of redundant columns.
    unused_amenities: list[str]
        List of unused amenities. Cannot be dropped before because the dummies are not created and the unused amenities are not columns.

    Returns
    -------
    pd.DataFrame
        The new dataframe.
    """ 
    df = df.drop(columns = unused_amenities)

    grouped_columns = {}

    for new_col, cols in redundant.items():
        normalized_cols = [normalize_amenities_name(col) for col in cols]

        existing_cols = [col for col in normalized_cols if col in df.columns]

        if normalized_cols != existing_cols:
            missing_cols = [col for col in normalized_cols if col not in existing_cols]
            raise KeyError(f"Missing some columns: {missing_cols}")

        if existing_cols:
            grouped_columns[normalize_amenities_name(new_col)] = df[existing_cols].max(axis=1)

    df_grouped = pd.DataFrame(grouped_columns, index=df.index)

    cols_to_drop = [
        normalize_amenities_name(col)
        for cols in redundant.values()
        for col in cols
    ]

    df = df.drop(columns=cols_to_drop)

    df = pd.concat([df, df_grouped], axis=1)

    assert not df.columns.duplicated().any(), "There are duplicated columns"

    return df

def group_infrequent_properties(df: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """ 
    Groups infrequent properties in a single column called 'property_other' 

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe
    min_count: int
        Minimum count for properties.

    Returns
    -------
    pd.DataFrame
        The processed dataframe
    """ 
    df = df.copy() 
    prop = [c for c in df if c.startswith("property_") and c != "property_other" and df[c].sum() < min_count]
    if prop:
        df["property_other"] = df[["property_other", *prop]].max(axis=1)
    df = df.drop(columns = prop)
    return df, {"grouped_properties": prop}

def delete_infrequent_amenities(df: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """ 
    Deletes infrequent amenities.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe
    min_count: int
        Minimum count for amenities.

    Returns
    -------
    pd.DataFrame
        The processed dataframe
    """ 
    df = df.copy()
    amen = [c for c in df if c.startswith("amenity_") and df[c].sum() < min_count]
    df = df.drop(columns = amen)
    return df, {"deleted_amenities": amen}

def order_columns(df: pd.DataFrame, feature_columns: list[str], target_column: str) -> pd.DataFrame:
    """ 
    Establishes a deterministic order for the dataset columns

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe
    feature_columns: list[str]
        The feature columns' name.
    target_column: str
        The target column name.

    Returns
    -------
    pd.DataFrame
        The dataframe with the set order.
    """ 
    columns = feature_columns + [target_column]

    for column in columns: 
        if column not in df.columns:
            df[column] = 0
            
    return df[columns].copy()


def feature_engineering(df: pd.DataFrame, config: dict, report: dict) -> tuple[pd.DataFrame, dict]:
    """ 
    Creates dummies, groups redundant amenities, groups infrequent property types and deletes infrequent amenities.

    Parameters
    ----------
    df: pd.DataFrame
        The dataframe
    config: dict
        The configuration dictiorany, expected from the YAML file.
    report: dict
        The shape report.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        The processed dataframe and a dictionary containing a report of the evolution of the dataframe.
    """ 
    df = create_dummies(df = df)

    report['create_dummies'] = df.shape 

    df = group_redundant_amenities(df = df, redundant = config['redundant_amenities'], unused_amenities=config['unused_amenities'])

    report['group_redundant_amenities'] = df.shape 

    df, grouped_properties = group_infrequent_properties(df = df, min_count = config['min_count_property'])

    report['infrequent_properties'] = df.shape 
    report.update(grouped_properties)

    df, deleted_amenities = delete_infrequent_amenities(df = df, min_count = config['min_count_amenity'])

    report['infrequent_amenities'] = df.shape 
    report.update(deleted_amenities)

    df = order_columns(df = df, feature_columns = config['feature_columns'], target_column = config['target_column'])

    report['final_shape'] = df.shape
    
    return df, report