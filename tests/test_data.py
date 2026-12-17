import pandas as pd
import pytest


def test_directory_exists(processed_directory):
    assert processed_directory.exists(), "The processed directory does not exist"

def test_files_exist(processed_file, report_file):
    assert processed_file.exists(), "The processed file does not exist"
    assert report_file.exists(), "The report file does not exist"

def test_shape(df, data_config):
    expected_cols = len(data_config["feature_columns"]) + 1
    assert df.shape[1] == expected_cols, f"{df.shape[1]} columns, expected {expected_cols}"
    assert len(df) > 15_000, f"Only {len(df)} rows: the cleaning may be too aggressive"

def test_columns_and_column_order(df, data_config):

    expected = data_config["feature_columns"] + [data_config["target_column"]]
    actual = list(df.columns)

    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]

    assert not missing, f"There are missing columns: {missing}"
    assert not extra, f"There are extra columns: {extra}"
    assert actual == expected, "The columns are not in the correct order."

is_int, is_float = pd.api.types.is_integer_dtype, pd.api.types.is_float_dtype

def test_data_types(df, data_config, dummy_groups):
    expected = {
        data_config["target_column"]: is_float, "bathrooms": is_float,
        "accommodates": is_int, "bedrooms": is_int, "beds": is_int, "minimum_nights": is_int,
    }
    expected |= {c: is_int for cols in dummy_groups.values() for c in cols}
    wrong = {c: str(df[c].dtype) for c, check in expected.items() if not check(df[c])}
    assert not wrong, f"Columns with an unexpected type: {wrong}"

def test_dummies_are_binary(df, dummy_groups):
    cols = [c for group in dummy_groups.values() for c in group]
    bad = [c for c in cols if not df[c].isin([0, 1]).all()]
    assert not bad, f"Dummy columns with values other than 0/1: {bad}"

@pytest.mark.parametrize("group", ["neighbourhood", "property", "room"])
def test_single_label_groups_sum_to_one(df, dummy_groups, group):
    cols = dummy_groups[group]
    assert cols, f"No columns found for group '{group}'"
    sums = df[cols].sum(axis=1)
    bad = sums != 1
    assert not bad.any(), (
        f"{bad.sum()} rows where the '{group}_*' columns do not sum to 1 "
        f"(sums found: {sorted(sums[bad].unique())[:5]})"
    )

def test_min_frequency(df, data_config, dummy_groups):
    few_amenities = {c: int(df[c].sum()) for c in dummy_groups["amenity"] if df[c].sum() < data_config["min_count_amenity"]}
    few_properties = {c: int(df[c].sum()) for c in dummy_groups["property"] if c != "property_other" and df[c].sum() < data_config["min_count_property"]}
    
    assert not few_amenities, f"Amenities below the minimum count: {few_amenities}"
    assert not few_properties, f"Property types below the minimum count: {few_properties}"

def test_value_ranges(df, ranges):
    errors = []
    for col, (lo, hi) in ranges.items():
        if col not in df.columns:
            errors.append(f"{col}: column not in the dataset")
            continue
        outside = pd.Series(False, index=df.index)
        if lo is not None:
            outside |= df[col] < lo
        if hi is not None:
            outside |= df[col] > hi
        if outside.any():
            errors.append(
                f"{col}: {outside.sum()} values outside [{lo}, {hi}], "
                f"e.g. {df.loc[outside, col].head().tolist()}"
            )
    assert not errors, "Range violations:\n" + "\n".join(errors)

def test_report_matches_processed_file(df, report):
    assert report["final_shape"] == list(df.shape), "The report does not describe this CSV"

def test_row_loss_is_bounded(report):
    kept = report["final_shape"][0] / report["original_shape"][0]
    assert kept >= 0.95, f"Only {kept:.1%} of the raw rows survive the cleaning"
