# tests/test_split.py
import numpy as np
import pandas as pd

from airbnb_requirements_optimizer.data.split import kfold_indices, split_data


def test_split_is_disjoint_and_complete(mock_df):
    train, test = split_data(df = mock_df)
    assert set(train["id"]).isdisjoint(test["id"]), "Train-test split is not disjoint."
    assert sorted(np.concatenate([train["id"], test["id"]])) == list(range(1000)), "Train-test split loses data when splitting"

def test_split_sizes(mock_df):
    train, test = split_data(df = mock_df, test_size = 0.2)
    assert len(test) == 200 and len(train) == 800, "Train-test split is not the apropiate size."

    train, test = split_data(df = mock_df, test_size = 0.7)
    assert len(test) == 700 and len(train) == 300, "Train-test split is not the apropiate size."

def test_split_reproducible(mock_df):
    a, b = split_data(df = mock_df, seed = 1), split_data(df = mock_df, seed = 1)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])

def test_split_depends_on_seed(mock_df):
    assert not split_data(mock_df, seed=1)[1]["id"].equals(split_data(mock_df, seed=2)[1]["id"])

def test_split_resets_index(mock_df):
    train, test = split_data(mock_df)
    assert list(train.index) == list(range(len(train)))
    assert list(test.index) == list(range(len(test)))

def test_split_does_not_modify_input(mock_df):
    before = mock_df.copy()
    split_data(mock_df)
    pd.testing.assert_frame_equal(mock_df, before)

def test_kfold_each_row_validated_once():
    folds = list(kfold_indices(103, k=5))
    assert len(folds) == 5, "Kfold split generates more or less splits than expected."
    assert sorted(np.concatenate([va for _, va in folds])) == list(range(103))

def test_kfold_train_val_disjoint_and_complete():
    for tr, va in kfold_indices(103, k=5):
        assert set(tr).isdisjoint(va), "Kfold split is not disjoint."
        assert len(tr) + len(va) == 103, "Kfold split loses data when splitting."

def test_kfold_balanced_sizes():
    sizes = [len(va) for _, va in kfold_indices(103, k=5)]
    assert max(sizes) - min(sizes) <= 1, "Kfold split does not split balanced."

def test_kfold_reproducible():
    a, b = list(kfold_indices(100, 5, seed=3)), list(kfold_indices(100, 5, seed=3))
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b)), "Kfold split is not reproducible."