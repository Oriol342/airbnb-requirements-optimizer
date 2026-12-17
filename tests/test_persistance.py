import pickle

import numpy as np
import pandas as pd
import pytest

from airbnb_requirements_optimizer import (
    BinaryRule,
    NumericRule,
    Spec,
    TrainedOptimizer,
    load_optimizer,
    optimizer_path,
    save_optimizer,
)
from airbnb_requirements_optimizer.prediction import (
    MeanPredictor,
    Ridge,
    load_predictor,
    save_predictor,
)

#  Predictors persistance

def test_roundtrip_same_predictions(fitted, tmp_path):
    model, X = fitted
    path = save_predictor(model, tmp_path / "m.pkl")
    loaded = load_predictor(path)
    assert isinstance(loaded, MeanPredictor), "Saved and loaded predictors are not of the same class."
    assert np.array_equal(loaded.predict(X), model.predict(X)), "Prediction varies between saved and loaded models."

def test_roundtrip_keeps_feature_names(fitted, tmp_path):
    model, X = fitted
    loaded = load_predictor(save_predictor(model, tmp_path / "m.pkl"))
    assert loaded.feature_names == list(X.columns), "Saved and loaded predictors have different feature names."
    assert loaded.is_fitted, "Loaded predictor loses fitted status."

def test_loaded_model_still_checks_column_order(fitted, tmp_path):
    model, X = fitted
    loaded = load_predictor(save_predictor(model, tmp_path / "m.pkl"))
    with pytest.raises(ValueError):
        loaded.predict(X[["b", "a"]])

def test_save_creates_directories(fitted, tmp_path):
    model, _ = fitted
    path = save_predictor(model, tmp_path / "a" / "b" / "m.pkl")
    assert path.exists(), "Saving a model to a path does not create a valid path if one does not exist."

def test_save_unfitted_raises(tmp_path):
    with pytest.raises(RuntimeError):
        save_predictor(MeanPredictor(), tmp_path / "m.pkl")

def test_save_non_predictor_raises(tmp_path):
    with pytest.raises(TypeError):
        save_predictor("Not a model", tmp_path / "m.pkl")

def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "not_a_file.pkl")

def test_load_non_predictor_raises(tmp_path):
    path = tmp_path / "x.pkl"
    path.write_bytes(pickle.dumps({"no": "model"}))
    with pytest.raises(TypeError):
        load_predictor(path)

# Optimizers persistance

NB = ("nb_D", "nb_A", "nb_B")
COLS = ("accommodates", "bathrooms", "minimum_nights", "amenity_wifi", "amenity_pool", "amenity_ac", *NB)
VALUES = {"accommodates": 4, "bathrooms": 2, "minimum_nights": 10,
          "amenity_wifi": 1, "amenity_pool": 1, "amenity_ac": 0, "nb_D": 0, "nb_A": 1, "nb_B": 0}
SA_PARAMS = {"initial_temperature": 2.0, "cooling_rate": 0.95, "min_temperature": 0.001}


def make_spec():
    return Spec(
        feature_columns=COLS,
        numeric_rules={"accommodates": NumericRule(1, "down", 1), "bathrooms": NumericRule(0.5, "down", 1),
                       "minimum_nights": NumericRule(1, "up", 30)},
        binary_groups={
            "amenities": BinaryRule("amenities", ("amenity_wifi", "amenity_pool", "amenity_ac"), "remove", max_active=2),
            "neighbourhood": BinaryRule("neighbourhood", NB, "choice"),
        },
        neighbourhood_columns=NB,
        neighbourhood_cost_matrix=np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 1.0], [1.5, 1.0, 0.0]]) / 1.5,
        numeric_ranges={"accommodates": [1, 16], "bathrooms": [0.5, 8], "minimum_nights": [1, None]},
        numeric_relations=(("accommodates", ">=", "bathrooms"),),
    )


@pytest.fixture
def toy_predictor():
    """ A Ridge trained on random rows with the columns of the toy spec: the price grows with every feature. """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "accommodates": rng.integers(1, 17, 200), "bathrooms": rng.integers(1, 9, 200) / 2,
        "minimum_nights": rng.integers(1, 31, 200),
        **{c: rng.integers(0, 2, 200) for c in ("amenity_wifi", "amenity_pool", "amenity_ac")},
        **dict(zip(NB, np.eye(3, dtype=int)[rng.integers(0, 3, 200)].T)),
    })[list(COLS)]
    y = 20 + 10 * X["accommodates"] + 15 * X["bathrooms"] + 5 * X[["amenity_wifi", "amenity_pool", "amenity_ac"]].sum(axis=1)
    return Ridge(alpha=1.0).fit(X, y.to_numpy(dtype=float))


@pytest.fixture
def trained_optimizer(toy_predictor):
    return TrainedOptimizer(
        name="sa", optimizer_class="simulated_annealing", params=SA_PARAMS, predictor_name="toy",
        spec=make_spec(), limits={"max_evaluations": 40}, seed=0, metadata={"source": "test"},
        predictor=toy_predictor,
    )


def test_optimizer_roundtrip_keeps_fields(trained_optimizer, toy_predictor, tmp_path):
    path = save_optimizer(trained_optimizer, tmp_path / "o.pkl")
    loaded = load_optimizer(path, predictor=toy_predictor)
    assert isinstance(loaded, TrainedOptimizer), "Loaded object is not a TrainedOptimizer."
    for name in ("name", "optimizer_class", "params", "predictor_name", "limits", "seed", "hard_limit", "metadata"):
        assert getattr(loaded, name) == getattr(trained_optimizer, name), f"Field '{name}' changes after saving and loading."
    assert loaded.spec.feature_columns == trained_optimizer.spec.feature_columns, "Spec columns change after saving and loading."
    assert np.array_equal(loaded.spec.neighbourhood_cost_matrix, trained_optimizer.spec.neighbourhood_cost_matrix), "Neighbourhood matrix changes after saving and loading."


def test_optimizer_roundtrip_same_result(trained_optimizer, toy_predictor, tmp_path):
    loaded = load_optimizer(save_optimizer(trained_optimizer, tmp_path / "o.pkl"), predictor=toy_predictor)
    original = trained_optimizer.optimize(VALUES, budget=80.0)
    reloaded = loaded.optimize(VALUES, budget=80.0)
    assert original.success == reloaded.success
    assert original.relaxation_cost == reloaded.relaxation_cost
    assert np.array_equal(original.best_candidate, reloaded.best_candidate), "Same seed gives a different solution after loading."


def test_optimizer_file_does_not_store_predictor(trained_optimizer, tmp_path):
    path = save_optimizer(trained_optimizer, tmp_path / "o.pkl")
    content = pickle.loads(path.read_bytes())
    assert content["optimizer"].predictor is None, "The predictor must be referenced by name, not stored in the file."
    assert trained_optimizer.predictor is not None, "Saving must not detach the predictor of the original object."


def test_hard_limit_is_never_exceeded(trained_optimizer):
    result = trained_optimizer.optimize(VALUES, budget=1.0)
    assert result.n_evaluations <= trained_optimizer.limits["max_evaluations"]


def test_build_without_predictor_raises(trained_optimizer, tmp_path):
    path = save_optimizer(trained_optimizer, tmp_path / "o.pkl")
    detached = pickle.loads(path.read_bytes())["optimizer"]
    with pytest.raises(RuntimeError):
        detached.build(detached.make_request(VALUES, budget=80.0))


def test_attach_predictor_with_other_columns_raises(trained_optimizer, toy_predictor):
    X = pd.DataFrame(np.zeros((5, len(COLS))), columns=list(reversed(COLS)))
    other = MeanPredictor().fit(X, np.ones(5))
    with pytest.raises(ValueError):
        trained_optimizer.attach_predictor(other)


@pytest.mark.parametrize("params", [{**SA_PARAMS, "unknown": 1}, {**SA_PARAMS, "seed": 1}, {"cooling_rate": 0.9}])
def test_invalid_params_raise(params):
    with pytest.raises(ValueError):
        TrainedOptimizer(name="sa", optimizer_class="simulated_annealing", params=params, predictor_name="toy", spec=make_spec())


def test_unknown_optimizer_class_raises():
    with pytest.raises(ValueError):
        TrainedOptimizer(name="x", optimizer_class="not_an_optimizer", params={}, predictor_name="toy", spec=make_spec())


def test_optimizer_path():
    assert optimizer_path("sa", "gb_log", "models").as_posix() == "models/sa__gb_log.pkl"


def test_save_optimizer_non_optimizer_raises(tmp_path):
    with pytest.raises(TypeError):
        save_optimizer("Not an optimizer", tmp_path / "o.pkl")


def test_load_optimizer_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_optimizer(tmp_path / "not_a_file.pkl")


def test_load_optimizer_non_optimizer_raises(tmp_path):
    path = tmp_path / "x.pkl"
    path.write_bytes(pickle.dumps({"version": 1, "optimizer": "no"}))
    with pytest.raises(TypeError):
        load_optimizer(path)


def test_load_optimizer_wrong_version_raises(trained_optimizer, toy_predictor, tmp_path):
    path = save_optimizer(trained_optimizer, tmp_path / "o.pkl")
    content = pickle.loads(path.read_bytes())
    content["version"] = -1
    path.write_bytes(pickle.dumps(content))
    with pytest.raises(ValueError):
        load_optimizer(path, predictor=toy_predictor)
