"""Tests of the Spec validation (neighbourhood group and cost matrix) and of the matrix built by neighbourhood_matrix.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airbnb_requirements_optimizer import (
    BinaryRule,
    NumericRule,
    SimulatedAnnealingOptimizer,
    Spec,
    build_raw_neighbourhood_matrix,
    make_request,
    neighbourhood_columns_from_config,
    validate_neighbourhood_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"

NB = ("nb_D", "nb_A", "nb_B")          # district D (contains A and B) and two neighbourhoods
TOY = np.array([[0.0, 0.0, 0.0],       # D -> A, D -> B: refinement, free
                [1.5, 0.0, 1.0],       # A -> D: eccentricity + margin; A -> B: one step
                [1.5, 1.0, 0.0]]) / 1.5


def make_spec(matrix=TOY, nb_columns=NB, **over):
    cols = ("accommodates", "minimum_nights", "amenity_wifi", "amenity_pool", *nb_columns)
    kw = dict(  # noqa: C408
        feature_columns=cols,
        numeric_rules={"accommodates": NumericRule(1, "down", 1), "minimum_nights": NumericRule(1, "up", 30)},
        binary_groups={
            "amenities": BinaryRule("amenities", ("amenity_wifi", "amenity_pool"), "remove", min_active=0),
            "neighbourhood": BinaryRule("neighbourhood", tuple(nb_columns), "choice"),
        },
        neighbourhood_columns=tuple(nb_columns),
        neighbourhood_cost_matrix=matrix,
        numeric_ranges={"accommodates": [1, None], "minimum_nights": [1, None]},
    )
    kw.update(over)
    return Spec(**kw)


# ---------------------------------------------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------------------------------------------

def test_valid_spec_with_directed_matrix():
    spec = make_spec()
    M = spec.neighbourhood_cost_matrix
    assert not np.allclose(M, M.T)                  # asymmetric by design
    assert spec.col_index["nb_A"] == 5
    assert spec.rho == 0.5                          # default
    assert not M.flags.writeable                    # read-only copy


def test_matrix_does_not_need_to_be_symmetric():
    make_spec(matrix=np.array([[0, 0.5, 0.5], [1, 0, 0.3], [1, 0.3, 0]]))


@pytest.mark.parametrize("bad", [
    np.array([[0.1, 0, 0], [1, 0, 1], [1, 1, 0]]),          # diagonal != 0
    np.array([[0, 0, 0], [2, 0, 1], [2, 1, 0]]),            # value > 1
    np.array([[0, 0, 0], [-0.1, 0, 1], [1, 1, 0]]),         # value < 0
    np.array([[0, 0, 0], [np.nan, 0, 1], [1, 1, 0]]),       # not finite
    np.array([[0, 0, 0], [np.inf, 0, 1], [1, 1, 0]]),       # not finite
    np.array([[0, 0, 0], [0.5, 0, 0.5], [0.5, 0.5, 0]]),    # not normalized (max != 1)
])
def test_invalid_matrix_values(bad):
    with pytest.raises(ValueError):
        make_spec(matrix=bad.astype(float))


def test_wrong_shape_or_type():
    with pytest.raises(ValueError):
        make_spec(matrix=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        make_spec(matrix=np.zeros(3))
    with pytest.raises(TypeError):
        make_spec(matrix=[[0, 0, 0], [1, 0, 1], [1, 1, 0]])


def test_group_columns_must_match_neighbourhood_columns():
    with pytest.raises(ValueError, match="neighbourhood"):
        make_spec(neighbourhood_columns=("nb_D", "nb_A"))


def test_neighbourhood_group_must_be_choice():
    groups = {
        "amenities": BinaryRule("amenities", ("amenity_wifi", "amenity_pool"), "remove", min_active=0),
        "neighbourhood": BinaryRule("neighbourhood", NB, "remove", min_active=0),
    }
    with pytest.raises(ValueError, match="choice"):
        make_spec(binary_groups=groups)


def test_neighbourhood_group_must_exist():
    groups = {
        "amenities": BinaryRule("amenities", ("amenity_wifi", "amenity_pool"), "remove", min_active=0),
        "zone": BinaryRule("zone", NB, "choice"),
    }
    with pytest.raises(ValueError, match="'neighbourhood'"):
        make_spec(binary_groups=groups)


@pytest.mark.parametrize("rho", [-0.1, 1.1, np.nan])
def test_rho_must_be_in_unit_interval(rho):
    with pytest.raises(ValueError):
        make_spec(rho=rho)


def test_rho_must_be_numeric():
    with pytest.raises(TypeError):
        make_spec(rho=True)
    assert make_spec(rho=0).rho == 0.0 and make_spec(rho=1).rho == 1.0


def test_numeric_ranges_checks():
    with pytest.raises(ValueError, match="exactly"):                     # a key is missing
        make_spec(numeric_ranges={"accommodates": [1, None]})
    with pytest.raises(ValueError, match="exceeds"):                     # limit 30 > upper bound 10
        make_spec(numeric_ranges={"accommodates": [1, None], "minimum_nights": [1, 10]})
    with pytest.raises(TypeError):                                       # lower bound cannot be None
        make_spec(numeric_ranges={"accommodates": [None, 5], "minimum_nights": [1, None]})
    with pytest.raises(ValueError, match="lower bound exceeds"):
        make_spec(numeric_ranges={"accommodates": [5, 2], "minimum_nights": [1, None]})
    make_spec(numeric_ranges={"accommodates": [1, 20], "minimum_nights": [1, 365]})   # upper bound given: valid


def test_every_feature_needs_exactly_one_rule():
    with pytest.raises(ValueError, match="without a rule"):
        make_spec(feature_columns=("accommodates", "minimum_nights", "amenity_wifi", "amenity_pool", *NB, "extra"))


def test_relations_must_be_numeric_columns():
    with pytest.raises(KeyError):
        make_spec(numeric_relations=(("accommodates", ">=", "amenity_wifi"),))
    with pytest.raises(TypeError):
        make_spec(numeric_relations=(("accommodates", ">=", 1),))
    with pytest.raises(ValueError, match="operator"):
        make_spec(numeric_relations=(("accommodates", "=>", "minimum_nights"),))
    make_spec(numeric_relations=(("minimum_nights", ">=", "accommodates"),))


def test_make_request_orders_values_and_defaults_weights():
    spec = make_spec()
    requested = {c: 0 for c in spec.feature_columns}
    requested.update({"accommodates": 4, "minimum_nights": 2, "nb_A": 1})
    req = make_request(spec, dict(reversed(list(requested.items()))), budget=120)   # reversed order on purpose
    assert req.x0[spec.col_index["accommodates"]] == 4 and req.x0[spec.col_index["nb_A"]] == 1
    assert dict(req.weights) == dict.fromkeys(spec.feature_columns, 1.0) and req.budget == 120.0
    with pytest.raises(ValueError, match="Missing"):
        make_request(spec, {"accommodates": 4}, 120)
    with pytest.raises(ValueError, match="Unknown"):
        make_request(spec, {**requested, "invented": 1}, 120)


def test_neighbourhood_scale_must_be_positive():
    spec = make_spec()
    values = dict.fromkeys(spec.feature_columns, 0) | {"accommodates": 4, "minimum_nights": 2, "nb_A": 1}
    request = make_request(spec, values, budget=100)

    def build(scale):
        return SimulatedAnnealingOptimizer(spec=spec, request=request, predictor=None, initial_temperature=1.0,
                                           cooling_rate=0.9, min_temperature=0.01, neighbourhood_scale=scale)

    for bad in (0.0, -1.0, np.inf, True):
        with pytest.raises(ValueError, match="neighbourhood_scale"):
            build(bad)

    build(0.2)


# ---------------------------------------------------------------------------------------------------------------
# Real matrix, as built by neighbourhood_matrix.py from the columns of data.yaml (raw, in steps)
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_matrix() -> pd.DataFrame:
    return build_raw_neighbourhood_matrix(neighbourhood_columns_from_config(DATA_CONFIG))


def test_real_matrix_is_valid(raw_matrix):
    validate_neighbourhood_matrix(raw_matrix)


def test_mutual_free_pair_rejected(raw_matrix):
    M = raw_matrix.copy()
    a, b = "neighbourhood_el_gotic", "neighbourhood_el_raval"
    M.loc[a, b] = M.loc[b, a] = 0.0                 # free both ways: indistinguishable
    with pytest.raises(ValueError, match="lliures"):
        validate_neighbourhood_matrix(M)


def test_shortcut_rejected(raw_matrix):
    M = raw_matrix.copy()
    M.loc["neighbourhood_el_gotic", "neighbourhood_ciutat_vella"] += 10.0   # going through a neighbour is cheaper
    with pytest.raises(ValueError, match="dreceres"):
        validate_neighbourhood_matrix(M)


def test_real_matrix_costs(raw_matrix):
    scale = float(raw_matrix.to_numpy().max())
    spec = make_spec(matrix=raw_matrix.to_numpy(dtype=float) / scale, nb_columns=tuple(raw_matrix.columns))

    ix = {c: i for i, c in enumerate(spec.neighbourhood_columns)}
    D = spec.neighbourhood_cost_matrix
    P = "neighbourhood_"
    assert D[ix[P + "sant_pere/santa_caterina"], ix[P + "el_born"]] == 0.0           # neighbourhood -> subzone
    assert D[ix[P + "el_born"], ix[P + "sant_pere/santa_caterina"]] == pytest.approx(0.5 / scale)
    assert D[ix[P + "ciutat_vella"], ix[P + "el_gotic"]] == 0.0                      # district -> neighbourhood
    assert D[ix[P + "el_gotic"], ix[P + "ciutat_vella"]] > 0.0                       # neighbourhood -> district
    assert D[ix[P + "el_gotic"], ix[P + "la_barceloneta"]] * scale == pytest.approx(1.0)   # contiguous: one step
    assert D.max() == pytest.approx(1.0)
    assert not np.allclose(D, D.T)
