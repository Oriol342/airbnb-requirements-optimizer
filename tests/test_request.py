"""Tests of make_request and Request with a toy Spec."""

import numpy as np
import pytest

from airbnb_requirements_optimizer import (
    BinaryRule,
    NumericRule,
    Request,
    Spec,
    make_request,
)

NB = ("nb_D", "nb_A", "nb_B")
M = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 1.0], [1.5, 1.0, 0.0]]) / 1.5
COLS = ("accommodates", "bathrooms", "minimum_nights", "amenity_wifi", "amenity_pool", "amenity_ac", *NB)


def make_spec(**over):
    kw = dict(  # noqa: C408
        feature_columns=COLS,
        numeric_rules={"accommodates": NumericRule(1, "down", 1), "bathrooms": NumericRule(0.5, "down", 1),
                       "minimum_nights": NumericRule(1, "up", 30)},
        binary_groups={
            "amenities": BinaryRule("amenities", ("amenity_wifi", "amenity_pool", "amenity_ac"), "remove", max_active=2),
            "neighbourhood": BinaryRule("neighbourhood", NB, "choice"),
        },
        neighbourhood_columns=NB, neighbourhood_cost_matrix=M,
        numeric_ranges={"accommodates": [1, 16], "bathrooms": [0.5, 8], "minimum_nights": [1, None]},
        numeric_relations=(("accommodates", ">=", "bathrooms"),),
    )
    kw.update(over)
    return Spec(**kw)


SPEC = make_spec()
BASE = {"accommodates": 4, "bathrooms": 2, "minimum_nights": 10,
        "amenity_wifi": 1, "amenity_pool": 0, "amenity_ac": 0, "nb_D": 0, "nb_A": 1, "nb_B": 0}


def req(**ch):
    return make_request(SPEC, {**BASE, **ch}, 100)


def test_normal_request():
    r = req()
    assert isinstance(r, Request)
    assert r.x0[SPEC.col_index["bathrooms"]] == 2.0
    assert r.x0.dtype == float and not r.x0.flags.writeable
    assert dict(r.weights) == dict.fromkeys(COLS, 1.0)                  # every column, weight 1 by default


def test_numeric_value_at_its_limit_is_valid():
    r = req(bathrooms=1)                                                # cannot be relaxed, but it is a valid request
    assert r.x0[SPEC.col_index["bathrooms"]] == 1.0 and r.weights["bathrooms"] == 1.0


def test_choice_group_without_category_means_no_preference():
    r = req(nb_A=0)
    assert all(r.x0[SPEC.col_index[c]] == 0.0 for c in NB)              # the optimizer picks a category later
    assert {c: r.weights[c] for c in NB} == dict.fromkeys(NB, 0.0)
    assert r.weights["accommodates"] == 1.0                             # the rest does not change


def test_no_preference_overrides_given_weights():
    r = make_request(SPEC, {**BASE, "nb_A": 0}, 100, weights={"nb_B": 2.0, "nb_D": 1.0})
    assert all(r.weights[c] == 0.0 for c in NB)


def test_requested_choice_category_keeps_its_weight():
    r = make_request(SPEC, BASE, 100, weights={"nb_A": 3.0})
    assert r.weights["nb_A"] == 3.0 and r.weights["nb_B"] == 1.0


def test_choice_with_two_categories_is_rejected():
    with pytest.raises(ValueError, match="neighbourhood"):
        req(nb_B=1)


def test_binary_values():
    for bad in (2, None, 0.5, "1"):
        with pytest.raises(ValueError, match="0 or 1"):
            req(amenity_pool=bad)
    assert req(amenity_pool=True).x0[SPEC.col_index["amenity_pool"]] == 1.0
    assert req(amenity_pool=np.int64(0)).x0[SPEC.col_index["amenity_pool"]] == 0.0
    with pytest.raises(ValueError, match="amenities"):                 # max_active=2
        req(amenity_pool=1, amenity_ac=1)


def test_numeric_value_checks():
    with pytest.raises(ValueError, match="admissible range"):
        req(accommodates=20)
    with pytest.raises(ValueError, match="admissible range"):
        req(bathrooms=0.25)
    with pytest.raises(ValueError, match="finite"):
        req(accommodates=np.nan)
    with pytest.raises(TypeError, match="numeric"):
        req(accommodates="4")
    with pytest.raises(TypeError, match="numeric"):
        req(accommodates=True)


def test_relations_and_step_lattice_are_not_checked_on_the_request():
    # The request is what the user asks for: the relations and the step lattice only constrain the candidates.
    assert req(accommodates=2, bathrooms=3).x0[SPEC.col_index["bathrooms"]] == 3.0
    assert req(bathrooms=1.3).x0[SPEC.col_index["bathrooms"]] == 1.3


def test_budget_checks():
    for bad in (0, -5, np.nan, np.inf):
        with pytest.raises(ValueError, match="budget"):
            make_request(SPEC, BASE, bad)
    for bad in ("100", True, None):
        with pytest.raises(TypeError, match="budget"):
            make_request(SPEC, BASE, bad)
    assert make_request(SPEC, BASE, np.int64(80)).budget == 80.0


def test_weights():
    r = make_request(SPEC, BASE, 100, weights={"amenity_wifi": 3.0, "accommodates": 0.5})
    assert r.weights["amenity_wifi"] == 3.0 and r.weights["accommodates"] == 0.5 and r.weights["bathrooms"] == 1.0
    assert make_request(SPEC, BASE, 100, weights={"amenity_wifi": 0.0}).weights["amenity_wifi"] == 0.0
    with pytest.raises(ValueError, match="Unknown features in weights"):
        make_request(SPEC, BASE, 100, weights={"invented": 1.0})
    with pytest.raises(ValueError, match="negative"):
        make_request(SPEC, BASE, 100, weights={"amenity_wifi": -1.0})
    with pytest.raises(ValueError, match="finite"):
        make_request(SPEC, BASE, 100, weights={"amenity_wifi": np.nan})
    with pytest.raises(TypeError, match="numeric"):
        make_request(SPEC, BASE, 100, weights={"amenity_wifi": "3"})
    with pytest.raises(TypeError):
        make_request(SPEC, BASE, 100, weights=[("amenity_wifi", 1.0)])


def test_weights_are_read_only():
    r = req()
    with pytest.raises(TypeError):
        r.weights["accommodates"] = 5.0


def test_missing_and_extra_features():
    with pytest.raises(ValueError, match="Missing"):
        make_request(SPEC, {k: v for k, v in BASE.items() if k != "nb_B"}, 100)
    with pytest.raises(ValueError, match="Unknown"):
        make_request(SPEC, {**BASE, "extra": 1}, 100)
    with pytest.raises(TypeError):
        make_request(SPEC, list(BASE.items()), 100)
