import numpy as np
import pytest
from sklearn.linear_model import Ridge as SkRidge
from sklearn.preprocessing import StandardScaler

from airbnb_requirements_optimizer import Ridge


@pytest.mark.parametrize("alpha", [0.1, 1.0, 50.0])
def test_matches_sklearn(mock_data, alpha):
    X, y = mock_data
    scaler = StandardScaler().fit(X)
    expected = SkRidge(alpha=alpha).fit(scaler.transform(X), y).predict(scaler.transform(X))
    assert np.allclose(Ridge(alpha).fit(X, y).predict(X), expected)