import json

import numpy as np
import pandas as pd
import pytest
import yaml

from airbnb_requirements_optimizer import PROJECT_ROOT, MeanPredictor, load_data


### TEST_DATA FIXTURES ###
@pytest.fixture(scope="session")
def data_config():
    with open(PROJECT_ROOT / 'configs/data.yaml') as f:
        return yaml.safe_load(f)

@pytest.fixture(scope="session")
def pipeline_run():
    from scripts.prepare_data import main
    main()
    
@pytest.fixture(scope="session")
def processed_directory(pipeline_run, data_config):
    return PROJECT_ROOT / data_config['processed_path']

@pytest.fixture(scope="session")
def processed_file(processed_directory, data_config):
    return processed_directory / data_config['processed_filename']

@pytest.fixture(scope="session")
def report_file(processed_directory, data_config):
    return processed_directory / data_config['processed_report']

@pytest.fixture(scope="session")
def report(report_file):
    return json.loads(report_file.read_text(encoding="utf-8"))

@pytest.fixture(scope="session")
def df(processed_file):
    return load_data(path=processed_file)

GROUP_PREFIXES = ("neighbourhood", "property", "room", "amenity")

@pytest.fixture(scope="session")
def dummy_groups(data_config):
    features = data_config["feature_columns"]
    return {p: [c for c in features if c.startswith(f"{p}_")] for p in GROUP_PREFIXES}

@pytest.fixture(scope="session")
def ranges(data_config):
    return data_config["ranges"]
#######

### TEST_SPLIT FIXTURES ###
@pytest.fixture
def mock_df():
    return pd.DataFrame({"id": np.arange(1000), "x": np.random.default_rng(0).normal(size=1000)})
#######

### TEST_PREDICTION FIXTURES ###
@pytest.fixture
def fitted():
    X = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) % 2})
    y = np.arange(10.0) * 3
    return MeanPredictor().fit(X, y), X

@pytest.fixture
def mock_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        np.column_stack([rng.normal(size=(300, 5)), rng.integers(0, 2, (300, 8))]),
        columns=[f"f{i}" for i in range(13)],
    )
    y = X.to_numpy() @ rng.normal(size=13) + 5 + rng.normal(scale=0.1, size=300)
    return X, y
#######