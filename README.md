# Airbnb Requirements Optimizer

**English** | [Català](README-catalan.md)

## Overview

This project explores machine learning-based price prediction and optimization of apartment requirements using Airbnb listings in Barcelona.

Given a user's budget and apartment preferences, the system aims to identify the minimum modifications to those preferences required to obtain a predicted price within the specified budget.

## Project objectives

- Develop machine learning models to predict Airbnb listing prices.
- Formulate an optimization problem based on user preferences and their relative importance.
- Implement and compare different optimization algorithms.
- Evaluate their performance through computational experiments.

## Dataset

- **Source:** [Barcelona Airbnb Listings — Kaggle](https://www.kaggle.com/datasets/zakariaeyoussefi/barcelona-airbnb-listings-inside-airbnb), based on data from [Inside Airbnb](http://insideairbnb.com/get-the-data/).
- **File:** `Cleaned_airbnb_barcelona.csv` (19,834 rows, 25 columns).
- **License:** CC0 (public domain), according to the Kaggle page.

The raw file is **not modified manually**. Download it from Kaggle and place it at `data/raw/Cleaned_airbnb_barcelona.csv`. All cleaning is done by the data processing pipeline, which makes the processed dataset fully reproducible. Neither the raw CSV in `data/raw/` nor the generated files in `data/processed/` are included in the repository: download the raw file from Kaggle and generate the rest as explained in [Usage](#usage).

## Project structure

```
.
├── configs/
│   ├── data.yaml                          # data processing configuration
│   ├── optimizer_benchmark.yaml           # optimizers benchmark parameters and configurations
│   ├── optimizers.yaml                    # optimizers parameters
│   ├── predictors.yaml                    # predictors parameters
│   └── spec.yaml                          # optimizer problem specification
├── data/
│   ├── raw/                               # original Kaggle CSV (never modified)
│   └── processed/                         # processed_data.csv, report.json and bcn_distance_matrix.csv (generated, not in the repository)
├── docs/
│   ├── binary_features_prevalence.png     # PNG image used in the data_processing.md
│   ├── data_processing.md                 # data processing analysis and problems
│   ├── decision_register.md               # registers all project decisions
│   ├── optimizers.md                      # optimizers analysis and problems
│   └── predictors.md                      # prediction models analysis and problems
├── experiments/
│   ├── data_cv_experiments.py             # data cross-validation
│   ├── data_cv_visualization.py           # graphs for the data cross-validation
│   ├── data_distribution_analysis.py      # exploratory data analysis (EDA)
│   ├── model_cv_experiments.py            # predictors cross-validation
│   ├── model_final_experiments.py         # best predictors test
│   ├── neighbourhood_distance_matrix.py   # graph and distances of barcelona's neighbourhoods
│   ├── optimizer_cv_experiments.py        # optimizers cross-validation
│   ├── optimizer_final_experiment.py      # final comparison of the best optimizers on every predictor
│   └── optimizer_problems.py              # optimization problem formulation
├── results/                               # experiment outputs (generated, not in the repository)
├── scripts/
│   ├── create_graphs_presentation.py      # creates some graphs
│   ├── create_optimizers.py               # generates the best optimizers and saves them as .pkl
│   ├── prepare_data.py                    # runs the data processing pipeline
│   └── train_models.py                    # generates the best predictors and saves them as .pkl
├── src/airbnb_requirements_optimizer/
│   ├── data/                              # preprocessing pipeline and data splits
│   ├── helpers/                           # helpers
│   ├── optimitzation/                     # problem definition, interface, models, evaluation
│   ├── prediction/                        # predictor interface, models, evaluation, persistence
│   └── paths.py                           # paths
├── tests/                                 # pytest test suite
├── trained_models/
│   ├── optimizers/                        # optimizers as .pkl
│   └── predictors/                        # trained predictors as .pkl
├── LICENSE
└── pyproject.toml
```

## Installation

Requires Python 3.14 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

To run the tests:

```bash
uv run pytest
```

## Usage

1. Download the dataset and place it at `data/raw/Cleaned_airbnb_barcelona.csv`.
2. Process the data:

   ```bash
   uv run scripts/prepare_data.py
   ```

   This always regenerates `data/processed/processed_data.csv` and `data/processed/report.json`. Use `--skip-if-exists` to skip the processing when the processed file is already there.

   Then build the neighbourhood distance matrix used by the optimizers (`data/processed/bcn_distance_matrix.csv`):

   ```bash
   uv run experiments/neighbourhood_distance_matrix.py
   ```

3. Train and evaluate the price predictors:

   ```bash
   uv run scripts/train_models.py
   ```

   Stores the trained models as .pkl files in `trained_models/predictors`, for future use. Use `--skip-if-exists` to skip the process when there are models trained there.

4. Create the optimizers:

   ```bash
   uv run scripts/create_optimizers.py
   ```

   Creates every optimizer of `configs/optimizers.yaml` (simulated annealing, genetic algorithm and bayesian) for the `gb_log` predictor and stores them as `trained_models/optimizers/<optimizer>__<predictor>.pkl`. The predictor must already be trained (step 3), and the neighbourhood distance matrix must exist at `data/processed/bcn_distance_matrix.csv` (step 2). After saving, each optimizer is checked by solving one request built from a listing of the test split, with a budget of 75% of its predicted price.

   Main options:

   | Option | Meaning |
   | :--- | :--- |
   | `--predictor NAME` | Predictor of `predictors.yaml` used by the optimizers (default `gb_log`). `mean` and `median` are rejected, since their price never changes. |
   | `--optimizers NAME [NAME ...]` | Only create these optimizers (default: all). |
   | `--params global` | Hyperparameters from `configs/optimizers.yaml`: the best configuration averaged over every predictor in the optimizer CV (default). |
   | `--params per-predictor` | Hyperparameters with the best CV loss for the chosen predictor, read from `results/6-Optimizers_CV/cv_summary.csv` (requires running `experiments/optimizer_cv_experiments.py` first). |
   | `--max-evaluations N` | Price queries allowed per request (default 150, the same as the benchmark). |
   | `--time-limit S` | Seconds allowed per request (default: no limit). |
   | `--seed N` | Seed stored in the optimizers (default: random runs). |
   | `--output-dir DIR` | Output directory (default `trained_models/optimizers`). |
   | `--no-check` | Skip the test request after saving. |

   For example, `uv run scripts/create_optimizers.py --predictor knn_log --optimizers genetic_algorithm --params per-predictor`.

5. Build a problem specification and solve a request:

   The problem specification (`Spec`) is built from `configs/spec.yaml`, `configs/data.yaml` and the neighbourhood matrix. A saved optimizer already contains its `Spec`, so it only has to be built again when `spec.yaml` changes (then recreate the optimizers with step 4).

   ```python
   from airbnb_requirements_optimizer import build_spec, load_trained_optimizer

   spec = build_spec("configs/spec.yaml", "configs/data.yaml", "data/processed/bcn_distance_matrix.csv")

   optimizer = load_trained_optimizer("genetic_algorithm", "gb_log")   # loads its predictor too
   values = {...}                                                      # a value for every column of feature_columns
   weights = {"bedrooms": 3.0, "neighbourhood_gracia": 2.0}            # importance of each feature (1 if omitted)

   request = optimizer.make_request(values, budget = 120.0, weights = weights)
   result = optimizer.build(request).optimize()                        # or optimizer.optimize(values, 120.0, weights)

   print(result.success, result.prediction, result.relaxation_cost)
   print(optimizer.describe(result, request))                          # {feature: (requested, proposed)}
   ```

   `values` must contain every feature column: numeric features as numbers and binary ones as 0/1, with at most one active column per `choice` group. If a `choice` group has no active column (for example, no neighbourhood requested), any value of that group is accepted at no cost.

## Problem specification (`configs/spec.yaml`)

| Key | Meaning |
| :--- | :--- |
| `rho` | Fixed share, in `[0, 1]`, of the cost of changing a numeric feature. Changing it costs `weight · (rho + (1 - rho) · d)`, where `d` is how far it moves towards its limit, normalized to `[0, 1]`. |
| `numeric_rules` | For each numeric feature: `step` of each change, `direction` in which it may be relaxed (`down` or `up`) and the `limit` it can reach. |
| `binary_groups` | Groups of binary columns, selected by their `prefix` in `feature_columns`, and their `mode`: `choice` (exactly one active column, which can be swapped for another; for the neighbourhood the cost depends on the distance matrix), `remove` (active columns can only be turned off, e.g. amenities; optional `min_active`/`max_active`) or `independent` (a single column that can change in both directions). |
| `numeric_relations` | Constraints between numeric features that every solution must satisfy, e.g. `bedrooms <= beds`. |

A group named `neighbourhood` with mode `choice` is required, and its columns must match the rows of the distance matrix.

## Saved optimizers

An optimizer object depends on the request (requested values, budget and weights), so what is saved is not an `Optimizer` but a `TrainedOptimizer` (`src/airbnb_requirements_optimizer/optimitzation/persistance.py`), which builds a new `Optimizer` for every request. Each `.pkl` file stores:

- the algorithm (`optimizer_class`) and its hyperparameters (`params`), validated against the constructor of the class;
- the stopping limits (`max_evaluations`, `max_iterations`, `time_limit`). By default `max_evaluations` is a hard limit, as in the benchmark: the optimizer stops right before the query that would exceed it;
- the problem specification (`Spec`), which is validated again when the file is loaded;
- the **name** of the predictor, the seed, and metadata about where the hyperparameters came from (`params_mode`, source file and CV loss).

The predictor itself is not copied into the file (a `knn_log` takes about 20 MB): `load_optimizer` / `load_trained_optimizer` loads it from `trained_models/predictors` and checks that its columns match the order of `spec.feature_columns`. A different predictor can be attached with `load_optimizer(path, predictor = ...)` or `attach_predictor(...)`.

Optimizers can also be created without the script:

```python
from airbnb_requirements_optimizer import TrainedOptimizer, build_spec, optimizer_path, save_optimizer

spec = build_spec("configs/spec.yaml", "configs/data.yaml", "data/processed/bcn_distance_matrix.csv")
optimizer = TrainedOptimizer(
    name = "my_sa", optimizer_class = "simulated_annealing",
    params = {"cooling_rate": 0.995, "initial_temperature": 2.0, "min_temperature": 0.001},
    predictor_name = "gb_log", spec = spec, limits = {"max_evaluations": 150}, seed = 0,
)
save_optimizer(optimizer, optimizer_path("my_sa", "gb_log"))   # trained_models/optimizers/my_sa__gb_log.pkl
```

The files have a format version: if `TrainedOptimizer` changes in an incompatible way, loading an old file raises an error and it has to be created again. As with any pickle, only load files from trusted sources.

## Data processing pipeline

The pipeline is run by `scripts/prepare_data.py` and is configured entirely from `configs/data.yaml`. It consists of six steps:

1. **Columns and rows:** drops unused columns, checks for duplicated columns and `id`s, and drops rows with null values or an empty amenities list.
2. **Types:** converts `price` (text with `$` and thousands separators) to a decimal, and `bedrooms` and `beds` to integers.
3. **Ranges:** drops rows with values outside the valid ranges.
4. **Binary variables:** one-hot encoding of neighbourhood, property type, room type and amenities, with normalized names and grouped amenities.
5. **Minimum frequency:** rare property types are merged into `property_other`, and rare amenities are dropped.
6. **Column order:** checks that no column is missing or extra with respect to `feature_columns`, and sets a deterministic order.

At each step the pipeline records the shape of the data in `data/processed/report.json`, together with the columns dropped by the frequency filter.

### Configuration (`configs/data.yaml`)

| Key | Meaning |
| :--- | :--- |
| `raw_path`, `raw_filename` | Location of the original CSV. |
| `processed_path`, `processed_filename`, `processed_report` | Output files. |
| `unused_columns` | Columns dropped at the start of the pipeline. |
| `ranges` | Valid range `[min, max]` per column (`null` means no limit). |
| `redundant_amenities` | Amenities that are merged into a single column (new name: columns to merge). |
| `unused_amenities` | Amenities that are not relevant to the model or have not been translated correctly. |
| `min_count_property`, `min_count_amenity` | Minimum number of rows with a 1 for a property or amenity column to be kept. |
| `id_column`, `target_column` | Identifier and target columns. |
| `feature_columns` | Expected feature columns, in order. This list is the source of truth for the dataset schema. |

All paths in the configuration are relative to the project root.

`feature_columns` is checked strictly: if a change to the pipeline or to the configuration adds or removes a column, `prepare_data.py` raises an error listing the differences, and the list must be updated on purpose.

The processed dataset has the columns `feature_columns + [price]`.

## Results

The experiments write their outputs to `results/`, in folders numbered in the order in which they were run. These outputs are not included in the repository: they can be regenerated with the scripts below, and the main results are summarized in `docs/`.

| Folder | Content |
| :--- | :--- |
| `1-EDA` | Exploratory data analysis (`experiments/data_distribution_analysis.py`). |
| `2-Data_CV` | Cross-validation of the frequency thresholds of the data pipeline (`experiments/data_cv_experiments.py`, `experiments/data_cv_visualization.py`). |
| `3-Predictors_CV` | Hyperparameter cross-validation of the predictors (`experiments/model_cv_experiments.py`). |
| `4-Predictors_Final_Test` | Final evaluation of the predictors on the test split (`experiments/model_final_experiments.py`). |
| `6-Optimizers_CV` | Hyperparameter cross-validation of the optimizers (`experiments/optimizer_cv_experiments.py`). |
| `7-Optimizers_VS_Predictors` | Final comparison of the optimizers on every predictor (`experiments/optimizer_final_experiment.py`). |
| `8-Figures` | Figures used in the presentation (`scripts/create_graphs_presentation.py`). |

## Documentation

The reasoning behind each data decision (excluded columns, outliers, amenity grouping, frequency thresholds) and the final dataset description are in `docs/data_processing.md`.
The predictors description, limitations and results are in `docs/predictors.md`.
The optimizers description, limitations and results are in `docs/optimizers.md`.
Every project decision, with its justification and limitations, is recorded in `docs/decision_register.md`.

The documentation in `docs/` is written in Catalan.

## Authors

- Oriol Figueras Ollé
- Miguel Arlindo Correia Salgueiro

## License

The source code is released under the [MIT License](LICENSE).

The dataset is not covered by this license: it is published on Kaggle under CC0 and is derived from [Inside Airbnb](http://insideairbnb.com/), whose data is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
