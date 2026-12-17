from pathlib import Path

import yaml

from airbnb_requirements_optimizer import (
    PREDICTOR_REGISTRY,
    compare_predictors,
    load_data,
    load_predictors_config,
    model_path,
    save_predictor,
    split_data,
)

CONFIG_PATH = 'configs/predictors.yaml'
DATA_CONFIG_PATH = 'configs/data.yaml'


def main():
    with open(DATA_CONFIG_PATH, 'r', encoding = 'utf-8') as f:
        data_config = yaml.safe_load(f)

    config = load_predictors_config(CONFIG_PATH)
    specs = config['models']

    unknown_classes = {spec['class'] for spec in specs.values()} - set(PREDICTOR_REGISTRY)

    if unknown_classes:
        raise ValueError(f"There are classes in 'predictors.yaml' that are not in 'PREDICTOR_REGISTRY': {sorted(unknown_classes)}.")

    data_path = data_config['processed_path'] + "/" + data_config['processed_filename']
    df = load_data(path = data_path)
    features, target = data_config['feature_columns'], data_config['target_column']

    train, test = split_data(df = df, **config['split'])
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    trained = {}

    for name, spec in specs.items():
        print(f"Training {name} ({spec['class']}, {spec['params']})...")

        model = PREDICTOR_REGISTRY[spec['class']](**spec['params']).fit(X_train, y_train)
        save_predictor(model = model, path = model_path(config, name))
        trained[name] = model

    # The models are trained with the whole train set and evaluated only with the test set.
    results = compare_predictors(models = trained, X = X_test, y = y_test)
    results['params'] = {name: str(spec['params']) for name, spec in specs.items()}

    results_dir = Path(config['results_dir'])
    results_dir.mkdir(parents = True, exist_ok = True)
    results.to_csv(results_dir / "results.csv")

    print(results.round(3))
    return results


if __name__ == '__main__':

    main()