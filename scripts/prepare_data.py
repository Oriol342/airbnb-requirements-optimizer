import argparse
import json
from pathlib import Path

import yaml

from airbnb_requirements_optimizer import (
    PROJECT_ROOT,
    clean_data,
    create_processed_file,
    feature_engineering,
    load_data,
)


def main(skip_if_exists: bool = False):
    with open(PROJECT_ROOT / 'configs/data.yaml', 'r', encoding = 'utf-8') as f:
        config = yaml.safe_load(f)

    if (PROJECT_ROOT / Path(config['processed_path']) / Path(config['processed_filename'])).exists() and skip_if_exists:

        print("Skiping data processing, processed data file already exists.")

    else:

        raw_path = str(PROJECT_ROOT) + "/" + config['raw_path'] + "/" + config['raw_filename']
        df = load_data(path = raw_path)
        
        clean_df, report = clean_data(df = df, config = config)
        processed_df, report = feature_engineering(df = clean_df, config = config, report = report)

        processed_path = PROJECT_ROOT / Path(config['processed_path'])
        processed_path.mkdir(parents = True, exist_ok = True)

        create_processed_file(df = processed_df, path = processed_path / config['processed_filename'])

        with open(processed_path / config['processed_report'], 'w', encoding='utf-8') as f:
            json.dump(report, f, indent = 4, ensure_ascii = False)

        print("The processed data file and report are ready.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-if-exists", action="store_true", help="Does not regenerate de clean CSV if it already exists")
    args = parser.parse_args()

    main(skip_if_exists = args.skip_if_exists)