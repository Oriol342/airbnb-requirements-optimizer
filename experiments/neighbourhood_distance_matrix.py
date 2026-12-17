"""
Builds the raw (unnormalized) neighbourhood distance matrix and saves it to data/processed/bcn_distance_matrix.csv.
Run from the project root:

    python experiments/neighbourhood_distance_matrix.py
"""
from airbnb_requirements_optimizer import build_neighbourhood_matrix

if __name__ == "__main__":
    build_neighbourhood_matrix()
