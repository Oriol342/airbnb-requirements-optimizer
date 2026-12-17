"""
Analitza l'efecte de min_count_property i min_count_amenity sobre el MAE.

Ús (des de l'arrel del projecte, després d'executar experiments/data_cv_experiments.py):
    uv run experiments/data_cv_visualization.py

Per defecte llegeix i escriu a results/2-Data_CV. Es pot canviar amb:
    uv run experiments/data_cv_visualization.py \
        --aggregated results/2-Data_CV/all_models_agregated_folds.csv \
        --folds results/2-Data_CV/all_models_all_folds.csv \
        --output-dir results/2-Data_CV
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PARAMS = ["min_count_property", "min_count_amenity"]
MODEL_KEY = DATA_PARAMS + ["model"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compara configuracions de càrrega de dades utilitzant MAE."
    )
    parser.add_argument(
        "--aggregated",
        default="results/2-Data_CV/all_models_agregated_folds.csv",
        help="CSV amb mean_mae, std_mae, n_features i hiperparàmetres."
    )
    parser.add_argument(
        "--folds",
        default="results/2-Data_CV/all_models_all_folds.csv",
        help="CSV amb els resultats de cada fold."
    )
    parser.add_argument(
        "--output-dir",
        default="results/2-Data_CV",
        help="Directori on es guardaran taules i gràfics."
    )
    return parser.parse_args()


def validate_columns(df, required, filename):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(
            f"Al fitxer {filename} falten aquestes columnes: {missing}"
        )


def save_heatmap(table, title, filename, cbar_label, output_dir):
    """Guarda un heatmap amb min_count_property a l'eix Y."""
    table = table.sort_index().sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(9, 6))
    values = table.to_numpy(dtype=float)
    image = ax.imshow(values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns)
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)

    ax.set_xlabel("min_count_amenity")
    ax.set_ylabel("min_count_property")
    ax.set_title(title)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(
                    j, i, f"{values[i, j]:.3f}",
                    ha="center", va="center", color="white", fontsize=9
                )

    fig.colorbar(image, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregated = pd.read_csv(args.aggregated)
    folds = pd.read_csv(args.folds)

    validate_columns(
        aggregated,
        DATA_PARAMS + [
            "n_features", "model", "parameters", "mean_mae", "std_mae"
        ],
        args.aggregated
    )
    validate_columns(
        folds,
        DATA_PARAMS + ["model", "parameters", "fold", "mae"],
        args.folds
    )

    # Una fila per combinació de càrrega i model:
    # conserva el conjunt d'hiperparàmetres del model amb menor MAE mitjà.
    best_idx = aggregated.groupby(MODEL_KEY)["mean_mae"].idxmin()
    best = aggregated.loc[best_idx].copy()
    best = best.sort_values(MODEL_KEY).reset_index(drop=True)

    # Recupera els resultats fold a fold de les configuracions seleccionades.
    merge_keys = MODEL_KEY + ["parameters"]
    selected_folds = folds.merge(
        best[merge_keys],
        on=merge_keys,
        how="inner"
    )

    fold_summary = (
        selected_folds
        .groupby(MODEL_KEY)
        .agg(
            fold_mean_mae=("mae", "mean"),
            fold_std_mae=("mae", "std"),
            n_folds=("fold", "nunique")
        )
        .reset_index()
    )
    best = best.merge(fold_summary, on=MODEL_KEY, how="left")

    # Ranking de configuracions de càrrega dins de cada model.
    # Un rang més baix és millor.
    best["rank_mae_within_model"] = (
        best.groupby("model")["mean_mae"]
        .rank(method="average", ascending=True)
    )

    # Resum global: cada model té el mateix pes, independentment
    # del nombre d'hiperparàmetres provats per aquell model.
    ranking = (
        best.groupby(DATA_PARAMS)
        .agg(
            mean_rank=("rank_mae_within_model", "mean"),
            mean_best_mae=("mean_mae", "mean"),
            std_best_mae_between_models=("mean_mae", "std"),
            mean_n_features=("n_features", "mean"),
            min_n_features=("n_features", "min"),
            max_n_features=("n_features", "max"),
            n_models=("model", "nunique")
        )
        .reset_index()
        .sort_values(["mean_rank", "mean_best_mae"])
        .reset_index(drop=True)
    )
    ranking.insert(0, "global_rank", np.arange(1, len(ranking) + 1))

    # Millor combinació per model.
    best_per_model = (
        best.sort_values(["model", "mean_mae"])
        .groupby("model", as_index=False)
        .first()
        .sort_values("mean_mae")
    )

    # Desa taules.
    best.to_csv(output_dir / "best_per_model_i_configuracio.csv", index=False)
    ranking.to_csv(output_dir / "ranking_global_configuracions.csv", index=False)
    best_per_model.to_csv(output_dir / "millor_configuracio_per_model.csv", index=False)
    selected_folds.to_csv(output_dir / "folds_de_configuracions_seleccionades.csv", index=False)

    # Heatmap global: mitjana del ranking dels models.
    rank_pivot = ranking.pivot(
        index="min_count_property",
        columns="min_count_amenity",
        values="mean_rank"
    )
    save_heatmap(
        rank_pivot,
        "Ranking mitjà entre models (menor és millor)",
        "heatmap_ranking_mitja.png",
        "Ranking mitjà",
        output_dir
    )

    # Heatmap de MAE per model, després d'escollir el millor
    # hiperparàmetre intern del model per cada combinació de càrrega.
    for model_name, model_df in best.groupby("model"):
        pivot = model_df.pivot(
            index="min_count_property",
            columns="min_count_amenity",
            values="mean_mae"
        )
        safe_name = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in str(model_name)
        )
        save_heatmap(
            pivot,
            f"MAE mitjà - {model_name} (menor és millor)",
            f"heatmap_mae_{safe_name}.png",
            "MAE mitjà",
            output_dir
        )

    # Gràfic: MAE mitjà vs nombre de features, un punt per model/configuració.
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name, model_df in best.groupby("model"):
        ax.scatter(
            model_df["n_features"],
            model_df["mean_mae"],
            label=model_name,
            alpha=0.8
        )
    ax.set_xlabel("Nombre de features")
    ax.set_ylabel("MAE mitjà (menor és millor)")
    ax.set_title("MAE vs nombre de features")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model")
    fig.tight_layout()
    fig.savefig(output_dir / "mae_vs_n_features.png", dpi=160)
    plt.close(fig)

    # Gràfic de la millor combinació per model.
    plot_df = best_per_model.sort_values("mean_mae")
    labels = (
        plot_df["model"].astype(str)
        + " ("
        + plot_df["min_count_property"].astype(str)
        + ", "
        + plot_df["min_count_amenity"].astype(str)
        + ")"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels, plot_df["mean_mae"])
    ax.invert_yaxis()
    ax.set_xlabel("MAE mitjà (menor és millor)")
    ax.set_title("Millor configuració de càrrega per model")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "millor_mae_per_model.png", dpi=160)
    plt.close(fig)

    print("\n=== RANKING GLOBAL DE CONFIGURACIONS ===")
    print(ranking.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== MILLOR CONFIGURACIÓ PER MODEL ===")
    columns_to_show = [
        "model", "min_count_property", "min_count_amenity",
        "n_features", "mean_mae", "std_mae", "fold_std_mae", "parameters"
    ]
    print(
        best_per_model[columns_to_show].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )

    print(f"\nResultats desats a: {output_dir.resolve()}")
    print(
        "\nInterpretació: el global_rank es calcula a partir de la mitjana "
        "dels rankings dels models. No és una prova estadística ni garanteix "
        "que la diferència de MAE sigui significativa."
    )


if __name__ == "__main__":
    main()
