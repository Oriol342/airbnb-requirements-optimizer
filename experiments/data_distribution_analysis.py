from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from airbnb_requirements_optimizer import clean_data, load_data
from airbnb_requirements_optimizer.data.feature_engineering import create_dummies


def _is_binary_01(series: pd.Series) -> bool:
    """Retorna True si els valors no nuls són exclusivament 0 i 1."""
    values = pd.unique(series.dropna())
    if len(values) == 0:
        return False
    try:
        return set(values).issubset({0, 1, 0.0, 1.0, False, True})
    except TypeError:
        return False


def _safe_filename(name: object) -> str:
    text = str(name).strip()
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)[:80]


def analyze_dataset(
    df: pd.DataFrame,
    target_col: str = "price",
    output_dir: str | Path = "results/1-EDA",
    numeric_features = None,
    max_categorical_levels: int = 50,
    top_categories: int = 30,
) -> dict[str, object]:
    """
    Genera informes i gràfics exploratoris sense modificar `df`.

    Parameters
    ----------
    df:
        DataFrame d'entrada.
    target_col:
        Nom de la variable objectiu; per defecte, "price".
    output_dir:
        Directori on desar CSV i PNG.
    numeric_features:
        Llista opcional de variables numèriques a analitzar. Si és None,
        s'infereixen totes les columnes numèriques excepte la target.
    max_categorical_levels:
        Nombre màxim de categories per generar un gràfic de freqüències.
    top_categories:
        Nombre de categories que s'inclouen als informes/gràfics categòrics.

    Returns
    -------
    Diccionari amb les taules pandas generades i els noms dels fitxers.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = df.copy(deep=True)
    target = pd.to_numeric(data[target_col])
    log_target = pd.to_numeric(np.log(data[target_col]))

    # 1. Resum general i valors absents.
    missing = pd.DataFrame({
        "column": data.columns,
        "dtype": [str(data[c].dtype) for c in data.columns],
        "missing_count": [int(data[c].isna().sum()) for c in data.columns],
        "missing_pct": [float(data[c].isna().mean() * 100) for c in data.columns],
        "n_unique": [int(data[c].nunique(dropna=True)) for c in data.columns],
    }).sort_values("missing_pct", ascending=False)
    missing.to_csv(out / "missing_values.csv", index=False)

    # 2. Estadístiques de la target.
    target_stats = target.describe(
        percentiles=[.01, .05, .10, .25, .50, .75, .90, .95, .99]
    ).to_frame(name=target_col)
    target_stats.loc["skewness", target_col] = target.skew()
    target_stats.loc["kurtosis", target_col] = target.kurtosis()
    target_stats.loc["zero_count", target_col] = int((target == 0).sum())
    target_stats.loc["negative_count", target_col] = int((target < 0).sum())
    target_stats.to_csv(out / "target_statistics.csv", header=True)

    # 2. Estadístiques de la log_target.
    target_stats = log_target.describe(
        percentiles=[.01, .05, .10, .25, .50, .75, .90, .95, .99]
    ).to_frame(name=target_col)
    target_stats.loc["skewness", target_col] = log_target.skew()
    target_stats.loc["kurtosis", target_col] = log_target.kurtosis()
    target_stats.loc["zero_count", target_col] = int((log_target == 0).sum())
    target_stats.loc["negative_count", target_col] = int((log_target < 0).sum())
    target_stats.to_csv(out / "log_target_statistics.csv", header=True)

    # Histograma i boxplot de la target en escala original.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(target, bins=50, edgecolor="black", linewidth=0.3)
    axes[0].set(title=f"Distribució de {target_col}", xlabel=target_col, ylabel="Freqüència")
    axes[1].boxplot(target, vert=False, showfliers=True)
    axes[1].set(title=f"Boxplot de {target_col}", xlabel=target_col)
    fig.tight_layout()
    fig.savefig(out / "target_distribution.png", dpi=150)
    plt.close(fig)

    # Histograma i boxplot de la log_target en escala original.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(log_target, bins=50, edgecolor="black", linewidth=0.3)
    axes[0].set(title=f"Distribució de {target_col}", xlabel=target_col, ylabel="Freqüència")
    axes[1].boxplot(log_target, vert=False, showfliers=True)
    axes[1].set(title=f"Boxplot de {target_col}", xlabel=target_col)
    fig.tight_layout()
    fig.savefig(out / "log_target_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Variables numèriques.
    inferred_numeric = data.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_features is None:
        numeric_cols = [c for c in inferred_numeric if c != target_col]
    else:
        unknown = [c for c in numeric_features if c not in data.columns]
        if unknown:
            raise KeyError(f"Variables numèriques inexistents: {unknown}")
        numeric_cols = list(numeric_features)
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)

    numeric_summary = data[numeric_cols].describe(
        percentiles=[.05, .25, .50, .75, .95]
    ).T if numeric_cols else pd.DataFrame()
    if numeric_cols:
        numeric_summary["skewness"] = data[numeric_cols].skew(numeric_only=True)
        numeric_summary["missing_count"] = data[numeric_cols].isna().sum()
        numeric_summary.to_csv(out / "numeric_features_statistics.csv")

        for col in numeric_cols:
            if col.startswith(("amenity", "property", "room", "neighbourhood")): 
                continue
            values = pd.to_numeric(data[col], errors="coerce").dropna()
            if values.empty:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            axes[0].hist(values, bins=40, edgecolor="black", linewidth=0.3)
            axes[0].set(title=f"Distribució: {col}", xlabel=col, ylabel="Freqüència")
            axes[1].boxplot(values, vert=False, showfliers=True)
            axes[1].set(title=f"Boxplot: {col}", xlabel=col)
            fig.tight_layout()
            fig.savefig(out / f"numeric_{_safe_filename(col)}.png", dpi=140)
            plt.close(fig)

    # 4. Columnes binàries 0/1 (habitualment dummies).
    binary_cols = [
        c for c in data.columns
        if c != target_col and _is_binary_01(data[c])
    ]
    binary_rows = []
    for col in binary_cols:
        s = data[col]
        n_valid = int(s.notna().sum())
        n_one = int((s == 1).sum())
        n_zero = int((s == 0).sum())
        binary_rows.append({
            "column": col,
            "count_1": n_one,
            "count_0": n_zero,
            "prevalence_1_pct": (100 * n_one / n_valid) if n_valid else np.nan,
            "missing_count": int(s.isna().sum()),
        })
    binary_summary = pd.DataFrame(binary_rows)
    if not binary_summary.empty:
        binary_summary = binary_summary.sort_values(
            "prevalence_1_pct", ascending=True
        )
        binary_summary.to_csv(out / "binary_features_prevalence.csv", index=False)

        # Gràfic de prevalença: llegible fins i tot amb moltes dummies.
        plot_data = binary_summary.tail(50)
        height = max(5, 0.22 * len(plot_data))
        fig, ax = plt.subplots(figsize=(10, height))
        ax.barh(plot_data["column"].astype(str), plot_data["prevalence_1_pct"])
        ax.set(
            title="Prevalença de les columnes binàries (top 50 més freqüents)",
            xlabel="Observacions amb valor 1 (%)",
        )
        fig.tight_layout()
        fig.savefig(out / "binary_features_prevalence.png", dpi=150)
        plt.close(fig)

    # 5. Variables categòriques no binàries: resum de freqüències.
    categorical_cols = [
        c for c in data.columns
        if c != target_col
        and (pd.api.types.is_object_dtype(data[c])
             or pd.api.types.is_categorical_dtype(data[c])
             or pd.api.types.is_bool_dtype(data[c]))
        and c not in binary_cols
    ]
    categorical_summaries = []
    for col in categorical_cols:
        counts = data[col].value_counts(dropna=False).head(top_categories)
        for category, count in counts.items():
            categorical_summaries.append({
                "column": col,
                "category": str(category),
                "count": int(count),
                "percentage": float(count / len(data) * 100),
            })
        if data[col].nunique(dropna=True) <= max_categorical_levels:
            fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * len(counts))))
            counts.sort_values().plot(kind="barh", ax=ax)
            ax.set(title=f"Freqüències: {col}", xlabel="Observacions", ylabel=col)
            fig.tight_layout()
            fig.savefig(out / f"categorical_{_safe_filename(col)}.png", dpi=140)
            plt.close(fig)
    categorical_summary = pd.DataFrame(categorical_summaries)
    if not categorical_summary.empty:
        categorical_summary.to_csv(out / "categorical_features_frequencies.csv", index=False)

    # 6. Correlacions numèriques i binàries amb la target.
    correlation_cols = list(dict.fromkeys(numeric_cols + binary_cols))
    corr_rows = []
    target_for_corr = log_target.rename(target_col)
    for col in correlation_cols:
        x = pd.to_numeric(data[col], errors="coerce")
        pair = pd.concat([x.rename(col), target_for_corr], axis=1).dropna()
        if len(pair) < 3 or pair[col].nunique() < 2:
            pearson = spearman = np.nan
        else:
            pearson = pair[col].corr(pair[target_col], method="pearson")
            spearman = pair[col].corr(pair[target_col], method="spearman")
        corr_rows.append({
            "feature": col,
            "pearson_with_target": pearson,
            "spearman_with_target": spearman,
            "n_pairs": len(pair),
        })
    correlations = pd.DataFrame(corr_rows)
    if not correlations.empty:
        correlations["abs_spearman"] = correlations["spearman_with_target"].abs()
        correlations = correlations.sort_values("abs_spearman", ascending=False)
        correlations.to_csv(out / "correlations_with_log_target.csv", index=False)

    # 7. Fitxer resum amb la configuració de l'anàlisi.
    summary = pd.DataFrame([{
        "n_rows": len(data),
        "n_columns": data.shape[1],
        "target": target_col,
        "target_missing": int(data[target_col].isna().sum()),
        "numeric_features_analyzed": len(numeric_cols),
        "binary_features_detected": len(binary_cols),
        "categorical_features_detected": len(categorical_cols),
    }])
    summary.to_csv(out / "analysis_summary.csv", index=False)

    print(f"Anàlisi completada. Informes desats a: {out.resolve()}")
    print(f"Files: {len(data):,} | Columnes: {data.shape[1]:,}")
    print(
        f"Variables numèriques: {len(numeric_cols)} | "
        f"Binàries 0/1: {len(binary_cols)} | "
        f"Categòriques: {len(categorical_cols)}"
    )

    return {
        "summary": summary,
        "missing_values": missing,
        "target_statistics": target_stats,
        "numeric_statistics": numeric_summary,
        "binary_prevalence": binary_summary,
        "categorical_frequencies": categorical_summary,
        "correlations": correlations,
        "output_dir": out,
    }


def run_project_analysis(
    config_path: str | Path = "configs/data.yaml",
    data_path = None,
    data_path_key: str = "data.path",
    output_dir: str | Path = "reports/exploratory",
    target_col: str = "price",
) -> dict[str, object]:
    """
    Executa el pipeline del projecte i analitza el dataset net.

    Ordre:
      1. Carrega configs/data.yaml amb yaml.safe_load.
      2. Obté la ruta del CSV (de `data_path` o de `data_path_key`).
      3. Crida project.load_data(path).
      4. Crida project.clean_data(df, config).
      5. Analitza el DataFrame net, sense tornar-lo a modificar.

    `data_path_key` és una clau niada separada per punts. Per exemple,
    si el YAML conté `dataset: {csv_path: ...}`, cal passar
    data_path_key="dataset.csv_path".
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"No existeix el fitxer de configuració: {config_file}")

    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise TypeError("La configuració YAML ha de contenir un diccionari a nivell superior.")

    data_path = Path(config['raw_path']+"/"+config['raw_filename'])

    # S'utilitzen les funcions de càrrega i neteja ja definides al projecte.
    df = load_data(str(data_path))
    df_clean, cleaning_info = clean_data(df, config)
    df_clean = create_dummies(df = df_clean)

    if not isinstance(df_clean, pd.DataFrame):
        raise TypeError("clean_data() ha de retornar un DataFrame com a primer element.")

    reports = analyze_dataset(
        df_clean,
        target_col=target_col,
        output_dir=output_dir,
    )
    reports["cleaning_info"] = cleaning_info
    reports["config"] = config
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Carrega la configuració del projecte, neteja el dataset "
            "i analitza les distribucions del dataset net."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/data.yaml",
        help="Ruta a la configuració YAML (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Ruta opcional al CSV; si s'omet, s'obté del YAML.",
    )
    parser.add_argument(
        "--data-path-key",
        default="data.path",
        help=(
            "Clau del YAML on es troba la ruta del CSV, amb punts per a "
            "claus niades (default: data.path)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="reports/exploratory",
        help="Directori dels informes (default: reports/exploratory).",
    )
    parser.add_argument(
        "--target",
        default="price",
        help="Columna objectiu (default: price).",
    )
    args = parser.parse_args()

    run_project_analysis(
        config_path=args.config,
        data_path=args.data_path,
        data_path_key=args.data_path_key,
        output_dir=args.output_dir,
        target_col=args.target,
    )


if __name__ == "__main__":
    main()
