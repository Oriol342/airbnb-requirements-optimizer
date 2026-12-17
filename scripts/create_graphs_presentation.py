"""Gràfics de la columna objectiu (price) amb l'estil de la presentació.

Ús (des de l'arrel del projecte):
    uv run scripts/create_graphs_presentation.py data/processed/processed_data.csv               # columna 'price'
    uv run scripts/create_graphs_presentation.py data/processed/processed_data.csv --col preu    # si la columna té un altre nom

Genera price_lineal.png i price_log.png (fons del color de la diapositiva).

Resultats dels optimitzadors (experiment final, carpeta results/7-Optimizers_VS_Predictors):
    uv run scripts/create_graphs_presentation.py --optimitzadors results/7-Optimizers_VS_Predictors --sortida results/8-Figures
    uv run scripts/create_graphs_presentation.py --optimitzadors results/7-Optimizers_VS_Predictors \
        --bootstrap results/4-Predictors_Final_Test/test_bootstrap.csv --sortida results/8-Figures
Genera opt_loss_per_predictor, opt_exit_vs_cost, opt_mapa_success, opt_mapa_loss, opt_loss_per_factor i,
si es passa --bootstrap, opt_mae_vs_dificultat.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator

# --- Paleta (Canva) -----------------------------------------------------------
BG = "#fbf4e7"        # fons de la diapositiva
INK = "#000000"       # text principal
MUTED = "#746b60"     # números dels eixos
AXIS = "#9e8c76"      # eix inferior
GRID = "#d3c4b1"      # quadrícula suau (com els separadors de la presentació)
ACCENT = "#c64a36"    # destacat (barres)
SOFT = "#f5b59f"      # detalls
GREEN = "#65715a"     # contrast per a la mitjana

BAR_COLOR = ACCENT
MEDIAN_COLOR = INK
MEAN_COLOR = GREEN

FIGSIZE = (6.2, 4.05)  # proporció del forat de la diapositiva (~1,53)
DPI = 300

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "font.family": ["Open Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 14, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.9,
    "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 13,
})


def cat_num(x, _pos=None):
    """17500 -> '17.500' (separador de milers català)."""
    return f"{x:,.0f}".replace(",", ".")


def _estil_comu(ax, xlabel):
    ax.yaxis.set_major_formatter(FuncFormatter(cat_num))
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel("Freqüència", labelpad=8)


def _linies_estadistics(ax, price):
    med, mean = price.median(), price.mean()
    ax.axvline(med, color=MEDIAN_COLOR, ls="--", lw=2, label=f"Mediana: {med:.0f} $")
    ax.axvline(mean, color=MEAN_COLOR, ls="-", lw=2, label=f"Mitjana: {mean:.0f} $")


def grafic_lineal(price, path="price_lineal.png"):
    """Histograma del preu retallat al percentil 99, amb nota sobre la cua."""
    p99 = price.quantile(0.99)
    sub = price[price <= p99]                      # NO .clip(): amuntegaria l'última barra
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(sub, bins=np.arange(0, p99 + 20, 20), color=BAR_COLOR, edgecolor=BG, linewidth=0.6)
    _linies_estadistics(ax, price)
    _estil_comu(ax, "Preu ($)")
    ax.set_xlim(0, p99)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.8)
    ax.text(0.98, 0.70,
            f"L'1 % més car supera {cat_num(p99)} $\n(màxim: {cat_num(price.max())} $)",
            transform=ax.transAxes, ha="right", va="top", fontsize=12, color=MUTED)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_log(price, path="price_log.png"):
    """Histograma amb eix x logarítmic i marques en dòlars."""
    bins = np.logspace(np.log10(price.min()), np.log10(price.max()), 50)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(price, bins=bins, color=BAR_COLOR, edgecolor=BG, linewidth=0.6)
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [10, 25, 50, 100, 250, 500, 1000, 5000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([cat_num(t) for t in ticks])
    _linies_estadistics(ax, price)
    _estil_comu(ax, "Preu ($, escala logarítmica)")
    ax.legend(loc="upper right", handlelength=1.8)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- Prevalença de les variables binàries -------------------------------------
# IMPORTANT: passa-hi la codificació EXPLORATÒRIA (one-hot + multi-hot, 296 columnes,
# abans d'agrupar i filtrar). Al dataset final ja s'han eliminat les poc freqüents
# i el gràfic no mostraria el problema que justifica els llindars min_count.
OTHER = AXIS  # variables que no són serveis (tipus d'habitació, propietat, barri...)

CATALA = {
    "amenity_wifi": "Wi-Fi", "amenity_essentials": "Productes bàsics",
    "amenity_kitchen": "Cuina", "property_apartment": "Apartament",
    "amenity_hangers": "Penjadors", "amenity_hair_dryer": "Assecador de cabell",
    "amenity_washer": "Rentadora", "amenity_heating": "Calefacció",
    "amenity_iron": "Planxa", "amenity_tv": "Televisió", "amenity_shampoo": "Xampú",
    "amenity_elevator": "Ascensor", "amenity_hot_water": "Aigua calenta",
    "amenity_air_conditioning": "Aire condicionat",
    "amenity_laptop_friendly_workspace": "Espai de treball",
    "room_private_room": "Habitació privada", "room_entire_home/apt": "Casa/apt. sencer",
    "amenity_refrigerator": "Nevera", "amenity_dishes_and_silverware": "Vaixella i coberts",
    "amenity_host_greets_you": "L'amfitrió et rep", "amenity_bed_linens": "Roba de llit",
    "amenity_microwave": "Microones", "amenity_familykid_friendly": "Apte per a famílies",
    "amenity_coffee_maker": "Cafetera", "amenity_cooking_basics": "Utensilis de cuina",
    "amenity_oven": "Forn", "amenity_stove": "Fogons", "amenity_internet": "Internet",
    "amenity_dryer": "Assecadora", "amenity_smoking_allowed": "Es permet fumar",
    "amenity_long_term_stays_allowed": "Estades llargues",
}  # edita-ho o amplia-ho; el que no hi sigui es mostra amb el nom original net


def _pct(v):
    return f"{v:.1f}".replace(".", ",") + " %"


def _prevalences(df):
    """% d'observacions amb valor 1 de cada columna binària, de més a menys freqüent."""
    num = df.select_dtypes(include=["number", "bool"])
    binary = [c for c in num.columns if num[c].dropna().isin([0, 1]).all()]
    return (num[binary].astype(float).mean() * 100).sort_values(ascending=False)


def _etiqueta(name, traduir):
    if traduir and name in CATALA:
        return CATALA[name]
    if name.startswith("amenity_"):
        return name[len("amenity_"):].replace("_", " ")
    for pre in ("room_", "property_", "neighbourhood_"):
        if name.startswith(pre):
            return f"{pre[:-1]}: {name[len(pre):].replace('_', ' ')}"
    return name.replace("_", " ")


def grafic_prevalenca(df, top=28, traduir=True, path="prevalenca_top.png", figsize=(6.2, 6.6)):
    """Les `top` variables binàries més freqüents, amb el valor escrit a cada barra."""
    from matplotlib.patches import Patch

    prev = _prevalences(df).head(top)
    names = list(prev.index)
    y = np.arange(len(prev))
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(y, prev.values, height=0.72,
            color=[ACCENT if n.startswith("amenity_") else OTHER for n in names])
    ax.set_yticks(y)
    ax.set_yticklabels([_etiqueta(n, traduir) for n in names])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelsize=12, labelcolor=INK, pad=6)
    ax.grid(False)
    ax.xaxis.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(0, 114)
    for yi, v in zip(y, prev.values):
        ax.text(v + 1.2, yi, _pct(v), va="center", ha="left", fontsize=11, color=INK)
    ax.legend(handles=[Patch(color=ACCENT, label="Serveis (amenities)"),
                       Patch(color=OTHER, label="Altres variables")],
              loc="lower right", fontsize=12)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_prevalenca_trams(df, path="prevalenca_trams.png"):
    """Quantes variables hi ha a cada tram de prevalença: justifica els llindars min_count."""
    prev = _prevalences(df)
    labels = ["< 1 %", "1–5 %", "5–20 %", "20–50 %", "≥ 50 %"]
    cut = pd.cut(prev, bins=[0, 1, 5, 20, 50, 100.001], labels=labels, right=False,
                 include_lowest=True)
    counts = cut.value_counts().reindex(labels).fillna(0).astype(int)
    total = int(counts.sum())
    rare = counts.iloc[:2].sum() / total * 100

    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = np.arange(len(labels))
    ax.bar(x, counts.values, width=0.7, color=[ACCENT, ACCENT, OTHER, OTHER, OTHER])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Prevalença (% d'anuncis amb valor 1)", labelpad=8)
    ax.yaxis.set_visible(False)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ymax = counts.max()
    ax.set_ylim(0, ymax * 1.22)
    for xi, n in zip(x, counts.values):
        ax.text(xi, n + ymax * 0.02, f"{n}\n({n / total * 100:.0f} %)", ha="center",
                va="bottom", fontsize=12, color=INK)
    ax.text(0.98, 0.80, f"{rare:.0f} % de les {total} variables\napareixen en menys\ndel 5 % dels anuncis",
            transform=ax.transAxes, ha="right", va="top", fontsize=13, color=INK)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- Resultats dels predictors sobre el test ----------------------------------
NOM = {"mean": "Mitjana", "median": "Mediana", "ridge_log": "Ridge",
       "knn_log": "KNN", "rf_log": "RF", "gb_log": "GB"}
# Mateixos colors a tots els gràfics: GB (el triat) en vermell, KNN en verd.
COLOR_MODEL = {"mean": AXIS, "median": AXIS, "ridge_log": SOFT, "rf_log": SOFT,
               "knn_log": GREEN, "gb_log": ACCENT}


def _usd(v, dec=1):
    """41.37 -> '41,4 $' ; 1421.2 (dec=0) -> '1.421 $'."""
    s = f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s} $"


def _mae(d, m):
    return (d["pred_" + m] - d["y_true"]).abs().mean()


def _sense_eix_y(ax):
    ax.yaxis.set_visible(False)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)


def grafic_mae_test(boot, path="resultats_mae_test.png", figsize=(6.4, 4.0)):
    """MAE de test per predictor amb l'IC 95 % (bootstrap).
    `boot`: test_bootstrap.csv llegit amb index_col=0 (index = nom del model)."""
    b = boot.sort_values("mae")
    y = np.arange(len(b))
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(y, b["mae"], height=0.68, color=[COLOR_MODEL[m] for m in b.index])
    ax.errorbar(b["mae"], y, xerr=[b["mae"] - b["mae_low"], b["mae_high"] - b["mae"]],
                fmt="none", ecolor=INK, elinewidth=1.6, capsize=4, capthick=1.6)
    for yi, (m, r) in zip(y, b.iterrows()):
        ax.text(r["mae_high"] + 2.5, yi, _usd(r["mae"]), va="center", ha="left", fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels([NOM[m] for m in b.index])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelsize=13, labelcolor=INK, pad=6)
    ax.grid(False)
    ax.grid(True, axis="x")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 150)
    ax.set_xticks(range(0, 121, 20))
    ax.set_xlabel("MAE al conjunt de test ($)", labelpad=8)

    # Claveta entre KNN i GB: diferència no significativa si l'IC de la diferència conté 0
    if {"knn_log", "gb_log"} <= set(b.index):
        yk, yg = list(b.index).index("knn_log"), list(b.index).index("gb_log")
        d = boot.loc["gb_log"]
        sig = not (d["diff_low"] <= 0 <= d["diff_high"])
        x0 = 78
        ax.plot([x0, x0 + 2, x0 + 2, x0], [yk, yk, yg, yg], color=INK, lw=1.4)
        ax.text(x0 + 5, (yk + yg) / 2,
                f"Diferència: {_usd(abs(d['diff_vs_best']))}\n" + ("significativa" if sig else "no significativa"),
                va="center", ha="left", fontsize=12)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_bessons(pred, path="resultats_bessons.png", models=("knn_log", "gb_log"),
                   nomes_bessons=True, figsize=(6.4, 4.0)):
    """MAE de KNN i GB sobre: tot el test, sense bessons i només bessons.
    `pred`: test_predictions.csv llegit amb index_col=0."""
    grups = [("Tot el test", pred), ("Sense bessons", pred[~pred["has_twin"]])]
    if nomes_bessons:
        grups.append(("Només bessons", pred[pred["has_twin"]]))
    x = np.arange(len(grups))
    w = 0.36
    fig, ax = plt.subplots(figsize=figsize)
    valors = {m: [_mae(d, m) for _, d in grups] for m in models}
    for i, m in enumerate(models):
        xs = x + (i - 0.5) * w
        ax.bar(xs, valors[m], w, color=COLOR_MODEL[m], label=NOM[m])
        for j, (xi, v) in enumerate(zip(xs, valors[m])):
            guanya = v == min(valors[mm][j] for mm in models)
            ax.text(xi, v + 0.8, _usd(v), ha="center", va="bottom", fontsize=12,
                    fontweight="bold" if guanya else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(n = {cat_num(len(d))})" for n, d in grups])
    ax.tick_params(axis="x", labelsize=12, labelcolor=INK)
    _sense_eix_y(ax)
    ax.set_ylim(0, max(max(v) for v in valors.values()) * 1.25)
    ax.text(0, 1.0, "MAE ($)", transform=ax.transAxes, fontsize=12, color=MUTED, va="bottom")
    ax.legend(loc="upper left", ncol=len(models), fontsize=13)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_franges(pred, path="resultats_franges.png", models=("knn_log", "gb_log"),
                   figsize=(6.4, 4.0)):
    """MAE per franja de preu real (eix vertical logarítmic). Gràfic de reserva."""
    edges = [0, 40, 65, 114, 200, 705, np.inf]
    labels = ["8–40", "40–65", "65–114", "114–200", "200–705", "> 705"]
    band = pd.cut(pred["y_true"], edges, labels=labels, right=True)
    n = band.value_counts().reindex(labels)
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=figsize)
    for i, m in enumerate(models):
        v = pred.groupby(band, observed=True).apply(lambda d: _mae(d, m)).reindex(labels)
        xs = x + (i - 0.5) * w
        ax.bar(xs, v.values, w, color=COLOR_MODEL[m], label=NOM[m])
        for xi, val in zip(xs, v.values):
            ax.text(xi, val * 1.08, cat_num(val), ha="center", va="bottom", fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(5, 3500)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n = {cat_num(k)})" for l, k in zip(labels, n)])
    ax.tick_params(axis="x", labelsize=11, labelcolor=INK)
    ax.set_xlabel("Preu real ($)", labelpad=8)
    _sense_eix_y(ax)
    ax.text(0, 1.0, "MAE ($, escala logarítmica)", transform=ax.transAxes, fontsize=12,
            color=MUTED, va="bottom")
    ax.legend(loc="upper left", fontsize=13)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- Resultats dels optimitzadors sobre els predictors (experiment final, test) ---
# Entrada: summary.csv i loss_by_factor.csv de results/7-Optimizers_VS_Predictors/.
# Colors per OPTIMITZADOR (a tots els gràfics d'aquesta secció). Ojo: GA reutilitza el vermell
# i BO el verd que als gràfics de predictors són GB i KNN; si ho vols evitar, canvia COLOR_OPT.
NOM_OPT = {"genetic_algorithm": "Genètic (GA)", "simulated_annealing": "Recuita simulada (SA)",
           "bayesian": "Bayesiana (BO)", "bayesian_optimization": "Bayesiana (BO)"}
NOM_OPT_CURT = {"genetic_algorithm": "GA", "simulated_annealing": "SA",
                "bayesian": "BO", "bayesian_optimization": "BO"}
COLOR_OPT = {"genetic_algorithm": ACCENT, "simulated_annealing": SOFT,
             "bayesian": GREEN, "bayesian_optimization": GREEN}
ORDRE_OPT = ["genetic_algorithm", "simulated_annealing", "bayesian", "bayesian_optimization"]
ORDRE_PRED = ["gb_log", "ridge_log", "rf_log", "knn_log"]   # de més fàcil a més difícil d'optimitzar
NOM_PRED_CURT = {"gb_log": "GB", "ridge_log": "Ridge", "rf_log": "RF", "knn_log": "KNN"}


def _dec(v, n=3):
    """0.0375 -> '0,037' (decimal català)."""
    return f"{v:.{n}f}".replace(".", ",")


def _ordenats(summary):
    s = summary[summary["predictor"] != "ALL"]
    preds = [p for p in ORDRE_PRED if p in set(s["predictor"])]
    opts = [o for o in ORDRE_OPT if o in set(s["optimizer"])]
    return s, preds, opts


def grafic_loss_optimitzadors(summary, path="opt_loss_per_predictor.png", figsize=(6.4, 4.0)):
    """Pèrdua (loss) per predictor i optimitzador, amb ± error estàndard sobre listings. Menys és millor."""
    s, preds, opts = _ordenats(summary)
    x = np.arange(len(preds))
    w = 0.27
    fig, ax = plt.subplots(figsize=figsize)

    for i, o in enumerate(opts):
        d = s[s["optimizer"] == o].set_index("predictor").reindex(preds)
        xs = x + (i - (len(opts) - 1) / 2) * w
        ax.bar(xs, d["loss"], w * 0.92, color=COLOR_OPT[o], label=NOM_OPT[o], zorder=3)
        se = d["se_loss"].fillna(0)
        ax.errorbar(xs, d["loss"], yerr=se, fmt="none", ecolor=INK, elinewidth=1.3,
                    capsize=3, capthick=1.3, zorder=4)
        for xi, v, e in zip(xs, d["loss"], se):
            ax.text(xi, v + e + 0.004, _dec(v), ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([NOM_PRED_CURT[p] for p in preds])
    ax.tick_params(axis="x", labelsize=13, labelcolor=INK)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _dec(v, 2)))
    ax.set_ylabel("Pèrdua", labelpad=8)
    ax.set_ylim(0, max(s["loss"] + s["se_loss"].fillna(0)) * 1.18)
    ax.legend(loc="upper left", fontsize=12)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_exit_cost(summary, path="opt_exit_vs_cost.png", figsize=(6.4, 4.0)):
    """Fiabilitat (èxit) contra cost de la solució: un punt petit per predictor i un de gran per la mitjana."""
    s, preds, opts = _ordenats(summary)
    al = summary[summary["predictor"] == "ALL"].set_index("optimizer")
    fig, ax = plt.subplots(figsize=figsize)

    for o in opts:
        d = s[s["optimizer"] == o]
        ax.scatter(d["success"] * 100, d["feasible_cost"], s=75, color=COLOR_OPT[o],
                   alpha=0.6, edgecolor="none", zorder=3)

        for _, r in d[d["predictor"] == "knn_log"].iterrows():
            ax.annotate("KNN", (r["success"] * 100, r["feasible_cost"]), xytext=(8, -3),
                        textcoords="offset points", fontsize=10, color=MUTED)

        if o in al.index:
            ax.scatter(al.loc[o, "success"] * 100, al.loc[o, "feasible_cost"], s=300, color=COLOR_OPT[o],
                       edgecolor=INK, linewidth=1.8, zorder=4)

    handles = [Line2D([], [], marker="o", ls="", ms=11, color=COLOR_OPT[o], label=NOM_OPT[o]) for o in opts]
    handles += [Line2D([], [], marker="o", ls="", ms=7, color=AXIS, alpha=0.7, label="Un predictor"),
                Line2D([], [], marker="o", ls="", ms=13, color=BG, markeredgecolor=INK,
                       markeredgewidth=1.8, label="Mitjana dels predictors")]
    ax.legend(handles=handles, loc="lower left", fontsize=11, handletextpad=0.4, labelspacing=0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _dec(v, 2)))
    ax.set_xlabel("Èxit: execucions que compleixen el pressupost", labelpad=8)
    ax.set_ylabel("Cost de la solució", labelpad=8)
    ax.set_xlim(88, 101)
    ax.set_ylim(0, None)
    ax.grid(True, axis="x")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_loss_factor(by_factor, path="opt_loss_per_factor.png", figsize=(6.4, 4.0)):
    """Pèrdua segons el factor de pressupost (0,6 = més ajustat). `by_factor`: loss_by_factor.csv amb index_col=0."""
    bf = by_factor.copy()
    bf.columns = [float(c) for c in bf.columns]
    xs = sorted(bf.columns)
    opts = [o for o in ORDRE_OPT if o in bf.index]
    fig, ax = plt.subplots(figsize=figsize)

    for o in opts:
        ax.plot(xs, bf.loc[o, xs], marker="o", ms=9, lw=2.8, color=COLOR_OPT[o], label=NOM_OPT[o], zorder=3)
        ax.text(xs[-1] + 0.012, bf.loc[o, xs[-1]], _dec(bf.loc[o, xs[-1]]), va="center", ha="left", fontsize=11)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}".replace(".", ",") for x in xs])
    ax.set_xlim(xs[0] - 0.03, xs[-1] + 0.07)
    ax.set_ylim(0, bf.to_numpy().max() * 1.35)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _dec(v, 2)))
    ax.set_xlabel("Factor de pressupost (més baix = més ajustat)", labelpad=8)
    ax.set_ylabel("Pèrdua", labelpad=8)
    ax.legend(loc="upper right", fontsize=12)
    ax.text(0, 1.0, "Mitjana dels predictors", transform=ax.transAxes, fontsize=12, color=MUTED, va="bottom")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_mapa(summary, metric="success", path=None, figsize=(6.4, 3.6)):
    """Mapa de calor predictor x optimitzador. Més vermell = més difícil. Requadre = millor optimitzador de cada fila."""
    s, preds, opts = _ordenats(summary)
    piv = s.pivot(index="predictor", columns="optimizer", values=metric).reindex(index=preds, columns=opts)
    higher_better = metric in ("success", "solve_rate")
    dificultat = (1 - piv) if higher_better else piv
    cmap = LinearSegmentedColormap.from_list("pres", ["#efe3cf", SOFT, ACCENT])

    fig, ax = plt.subplots(figsize=figsize)
    ax.pcolormesh(dificultat.to_numpy(), cmap=cmap, edgecolors=BG, linewidth=4,
                  vmin=dificultat.to_numpy().min(), vmax=dificultat.to_numpy().max())
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(opts)) + 0.5)
    ax.set_xticklabels([NOM_OPT_CURT[o] for o in opts])
    ax.set_yticks(np.arange(len(preds)) + 0.5)
    ax.set_yticklabels([NOM[p] for p in preds])
    ax.tick_params(axis="both", length=0, labelcolor=INK, labelsize=13, pad=6)
    ax.grid(False)

    for sp in ax.spines.values():
        sp.set_visible(False)

    lo, hi = dificultat.to_numpy().min(), dificultat.to_numpy().max()

    for i, p in enumerate(preds):
        millor = piv.loc[p].max() if higher_better else piv.loc[p].min()

        for j, o in enumerate(opts):
            v = piv.loc[p, o]
            text = f"{v * 100:.1f} %".replace(".", ",") if higher_better else _dec(v)
            fosc = (dificultat.loc[p, o] - lo) / (hi - lo + 1e-12) > 0.75
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=13, color=BG if fosc else INK)

            if np.isclose(v, millor):   # recuadre al millor de la fila (si n'hi ha d'empatats, a tots)
                ax.add_patch(Rectangle((j + 0.03, i + 0.03), 0.94, 0.94, fill=False, edgecolor=INK, linewidth=2.6))

    titol = ("Èxit" if higher_better else "Pèrdua") + " · requadre: millor de la fila"
    ax.text(0, 1.02, titol, transform=ax.transAxes, fontsize=12, color=MUTED, va="bottom")
    fig.savefig(path or f"opt_mapa_{metric}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafic_mae_vs_dificultat(summary, boot, path="opt_mae_vs_dificultat.png", figsize=(6.4, 4.0)):
    """Qualitat del predictor (MAE de test) contra com de difícil és optimitzar-lo (pèrdua mitjana dels optimitzadors).
    `boot`: test_bootstrap.csv amb index_col=0 (columnes mae, mae_low, mae_high; index = nom del model)."""
    s, preds, _ = _ordenats(summary)
    preds = [p for p in preds if p in boot.index]
    dif = s.groupby("predictor")["loss"].mean()
    fig, ax = plt.subplots(figsize=figsize)

    for p in preds:
        x, y = boot.loc[p, "mae"], dif[p]
        if {"mae_low", "mae_high"} <= set(boot.columns):
            ax.errorbar(x, y, xerr=[[x - boot.loc[p, "mae_low"]], [boot.loc[p, "mae_high"] - x]], fmt="none",
                        ecolor=AXIS, elinewidth=1.4, capsize=3, zorder=2)
        ax.scatter(x, y, s=260, color=COLOR_MODEL[p], zorder=3)
        ax.annotate(NOM[p], (x, y), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=12)

    ax.margins(x=0.15, y=0.25)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _dec(v, 2)))
    ax.set_xlabel("MAE al conjunt de test ($)", labelpad=8)
    ax.set_ylabel("Pèrdua mitjana dels optimitzadors", labelpad=8)
    ax.grid(True, axis="x")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grafics_optimitzadors(directori, bootstrap=None, sortida="."):
    """Genera tots els gràfics d'optimitzadors a partir de la carpeta de resultats (summary.csv, loss_by_factor.csv)."""
    d, out = Path(directori), Path(sortida)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(d / "summary.csv")
    fets = []

    for nom, funcio in (("opt_loss_per_predictor.png", grafic_loss_optimitzadors),
                        ("opt_exit_vs_cost.png", grafic_exit_cost)):
        funcio(summary, out / nom)
        fets.append(nom)

    for metric in ("success", "loss"):
        grafic_mapa(summary, metric, out / f"opt_mapa_{metric}.png")
        fets.append(f"opt_mapa_{metric}.png")

    if (d / "loss_by_factor.csv").exists():
        grafic_loss_factor(pd.read_csv(d / "loss_by_factor.csv", index_col=0), out / "opt_loss_per_factor.png")
        fets.append("opt_loss_per_factor.png")

    if bootstrap:
        grafic_mae_vs_dificultat(summary, pd.read_csv(bootstrap, index_col=0), out / "opt_mae_vs_dificultat.png")
        fets.append("opt_mae_vs_dificultat.png")

    return fets


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", nargs="?", help="dataset net amb la columna de preu")
    ap.add_argument("--col", default="price", help="nom de la columna de preu")
    ap.add_argument("--binaries", help="CSV amb la codificació exploratòria (one-hot + multi-hot)")
    ap.add_argument("--top", type=int, default=28, help="nombre de barres al gràfic de prevalença")
    ap.add_argument("--bootstrap", help="test_bootstrap.csv (MAE de test amb IC 95 %%)")
    ap.add_argument("--predictions", help="test_predictions.csv (y_true, has_twin, pred_*)")
    ap.add_argument("--optimitzadors", help="carpeta results/7-Optimizers_VS_Predictors (summary.csv, loss_by_factor.csv)")
    ap.add_argument("--sortida", default=".", help="carpeta on es desen els PNG dels optimitzadors")
    a = ap.parse_args()

    if a.optimitzadors:
        # Amb --bootstrap també genera el gràfic MAE del predictor contra dificultat d'optimitzar.
        print("Fet:", ", ".join(grafics_optimitzadors(a.optimitzadors, a.bootstrap, a.sortida)))
    if a.bootstrap:
        grafic_mae_test(pd.read_csv(a.bootstrap, index_col=0))
        print("Fet: resultats_mae_test.png")
    if a.predictions:
        pred = pd.read_csv(a.predictions, index_col=0)
        grafic_bessons(pred)
        grafic_franges(pred)
        print("Fet: resultats_bessons.png i resultats_franges.png")

    if a.csv:
        price = pd.read_csv(a.csv, usecols=[a.col])[a.col].astype(float)
        grafic_lineal(price)
        grafic_log(price)
        print("Fet: price_lineal.png i price_log.png")
    if a.binaries:
        enc = pd.read_csv(a.binaries)
        grafic_prevalenca(enc, top=a.top)
        grafic_prevalenca_trams(enc)
        print("Fet: prevalenca_top.png i prevalenca_trams.png")