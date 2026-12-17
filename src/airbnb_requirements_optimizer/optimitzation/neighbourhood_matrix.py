"""
Matriu de distàncies DIRIGIDA entre les categories geogràfiques (districtes, barris i subzones).

M[i, j] = cost de passar de la categoria demanada `i` a la categoria acceptada `j`, en passos.
Idea: el cost és com de lluny s'estén la regió acceptada respecte de la sol·licitada.

    barri -> barri ............. distància pel graf de contigüitat (1 per barri creuat)
    districte -> barri ......... distància des de la vora del districte (0 si és dins)
    barri -> districte ......... distància al barri més llunyà del districte + DISTRICT_MARGIN
    districte -> districte ..... màxim, sobre els barris del districte destí, de la distància des de la vora
                                 del districte origen (màxim-mínim; asimètric)
    subzona -> x ............... SUBZONE_EXIT + cost des del barri pare
    x -> subzona ............... cost d'anar al barri pare (barri pare -> subzona = 0: refinament)

No hi ha cap pas prohibit: tota la matriu és finita. El CSV es desa en BRUT (en passos) i es
normalitza en CARREGAR-lo (load_neighbourhood_matrix). Veïns = comparteixen frontera de longitud positiva.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

RAW_MATRIX_PATH = Path("data/processed/bcn_distance_matrix.csv")
FEATURE_COLUMNS_KEY = "feature_columns"
NEIGHBOURHOOD_PREFIX = "neighbourhood_"
CONFIG_PATH = "configs/data.yaml"

BARRI_STEP = 1.0         # cost de passar a un barri contigu
DISTRICT_MARGIN = 0.5    # marge en anar d'un barri a un districte
SUBZONE_EXIT = 0.5       # cost de sortir d'una subzona cap al barri on és

districte_a_barris = {
    "neighbourhood_ciutat_vella": [
        "neighbourhood_el_gotic",
        "neighbourhood_el_raval",
        "neighbourhood_la_barceloneta",
        "neighbourhood_sant_pere/santa_caterina",
    ],
    "neighbourhood_eixample": [
        "neighbourhood_dreta_de_l'eixample",
        "neighbourhood_el_fort_pienc",
        "neighbourhood_l'antiga_esquerra_de_l'eixample",
        "neighbourhood_la_nova_esquerra_de_l'eixample",
        "neighbourhood_la_sagrada_familia",
        "neighbourhood_sant_antoni",
    ],
    "neighbourhood_sants_montjuic": [
        "neighbourhood_el_poble_sec",
    ],
    "neighbourhood_les_corts": [
        "neighbourhood_la_maternitat_i_sant_ramon",
        "neighbourhood_pedralbes",
    ],
    "neighbourhood_sarria_sant_gervasi": [
        "neighbourhood_el_putget_i_farro",
        "neighbourhood_les_tres_torres",
        "neighbourhood_sant_gervasi___galvany",
        "neighbourhood_sant_gervasi___la_bonanova",
        "neighbourhood_sarria",
    ],
    "neighbourhood_gracia": [
        "neighbourhood_camp_d'en_grassot_i_gracia_nova",
        "neighbourhood_el_coll",
        "neighbourhood_la_salut",
        "neighbourhood_vallcarca_i_els_penitents",
        "neighbourhood_vila_de_gracia",
    ],
    "neighbourhood_horta_guinardo": [
        "neighbourhood_can_baro",
        "neighbourhood_carmel",
        "neighbourhood_el_baix_guinardo",
        "neighbourhood_guinardo",
        "neighbourhood_horta",
        "neighbourhood_la_font_d'en_fargues",
        "neighbourhood_la_teixonera",
        "neighbourhood_la_vall_d'hebron",
        "neighbourhood_montbau",
        "neighbourhood_sant_genis_dels_agudells",
    ],
    "neighbourhood_nou_barris": [
        "neighbourhood_la_guineueta___canyelles",
        "neighbourhood_la_prosperitat",
        "neighbourhood_porta",
        "neighbourhood_torre_baro",
        "neighbourhood_trinitat_nova",
        "neighbourhood_turo_de_la_peira___can_peguera",
        "neighbourhood_verdum___los_roquetes",
        "neighbourhood_vilapicina_i_la_torre_llobeta",
    ],
    "neighbourhood_sant_andreu": [
        "neighbourhood_el_bon_pastor",
        "neighbourhood_el_congres_i_els_indians",
        "neighbourhood_la_sagrera",
        "neighbourhood_la_trinitat_vella",
        "neighbourhood_navas",
        "neighbourhood_sant_andreu_de_palomar",
    ],
    "neighbourhood_sant_marti": [
        "neighbourhood_diagonal_mar___la_mar_bella",
        "neighbourhood_el_besos_i_el_maresme",
        "neighbourhood_el_camp_de_l'arpa_del_clot",
        "neighbourhood_el_clot",
        "neighbourhood_el_poblenou",
        "neighbourhood_glories___el_parc",
        "neighbourhood_la_verneda_i_la_pau",
        "neighbourhood_la_vila_olimpica",
        "neighbourhood_provencals_del_poblenou",
        "neighbourhood_sant_marti_de_provencals",
    ],
}

# Subzones: parts d'un barri (un sol pare). Només n'hi ha una, perquè la resta eren barris oficials.
subzona_a_barri = {
    "neighbourhood_el_born": "neighbourhood_sant_pere/santa_caterina",
}

barris_contigus = [
    # Ciutat Vella
    ("neighbourhood_el_raval", "neighbourhood_el_gotic"),
    ("neighbourhood_el_raval", "neighbourhood_sant_antoni"),
    ("neighbourhood_el_gotic", "neighbourhood_la_barceloneta"),
    ("neighbourhood_el_gotic", "neighbourhood_dreta_de_l'eixample"),
    ("neighbourhood_la_barceloneta", "neighbourhood_la_vila_olimpica"),
    # Eixample
    ("neighbourhood_sant_antoni", "neighbourhood_la_nova_esquerra_de_l'eixample"),
    ("neighbourhood_sant_antoni", "neighbourhood_l'antiga_esquerra_de_l'eixample"),
    ("neighbourhood_sant_antoni", "neighbourhood_el_poble_sec"),
    ("neighbourhood_la_nova_esquerra_de_l'eixample", "neighbourhood_l'antiga_esquerra_de_l'eixample"),
    ("neighbourhood_la_nova_esquerra_de_l'eixample", "neighbourhood_la_maternitat_i_sant_ramon"),
    ("neighbourhood_l'antiga_esquerra_de_l'eixample", "neighbourhood_dreta_de_l'eixample"),
    ("neighbourhood_l'antiga_esquerra_de_l'eixample", "neighbourhood_sant_gervasi___galvany"),
    ("neighbourhood_dreta_de_l'eixample", "neighbourhood_la_sagrada_familia"),
    ("neighbourhood_dreta_de_l'eixample", "neighbourhood_el_fort_pienc"),
    ("neighbourhood_dreta_de_l'eixample", "neighbourhood_vila_de_gracia"),
    ("neighbourhood_dreta_de_l'eixample", "neighbourhood_camp_d'en_grassot_i_gracia_nova"),
    ("neighbourhood_la_sagrada_familia", "neighbourhood_camp_d'en_grassot_i_gracia_nova"),
    ("neighbourhood_la_sagrada_familia", "neighbourhood_el_fort_pienc"),
    ("neighbourhood_la_sagrada_familia", "neighbourhood_el_camp_de_l'arpa_del_clot"),
    # Les Corts i Sarrià-Sant Gervasi
    ("neighbourhood_la_maternitat_i_sant_ramon", "neighbourhood_pedralbes"),
    ("neighbourhood_la_maternitat_i_sant_ramon", "neighbourhood_sant_gervasi___galvany"),
    ("neighbourhood_pedralbes", "neighbourhood_sarria"),
    ("neighbourhood_pedralbes", "neighbourhood_sant_gervasi___la_bonanova"),
    ("neighbourhood_sarria", "neighbourhood_les_tres_torres"),
    ("neighbourhood_sarria", "neighbourhood_sant_gervasi___la_bonanova"),
    ("neighbourhood_les_tres_torres", "neighbourhood_sant_gervasi___la_bonanova"),
    ("neighbourhood_les_tres_torres", "neighbourhood_sant_gervasi___galvany"),
    ("neighbourhood_sant_gervasi___la_bonanova", "neighbourhood_sant_gervasi___galvany"),
    ("neighbourhood_sant_gervasi___la_bonanova", "neighbourhood_el_putget_i_farro"),
    ("neighbourhood_sant_gervasi___galvany", "neighbourhood_el_putget_i_farro"),
    ("neighbourhood_sant_gervasi___galvany", "neighbourhood_vila_de_gracia"),
    ("neighbourhood_el_putget_i_farro", "neighbourhood_vila_de_gracia"),
    ("neighbourhood_el_putget_i_farro", "neighbourhood_vallcarca_i_els_penitents"),
    # Gràcia
    ("neighbourhood_vallcarca_i_els_penitents", "neighbourhood_vila_de_gracia"),
    ("neighbourhood_vallcarca_i_els_penitents", "neighbourhood_el_coll"),
    ("neighbourhood_vallcarca_i_els_penitents", "neighbourhood_la_salut"),
    ("neighbourhood_vallcarca_i_els_penitents", "neighbourhood_la_teixonera"),
    ("neighbourhood_el_coll", "neighbourhood_la_salut"),
    ("neighbourhood_el_coll", "neighbourhood_carmel"),
    ("neighbourhood_la_salut", "neighbourhood_vila_de_gracia"),
    ("neighbourhood_la_salut", "neighbourhood_carmel"),
    ("neighbourhood_vila_de_gracia", "neighbourhood_camp_d'en_grassot_i_gracia_nova"),
    ("neighbourhood_camp_d'en_grassot_i_gracia_nova", "neighbourhood_el_baix_guinardo"),
    ("neighbourhood_camp_d'en_grassot_i_gracia_nova", "neighbourhood_el_camp_de_l'arpa_del_clot"),
    # Horta-Guinardó
    ("neighbourhood_el_baix_guinardo", "neighbourhood_guinardo"),
    ("neighbourhood_el_baix_guinardo", "neighbourhood_can_baro"),
    ("neighbourhood_el_baix_guinardo", "neighbourhood_el_camp_de_l'arpa_del_clot"),
    ("neighbourhood_guinardo", "neighbourhood_can_baro"),
    ("neighbourhood_guinardo", "neighbourhood_carmel"),
    ("neighbourhood_guinardo", "neighbourhood_horta"),
    ("neighbourhood_guinardo", "neighbourhood_la_font_d'en_fargues"),
    ("neighbourhood_can_baro", "neighbourhood_carmel"),
    ("neighbourhood_carmel", "neighbourhood_la_teixonera"),
    ("neighbourhood_carmel", "neighbourhood_horta"),
    ("neighbourhood_la_teixonera", "neighbourhood_sant_genis_dels_agudells"),
    ("neighbourhood_la_teixonera", "neighbourhood_montbau"),
    ("neighbourhood_la_teixonera", "neighbourhood_horta"),
    ("neighbourhood_sant_genis_dels_agudells", "neighbourhood_montbau"),
    ("neighbourhood_montbau", "neighbourhood_la_vall_d'hebron"),
    ("neighbourhood_montbau", "neighbourhood_horta"),
    ("neighbourhood_horta", "neighbourhood_la_font_d'en_fargues"),
    # Nou Barris
    ("neighbourhood_vilapicina_i_la_torre_llobeta", "neighbourhood_porta"),
    ("neighbourhood_porta", "neighbourhood_la_prosperitat"),
    ("neighbourhood_la_prosperitat", "neighbourhood_trinitat_nova"),
    ("neighbourhood_trinitat_nova", "neighbourhood_torre_baro"),
    # Sant Andreu i Sant Martí
    ("neighbourhood_el_camp_de_l'arpa_del_clot", "neighbourhood_el_clot"),
    ("neighbourhood_el_camp_de_l'arpa_del_clot", "neighbourhood_navas"),
    ("neighbourhood_el_clot", "neighbourhood_navas"),
    ("neighbourhood_el_clot", "neighbourhood_la_sagrera"),
    ("neighbourhood_el_clot", "neighbourhood_provencals_del_poblenou"),
    ("neighbourhood_navas", "neighbourhood_la_sagrera"),
    ("neighbourhood_navas", "neighbourhood_el_congres_i_els_indians"),
    ("neighbourhood_la_sagrera", "neighbourhood_el_congres_i_els_indians"),
    ("neighbourhood_la_trinitat_vella", "neighbourhood_el_bon_pastor"),
    ("neighbourhood_el_bon_pastor", "neighbourhood_la_verneda_i_la_pau"),
    ("neighbourhood_la_verneda_i_la_pau", "neighbourhood_sant_marti_de_provencals"),
    ("neighbourhood_la_verneda_i_la_pau", "neighbourhood_el_besos_i_el_maresme"),
    ("neighbourhood_sant_marti_de_provencals", "neighbourhood_provencals_del_poblenou"),
    ("neighbourhood_sant_marti_de_provencals", "neighbourhood_el_besos_i_el_maresme"),
    ("neighbourhood_provencals_del_poblenou", "neighbourhood_el_poblenou"),
    ("neighbourhood_provencals_del_poblenou", "neighbourhood_el_besos_i_el_maresme"),
    ("neighbourhood_el_poblenou", "neighbourhood_la_vila_olimpica"),
    # Barris afegits (abans considerats subzones o agrupacions) i adjacències derivades de les
    # llistes de veïns. Criteri: són veïns si comparteixen frontera de longitud positiva
    # (dos barris que només es toquen en un punt no ho són).
    ("neighbourhood_diagonal_mar___la_mar_bella", "neighbourhood_el_poblenou"),
    ("neighbourhood_diagonal_mar___la_mar_bella", "neighbourhood_el_besos_i_el_maresme"),
    ("neighbourhood_glories___el_parc", "neighbourhood_el_clot"),
    ("neighbourhood_glories___el_parc", "neighbourhood_el_poblenou"),
    ("neighbourhood_glories___el_parc", "neighbourhood_la_vila_olimpica"),
    ("neighbourhood_glories___el_parc", "neighbourhood_el_fort_pienc"),
    ("neighbourhood_glories___el_parc", "neighbourhood_sant_pere/santa_caterina"),
    ("neighbourhood_sant_pere/santa_caterina", "neighbourhood_la_barceloneta"),
    ("neighbourhood_sant_pere/santa_caterina", "neighbourhood_la_vila_olimpica"),
    ("neighbourhood_sant_pere/santa_caterina", "neighbourhood_el_fort_pienc"),
    ("neighbourhood_sant_pere/santa_caterina", "neighbourhood_dreta_de_l'eixample"),
    ("neighbourhood_sant_pere/santa_caterina", "neighbourhood_el_gotic"),
    ("neighbourhood_sant_andreu_de_palomar", "neighbourhood_la_sagrera"),
    ("neighbourhood_sant_andreu_de_palomar", "neighbourhood_la_prosperitat"),
    ("neighbourhood_sant_andreu_de_palomar", "neighbourhood_porta"),
    ("neighbourhood_sant_andreu_de_palomar", "neighbourhood_vilapicina_i_la_torre_llobeta"),
    ("neighbourhood_sant_andreu_de_palomar", "neighbourhood_el_bon_pastor"),
    ("neighbourhood_sant_andreu_de_palomar", "neighbourhood_la_trinitat_vella"),
    ("neighbourhood_la_guineueta___canyelles", "neighbourhood_porta"),
    ("neighbourhood_la_guineueta___canyelles", "neighbourhood_horta"),
    ("neighbourhood_la_guineueta___canyelles", "neighbourhood_torre_baro"),
    ("neighbourhood_la_guineueta___canyelles", "neighbourhood_verdum___los_roquetes"),
    ("neighbourhood_la_guineueta___canyelles", "neighbourhood_turo_de_la_peira___can_peguera"),
    ("neighbourhood_la_guineueta___canyelles", "neighbourhood_la_prosperitat"),
    ("neighbourhood_turo_de_la_peira___can_peguera", "neighbourhood_porta"),
    ("neighbourhood_turo_de_la_peira___can_peguera", "neighbourhood_vilapicina_i_la_torre_llobeta"),
    ("neighbourhood_turo_de_la_peira___can_peguera", "neighbourhood_horta"),
    ("neighbourhood_verdum___los_roquetes", "neighbourhood_la_prosperitat"),
    ("neighbourhood_verdum___los_roquetes", "neighbourhood_trinitat_nova"),
    ("neighbourhood_verdum___los_roquetes", "neighbourhood_torre_baro"),
    # Veïns que faltaven segons les llistes completes del Clot i la Sagrera
    ("neighbourhood_el_clot", "neighbourhood_la_sagrada_familia"),
    ("neighbourhood_el_clot", "neighbourhood_sant_marti_de_provencals"),
    ("neighbourhood_la_sagrera", "neighbourhood_vilapicina_i_la_torre_llobeta"),
    ("neighbourhood_la_sagrera", "neighbourhood_sant_marti_de_provencals"),
    ("neighbourhood_la_sagrera", "neighbourhood_la_verneda_i_la_pau"),
    ("neighbourhood_la_sagrera", "neighbourhood_el_bon_pastor"),
]

connexions_addicionals = [
    # el Poble-sec (Sants-Montjuïc) amb Ciutat Vella, Eixample i Les Corts
    ("neighbourhood_el_poble_sec", "neighbourhood_el_raval"),
    ("neighbourhood_el_poble_sec", "neighbourhood_la_nova_esquerra_de_l'eixample"),
    ("neighbourhood_el_poble_sec", "neighbourhood_la_maternitat_i_sant_ramon"),
    # Les Corts amb Sarrià-Sant Gervasi
    ("neighbourhood_la_maternitat_i_sant_ramon", "neighbourhood_sarria"),
    # Nou Barris amb Sant Andreu i Horta-Guinardó
    ("neighbourhood_vilapicina_i_la_torre_llobeta", "neighbourhood_horta"),
    ("neighbourhood_trinitat_nova", "neighbourhood_la_trinitat_vella"),
    ("neighbourhood_torre_baro", "neighbourhood_la_trinitat_vella"),
    # Sant Martí amb Sant Andreu
    ("neighbourhood_sant_marti_de_provencals", "neighbourhood_el_bon_pastor"),
]

def neighbourhood_columns_from_config(config_path: Path = CONFIG_PATH) -> list[str]:
    """
    Fetches neighbourhood columns from the .yaml
    """
    config = yaml.safe_load(Path(config_path).read_text())

    if FEATURE_COLUMNS_KEY not in config:
        raise KeyError(f"El data.yaml no té la clau {FEATURE_COLUMNS_KEY!r}: ajusta FEATURE_COLUMNS_KEY")

    return [c for c in config[FEATURE_COLUMNS_KEY] if c.startswith(NEIGHBOURHOOD_PREFIX)]

def load_neighbourhood_matrix(path: Path, columns: list[str]) -> tuple[np.ndarray, float]:
    """
    Loads the neighbourhood matrix, ordered by `columns` and normalized.
    
    Parameters
    ----------
    path: Path
        Path to the csv with the data.
    columns: list[str]
        List of the expected order of columns.

    Returns
    -------
    tuple[np.ndarray, float]
        The matrix and the normalizer value.
    """
    raw = pd.read_csv(path, index_col=0)
    if set(raw.index) != set(columns) or set(raw.columns) != set(columns):
        raise ValueError("Les categories del CSV no coincideixen amb les columnes del data.yaml")
    M = raw.loc[list(columns), list(columns)].to_numpy(dtype=float)
    if not np.isfinite(M).all():
        raise ValueError("La matriu del CSV té valors no finits")
    scale = float(M.max())
    if not scale > 0:
        raise ValueError("La matriu no té cap cost positiu per normalitzar")
    return M / scale, scale

def _barris() -> list[str]:
    return [b for bs in districte_a_barris.values() for b in bs]


def _contiguity_graph() -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(_barris())
    G.add_edges_from([*barris_contigus, *connexions_addicionals])
    return G


def validate_inputs(columns: list[str]) -> None:
    districts, barris, subzones = set(districte_a_barris), set(_barris()), set(subzona_a_barri)

    if len(set(columns)) != len(columns):
        raise ValueError("Hi ha columnes geogràfiques repetides al data.yaml")
    if any(not bs for bs in districte_a_barris.values()):
        raise ValueError("Hi ha districtes sense barris")
    if len(_barris()) != len(barris):
        raise ValueError("Hi ha barris assignats a més d'un districte")
    if len(districts | barris | subzones) != len(districts) + len(barris) + len(subzones):
        raise ValueError("Una categoria apareix com a més d'un tipus (districte / barri / subzona)")

    bad_parents = set(subzona_a_barri.values()) - barris
    if bad_parents:
        raise ValueError(f"Subzones amb un pare que no és un barri: {sorted(bad_parents)}")

    edges = [*barris_contigus, *connexions_addicionals]
    not_barri = [(a, b) for a, b in edges if a not in barris or b not in barris]
    if not_barri:
        raise ValueError(f"Arestes de contigüitat amb extrems que no són barris: {not_barri}")
    if any(a == b for a, b in edges):
        raise ValueError("Hi ha arestes de contigüitat d'un barri amb ell mateix")
    pairs = [frozenset(e) for e in edges]
    if len(pairs) != len(set(pairs)):
        repeated = sorted({tuple(sorted(p)) for p in pairs if pairs.count(p) > 1})
        raise ValueError(f"Hi ha arestes de contigüitat repetides: {repeated}")
    if not nx.is_connected(_contiguity_graph()):
        raise ValueError("El graf de contigüitat entre barris no és connex")

    categories = districts | barris | subzones
    if categories != set(columns):
        raise ValueError(
            f"Les categories del graf i les columnes del data.yaml no coincideixen.\n"
            f"  Al graf però no al yaml: {sorted(categories - set(columns))}\n"
            f"  Al yaml però no al graf: {sorted(set(columns) - categories)}"
        )


def build_raw_matrix(columns: list[str]) -> pd.DataFrame:
    barris = _barris()
    steps = dict(nx.all_pairs_shortest_path_length(_contiguity_graph()))
    Dbb = pd.DataFrame([[steps[a][b] * BARRI_STEP for b in barris] for a in barris],
                       index=barris, columns=barris, dtype=float)

    M = pd.DataFrame(np.nan, index=columns, columns=columns)
    M.loc[barris, barris] = Dbb.to_numpy()                                              # barri -> barri
    for districte, bs in districte_a_barris.items():
        M.loc[barris, districte] = Dbb[bs].max(axis=1).to_numpy() + DISTRICT_MARGIN     # barri -> districte
        M.loc[districte, barris] = Dbb.loc[bs].min(axis=0).to_numpy()                   # districte -> barri
    for d1 in districte_a_barris:
        for d2, bs2 in districte_a_barris.items():                                      # districte -> districte
            M.loc[d1, d2] = 0.0 if d1 == d2 else M.loc[d1, bs2].max()

    no_subzona = [c for c in columns if c not in subzona_a_barri]
    for s, p in subzona_a_barri.items():
        M.loc[s, no_subzona] = SUBZONE_EXIT + M.loc[p, no_subzona].to_numpy()           # subzona -> x
        M.loc[no_subzona, s] = M.loc[no_subzona, p].to_numpy()                          # x -> subzona
    for s, ps in subzona_a_barri.items():
        for t, pt in subzona_a_barri.items():
            M.loc[s, t] = 0.0 if s == t else SUBZONE_EXIT + M.loc[ps, pt]

    if M.isna().any().any():
        raise ValueError("La matriu té entrades sense definir")
    return M


def validate_raw_matrix(M: pd.DataFrame) -> None:
    A = M.to_numpy(dtype=float)
    n = len(A)

    if not np.isfinite(A).all() or (A < 0).any():
        raise ValueError("La matriu ha de ser finita i no negativa")
    if not np.allclose(np.diag(A), 0):
        raise ValueError("La diagonal ha de ser 0")
    zero = (A == 0) & ~np.eye(n, dtype=bool)
    if (zero & zero.T).any():
        raise ValueError("Hi ha parelles de categories lliures en els dos sentits (indistingibles)")
    B = M.loc[_barris(), _barris()].to_numpy(dtype=float)
    if not np.allclose(B, B.T):
        raise ValueError("El bloc barri -> barri ha de ser simètric")
    shortcuts = A[:, None, :] > A[:, :, None] + A[None, :, :] + 1e-9
    if shortcuts.any():
        i, j, k = (int(x[0]) for x in np.nonzero(shortcuts))
        raise ValueError(f"Hi ha dreceres: {M.index[i]} -> {M.index[k]} costa més que passant per {M.index[j]}")


def main() -> None:
    columns = neighbourhood_columns_from_config()
    validate_inputs(columns)
    M = build_raw_matrix(columns)
    validate_raw_matrix(M)

    RAW_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    M.to_csv(RAW_MATRIX_PATH)

    A = M.to_numpy(dtype=float)
    print(f"{len(columns)} categories: {len(districte_a_barris)} districtes, {len(_barris())} barris, "
          f"{len(subzona_a_barri)} subzones | cost màxim: {A.max()} passos "
          f"(un pas normalitzat = {BARRI_STEP / A.max():.3f})")
    print(f"Matriu en brut desada a {RAW_MATRIX_PATH}")


if __name__ == "__main__":
    main()