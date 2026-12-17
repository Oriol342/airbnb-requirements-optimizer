# Airbnb Requirements Optimizer

[English](README.md) | **Català**

## Descripció general

Aquest projecte explora la predicció de preus basada en aprenentatge automàtic i l'optimització dels requisits d'un allotjament a partir dels anuncis d'Airbnb a Barcelona.

Donats el pressupost d'un usuari i les seves preferències sobre l'allotjament, el sistema busca les modificacions mínimes d'aquestes preferències necessàries per obtenir un preu predit dins del pressupost indicat.

## Objectius del projecte

- Desenvolupar models d'aprenentatge automàtic per predir el preu dels anuncis d'Airbnb.
- Formular un problema d'optimització basat en les preferències de l'usuari i la seva importància relativa.
- Implementar i comparar diferents algorismes d'optimització.
- Avaluar-ne el rendiment mitjançant experiments computacionals.

## Dataset

- **Font:** [Barcelona Airbnb Listings — Kaggle](https://www.kaggle.com/datasets/zakariaeyoussefi/barcelona-airbnb-listings-inside-airbnb), basat en dades d'[Inside Airbnb](http://insideairbnb.com/get-the-data/).
- **Fitxer:** `Cleaned_airbnb_barcelona.csv` (19.834 files, 25 columnes).
- **Llicència:** CC0 (domini públic), segons la pàgina de Kaggle.

El fitxer original **no es modifica manualment**. Cal descarregar-lo de Kaggle i desar-lo a `data/raw/Cleaned_airbnb_barcelona.csv`. Tota la neteja la fa el pipeline de processament de dades, de manera que el dataset processat és totalment reproduïble. Ni el CSV original de `data/raw/` ni els fitxers generats de `data/processed/` s'inclouen al repositori: cal descarregar el fitxer original de Kaggle i generar la resta tal com s'explica a [Ús](#ús).

## Estructura del projecte

```
.
├── configs/
│   ├── data.yaml                          # configuració del processament de dades
│   ├── optimizer_benchmark.yaml           # paràmetres i configuracions del benchmark d'optimitzadors
│   ├── optimizers.yaml                    # paràmetres dels optimitzadors
│   ├── predictors.yaml                    # paràmetres dels predictors
│   └── spec.yaml                          # especificació del problema d'optimització
├── data/
│   ├── raw/                               # CSV original de Kaggle (mai modificat)
│   └── processed/                         # processed_data.csv, report.json i bcn_distance_matrix.csv (generats, no són al repositori)
├── docs/
│   ├── binary_features_prevalence.png     # imatge PNG utilitzada a data_processing.md
│   ├── data_processing.md                 # anàlisi i problemes del processament de dades
│   ├── decision_register.md               # registre de totes les decisions del projecte
│   ├── optimizers.md                      # anàlisi i problemes dels optimitzadors
│   └── predictors.md                      # anàlisi i problemes dels models de predicció
├── experiments/
│   ├── data_cv_experiments.py             # validació creuada de les dades
│   ├── data_cv_visualization.py           # gràfics de la validació creuada de les dades
│   ├── data_distribution_analysis.py      # anàlisi exploratòria de les dades (EDA)
│   ├── model_cv_experiments.py            # validació creuada dels predictors
│   ├── model_final_experiments.py         # test dels millors predictors
│   ├── neighbourhood_distance_matrix.py   # graf i distàncies entre els barris de Barcelona
│   ├── optimizer_cv_experiments.py        # validació creuada dels optimitzadors
│   ├── optimizer_final_experiment.py      # comparació final dels millors optimitzadors amb cada predictor
│   └── optimizer_problems.py              # formulació del problema d'optimització
├── results/                               # sortides dels experiments (generades, no són al repositori)
├── scripts/
│   ├── create_graphs_presentation.py      # genera alguns gràfics
│   ├── create_optimizers.py               # genera els millors optimitzadors i els desa com a .pkl
│   ├── prepare_data.py                    # executa el pipeline de processament de dades
│   └── train_models.py                    # genera els millors predictors i els desa com a .pkl
├── src/airbnb_requirements_optimizer/
│   ├── data/                              # pipeline de preprocessament i particions de les dades
│   ├── helpers/                           # funcions auxiliars
│   ├── optimitzation/                     # definició del problema, interfície, models, avaluació
│   ├── prediction/                        # interfície dels predictors, models, avaluació, persistència
│   └── paths.py                           # rutes
├── tests/                                 # tests amb pytest
├── trained_models/
│   ├── optimizers/                        # optimitzadors en .pkl
│   └── predictors/                        # predictors entrenats en .pkl
├── LICENSE
└── pyproject.toml
```

## Instal·lació

Requereix Python 3.14 o superior i [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Per executar els tests:

```bash
uv run pytest
```

## Ús

1. Descarrega el dataset i desa'l a `data/raw/Cleaned_airbnb_barcelona.csv`.
2. Processa les dades:

   ```bash
   uv run scripts/prepare_data.py
   ```

   Sempre regenera `data/processed/processed_data.csv` i `data/processed/report.json`. Amb `--skip-if-exists` s'omet el processament si el fitxer processat ja existeix.

   Després, construeix la matriu de distàncies entre barris que fan servir els optimitzadors (`data/processed/bcn_distance_matrix.csv`):

   ```bash
   uv run experiments/neighbourhood_distance_matrix.py
   ```

3. Entrena i avalua els predictors de preu:

   ```bash
   uv run scripts/train_models.py
   ```

   Desa els models entrenats com a fitxers .pkl a `trained_models/predictors`, per fer-los servir més endavant. Amb `--skip-if-exists` s'omet el procés si ja hi ha models entrenats en aquesta carpeta.

4. Crea els optimitzadors:

   ```bash
   uv run scripts/create_optimizers.py
   ```

   Crea tots els optimitzadors de `configs/optimizers.yaml` (simulated annealing, algorisme genètic i bayesià) per al predictor `gb_log` i els desa com a `trained_models/optimizers/<optimizer>__<predictor>.pkl`. El predictor ja ha d'estar entrenat (pas 3) i la matriu de distàncies entre barris ha d'existir a `data/processed/bcn_distance_matrix.csv` (pas 2). Després de desar-los, cada optimitzador es comprova resolent una sol·licitud construïda a partir d'un anunci de la partició de test, amb un pressupost del 75% del seu preu predit.

   Opcions principals:

   | Opció | Significat |
   | :--- | :--- |
   | `--predictor NAME` | Predictor de `predictors.yaml` que fan servir els optimitzadors (per defecte `gb_log`). `mean` i `median` es rebutgen, ja que el seu preu no canvia mai. |
   | `--optimizers NAME [NAME ...]` | Crea només aquests optimitzadors (per defecte: tots). |
   | `--params global` | Hiperparàmetres de `configs/optimizers.yaml`: la millor configuració de mitjana sobre tots els predictors a la CV dels optimitzadors (per defecte). |
   | `--params per-predictor` | Hiperparàmetres amb la millor pèrdua de CV per al predictor escollit, llegits de `results/6-Optimizers_CV/cv_summary.csv` (cal haver executat abans `experiments/optimizer_cv_experiments.py`). |
   | `--max-evaluations N` | Consultes de preu permeses per sol·licitud (per defecte 150, igual que al benchmark). |
   | `--time-limit S` | Segons permesos per sol·licitud (per defecte: sense límit). |
   | `--seed N` | Llavor desada als optimitzadors (per defecte: execucions aleatòries). |
   | `--output-dir DIR` | Carpeta de sortida (per defecte `trained_models/optimizers`). |
   | `--no-check` | Omet la sol·licitud de prova després de desar. |

   Per exemple, `uv run scripts/create_optimizers.py --predictor knn_log --optimizers genetic_algorithm --params per-predictor`.

5. Construeix una especificació del problema i resol una sol·licitud:

   L'especificació del problema (`Spec`) es construeix a partir de `configs/spec.yaml`, `configs/data.yaml` i la matriu de barris. Un optimitzador desat ja conté la seva `Spec`, de manera que només cal tornar-la a construir quan canvia `spec.yaml` (i llavors cal tornar a crear els optimitzadors amb el pas 4).

   ```python
   from airbnb_requirements_optimizer import build_spec, load_trained_optimizer

   spec = build_spec("configs/spec.yaml", "configs/data.yaml", "data/processed/bcn_distance_matrix.csv")

   optimizer = load_trained_optimizer("genetic_algorithm", "gb_log")   # també carrega el seu predictor
   values = {...}                                                      # un valor per a cada columna de feature_columns
   weights = {"bedrooms": 3.0, "neighbourhood_gracia": 2.0}            # importància de cada variable (1 si s'omet)

   request = optimizer.make_request(values, budget = 120.0, weights = weights)
   result = optimizer.build(request).optimize()                        # o bé optimizer.optimize(values, 120.0, weights)

   print(result.success, result.prediction, result.relaxation_cost)
   print(optimizer.describe(result, request))                          # {variable: (demanat, proposat)}
   ```

   `values` ha de contenir totes les columnes de variables: les numèriques com a números i les binàries com a 0/1, amb com a màxim una columna activa per grup `choice`. Si un grup `choice` no té cap columna activa (per exemple, no s'ha demanat cap barri), s'accepta qualsevol valor d'aquell grup sense cost.

## Especificació del problema (`configs/spec.yaml`)

| Clau | Significat |
| :--- | :--- |
| `rho` | Part fixa, dins de `[0, 1]`, del cost de canviar una variable numèrica. Canviar-la costa `weight · (rho + (1 - rho) · d)`, on `d` és quant s'apropa al seu límit, normalitzat a `[0, 1]`. |
| `numeric_rules` | Per a cada variable numèrica: el `step` de cada canvi, la `direction` en què es pot relaxar (`down` o `up`) i el `limit` que pot assolir. |
| `binary_groups` | Grups de columnes binàries, seleccionades pel seu `prefix` a `feature_columns`, i el seu `mode`: `choice` (exactament una columna activa, que es pot canviar per una altra; per al barri, el cost depèn de la matriu de distàncies), `remove` (les columnes actives només es poden desactivar, p. ex. els serveis; amb `min_active`/`max_active` opcionals) o `independent` (una sola columna que pot canviar en tots dos sentits). |
| `numeric_relations` | Restriccions entre variables numèriques que tota solució ha de complir, p. ex. `bedrooms <= beds`. |

Cal un grup anomenat `neighbourhood` amb mode `choice`, i les seves columnes han de coincidir amb les files de la matriu de distàncies.

## Optimitzadors desats

Un objecte optimitzador depèn de la sol·licitud (valors demanats, pressupost i pesos), per això el que es desa no és un `Optimizer` sinó un `TrainedOptimizer` (`src/airbnb_requirements_optimizer/optimitzation/persistance.py`), que construeix un `Optimizer` nou per a cada sol·licitud. Cada fitxer `.pkl` desa:

- l'algorisme (`optimizer_class`) i els seus hiperparàmetres (`params`), validats contra el constructor de la classe;
- els límits d'aturada (`max_evaluations`, `max_iterations`, `time_limit`). Per defecte, `max_evaluations` és un límit estricte, com al benchmark: l'optimitzador s'atura just abans de la consulta que el superaria;
- l'especificació del problema (`Spec`), que es torna a validar quan es carrega el fitxer;
- el **nom** del predictor, la llavor i metadades sobre l'origen dels hiperparàmetres (`params_mode`, fitxer d'origen i pèrdua de CV).

El predictor en si no es copia dins del fitxer (un `knn_log` ocupa uns 20 MB): `load_optimizer` / `load_trained_optimizer` el carrega des de `trained_models/predictors` i comprova que les seves columnes coincideixin amb l'ordre de `spec.feature_columns`. Es pot associar un altre predictor amb `load_optimizer(path, predictor = ...)` o `attach_predictor(...)`.

Els optimitzadors també es poden crear sense l'script:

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

Els fitxers tenen una versió de format: si `TrainedOptimizer` canvia de manera incompatible, carregar un fitxer antic genera un error i cal tornar-lo a crear. Com amb qualsevol pickle, només s'han de carregar fitxers de fonts de confiança.

## Pipeline de processament de dades

El pipeline l'executa `scripts/prepare_data.py` i es configura completament des de `configs/data.yaml`. Consta de sis passos:

1. **Columnes i files:** elimina les columnes no utilitzades, comprova que no hi hagi columnes ni `id`s duplicats i elimina les files amb valors nuls o amb la llista de serveis buida.
2. **Tipus:** converteix `price` (text amb `$` i separadors de milers) a decimal, i `bedrooms` i `beds` a enters.
3. **Rangs:** elimina les files amb valors fora dels rangs vàlids.
4. **Variables binàries:** codificació one-hot del barri, el tipus de propietat, el tipus d'habitació i els serveis, amb noms normalitzats i serveis agrupats.
5. **Freqüència mínima:** els tipus de propietat poc freqüents s'agrupen a `property_other` i els serveis poc freqüents s'eliminen.
6. **Ordre de les columnes:** comprova que no falti ni sobri cap columna respecte de `feature_columns` i fixa un ordre determinista.

A cada pas, el pipeline registra la mida de les dades a `data/processed/report.json`, juntament amb les columnes eliminades pel filtre de freqüència.

### Configuració (`configs/data.yaml`)

| Clau | Significat |
| :--- | :--- |
| `raw_path`, `raw_filename` | Ubicació del CSV original. |
| `processed_path`, `processed_filename`, `processed_report` | Fitxers de sortida. |
| `unused_columns` | Columnes que s'eliminen a l'inici del pipeline. |
| `ranges` | Rang vàlid `[min, max]` per columna (`null` vol dir sense límit). |
| `redundant_amenities` | Serveis que es fusionen en una sola columna (nom nou: columnes a fusionar). |
| `unused_amenities` | Serveis que no són rellevants per al model o que no s'han traduït correctament. |
| `min_count_property`, `min_count_amenity` | Nombre mínim de files amb un 1 perquè es conservi una columna de propietat o de servei. |
| `id_column`, `target_column` | Columnes d'identificador i d'objectiu. |
| `feature_columns` | Columnes de variables esperades, en ordre. Aquesta llista és la font de veritat de l'esquema del dataset. |

Totes les rutes de la configuració són relatives a l'arrel del projecte.

`feature_columns` es comprova de manera estricta: si un canvi al pipeline o a la configuració afegeix o elimina una columna, `prepare_data.py` genera un error amb la llista de diferències, i cal actualitzar la llista expressament.

El dataset processat té les columnes `feature_columns + [price]`.

## Resultats

Els experiments desen les seves sortides a `results/`, en carpetes numerades en l'ordre en què es van executar. Aquestes sortides no s'inclouen al repositori: es poden regenerar amb els scripts següents, i els resultats principals estan resumits a `docs/`.

| Carpeta | Contingut |
| :--- | :--- |
| `1-EDA` | Anàlisi exploratòria de les dades (`experiments/data_distribution_analysis.py`). |
| `2-Data_CV` | Validació creuada dels llindars de freqüència del pipeline de dades (`experiments/data_cv_experiments.py`, `experiments/data_cv_visualization.py`). |
| `3-Predictors_CV` | Validació creuada dels hiperparàmetres dels predictors (`experiments/model_cv_experiments.py`). |
| `4-Predictors_Final_Test` | Avaluació final dels predictors a la partició de test (`experiments/model_final_experiments.py`). |
| `6-Optimizers_CV` | Validació creuada dels hiperparàmetres dels optimitzadors (`experiments/optimizer_cv_experiments.py`). |
| `7-Optimizers_VS_Predictors` | Comparació final dels optimitzadors amb cada predictor (`experiments/optimizer_final_experiment.py`). |
| `8-Figures` | Figures utilitzades a la presentació (`scripts/create_graphs_presentation.py`). |

## Documentació

La justificació de cada decisió sobre les dades (columnes excloses, valors atípics, agrupació de serveis, llindars de freqüència) i la descripció del dataset final són a `docs/data_processing.md`.
La descripció, les limitacions i els resultats dels predictors són a `docs/predictors.md`.
La descripció, les limitacions i els resultats dels optimitzadors són a `docs/optimizers.md`.
Totes les decisions del projecte, amb la seva justificació i limitacions, queden registrades a `docs/decision_register.md`.

La documentació de `docs/` està escrita en català.

## Autors

- Oriol Figueras Ollé
- Miguel Arlindo Correia Salgueiro

## Llicència

El codi font es publica sota la [llicència MIT](LICENSE).

El dataset no està cobert per aquesta llicència: es publica a Kaggle sota CC0 i deriva de dades d'[Inside Airbnb](http://insideairbnb.com/), que es comparteixen sota [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
