# Predictors de preu

Documentació dels models utilitzats per predir el preu d'un allotjament a partir de les seves característiques. Tots els predictors comparteixen la interfície de `Predictor` (`base.py`) i es registren a `PREDICTOR_REGISTRY` mitjançant un identificador.

## 1. Models disponibles

### 1.1. Taula resum

| Nom al registre | Classe | Tipus | Escala del target |
|---|---|---|---|
| `mean` | `MeanPredictor` | Baseline constant | preu |
| `median` | `MedianPredictor` | Baseline constant | preu |
| `ridge` | `Ridge` | Lineal regularitzat | preu |
| `ridge_log` | `LogTarget(Ridge)` | Lineal regularitzat | log(preu) |
| `knn` | `KNNPredictor` | Basat en veïns | preu |
| `knn_log` | `LogTarget(KNNPredictor)` | Basat en veïns | log(preu) |
| `random_forest` | `RandomForestPredictor` | Conjunt d'arbres (bagging) | preu |
| `rf_log` | `LogTarget(RandomForestPredictor)` | Conjunt d'arbres (bagging) | log(preu) |
| `gradient_boosting` | `GradientBoostingPredictor` | Conjunt d'arbres (boosting) | preu |
| `gb_log` | `LogTarget(GradientBoostingPredictor)` | Conjunt d'arbres (boosting) | log(preu) |

### 1.2. Interfície comuna (`Predictor`)

- `fit(X, y)`: entrena. `X` pot ser un `DataFrame` o un array; `y` es converteix a `float64`. Si `X` és un `DataFrame`, es guarden els noms de columna.
- `predict(X)`: retorna un array amb una predicció per fila. Valida que el nombre de columnes coincideixi amb l'entrenament i, si `X` és un `DataFrame`, que els noms i l'ordre també coincideixin. Un vector 1-D es tracta com una sola fila.
- Les subclasses només implementen `_fit` i `_predict`, que reben arrays `float64`.

## 2. Implementació dels predictors

### 2.1. Baselines (`MeanPredictor`, `MedianPredictor`)

Predictors constants que ignoren les característiques: donen el mateix preu per a qualsevol allotjament. Serveixen com a referència mínima de qualitat: un model que no els supera no aprèn res útil.

| Classe | Prediu | Atribut després de `fit` |
|---|---|---|
| `MeanPredictor` | La mitjana del preu d'entrenament. | `mean` |
| `MedianPredictor` | La mediana del preu d'entrenament. | `median` |

No tenen paràmetres.

### 2.2. Transformació del target (`LogTarget`)

Embolcall que fa que qualsevol predictor aprengui sobre `log(preu)` en lloc de sobre el preu. S'usa al registre així:

```python
"ridge_log": lambda **p: LogTarget(Ridge(**p)),
"rf_log": lambda **p: LogTarget(RandomForestPredictor(**p)),
"gb_log": lambda **p: LogTarget(GradientBoostingPredictor(**p)),
```

Els paràmetres que es passen a la fàbrica van al model intern.

El que es modifica son els mètodes `fit` i `predict`: 

- `fit(X, y)`: entrena el model intern amb `log(y)`. Per tant, els valors del target han de ser estrictament positius.
- `predict(X)`: calcula la predicció del model intern i li aplica `exp` per tornar a l'escala de preu. Per al codi que usa el predictor, sigui una validació creuada o un optimitzador, el comportament és el d'un predictor de preu normal.

La decisió d'entrenar els predictors sobre el logaritme del preu es documenta al *Decision Register*, a l'entrada **D-004**. La interpretació de les prediccions resultants es descriu a l'apartat 5.1.

### 2.3. Regressió Ridge (`Ridge`)

Regressió lineal amb penalització L2 sobre els coeficients, resolta mitjançant la forma tancada de les equacions normals. El target es modela com una combinació lineal de les característiques, i la penalització encongeix els coeficients per reduir la variància i estabilitzar l'ajust.

**Funcionament**

1. S'estandarditzen totes les columnes de `X` utilitzant la mitjana i la desviació estàndard calculades sobre les dades d'entrenament: `Z = (X - μ) / σ`. Les columnes constants (`σ = 0`) s'assignen a `σ = 1` per evitar divisions per zero.
2. Es calcula la mitjana del target d'entrenament, `ȳ`, que s'utilitza com a terme independent.
3. Es resol el sistema d'equacions normals regularitzat:

   `(ZᵀZ + α·I) w = Zᵀ(y − ȳ)`

   La resolució es fa amb `np.linalg.solve`.
4. La predicció es calcula com:

   `Z·w + ȳ`

L'estandardització evita que les diferents escales de les variables condicionin la penalització: aquesta actua sobre els coeficients de les variables estandarditzades.

El terme independent no es penalitza, ja que es calcula separadament a partir de la mitjana del target. La penalització L2 actua únicament sobre els coeficients (`w`).

### 2.4. K veïns més propers (`KNNPredictor`)

Prediu el preu d'un allotjament a partir dels preus dels `k` allotjaments d'entrenament més semblants. Segons el tipus de ponderació seleccionat, calcula la mitjana simple dels preus dels veïns o una mitjana ponderada per la seva distància.

**Funcionament**

1. Durant l'entrenament es detecten les columnes no binàries (les que contenen algun valor diferent de 0 i 1) i s'estandarditzen utilitzant la mitjana i la desviació estàndard calculades sobre les dades d'entrenament. Les variables binàries no s'escalen, ja que estandarditzar-les podria donar un pes excessiu a les categories poc freqüents.
2. Durant la predicció es calcula, de manera vectoritzada, la distància euclidiana al quadrat entre cada observació de consulta i tots els exemples d'entrenament. A continuació, se seleccionen els `k` veïns més propers amb `argpartition`, sense necessitat d'ordenar totes les distàncies.
3. La predicció es calcula a partir dels preus dels veïns seleccionats. Amb `weight="uniform"`, tots tenen el mateix pes; amb `weight="distance"`, els pesos són inversament proporcionals a la distància.

No hi ha una fase d'entrenament pròpiament dita: `fit` només guarda les dades d'entrenament després d'aplicar-hi l'escalat. La major part del cost computacional es concentra en `predict`, ja que cal calcular les distàncies respecte de tots els exemples d'entrenament.

**Paràmetres**

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `k` | 10 | Nombre de veïns considerats. Valors petits produeixen prediccions més locals i potencialment més sorolloses; valors grans suavitzen les prediccions. |
| `weight` | `"uniform"` | Tipus de ponderació dels veïns. `"uniform"` assigna el mateix pes a tots els veïns, mentre que `"distance"` pondera més els veïns més propers. |
| `chunk` | 512 | Nombre de files de consulta processades simultàniament. Només afecta l'ús de memòria i el temps d'execució, no el resultat.

### 2.5. Components interns dels models basats en arbres

`FeatureBinner` i `RegressionTree` són components interns de `tree.py`, compartits per `RandomForestPredictor` i `GradientBoostingPredictor`. No són predictors independents ni apareixen al registre de models.

#### `FeatureBinner`

Transforma cada columna en codis de tipus `uint8` que representen intervals o categories (*bins*). Les columnes amb com a màxim `max_bins` valors diferents es codifiquen sense pèrdua d'informació; la resta es discretitzen mitjançant quantils.

La discretització es calcula durant l'entrenament i s'ha de reutilitzar durant la predicció per mantenir els mateixos intervals.

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `max_bins` | 32 | Nombre màxim de bins per columna (entre 2 i 255). |

#### `RegressionTree`

Arbre de regressió que utilitza l'error quadràtic com a criteri per seleccionar els talls. A cada node avalua simultàniament els talls candidats de les columnes seleccionades mitjançant histogrames, construïts amb `bincount` i sumes acumulades.

Els talls es defineixen com `bin ≤ b`. S'escull el que produeix la màxima reducció de la suma d'errors quadràtics. La predicció de cada fulla és la mitjana dels valors de `y` de les mostres que hi arriben.

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `max_depth` | `None` | Profunditat màxima de l'arbre (l'arrel té profunditat 0). `None` indica que no hi ha límit. |
| `min_samples_leaf` | 1 | Nombre mínim de mostres que ha de contenir cadascun dels dos fills d'un tall. |
| `max_features` | `None` | Nombre de columnes candidates per node: un enter indica el nombre de columnes, un decimal n'indica la fracció i `None` indica que s'utilitzen totes. Si cap de les columnes seleccionades permet fer un tall, es proven les restants abans de declarar el node com a fulla. |
| `min_gain` | 0.0 | Reducció mínima de l'error quadràtic necessària per acceptar un tall. |

El mètode `fit(Xb, y, sample_idx, rng, n_bins)` rep la matriu de característiques ja discretitzada (`Xb`). El paràmetre `sample_idx` permet indicar els índexs de les mostres que s'utilitzaran per entrenar l'arbre, incloent-hi índexs repetits en el cas del mostreig bootstrap.

Després de l'entrenament, l'arbre exposa els atributs `depth`, `n_nodes` i `feature_importances`.

### 2.6. Random forest (`RandomForestPredictor`)

Conjunt de `n_trees` arbres de regressió, entrenats independentment. Cada arbre s'entrena sobre una mostra bootstrap de les dades i utilitza un subconjunt aleatori de columnes candidates a cada node. La predicció del conjunt és la mitjana de les prediccions de tots els arbres.

El mostreig bootstrap i la selecció aleatòria de variables introdueixen diversitat entre els arbres. Aquesta decorrelació fa que l'agregació de les prediccions redueixi la variància del model.

**Paràmetres**

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `n_trees` | 100 | Nombre d'arbres. Augmentar-lo tendeix a reduir la variància, amb rendiments decreixents, però també incrementa el temps d'entrenament i de predicció. |
| `max_depth` | `None` | Profunditat màxima de cada arbre. |
| `min_samples_leaf` | 3 | Nombre mínim de mostres que ha de contenir cadascun dels dos fills d'un tall. Valors més grans produeixen arbres més petits i prediccions més suaus. |
| `max_features` | 0.33 | Nombre o fracció de columnes candidates a cada node. Valors més baixos augmenten la diversitat i la decorrelació entre els arbres. |
| `max_bins` | 32 | Nombre màxim de bins per columna. Vegeu `FeatureBinner`. |
| `bootstrap` | `True` | Indica si cada arbre s'entrena amb una mostra bootstrap de la mateixa mida que el conjunt d'entrenament. Si és `False`, tots els arbres utilitzen totes les files. |
| `oob` | `False` | Si és `True` i s'utilitza bootstrap, calcula `oob_prediction`: per a cada fila, la mitjana de les prediccions dels arbres que no han utilitzat aquella fila en l'entrenament. Permet obtenir una estimació de l'error sense reservar un conjunt de validació específic. |
| `seed` | 0 | Llavor del generador aleatori. Amb les mateixes dades i configuració, permet reproduir els resultats. |

**Atributs després de `fit`:** `trees`, `binner` i `feature_importances`, que recull la reducció de l'error atribuïda a cada columna, normalitzada. Si `oob=True`, també es genera `oob_prediction`.

**Notes d'implementació i rendiment**

- El cost d'entrenament depèn principalment del nombre de nodes dels arbres. Limitar `max_depth` i augmentar `min_samples_leaf` redueix la complexitat dels arbres i el temps d'entrenament, tot i que pot afectar la precisió.
- La predicció és relativament ràpida. En les proves del projecte, s'ha situat en l'ordre de centèsimes de segon per a aproximadament 1.000 files, un aspecte rellevant per a l'ús del model dins de l'optimitzador.

### 2.7. Gradient boosting (`GradientBoostingPredictor`)

Implementació de *gradient boosting* segons l'algorisme de Friedman, amb pèrdua quadràtica, reducció de pas (*shrinkage*) i submostreig de files (*stochastic gradient boosting*). El model es construeix seqüencialment: cada arbre intenta corregir els errors de predicció de l'ensemble acumulat fins a l'etapa anterior.

**Funcionament**

1. S'inicialitza el model amb la mitjana del target d'entrenament: \(F_0 = \operatorname{mitjana}(y)\).
2. A cada etapa \(m\), es calculen els residus \(r = y - F_{m-1}(X)\), que corresponen al gradient negatiu de la pèrdua quadràtica. S'entrena un arbre de regressió per aproximar aquests residus, utilitzant una submostra de les files d'entrenament.
3. S'actualitza la predicció acumulada incorporant les prediccions de l'arbre, multiplicades pel factor de reducció de pas:
   \[
   F_m(X) = F_{m-1}(X) + \text{learning\_rate}\cdot T_m(X)
   \]
   on \(T_m\) representa l'arbre de l'etapa \(m\).
4. La predicció final és la inicialització més la suma de les contribucions de tots els arbres:
   \[
   \hat{y}(X) = F_0 + \text{learning\_rate}\sum_{m=1}^{M}T_m(X)
   \]

**Paràmetres**

| Paràmetre | Per defecte | Descripció |
|---|---:|---|
| `n_estimators` | 200 | Nombre màxim d'etapes (arbres) de l'ensemble. |
| `learning_rate` | 0.1 | Factor que controla la contribució de cada arbre. Valors més petits redueixen el pes de cada etapa i habitualment requereixen més arbres. |
| `max_depth` | 4 | Profunditat màxima de cada arbre. Els arbres poc profunds (per exemple, de profunditat 3 a 6) tendeixen a capturar interaccions més simples. |
| `min_samples_leaf` | 5 | Nombre mínim de mostres que ha de contenir cadascun dels dos fills d'un tall. |
| `subsample` | 0.8 | Fracció de files seleccionades sense reemplaçament per entrenar cada arbre. Un valor d'1.0 utilitza totes les files. |
| `max_features` | `None` | Nombre de columnes candidates per node. La interpretació és la mateixa que a `RegressionTree`. |
| `max_bins` | 32 | Nombre màxim de bins per columna. Vegeu `FeatureBinner`. |
| `n_iter_no_change` | None | Si es defineix, activa l'aturada anticipada. L'entrenament s'atura quan l'error quadràtic sobre les files de validació no millora durant el nombre d'etapes indicat. L'ensemble es retalla per conservar només els arbres fins a l'etapa amb el millor resultat de validació. |
| `validation_fraction` | 0.1 | Fracció de les files d'entrenament reservada aleatòriament per a la validació quan s'activa l'aturada anticipada. |
| `seed` | 0 | Llavor del generador de nombres aleatoris, que permet reproduir el submostreig i la partició de validació. |

Atributs després de fit: `trees`, `f0`, `n_estimators` (nombre efectiu d'etapes), `binner` i `feature_importances`. Quan s'activa l'aturada anticipada, també es disposa de `val_mse`, que conté el millor error quadràtic obtingut sobre les files de validació.

**Consideracions**

- `learning_rate` i `n_estimators` estan relacionats: reduir el factor de pas acostuma a requerir més etapes per assolir un nivell de predicció similar. La combinació dels dos paràmetres condiciona tant l'ajust com la capacitat de generalització.
- Si s'activa l'aturada anticipada, les files reservades per a validació no s'utilitzen per entrenar els arbres. Per tant, aquest ajust no és directament comparable amb un altre entrenat amb totes les files, encara que la resta de paràmetres coincideixin.
- El cost d'entrenament augmenta amb el nombre d'etapes i la complexitat dels arbres. La predicció, en canvi, requereix sumar les prediccions dels arbres construïts.

## 3. Validació creuada i selecció d'hiperparàmetres

### 3.1. Configuració dels experiments

Els experiments utilitzen el dataset processat descrit al document *Data processing* (19.710 registres i 188 variables predictores), generat amb els llindars de freqüència seleccionats a l'entrada **D-009** del *Decision Register*.

La validació creuada s'executa sobre el conjunt d'entrenament, després de separar un 20% de les dades per reservar-les com a conjunt de test. La partició es fa amb `train_test_split`, utilitzant `random_state=42`.

Sobre el conjunt d'entrenament s'aplica una validació creuada de 5 particions (*5-fold cross-validation*), amb barreja prèvia de les observacions (`shuffle=True`) i llavor aleatòria 42. A cada iteració, quatre particions s'utilitzen per entrenar el predictor i la restant per avaluar-ne les prediccions. El procediment es repeteix fins que totes les observacions han format part d'una partició de validació. Aquest protocol es documenta al *Decision Register*, a l'entrada **D-013**.

S'avaluen els predictors `ridge_log`, `knn_log`, `rf_log` i `gb_log`, així com els predictors constants `mean` i `median`, que serveixen com a referència. Els hiperparàmetres dels predictors entrenables s'avaluen mitjançant les graelles de cerca que es detallen a l'apartat 3.2. La selecció d'aquests predictors es documenta al *Decision Register*, a l'entrada **D-012**.

La mètrica principal per comparar les configuracions és l'error absolut mitjà (MAE), calculat sobre l'escala original del preu, en dòlars. La selecció dels hiperparàmetres es basa en aquesta mètrica, tal com es justifica al *Decision Register*, a l'entrada **D-014**. També es calculen altres mètriques per obtenir una visió més completa del comportament dels predictors:

- **RMSE**: penalitza especialment els errors de predicció grans.
- **Median AE**: mesura la mediana dels errors absoluts i és menys sensible als valors extrems que el MAE.
- **MAPE**: expressa l'error absolut com a percentatge del preu real.
- **R²**: mesura la proporció de variabilitat del target explicada pel model.
- **Within 20%**: indica la proporció de prediccions que es troben dins d'un marge del 20% respecte del preu real.
- **Under rate**: mesura la proporció de prediccions inferiors al preu real. És especialment rellevant en aquest projecte, ja que infravalorar el preu es considera un error més costós que sobreestimar-lo.
- **Median log residue**: mesura la mediana dels residus en escala logarítmica i permet analitzar possibles biaixos sistemàtics en aquesta escala.

El conjunt de test es manté separat durant tot aquest procés i no intervé ni en l'avaluació de les configuracions ni en la selecció d'hiperparàmetres. Es reserva per a l'avaluació final dels models seleccionats.

### 3.2. Espai de cerca d'hiperparàmetres

L'espai de cerca es defineix mitjançant graelles de valors per als hiperparàmetres de cada predictor. Les configuracions avaluades són les especificades a `ALL_MODELS` del fitxer `predictor_cv_experiments.py`.

Les graelles s'han ampliat progressivament durant els experiments: quan la millor configuració es trobava en un extrem de l'interval provat per a un hiperparàmetre, s'hi afegien valors en aquella direcció. Aquest criteri i les seves limitacions es documenten al *Decision Register*, a l'entrada **D-015**.

El procés s'ha pogut dur a terme en diverses execucions. El sistema desa els resultats de cada configuració i permet reprendre la validació creuada posteriorment, recalculant les mètriques i els resultats sense alterar els experiments ja completats. Això ha permès ampliar les graelles de cerca de manera incremental.

Les graelles finals utilitzades per a cada predictor són les següents:

| Predictor | Hiperparàmetre | Valors provats | Configuracions |
|---|---|---|---:|
| `mean` | — | Sense hiperparàmetres | 1 |
| `median` | — | Sense hiperparàmetres | 1 |
| `ridge_log` | `alpha` | 0.01, 0.1, 1, 10, 100, 250, 500, 750, 1.000, 1.500, 5.000, 10.000 | 12 |
| `knn_log` | `k` | 1–40 (tots els enters) | 40 |
| `rf_log` | `n_trees` | 2, 3, 5, 10, 12, 25, 50, 100 | |
| | `max_depth` | 4, 6, 8, 12, 14, 16 | |
| | `min_samples_leaf` | 1, 3, 5, 7, 10 | |
| | `seed` | 42 | **240** |
| `gb_log` | `n_estimators` | 100, 200, 300, 400 | |
| | `learning_rate` | 0.05, 0.1, 0.2, 0.3, 0.4 | |
| | `max_depth` | 3, 4, 5, 6, 7 | |
| | `subsample` | 0.25, 0.35, 0.45, 0.5, 0.65, 0.75, 0.85, 0.9 | |
| | `seed` | 42 | **800** |

En els models basats en arbres, `seed` es manté fix a 42 (`GLOBAL_SEED`) i no forma part de la combinació de valors explorada. Les configuracions de `rf_log` i `gb_log` corresponen al producte cartesià dels valors dels seus hiperparàmetres.

En total, s'avaluen **1.094 configuracions**: 1.092 configuracions de models entrenables i les dues referències (`mean` i `median`).

### 3.3. Resultats de la validació creuada

#### 3.3.1. Regla de selecció i configuracions escollides

Per a cada predictor no s'escull directament la configuració amb el MAE mitjà més baix, sinó que s'aplica la **regla d'un error estàndard aparellada**: es consideren equivalents les configuracions la diferència de MAE de les quals amb la millor no supera un error estàndard, calculat sobre les diferències fold a fold, i d'entre les equivalents s'escull la més simple. La regla es documenta al *Decision Register*, a l'entrada **D-016**.

| Predictor | Configuració escollida | MAE ($) | Millor configuració | MAE ($) | Equivalents (1 SE) |
|---|---|---:|---|---:|---:|
| `ridge_log` | `alpha=500` | 71.52 | `alpha=250` | 71.52 | 3 / 12 |
| `knn_log` | `k=2` | 42.97 | `k=2` | 42.97 | 1 / 40 |
| `rf_log` | `n_trees=10, max_depth=16, min_samples_leaf=1` | 54.47 | `n_trees=50`, resta igual | 54.00 | 4 / 240 |
| `gb_log` | `n_estimators=300, learning_rate=0.2, max_depth=6, subsample=0.85` | 53.40 | `n_estimators=400, learning_rate=0.2, max_depth=7, subsample=0.65` | 51.93 | 12 / 800 |

La regla té un cost en precisió petit (0.5 $ en el random forest i 1.5 $ en el gradient boosting) a canvi de models més lleugers: el random forest passa de 50 a 10 arbres, cosa que redueix cinc vegades el temps de predicció, rellevant per a l'optimitzador, que fa centenars de consultes per sol·licitud.

#### 3.3.2. Efecte dels hiperparàmetres

Per a cada valor d'un hiperparàmetre es mostra el millor MAE mitjà ($) obtingut combinant-lo amb la resta de la graella.

**`ridge_log`**: la regularització pràcticament no té efecte. El MAE es manté entre 71.52 i 71.57 $ per a tots els valors d'`alpha` entre 0.01 i 1.000, i només empitjora amb penalitzacions molt fortes (72.41 $ amb 5.000 i 73.30 $ amb 10.000). Amb moltes més observacions que variables (188), la solució de mínims quadrats ja és estable i la penalització L2 no aporta res. La limitació del model no és la variància sinó el biaix: una relació lineal en `log(preu)` no captura les interaccions entre variables.

**`knn_log`**: el millor resultat s'obté amb molt pocs veïns.

| `k` | 1 | 2 | 3 | 4 | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MAE ($) | 46.75 | **42.97** | 44.22 | 46.35 | 47.45 | 52.28 | 57.30 | 61.86 | 66.31 | 68.00 |

El MAE empitjora de manera monòtona a partir de `k=2`. Un òptim tan local indica que el preu d'un allotjament s'explica millor pels pocs allotjaments més semblants que per una mitjana sobre un veïnatge ampli. L'apartat 4.3 comprova quina part d'aquest efecte es deu a allotjaments duplicats.

**`rf_log`**:

| `max_depth` | 4 | 6 | 8 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| MAE ($) | 70.76 | 66.69 | 62.35 | 56.97 | 55.63 | **54.00** |

| `min_samples_leaf` | 1 | 3 | 5 | 7 | 10 |
|---|---:|---:|---:|---:|---:|
| MAE ($) | **54.00** | 57.39 | 59.62 | 62.10 | 63.55 |

| `n_trees` | 2 | 3 | 5 | 10 | 12 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MAE ($) | 58.77 | 56.74 | 55.28 | 54.47 | 54.65 | 54.11 | **54.00** | 54.16 |

El rendiment millora sempre que els arbres són més complexos (més profunds i amb fulles més petites), i el millor valor es troba als extrems de la graella (`max_depth=16`, `min_samples_leaf=1`). En canvi, el nombre d'arbres s'estabilitza a partir de 10: més arbres redueixen la variància de l'ensemble però no el biaix de cada arbre.

**`gb_log`**:

| `max_depth` | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|
| MAE ($) | 56.42 | 54.14 | 53.53 | 53.16 | **51.93** |

| `learning_rate` | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---:|---:|---:|---:|---:|
| MAE ($) | 53.16 | 52.44 | **51.93** | 52.97 | 54.62 |

| `n_estimators` | 100 | 200 | 300 | 400 |
|---|---:|---:|---:|---:|
| MAE ($) | 53.72 | 52.38 | 52.05 | **51.93** |

| `subsample` | 0.25 | 0.35 | 0.45 | 0.5 | 0.65 | 0.75 | 0.85 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MAE ($) | 54.37 | 54.30 | 53.93 | 53.50 | **51.93** | 52.59 | 52.44 | 52.65 |

El `learning_rate` i el `subsample` tenen un òptim interior (0.2 i entre 0.65 i 0.85), mentre que la profunditat i el nombre d'etapes milloren fins a l'extrem de la graella, amb rendiments decreixents en el cas de les etapes. Igual que en el random forest, el model guanya amb arbres més profunds.

Tant en `rf_log` (`max_depth`) com en `gb_log` (`max_depth`, `n_estimators`) el millor valor continua a l'extrem superior de la graella. No es pot descartar que valors més grans millorin lleugerament el MAE de validació (limitació recollida a l'entrada **D-015** del *Decision Register*). La tendència és la mateixa que la del `k` petit del KNN: els models més flexibles, capaços d'ajustar-se a grups petits d'allotjaments, són els que obtenen millors resultats.

### 3.4. Comparació dels predictors

#### 3.4.1. Mètriques de les configuracions escollides

Mitjana sobre els 5 folds (entre parèntesis, la desviació estàndard del MAE entre folds):

| Predictor | MAE ($) | RMSE ($) | Median AE ($) | MAPE | R² | Within 20% | Under rate | Median log residue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mean` | 114.73 (7.32) | 427.27 | 76.67 | 1.630 | −0.001 | 0.123 | 0.201 | −0.710 |
| `median` | 91.06 (9.52) | 432.14 | 30.20 | 0.665 | −0.024 | 0.203 | 0.485 | −0.013 |
| `ridge_log` | 71.52 (8.79) | 397.50 | 19.25 | 0.438 | 0.136 | 0.328 | 0.469 | −0.037 |
| `rf_log` | 54.47 (7.61) | 304.03 | 15.88 | 0.369 | 0.495 | 0.407 | 0.470 | −0.028 |
| `gb_log` | 53.40 (6.57) | 284.18 | 15.31 | **0.357** | 0.559 | 0.423 | 0.479 | −0.018 |
| `knn_log` | **42.97** (4.13) | **204.65** | **15.24** | 0.412 | **0.770** | **0.425** | 0.507 | 0.000 |

MAE per fold:

| Fold | `mean` | `median` | `ridge_log` | `rf_log` | `gb_log` | `knn_log` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 124.57 | 103.73 | 83.70 | 64.34 | 63.85 | 47.31 |
| 1 | 113.00 | 88.85 | 69.97 | 57.00 | 50.70 | 40.48 |
| 2 | 110.32 | 84.18 | 64.49 | 45.97 | 48.55 | 41.35 |
| 3 | 119.53 | 97.74 | 76.86 | 57.39 | 55.69 | 47.36 |
| 4 | 106.23 | 80.82 | 62.57 | 47.63 | 48.18 | 38.36 |

#### 3.4.2. Anàlisi

**Tots els models entrenables superen les referències.** Fins i tot el `ridge_log` redueix el MAE un 21% respecte de la mediana constant, i els models no lineals el redueixen entre un 40% i un 53%. L'ordre `mean` > `median` > `ridge_log` > {`rf_log`, `gb_log`} > `knn_log` es repeteix en els 5 folds, de manera que no depèn de la partició.

**Random forest i gradient boosting són equivalents.** El `gb_log` té un MAE mitjà 1 $ inferior, però el `rf_log` és millor en 2 dels 5 folds (2 i 4). La diferència queda per sota de la variabilitat entre folds, i en aquesta validació no es pot afirmar que un sigui millor que l'altre.

**El KNN guanya en totes les particions, però només en algunes mètriques.** El `knn_log` és el millor en MAE, RMSE i R² en tots els folds, amb un marge de 10 $ de MAE respecte dels arbres. En canvi:

- En **error relatiu** perd: el seu MAPE (0.412) és pitjor que el del gradient boosting (0.357) i el del random forest (0.369).
- En l'**allotjament típic** empata: la mediana de l'error absolut és pràcticament igual per als tres models no lineals (15.2–15.9 $), i el percentatge de prediccions dins del ±20% també (0.41–0.43).

Per tant, l'avantatge del KNN no prové dels allotjaments habituals, sinó de la **cua de preus alts**, que és la que domina el MAE i, sobretot, l'RMSE i l'R² en escala de preu.

**La distribució del preu té una cua molt llarga.** En els models entrenables, l'RMSE és unes 5 vegades el MAE (entre 4.8 i 5.6), i l'R² en escala de preu del model lineal és només de 0.14 malgrat que el MAE millora clarament respecte de les referències. Unes poques observacions molt cares concentren gran part de l'error quadràtic. Per això el MAE (escala de preu) és la mètrica de selecció, però la Median AE i el MAPE descriuen millor el comportament en l'allotjament típic.

**Cap model té biaix en escala logarítmica.** La mediana del residu logarítmic és pràcticament zero (entre −0.04 i 0.00), i la *under rate* és propera al 50% en tots els models amb `LogTarget`. Aquest comportament és l'esperat d'un model entrenat sobre `log(preu)`, i té conseqüències per a l'optimitzador (apartat 5.2).

#### 3.4.3. Possibles duplicats entre entrenament i validació

Alguns resultats feien pensar que part de les observacions de validació podien tenir un allotjament idèntic a l'entrenament (el mateix allotjament publicat diverses vegades, o diversos allotjaments iguals del mateix amfitrió): el KNN amb un sol veí ja obté un R² de 0.71, el seu avantatge es concentra en els preus extrems, i els arbres milloren sempre que poden ajustar-se a fulles d'una sola mostra. Si fos així, la validació amb particions aleatòries premiaria recordar allotjaments ja vistos més que generalitzar.

L'avaluació sobre el conjunt de test (apartat 4.3) mostra que els duplicats exactes són pocs (un 5.5% de les observacions de test) i que, per tant, no expliquen el bon rendiment general dels models més locals. Sí que expliquen, però, l'avantatge del KNN sobre el gradient boosting en el test.

## 4. Avaluació final sobre el conjunt de test

### 4.1. Protocol

El 20% de les dades reservat a l'apartat 3.1 no s'ha utilitzat en cap de les validacions creuades, ni en la dels predictors ni en la dels optimitzadors. S'utilitza una sola vegada per estimar l'error de les configuracions escollides sobre dades no vistes:

1. Cada predictor s'entrena amb la configuració escollida (taula de l'apartat 3.3.1) sobre **tot** el conjunt d'entrenament.
2. S'avalua sobre el conjunt de test amb les mateixes mètriques que la validació creuada.
3. Per al MAE es calcula un interval de confiança del 95% per *bootstrap* (2.000 remostrejos de les files de test), i l'interval de la diferència aparellada respecte del millor model. Si aquest interval conté el zero, la diferència no és significativa.
4. Es repeteix l'avaluació excloent les observacions de test amb un bessó exacte a l'entrenament (apartat 4.3).

El protocol d'avaluació final es documenta al *Decision Register*, a l'entrada **D-017**, i el tractament dels duplicats exactes a l'entrada **D-018**.

### 4.2. Resultats

Mètriques sobre les 3.942 observacions del conjunt de test, amb els models entrenats sobre les 15.768 observacions d'entrenament. Entre claudàtors, l'interval de confiança del 95% del MAE per *bootstrap*.

| Predictor | MAE ($) [IC 95%] | RMSE ($) | Median AE ($) | MAPE | R² | Within 20% | Under rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean` | 107.92 [96.13, 120.63] | 399.15 | 77.50 | 1.623 | −0.000 | 0.135 | 0.194 |
| `median` | 84.40 [72.27, 97.36] | 403.45 | 30.00 | 0.663 | −0.022 | 0.202 | 0.482 |
| `ridge_log` | 64.20 [53.41, 75.92] | 361.46 | 19.27 | 0.428 | 0.180 | 0.334 | 0.471 |
| `rf_log` | 47.29 [39.63, 55.55] | 257.38 | 15.37 | 0.369 | 0.584 | 0.423 | 0.472 |
| `gb_log` | 42.86 [36.90, 49.50] | 207.26 | 14.90 | **0.341** | 0.730 | 0.436 | 0.489 |
| `knn_log` | **41.37** [36.00, 47.45] | **189.95** | **14.70** | 0.416 | **0.773** | **0.441** | 0.502 |

Diferència aparellada de MAE respecte del millor model (`knn_log`), amb el mateix *bootstrap*:

| Predictor | Diferència ($) | IC 95% | Significativa |
|---|---:|---:|:---:|
| `gb_log` | +1.49 | [−2.73, 6.03] | No |
| `rf_log` | +5.92 | [0.77, 12.10] | Sí |
| `ridge_log` | +22.83 | [14.20, 32.91] | Sí |
| `median` | +43.03 | [33.16, 54.39] | Sí |
| `mean` | +66.55 | [56.55, 77.46] | Sí |

Comparació del MAE ($) entre la validació creuada i el test:

| Predictor | Validació creuada | Test | Diferència |
|---|---:|---:|---:|
| `mean` | 114.73 | 107.92 | −6.81 |
| `median` | 91.06 | 84.40 | −6.66 |
| `ridge_log` | 71.52 | 64.20 | −7.32 |
| `rf_log` | 54.47 | 47.29 | −7.18 |
| `gb_log` | 53.40 | 42.86 | −10.54 |
| `knn_log` | 42.97 | 41.37 | −1.60 |

**L'ordre dels models es manté**, però el KNN i el gradient boosting queden empatats: la diferència d'1.49 $ no és significativa. El random forest és significativament pitjor que el KNN, i el `ridge_log` i les referències ho són clarament.

**Tots els models tenen un error de test inferior al de validació.** Com que les referències constants també milloren uns 7 $, gran part de la diferència es deu al conjunt de test, que té menys preus extrems que els folds de validació, i no als models. Descomptant aquest efecte, el gradient boosting és el que més millora (uns 3–4 $ més que la resta), i el KNN el que menys. Una explicació possible és que el gradient boosting aprofita millor l'augment de dades d'entrenament (15.768 observacions en lloc de les ~12.600 de cada fold), però el test no permet confirmar-ho.

### 4.3. Duplicats i error sobre allotjaments nous

| | Valor |
|---|---:|
| Observacions de test amb un bessó exacte a l'entrenament | 216 de 3.942 (5.5%) |
| … de les quals amb el mateix preu | 152 (70%) |
| Observacions d'entrenament duplicades dins del mateix entrenament | 885 de 15.768 (5.6%) |

Els duplicats exactes són pocs. En canvi, el seu pes en la comparació no és menyspreable, perquè són sobretot allotjaments cars (sobre aquestes observacions, la mitjana constant s'equivoca 242 $ de mitjana, més del doble que sobre la resta):

| Predictor | MAE test complet ($) | MAE sense bessons ($) | MAE només bessons ($) |
|---|---:|---:|---:|
| `mean` | 107.92 | 100.14 | 242.24 |
| `median` | 84.40 | 75.90 | 230.97 |
| `ridge_log` | 64.20 | 56.59 | 195.52 |
| `rf_log` | 47.29 | 48.18 | 32.01 |
| `gb_log` | 42.86 | **42.10** | 56.05 |
| `knn_log` | **41.37** | 43.19 | **10.07** |

Sobre els allotjaments amb bessó, el KNN gairebé copia el preu (10 $ d'error mitjà), com és d'esperar d'un model que prediu a partir dels veïns més propers. Si s'exclouen aquestes observacions, l'ordre entre els dos millors s'inverteix: el gradient boosting passa a ser el millor, tot i que la diferència (−1.09 $, IC 95% [−5.44, 3.54]) tampoc és significativa.

En resum, la hipòtesi de l'apartat 3.4.3 només es confirma parcialment: els duplicats exactes no expliquen el bon rendiment general del KNN, però sí que expliquen el seu petit avantatge sobre el gradient boosting en el test. Per a allotjaments nous, **KNN i gradient boosting són equivalents** en MAE, i el gradient boosting és clarament millor en error relatiu (MAPE de 0.341 davant de 0.416). La comprovació només considera duplicats exactes, una limitació recollida a l'entrada **D-018** del *Decision Register*.

### 4.4. Error per franja de preu

MAE ($) per franja de preu real (quantils del conjunt de test):

| Franja de preu ($) | Observacions | `ridge_log` | `rf_log` | `gb_log` | `knn_log` |
|---|---:|---:|---:|---:|---:|
| 8–40 | 1.094 | 14.4 | 13.2 | **11.5** | 15.6 |
| 40–65 | 946 | 17.8 | 15.0 | **14.9** | 18.3 |
| 65–114 | 917 | 31.5 | 28.0 | **27.4** | 30.0 |
| 114–200 | 636 | 48.8 | **40.0** | 40.9 | 44.3 |
| 200–705 | 309 | 159.8 | 117.4 | 111.1 | **107.1** |
| 705–8.000 (1% més car) | 40 | 2779.8 | 1760.7 | 1421.2 | **997.0** |

Mediana del quocient entre preu predit i preu real per franja (1 = sense biaix):

| Franja de preu ($) | `ridge_log` | `rf_log` | `gb_log` | `knn_log` |
|---|---:|---:|---:|---:|
| 8–40 | 1.36 | 1.33 | 1.26 | 1.23 |
| 40–65 | 1.00 | 0.98 | 0.99 | 1.00 |
| 65–114 | 1.02 | 1.02 | 0.98 | 0.99 |
| 114–200 | 0.81 | 0.85 | 0.88 | 0.92 |
| 200–705 | 0.55 | 0.67 | 0.73 | 0.76 |
| 705–8.000 | 0.15 | 0.25 | 0.52 | 0.64 |

- **El gradient boosting és el millor en els allotjaments fins a 114 $**, que són el 75% del conjunt de test. El KNN només és el millor en el 9% més car.
- **L'1% més car concentra entre un 25% i un 44% de tot l'error absolut**, segons el model: un 44% en el `ridge_log`, un 38% en el `rf_log`, un 34% en el `gb_log` i un 25% en el `knn_log`. Per això el MAE global està tan influït per uns pocs allotjaments, i per això el KNN, que és el que millor reprodueix els preus extrems, surt tan ben parat en MAE, RMSE i R².
- **Tots els models tendeixen cap al preu típic.** Sobreestimen els allotjaments barats (un 23–36% en la franja més barata) i subestimen els cars, cada cop més com més car és l'allotjament. És l'efecte de regressió cap a la mediana propi de qualsevol model de regressió, accentuat pel `LogTarget`. El `ridge_log` és el més afectat: en l'1% més car prediu, en mediana, un 15% del preu real.

## 5. Consideracions sobre les prediccions

### 5.1. Interpretació de les prediccions amb transformació logarítmica

Un model entrenat sobre `log(preu)` amb pèrdua quadràtica aproxima la mitjana condicionada del logaritme, `E[log y | x]`. En desfer la transformació amb `exp`, la predicció és la **mitjana geomètrica** dels preus d'allotjaments semblants, no la mitjana aritmètica. Si els residus en escala logarítmica són aproximadament simètrics, la mitjana geomètrica coincideix amb la **mediana condicionada** del preu.

Això explica dos resultats de l'apartat 3.4:

- La *under rate* és propera al 50% en tots els models amb `LogTarget` (0.47–0.51): una mediana deixa per sota, per definició, la meitat dels valors. La mitjana constant, en canvi, té una *under rate* de 0.20, perquè en una distribució amb cua dreta la mitjana és superior a la majoria de preus.
- La mediana del residu logarítmic és pràcticament zero: el model no té biaix en la seva pròpia escala.

Com que la distribució del preu té una cua dreta llarga, la mitjana geomètrica és sistemàticament inferior a la mitjana aritmètica. Si es necessités una estimació del preu mitjà (per exemple, per minimitzar l'error quadràtic en dòlars), caldria multiplicar la predicció per un factor de correcció, com el de Duan (la mitjana de `exp(residu)` sobre dades no utilitzades per entrenar). Per a l'MAE, que és la mètrica de selecció, la mediana és precisament l'estimació òptima, de manera que la transformació logarítmica és coherent amb el criteri escollit (vegeu l'entrada **D-014** del *Decision Register*).

### 5.2. Implicacions per a l'optimitzador

L'optimitzador no prediu el preu d'allotjaments existents, sinó d'**allotjaments modificats**: perfils que relaxen algun requisit de la sol·licitud original (un dormitori menys, un barri veí, sense balcó). La pregunta rellevant no és només si el model encerta el preu, sinó si respon de manera raonable quan es modifica una característica. Cada predictor ofereix a l'optimitzador un paisatge diferent:

- **`ridge_log`**: el paisatge és suau i monòton. Cada característica multiplica el preu per un factor constant, `exp(w_j)`, independentment de la resta, i qualsevol canvi modifica la predicció. És el paisatge més fàcil d'explorar, però el menys precís, i assumeix que, per exemple, treure un dormitori abarateix en el mateix percentatge a tots els barris.
- **`rf_log` i `gb_log`**: el preu és constant a trossos, perquè els arbres treballen amb *bins*. Moltes modificacions no canvien la predicció i l'optimitzador troba zones planes on no rep cap senyal sobre la direcció a seguir. En canvi, capturen interaccions (l'efecte d'un dormitori pot dependre del barri).
- **`knn_log`**: el preu també és constant a trossos, però les regions són les zones on els dos allotjaments d'entrenament més propers no canvien. Modificar una característica pot fer saltar a una parella de veïns completament diferent, i el canvi de preu pot anar en qualsevol direcció, fins i tot en contra de l'esperable (treure un servei i que el preu pugi). A més, les variables binàries no s'escalen: canviar de barri (dues columnes *one-hot*) suma 2 a la distància al quadrat, mentre que un dormitori menys en suma aproximadament `1/σ²`. Els canvis de barri tendeixen a dominar.

D'aquí en surten quatre conseqüències:

1. **El millor predictor en validació no és necessàriament el millor per a l'optimitzador.** Al test, l'avantatge del KNN prové dels allotjaments duplicats i dels preus extrems (apartats 4.3 i 4.4): és el model que millor reprodueix el preu d'allotjaments existents, que no és el que l'optimitzador li demana. Per a allotjaments nous, el gradient boosting és equivalent en MAE, millor en error relatiu i millor en les franges de preu on es mouran la majoria de sol·licituds. Per aquest motiu, el `gb_log` és el predictor per defecte de l'optimitzador, decisió documentada al *Decision Register*, a l'entrada **D-019**. L'experiment conjunt optimitzador × predictor ha de comparar els predictors en aquest ús concret.
2. **Una solució "dins del pressupost" ho és en mediana.** Com que els models prediuen aproximadament la mediana condicionada, si el model és correcte, aproximadament la meitat dels allotjaments reals amb el perfil proposat costarien més que la predicció. Si infravalorar el preu es considera l'error més costós, caldria aplicar un marge de seguretat: per exemple, exigir que `preu predit × c ≤ pressupost`, amb `c` el quantil desitjat (per exemple, el 80%) de `preu real / preu predit`, calculat sobre les prediccions fora de fold de la validació creuada. A títol orientatiu, en el conjunt de test aquest quantil del 80% és de 1.34–1.44 segons el model: per tenir un 80% de confiança que el preu real cap en el pressupost, el preu predit hauria de ser aproximadament un 25–30% inferior al pressupost. El valor que s'utilitzi s'ha de calcular sobre les prediccions fora de fold, no sobre el test.
3. **El cost de predicció limita el nombre d'avaluacions.** El KNN calcula la distància a totes les observacions d'entrenament per a cada consulta, i el gradient boosting suma les prediccions de 300 arbres. Cal mesurar el temps per consulta de cada predictor per fixar un pressupost d'avaluacions comparable en l'experiment de l'optimitzador.
4. **El biaix per franja afecta les sol·licituds cares.** Com que els models subestimen els allotjaments cars (apartat 4.4), una solució que l'optimitzador considera dins del pressupost per a un perfil car té més probabilitat de ser, en realitat, més cara. En els perfils barats passa el contrari i l'optimitzador tendeix a ser conservador.