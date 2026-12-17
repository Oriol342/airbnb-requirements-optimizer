# Optimitzadors de requisits

Documentació dels algorismes que, donada la sol·licitud d'un usuari (un allotjament ideal i un pressupost), cerquen el perfil d'allotjament que **relaxa el mínim possible** els requisits demanats i que té un **preu predit dins del pressupost**. El preu de cada perfil candidat el dona un dels predictors documentats a *Predictors de preu*, que l'optimitzador tracta com una caixa negra.

Tots els optimitzadors hereten d'`Optimizer` (`optimitzation/base.py`), comparteixen el mateix conjunt de moviments (`MoveSet`, `moves.py`) i el mateix criteri per decidir quin candidat és millor. Només difereixen en l'estratègia de cerca:

| Classe | Fitxer | Clau al benchmark | Família |
|---|---|---|---|
| `SimulatedAnnealingOptimizer` | `algorithms/simulated_annealing.py` | `simulated_annealing` | Cerca local estocàstica (una sola solució) |
| `GeneticAlgorithm` | `algorithms/genetic_algorithm.py` | `genetic_algorithm` | Metaheurística poblacional |
| `BayesianOptimizer` | `algorithms/bayesian.py` | `bayesian` | Optimització bayesiana (TPE, via Optuna) |

La tria d'aquests tres algorismes, i del TPE en lloc d'un procés gaussià, es documenta al *Decision Register*, a l'entrada **D-025**.

## 1. Formulació del problema

### 1.1. Especificació (`Spec`) i sol·licitud (`Request`)

El problema es descriu amb dos objectes immutables de `problem_definition.py`:

- **`Spec`**: les regles del problema, comunes a totes les sol·licituds. Es construeix amb `build_spec(spec_path, data_path, matrix_path)` a partir de `configs/spec.yaml`, `configs/data.yaml` i la matriu de distàncies entre barris. Indica, per a cada columna de característiques, com es pot relaxar. La validació és estricta: cada columna ha de tenir exactament una regla, una columna no pot ser alhora numèrica i binària, i la matriu de barris ha d'estar normalitzada.
- **`Request`**: la sol·licitud concreta. Conté `x0` (el vector de característiques de l'allotjament demanat, en el mateix ordre que les columnes del predictor), `budget` (el pressupost, estrictament positiu) i `weights` (la importància que l'usuari dona a cada característica). Es crea amb `make_request(spec, values, budget, weights)`, que comprova que hi hagi un valor per a cada columna, que les binàries siguin 0/1, que els valors numèrics estiguin dins del rang admissible i que els grups respectin les seves restriccions. Les columnes sense pes explícit reben pes 1.

Un **candidat** és un vector de la mateixa mida que `x0` que s'obté relaxant-lo. Cada columna pertany a una de les famílies següents (`configs/spec.yaml`):

| Família | Columnes | Tipus de regla | Relaxació permesa |
|---|---|---|---|
| `accommodates` | 1 | `NumericRule(step=1, direction=down, limit=1)` | Baixar d'una en una fins a 1 plaça. |
| `bathrooms` | 1 | `NumericRule(step=0.5, direction=down, limit=0.5)` | Baixar de mig en mig fins a 0.5 banys. |
| `bedrooms` | 1 | `NumericRule(step=1, direction=down, limit=1)` | Baixar fins a 1 dormitori. |
| `beds` | 1 | `NumericRule(step=1, direction=down, limit=1)` | Baixar fins a 1 llit. |
| `minimum_nights` | 1 | `NumericRule(step=1, direction=up, limit=365)` | Acceptar una estada mínima més llarga, fins a 365 nits. |
| `room_type` | 3 | `BinaryRule(mode="choice")` | Canviar de tipus d'habitació (exactament una activa). |
| `property_type` | 17 | `BinaryRule(mode="choice")` | Canviar de tipus d'allotjament (exactament una activa). |
| `neighbourhood` | 68 | `BinaryRule(mode="choice")` | Canviar de zona, amb un cost que depèn de la distància (apartat 1.4). |
| `amenities` | 94 | `BinaryRule(mode="remove")` | Renunciar a serveis demanats. Mai se n'afegeixen de nous. |
| `host_is_superhost` | 1 | `BinaryRule(mode="independent")` | Canviar el valor en qualsevol sentit. |

A més, `numeric_relations` imposa dues relacions entre variables numèriques: `bedrooms ≤ accommodates` i `bedrooms ≤ beds`.

Com que el problema es defineix relatiu a `x0`, les relaxacions sempre van en la direcció que, en principi, abarateix l'allotjament (menys places, menys serveis, més nits mínimes). Un candidat no pot ser "millor" que la sol·licitud en cap característica numèrica ni pot tenir un servei que l'usuari no ha demanat. Aquesta decisió, i les relacions numèriques, es documenten al *Decision Register*, a l'entrada **D-020**.

Si un grup `choice` no té cap categoria activa a `x0` (l'usuari no té preferència), `make_request` posa a zero el pes de totes les seves columnes. Escollir-ne qualsevol no té cost.

### 1.2. Restriccions (`constraints.py`)

Hi ha dos nivells de factibilitat, amb un cost molt diferent:

1. **Factibilitat per definició** (`is_feasible_by_definition`): comprova que el candidat respecti l'estructura del problema sense consultar el predictor:
   - forma, tipus i valors finits;
   - cada variable numèrica dins del seu rang admissible (`data.yaml`), entre `x0` i el límit de relaxació, i sobre la graella de passos `x0 + k·step`;
   - grups `choice` amb exactament una categoria activa;
   - grups `remove` amb un nombre de columnes actives entre `min_active` i `max_active`, i sense cap columna activa que no ho fos a `x0`;
   - les relacions numèriques de la `Spec`.
2. **Factibilitat per pressupost** (`is_feasible_by_budget`): `preu predit ≤ pressupost`. Requereix una crida al predictor, que és l'operació cara.

Els optimitzadors només consulten el predictor amb candidats factibles per definició. Per tant, un candidat estructuralment invàlid no gasta cap avaluació.

### 1.3. Funció objectiu: cost de relaxació (`objective.py`)

`relaxation_cost(X, spec, request)` mesura com s'allunya un candidat de la sol·licitud. És la suma de les contribucions de cada família:

| Família | Contribució |
|---|---|
| Numèrica | `w · (ρ + (1 − ρ) · d)` si el valor ha canviat, amb `d = |x − x0| / |límit − x0|` ∈ (0, 1]. |
| `choice` (excepte barri) | `w` de la categoria original si s'ha canviat de categoria. |
| `choice` barri | `w` de la categoria original × `M[original, nova]`, el cost normalitzat de la matriu de barris. |
| `remove` | `w` de cada servei demanat que s'ha eliminat. |
| `independent` | `w` si el valor ha canviat. |

El paràmetre `ρ` (`rho` a `spec.yaml`, actualment 0.5) separa el cost de **tocar** una variable numèrica del cost de **quant** es toca. Amb `ρ = 0.5`, baixar un dormitori ja costa la meitat del pes, i relaxar-lo fins al límit en costa el pes sencer. Així es prefereixen les solucions que canvien poques característiques. Aquesta decisió es documenta al *Decision Register*, a l'entrada **D-021**.

La funció objectiu és exacta i barata. El que és desconegut és la restricció de pressupost, perquè depèn del predictor. Per tant, el problema és **minimitzar una funció coneguda sota una restricció de caixa negra**.

### 1.4. Matriu de distàncies entre zones (`neighbourhood_matrix.py`)

Les 68 columnes `neighbourhood_*` del dataset barregen tres nivells geogràfics: 10 **districtes**, 57 **barris** i 1 **subzona** (`el_born`, dins de Sant Pere/Santa Caterina). Per penalitzar de manera diferent els canvis de zona propers i els llunyans, i perquè acceptar un districte quan es demanava un barri no és el mateix que fer-ho a l'inrevés, es construeix una matriu de costos **dirigida**, `M[i, j]` = cost de passar de la zona demanada `i` a l'acceptada `j`, a partir d'un graf de contigüitat entre barris (dos barris són veïns si comparteixen una frontera de longitud positiva). La decisió es documenta al *Decision Register*, a l'entrada **D-022**.

| De → a | Cost (en passos) |
|---|---|
| barri → barri | Distància en el graf de contigüitat (1 per barri creuat). |
| districte → barri | Distància des de la vora del districte (0 si el barri és dins). |
| barri → districte | Distància al barri més llunyà del districte + 0.5. |
| districte → districte | Màxim, sobre els barris del districte destí, de la distància des de la vora del districte origen. |
| subzona → x | 0.5 + cost des del barri pare. |
| x → subzona | Cost fins al barri pare (barri pare → subzona = 0, és un refinament). |

El script valida les entrades (cada barri en un sol districte, graf connex, categories iguals a les del `data.yaml`) i la matriu resultant (finita, diagonal zero, bloc barri-barri simètric, cap parell de categories indistingibles i **cap drecera**: la desigualtat triangular es compleix en totes les ternes).

La matriu es genera amb `python experiments/neighbourhood_distance_matrix.py` (o `build_neighbourhood_matrix()`), que la desa en passos a `data/processed/bcn_distance_matrix.csv`. El cost màxim és de **9.5 passos** (del Poble-sec al districte de Nou Barris), i entre dos barris, de 9. `load_neighbourhood_matrix` divideix la matriu pel màxim en carregar-la, de manera que `M ∈ [0, 1]`: un barri contigu costa 1/9.5 ≈ 0.105 vegades el pes, sortir d'una subzona cap al seu barri ≈ 0.053, i el canvi de zona més llunyà, el pes sencer.

Aquesta és la versió vigent de la matriu (30 de novembre). Els experiments dels apartats 5 i 6 es van executar amb una versió anterior (vegeu la nota d'aquells apartats i l'entrada **D-022**).

### 1.5. Criteri comú per comparar candidats

Tots els optimitzadors escullen la millor solució amb el mateix criteri (`Optimizer._sort_key`), que segueix les regles de factibilitat de Deb:

1. Un candidat dins del pressupost sempre és millor que un de fora.
2. Entre dos candidats dins del pressupost, guanya el de **menor cost de relaxació**.
3. Entre dos candidats fora del pressupost, guanya el de **menor violació relativa**, `(preu − pressupost) / pressupost`. El cost de relaxació només desempata.

`_ranking` aplica el mateix ordre de manera vectoritzada (per ordenar poblacions). Si cap candidat no cap en el pressupost, l'optimitzador retorna el que s'hi acosta més. La decisió d'utilitzar un criteri comú es documenta al *Decision Register*, a l'entrada **D-023**.

## 2. Infraestructura comuna

### 2.1. Interfície `Optimizer`

**Paràmetres comuns**

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `spec`, `request`, `predictor` | — | El problema i el predictor de preu (qualsevol `Predictor` entrenat). |
| `max_iterations` | `None` | Límit d'iteracions (en el genètic, de generacions). |
| `max_evaluations` | `None` | Límit de crides al predictor. És el límit que s'utilitza per comparar els algorismes. |
| `time_limit` | `None` | Límit de temps en segons. |
| `seed` | `None` | Llavor del generador `self.rng`. Totes les decisions aleatòries hi passen, de manera que una mateixa llavor reprodueix l'execució. |
| `neighbourhood_scale` | 0.2 | Com de locals són els salts de barri dels moviments (apartat 2.3). |

**Flux d'`optimize()`**

1. `_reset()` reinicia el generador i els comptadors, de manera que el mateix objecte es pot executar diverses vegades amb el mateix resultat.
2. `_initialize_solution()` avalua `x0`. Si un grup `choice` no té categoria activa, se n'activa una a l'atzar. Si `x0` ja cap en el pressupost, és l'òptim (cost 0) i s'acaba amb `termination_reason = "converged"`.
3. Si no, s'executa `_optimize()`, l'únic mètode que implementa cada algorisme.
4. `_prepare_result()` construeix l'`OptimizationResult`.

**Límits suaus.** Els algorismes comproven els límits (`_raise_if_should_stop`) a l'inici de cada iteració, mai a dins. Una iteració que travessa un límit s'acaba, de manera que `n_evaluations` i `elapsed_time` poden superar el límit en com a màxim una iteració (una generació sencera en el genètic). En el benchmark, el límit d'avaluacions es fa dur (apartat 4.2).

**Mètodes auxiliars** que els algorismes utilitzen per no repetir lògica: `_check_definition` (barat, compta un candidat generat), `_predict` (car, compta una avaluació), `_relaxation_cost`, `_evaluate_candidate` (els tres anteriors en ordre), `_try_update_best` (actualitza la millor solució només si és estrictament millor segons l'apartat 1.5) i `_budget_violation`.

### 2.2. Resultat (`OptimizationResult`)

| Camp | Descripció |
|---|---|
| `best_candidate` | Millor candidat trobat (immutable). |
| `is_feasible` | Si el millor candidat cap en el pressupost. |
| `relaxation_cost` | El seu cost de relaxació. |
| `prediction` | El seu preu predit. |
| `success` | `True` si i només si el millor candidat cap en el pressupost, sigui quin sigui el motiu de l'aturada. |
| `n_iterations`, `n_evaluations` | Iteracions fetes i crides al predictor (incloent-hi la de `x0`). |
| `n_candidates_generated`, `n_candidates_feasible` | Candidats comprovats per definició i candidats dins del pressupost. |
| `elapsed_time` | Temps d'execució en segons. |
| `termination_reason` | `converged`, `max_iterations`, `max_evaluations`, `time_limit`, `min_temperature`, `max_generations_without_improvement`, `no_available_moves`, `no_valid_candidates` o `no_new_candidates`. |

### 2.3. Moviments (`MoveSet`)

`MoveSet` defineix com es passa d'un candidat a un altre; el seu disseny es documenta al *Decision Register*, a l'entrada **D-024**. Depèn només de la `Spec` i de la sol·licitud, i no té generador propi: rep el `rng` de l'optimitzador. En construir-se, agrupa les columnes en **famílies** que es poden moure (una variable numèrica que ja és al seu límit, o un grup `remove` on no es pot treure res, no formen cap família):

| Família | Moviment |
|---|---|
| Numèrica | Avança `n_steps` passos cap al límit o enrere cap a `x0`, sempre dins de `[x0, límit]`. El valor es calcula sempre com `x0 + signe · k · step`, sense error de coma flotant acumulat. |
| `choice` | Salta a una altra categoria. Uniforme, excepte per al barri: la probabilitat de saltar de `i` a `j` és proporcional a `exp(−M[i, j] / neighbourhood_scale)`. Amb l'escala per defecte (0.2) i la matriu actual, un barri contigu és unes 1.7 vegades més probable que un a dos passos, i unes 2.9 vegades més que un a tres. |
| `remove` | Treu un servei actiu o en restaura un de tret (només dels demanats a `x0`), respectant `min_active`. |
| `independent` | Inverteix el valor. |

Tots els moviments són **reversibles**: la cerca no està obligada a relaxar cada cop més.

**Probabilitat de cada família.** Primer s'escull la família i després la columna. Les famílies numèriques, `choice` i `independent` pesen 1, i el grup de serveis pesa `√(nombre de serveis demanats)`, perquè els serveis (fins a 94 columnes) no s'enduguin gairebé tots els moviments.

**Altres eines:**

- `neighbour(X, rng)`: aplica un moviment en una família aleatòria (fins a 50 intents si la família escollida no es pot moure).
- `propose_in_family(X, i, rng, n_steps)`: moviment en una família concreta (l'utilitza la mutació del genètic).
- `apply_moves(X, rng, n)`: passeig aleatori de `n` moviments.
- `crossover(Xa, Xb, rng)`: encreuament uniforme per famílies, que copia cada família sencera d'un dels pares. Manté l'estructura dels grups, de manera que el fill només pot ser infactible per les relacions numèriques.
- `distance(Xa, Xb)`: distància normalitzada a [0, 1], la mitjana de les distàncies per família (numèrica: diferència / rang; `choice` i `independent`: 0 o 1; `remove`: fracció de serveis diferents). Totes les famílies pesen igual.
- `max_relaxation_cost()`: el cost de relaxar tot el que es pot. Dona l'escala del cost d'una sol·licitud: en el benchmark, entre 6.75 i 60.75 (mitjana 25.9, calculat amb la matriu anterior), dominat pel nombre de serveis demanats.

Els moviments respecten l'estructura de cada grup però no les relacions numèriques: un veí pot no ser factible per definició, i l'optimitzador el comprova abans de predir-ne el preu.

## 3. Algorismes

### 3.1. Simulated annealing (`SimulatedAnnealingOptimizer`)

Cerca local que manté un sol candidat actual i, a cada iteració, en proposa un veí amb `MoveSet.neighbour`.

**Energia.** El simulated annealing necessita un sol valor escalar per comparar candidats, de manera que combina cost i pressupost en una energia penalitzada:

`E = cost de relaxació + violation_weight · violació relativa del pressupost`

Per als candidats dins del pressupost, `E` és el cost de relaxació. Per als de fora, domina el terme de violació i empeny la cerca cap al pressupost. Si `violation_weight` és `None`, val 5 × `max_relaxation_cost()`, de manera que s'adapta a l'escala dels pesos de cada sol·licitud. Aquesta decisió es documenta al *Decision Register*, a l'entrada **D-026**.

**Funcionament**

1. El candidat actual és `x0` (o el candidat inicial de l'apartat 2.1).
2. A cada iteració es genera un veí. Si és factible per definició, se'n prediu el preu i se n'ofereix el resultat a la millor solució global (`_try_update_best`, criteri de l'apartat 1.5, independent de l'acceptació).
3. El veí s'accepta sempre si no augmenta l'energia, i amb probabilitat `exp(−ΔE / T)` si l'augmenta (criteri de Metropolis).
4. La temperatura es refreda geomètricament, `T ← T · cooling_rate`, després de cada iteració, s'hagi acceptat o no el veí.
5. S'atura per un límit o quan `T ≤ min_temperature`.

La millor solució no s'escull per l'energia: l'energia només guia el passeig, i la solució retornada és la millor segons el criteri comú.

**Paràmetres**

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `initial_temperature` | — (obligatori) | Temperatura inicial. Valors alts accepten més empitjoraments al principi (exploració). |
| `cooling_rate` | — (obligatori) | Factor de refredament, entre 0 i 1. Valors propers a 1 refreden més lentament. |
| `min_temperature` | — (obligatori) | Temperatura d'aturada. Ha de ser inferior a la inicial. |
| `violation_weight` | `None` | Pes de la violació del pressupost a l'energia (vegeu més amunt). |

Amb `cooling_rate = 0.97` i `T0 = 0.5`, la temperatura arriba a `min_temperature = 0.001` en unes 204 iteracions. Amb `0.995` i `T0 = 2`, en calen unes 1.500. Amb un pressupost de 150 avaluacions, en la pràctica el límit sempre és el d'avaluacions, i el que canvia és la temperatura en què acaba la cerca.

### 3.2. Algorisme genètic (`GeneticAlgorithm`)

Metaheurística poblacional en què els operadors genètics es construeixen sobre els moviments de `MoveSet`.

**Funcionament**

1. **Població inicial.** El primer individu és el candidat inicial. La resta s'obtenen pertorbant-lo amb `max(1, Poisson(mutation_lambda))` moviments aleatoris. Només s'avaluen els candidats factibles per definició i nous. Si no se'n troba cap després d'un nombre d'intents, s'hi afegeix un immigrant.
2. **Rànquing.** La població s'ordena amb el criteri comú (`_ranking`): primer els individus dins del pressupost, per cost de relaxació, i després la resta, per violació. Així la població s'empeny primer cap al pressupost i, un cop hi cap, cap a costos més baixos.
3. **Selecció per torneig.** Es trien `tournament_size` individus a l'atzar i guanya el millor classificat.
4. **Encreuament** uniforme per famílies (`MoveSet.crossover`).
5. **Mutació.** Cada família muta amb probabilitat `mutation_probability`. Una família numèrica es mou `max(1, Poisson(mutation_lambda))` passos. Si el fill és idèntic a un dels pares, se li aplica un moviment addicional.
6. **Elitisme.** Els `elite_size` millors passen directament a la generació següent.
7. **Evitar repeticions.** Cada candidat es prediu com a màxim una vegada per generació: els que ja són a la població actual, o que ja s'han creat a la generació en construcció, es descarten sense consultar el predictor.
8. **Immigrants.** Si després de `max_offspring_attempts` intents no s'obté cap fill nou i factible, s'introdueix un immigrant. Es generen a partir del candidat inicial amb un `lambda` de mutació creixent (`+immigrant_lambda_increase` per intent, fins a `immigrant_lambda_max`). Es busquen `n_immigrant_candidates` candidats vàlids sense predir-ne el preu, i només es prediu el més divers respecte de la població (`MoveSet.distance`).
9. S'atura per un límit (comprovat entre generacions) o quan la millor solució no millora durant `patience` generacions.

**Paràmetres**

| Paràmetre | Descripció |
|---|---|
| `population_size` | Mida de la població. |
| `elite_size` | Individus que passen directament a la generació següent (ha de ser menor que la població). |
| `tournament_size` | Mida del torneig (com més gran, més pressió selectiva). |
| `mutation_probability` | Probabilitat que muti cada família. |
| `mutation_lambda` | Paràmetre de la Poisson que regula la mida dels moviments numèrics i el nombre de moviments de les pertorbacions. |
| `patience` | Generacions sense millora abans d'aturar-se. |
| `max_offspring_attempts` | Intents per obtenir un fill nou abans de recórrer a un immigrant. |
| `n_immigrant_candidates` | Candidats vàlids entre els quals s'escull l'immigrant més divers. |
| `immigrant_lambda_increase`, `immigrant_lambda_max` | Creixement i màxim del `lambda` de mutació dels immigrants. |

Tots els paràmetres són obligatoris: no hi ha valors per defecte a la classe. Els valors usats al benchmark són a `configs/optimizer_benchmark.yaml` i a `configs/optimizers.yaml`.

### 3.3. Optimització bayesiana (`BayesianOptimizer`)

Optimització bayesiana amb un *Tree-structured Parzen Estimator* (TPE), mitjançant el `TPESampler` d'Optuna. El TPE modela `p(x | bo)` i `p(x | dolent)` amb estimadors de densitat i proposa els punts que maximitzen el quocient. Per això treballa directament sobre aquest espai mixt (enters, categories, molts binaris) sense haver de codificar `X`. La tria del TPE en lloc d'un procés gaussià es justifica a l'entrada **D-025** del *Decision Register*.

**Espai de cerca.** Sempre és relatiu a `x0`, de manera que les regles de relaxació es compleixen per construcció:

| Família | Paràmetre d'Optuna |
|---|---|
| Numèrica | `steps:<nom>`, enter entre 0 i el nombre màxim de passos cap al límit. |
| `choice` | `choice:<grup>`, categòric sobre les columnes del grup. |
| `remove` | `keep:<columna>`, 0/1 per a cada servei demanat a `x0` (els altres es queden a 0). |
| `independent` | `keep:<columna>`, el seu valor 0/1. |

**Funcionament**

1. El primer *trial* és el candidat inicial, que s'encua i ja està avaluat (és gratuït).
2. A cada iteració, `study.ask()` proposa uns paràmetres que es tradueixen en un candidat.
3. El que no es garanteix per construcció (`min_active`/`max_active` i les relacions numèriques) es comprova amb `_check_definition`. Una proposta invàlida es comunica a Optuna com a *trial* fallit: el TPE la ignora, no compta com a iteració i no consulta el predictor.
4. El sampler minimitza el **cost de relaxació**, que és exacte, amb la **violació relativa del pressupost com a restricció** (`constraints_func`). Així els *trials* infactibles es classifiquen per com s'acosten al pressupost. La millor solució es tria amb el criteri comú.
5. Cada candidat avaluat es desa en una memòria cau: si el sampler el torna a proposar, no es torna a predir (però sí que compta com a iteració).
6. S'atura per un límit, quan la millor solució té cost 0 i cap en el pressupost, després de 1.000 propostes invàlides seguides (`no_valid_candidates`) o de 500 propostes repetides seguides (`no_new_candidates`).

**Paràmetres**

| Paràmetre | Per defecte | Descripció |
|---|---|---|
| `n_startup_trials` | 10 | *Trials* aleatoris abans que el TPE comenci a modelar. |
| `multivariate` | `False` | Si és `True`, el TPE modela la distribució conjunta dels paràmetres en lloc de cada paràmetre per separat. |
| `max_iterations` | 200 | Cal almenys un dels tres límits (`max_iterations`, `max_evaluations`, `time_limit`). |

Els *trials* aleatoris inicials mostregen cada `keep:<servei>` amb probabilitat 0.5, de manera que renuncien de mitjana a la meitat dels serveis demanats. Aquest comportament explica bona part dels resultats de l'apartat 6, i es comenta com a limitació a l'entrada **D-025**.

## 4. Protocol d'avaluació

El benchmark es defineix a `configs/optimizer_benchmark.yaml`. La validació creuada dels hiperparàmetres (`experiments/optimizer_cv_experiments.py`) i la comparació final (`experiments/optimizer_final_experiment.py`) llegeixen la **mateixa secció `protocol`** i resolen els problemes amb el mateix codi (`experiments/optimizer_problems.py`). Les configuracions s'escullen, per tant, en les mateixes condicions en què després es comparen.

### 4.1. Problemes

- **Allotjaments base.** Cada sol·licitud parteix d'un allotjament real: `x0` són les seves característiques i es demanen totes (pesos per defecte, 1). Per a la validació creuada s'utilitza un subconjunt fix del 20% del conjunt d'entrenament (subconjunt de validació). Per a l'experiment final s'utilitza el conjunt de test, que no ha intervingut ni en l'entrenament dels predictors ni en la validació creuada dels optimitzadors. Els allotjaments s'estratifiquen per preu real en 4 quantils, amb el mateix nombre d'allotjaments a cada estrat, i només es conserven els que formen una sol·licitud vàlida. Aquest protocol es documenta al *Decision Register*, a l'entrada **D-030**.
- **Pressupost.** `pressupost = factor × preu predit de x0` (`budget_reference: predicted_price`), amb `factor ∈ {0.9, 0.75, 0.6}` (de fàcil a difícil). Així `x0` mai no cap en el pressupost i totes les sol·licituds requereixen relaxació. Una sol·licitud és, doncs, un parell (predictor, allotjament, factor).
- **Predictors.** Tots els de `predictors.yaml` excepte els constants (`mean`, `median`), perquè el seu preu no canvia amb cap relaxació: `ridge_log`, `knn_log`, `rf_log` i `gb_log`, amb les configuracions escollides a *Predictors de preu*. La definició del pressupost i l'exclusió dels constants es justifiquen al *Decision Register*, a l'entrada **D-027**.

### 4.2. Igualtat de condicions

- **Pressupost d'avaluacions dur.** Cada execució disposa exactament de **150 crides al predictor**, incloent-hi la de `x0`. Com que els límits del projecte són suaus (apartat 2.1), el benchmark fa servir subclasses (`HardQueryBudget`) que aturen l'optimitzador just abans de la crida 151. És segur per als tres algorismes, perquè actualitzen la millor solució després de cada avaluació. Les tres decisions d'aquest apartat es documenten al *Decision Register*, a l'entrada **D-028**. `max_iterations = 10.000` és només una xarxa de seguretat.
- **Llavors aparellades.** La llavor de cada execució depèn només de l'allotjament, del factor i de la repetició, i no del predictor, de l'algorisme ni de la configuració.
- **Memòria cau de prediccions.** Totes les configuracions d'una mateixa tasca (predictor, allotjament) comparteixen una memòria cau de prediccions. Només accelera el càlcul: el comptador d'avaluacions de cada optimitzador no canvia.
- **Control de consistència.** Cada execució comprova que les crides comptades per l'optimitzador coincideixin amb les observades pel predictor, i que `success` coincideixi amb haver vist algun preu dins del pressupost. Un *manifest* amb el hash dels fitxers d'entrada impedeix barrejar resultats calculats amb configuracions diferents.

### 4.3. Mètriques (`evaluation.py`)

No es pot enumerar l'espai de cerca, de manera que no es coneix l'òptim de cada sol·licitud (**D-029**). Es calculen dues referències a partir de **totes** les execucions sobre la mateixa sol·licitud:

- `solvable`: 1 si alguna execució ha trobat un candidat dins del pressupost (un 0 no demostra que no n'hi hagi cap).
- `best_known`: el cost mínim trobat per qualsevol execució (una referència, no un òptim demostrat).

Els costos es divideixen per `max_relaxation_cost()` de la sol·licitud, perquè les sol·licituds amb molts serveis no pesin més que les altres.

| Mètrica | Definició | Millor |
|---|---|---|
| **`loss`** (criteri principal) | Un èxit compta el seu cost normalitzat, a [0, 1]. Un fracàs compta `1 + min(violació relativa, 1)`, de manera que sempre és pitjor que qualsevol èxit i un fracàs més proper al pressupost és millor. És el mateix ordre que el criteri comú de l'apartat 1.5. | ↓ |
| `success` | Fracció d'execucions que retornen un perfil dins del pressupost. | ↑ |
| `solve_rate` | Èxit sobre les sol·licituds que alguna execució ha resolt. | ↑ |
| `cost_gap` | Excés mitjà de cost normalitzat respecte del `best_known`, entre les execucions amb èxit. | ↓ |
| `best_known_rate` | Fracció d'execucions sobre sol·licituds resolubles que arriben al `best_known`. | ↑ |
| `feasible_cost` | Cost normalitzat mitjà entre els èxits. Descriptiva: cada optimitzador fa la mitjana sobre un conjunt d'èxits diferent. | ↓ |
| `anytime_auc` | Àrea sota la corba "èxit vs. avaluacions permeses": un primer èxit a la consulta `h` aporta `(B − h + 1) / B`. Premia trobar una solució aviat. | ↑ |
| `prevalence` | Fracció d'execucions sobre sol·licituds resolubles. Mesura la dificultat dels problemes, no la qualitat de l'optimitzador. | — |
| `evaluations` | Crides mitjanes al predictor. | ↓ |

La `loss` combina en un sol valor les dues coses que es volen: trobar una solució dins del pressupost i que relaxi poc. La decisió, la normalització i les limitacions de les referències es documenten al *Decision Register*, a l'entrada **D-029**.

## 5. Validació creuada d'hiperparàmetres

### 5.1. Configuració

> **Versió de la matriu de barris.** Aquests resultats es van obtenir amb una versió anterior de la matriu de barris (25 de novembre, cost màxim de 4 passos), que no compleix les validacions actuals de `neighbourhood_matrix.py`: tenia parelles de barris amb cost 0 en els dos sentits. La matriu vigent és la de l'apartat 1.4 (30 de novembre). Els resultats no s'han tornat a calcular; vegeu l'entrada **D-022** del *Decision Register*.

| | Valor |
|---|---|
| Allotjaments | 150 del subconjunt de validació (`cv.seed = 1`) |
| Factors de pressupost | 0.9, 0.75, 0.6 |
| Predictors | `ridge_log`, `knn_log`, `rf_log`, `gb_log` |
| Repeticions | 2 llavors per (configuració, sol·licitud) |
| Avaluacions per execució | 150 |
| Folds | 5 grups d'allotjaments (`posició mod 5`), només per estimar l'error estàndard |
| Execucions totals | 45 configuracions × 4 predictors × 150 allotjaments × 3 factors × 2 repeticions = **162.000** (cap error) |

Graelles avaluades (producte cartesià; la resta de paràmetres, fixos):

| Optimitzador | Hiperparàmetre | Valors provats | Configuracions |
|---|---|---|---:|
| `simulated_annealing` | `initial_temperature` | 0.5, 2.0, 5.0 | |
| | `cooling_rate` | 0.95, 0.97, 0.99, 0.995 | |
| | `min_temperature` | 0.001 (fix) | **12** |
| `genetic_algorithm` | `population_size` | 10, 20, 30 | |
| | `mutation_probability` | 0.1, 0.25, 0.5 | |
| | `mutation_lambda` | 0.5, 1.0, 2.0 | |
| | fixos | `elite_size=2`, `tournament_size=3`, `patience=10`, `max_offspring_attempts=30`, `n_immigrant_candidates=2`, `immigrant_lambda_increase=0.5`, `immigrant_lambda_max=4.0` | **27** |
| `bayesian` | `n_startup_trials` | 5, 10, 20 | |
| | `multivariate` | `false`, `true` | **6** |

**Regla de selecció.** Per a cada configuració es calcula la `loss` mitjana de cada predictor i se'n fa la mitjana, de manera que cada predictor pesa igual. La configuració escollida de cada optimitzador és la de menor `loss` global, amb desempat per menys avaluacions. L'error estàndard es calcula sobre els 5 folds del valor mitjà entre predictors. El resultat es desa a `configs/optimizers.yaml`.

**Dificultat dels problemes.** Pràcticament totes les sol·licituds són resolubles (prevalença 0.992): el 100% amb `ridge_log` i `gb_log`, i entre el 96% i el 99% amb `rf_log` i `knn_log`, on el factor 0.6 és el més difícil. Els factors escollits donen senyal a tots els predictors: la diferència entre algorismes està en el cost de la solució, més que en trobar-ne una.

### 5.2. Resultats

Configuració escollida per a cada optimitzador (millor `loss` mitjana entre predictors):

| Optimitzador | Configuració escollida | `loss` (SE) | `success` | `cost_gap` | `best_known_rate` | `anytime_auc` |
|---|---|---:|---:|---:|---:|---:|
| `genetic_algorithm` | `population_size=20, mutation_probability=0.5, mutation_lambda=2.0` | **0.166** (0.010) | 0.929 | **0.056** | **0.118** | 0.824 |
| `bayesian` | `n_startup_trials=5, multivariate=true` | 0.186 (0.002) | **0.986** | 0.137 | 0.009 | **0.964** |
| `simulated_annealing` | `initial_temperature=2.0, cooling_rate=0.995` | 0.198 (0.008) | 0.948 | 0.113 | 0.028 | 0.836 |

`loss` de les configuracions escollides per predictor:

| Optimitzador | `ridge_log` | `rf_log` | `gb_log` | `knn_log` |
|---|---:|---:|---:|---:|
| `genetic_algorithm` | 0.068 | 0.161 | 0.072 | 0.362 |
| `bayesian` | 0.138 | 0.214 | 0.184 | **0.208** |
| `simulated_annealing` | 0.117 | 0.189 | 0.102 | 0.386 |

### 5.3. Efecte dels hiperparàmetres

Per a cada valor es mostra la millor `loss` global obtinguda combinant-lo amb la resta de la graella.

**`simulated_annealing`**

| `initial_temperature` | 0.5 | 2.0 | 5.0 |
|---|---:|---:|---:|
| `loss` | 0.246 | **0.198** | 0.200 |

| `cooling_rate` | 0.95 | 0.97 | 0.99 | 0.995 |
|---|---:|---:|---:|---:|
| `loss` | 0.205 | 0.200 | 0.203 | **0.198** |

Una temperatura inicial baixa (0.5) és clarament pitjor de mitjana, però l'efecte depèn molt del predictor: amb `ridge_log`, `rf_log` i `gb_log` la millor configuració és la més "freda" (`T0=0.5`, `cooling_rate=0.97`, `loss` de 0.052–0.147), mentre que amb `knn_log` aquesta configuració és de les pitjors (0.84) i el millor és la més exploratòria (`T0=5`, `cooling_rate=0.995`, 0.36). La configuració global escollida és un compromís.

**`genetic_algorithm`**

| `mutation_probability` | 0.1 | 0.25 | 0.5 |
|---|---:|---:|---:|
| `loss` | 0.202 | 0.178 | **0.166** |

| `mutation_lambda` | 0.5 | 1.0 | 2.0 |
|---|---:|---:|---:|
| `loss` | 0.180 | 0.174 | **0.166** |

| `population_size` | 10 | 20 | 30 |
|---|---:|---:|---:|
| `loss` | 0.183 | **0.166** | 0.167 |

De mitjana guanya la mutació més forta, però, igual que en el simulated annealing, la mitjana amaga dos comportaments oposats. Amb `knn_log`, augmentar la mutació redueix la `loss` de 0.75 a 0.36. Amb la resta de predictors passa el contrari: la mutació més suau (`mutation_probability=0.1`) dona les `loss` més baixes (0.033–0.13), perquè quan el paisatge és suau convé refinar a prop de les bones solucions. Les poblacions de 10 individus fan menys avaluacions de mitjana (≈ 115), perquè s'aturen abans per `patience`.

**`bayesian`**

| `multivariate` | `false` | `true` |
|---|---:|---:|
| `loss` | 0.266 | **0.186** |

| `n_startup_trials` | 5 | 10 | 20 |
|---|---:|---:|---:|
| `loss` | **0.186** | 0.186 | 0.194 |

El TPE multivariant és clarament millor: modelar la distribució conjunta captura la interacció entre relaxacions (per exemple, que renunciar a un servei només cal si no s'ha relaxat una altra cosa). Menys *trials* aleatoris inicials és millor, cosa coherent amb l'observació de l'apartat 3.3: cada *trial* aleatori renuncia a la meitat dels serveis.

## 6. Experiment final: optimitzador × predictor

### 6.1. Configuració

> **Versió de la matriu de barris.** Aquests resultats es van obtenir amb una versió anterior de la matriu de barris (25 de novembre, cost màxim de 4 passos), que no compleix les validacions actuals de `neighbourhood_matrix.py`: tenia parelles de barris amb cost 0 en els dos sentits. La matriu vigent és la de l'apartat 1.4 (30 de novembre). Els resultats no s'han tornat a calcular; vegeu l'entrada **D-022** del *Decision Register*.

| | Valor |
|---|---|
| Allotjaments | 100 del conjunt de test (`final.seed = 2`) |
| Factors de pressupost | 0.9, 0.75, 0.6 |
| Repeticions | 3 llavors per (optimitzador, sol·licitud) |
| Avaluacions per execució | 150 |
| Execucions totals | 3 optimitzadors × 4 predictors × 100 allotjaments × 3 factors × 3 repeticions = **10.800** (cap error) |

**Configuracions utilitzades.** L'experiment final no fa servir la configuració global de `configs/optimizers.yaml`, sinó la **millor configuració de cada optimitzador per a cada predictor**, segons la columna `loss__<predictor>` de `cv_summary.csv`. L'apartat 5.3 mostra que els hiperparàmetres òptims depenen molt del predictor. La decisió es documenta al *Decision Register*, a l'entrada **D-031**. Configuracions resultants:

| Predictor | `simulated_annealing` | `genetic_algorithm` (`population_size`, `mutation_probability`, `mutation_lambda`) | `bayesian` |
|---|---|---|---|
| `ridge_log` | `T0=0.5`, `cooling=0.97` | 30, 0.1, 0.5 | `startup=5`, multivariant |
| `rf_log` | `T0=0.5`, `cooling=0.97` | 10, 0.1, 2.0 | `startup=5`, multivariant |
| `gb_log` | `T0=0.5`, `cooling=0.97` | 20, 0.1, 0.5 | `startup=10`, multivariant |
| `knn_log` | `T0=5.0`, `cooling=0.995` | 20, 0.5, 2.0 | `startup=10`, multivariant |

Com a unitat dels errors estàndard i dels tests s'utilitza la `loss` mitjana de cada allotjament (sobre els factors i les repeticions). Es fa un test de Friedman entre els tres optimitzadors i tests de Wilcoxon aparellats per a cada parell, amb correcció de Holm, per a cada predictor i sobre tots els predictors.

### 6.2. Resultats

`loss` per optimitzador i predictor (entre parèntesis, l'error estàndard sobre els allotjaments):

| Optimitzador | `ridge_log` | `rf_log` | `gb_log` | `knn_log` | Mitjana |
|---|---:|---:|---:|---:|---:|
| `genetic_algorithm` | **0.041** (0.005) | **0.103** (0.011) | **0.038** (0.003) | 0.227 (0.028) | **0.102** |
| `simulated_annealing` | 0.056 (0.003) | 0.116 (0.013) | 0.054 (0.003) | 0.283 (0.023) | 0.127 |
| `bayesian` | 0.131 (0.004) | 0.171 (0.005) | 0.174 (0.004) | **0.198** (0.014) | 0.168 |

Altres mètriques (mitjana entre predictors):

| Optimitzador | `success` | `cost_gap` | `best_known_rate` | `anytime_auc` | `evaluations` | Canvis mitjans respecte de `x0` |
|---|---:|---:|---:|---:|---:|---:|
| `genetic_algorithm` | 0.963 | **0.021** | **0.453** | 0.853 | 142.9 | 2.3–4.6 |
| `simulated_annealing` | 0.971 | 0.055 | 0.249 | 0.871 | 150.0 | 3.0–7.5 |
| `bayesian` | **0.995** | 0.120 | 0.035 | **0.975** | 150.0 | 6.5–7.9 |

`loss` i `success` per factor de pressupost (tots els predictors):

| Optimitzador | `loss` 0.9 | `loss` 0.75 | `loss` 0.6 | `success` 0.9 | `success` 0.75 | `success` 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| `genetic_algorithm` | **0.044** | **0.087** | **0.175** | 0.991 | 0.973 | 0.926 |
| `simulated_annealing` | 0.069 | 0.117 | 0.196 | 0.991 | 0.979 | 0.942 |
| `bayesian` | 0.150 | 0.164 | 0.192 | **0.997** | **0.996** | **0.993** |

Tests aparellats sobre la `loss` per allotjament (`a − b` negatiu: `a` és millor):

| Àmbit | Friedman (p) | GA − SA | GA − Bayes | SA − Bayes |
|---|---|---:|---:|---:|
| `ridge_log` | < 10⁻⁵ | −0.015 \* | −0.091 \* | −0.075 \* |
| `rf_log` | < 10⁻⁵ | −0.013 \* (p_holm = 0.002) | −0.068 \* | −0.055 \* |
| `gb_log` | < 10⁻⁵ | −0.017 \* | −0.136 \* | −0.119 \* |
| `knn_log` | < 10⁻⁵ | −0.056 \* | +0.029 \* (p_holm = 0.021) | +0.085 \* |
| Tots (400 blocs) | < 10⁻⁵ | −0.025 \* | −0.066 \* | −0.041 \* |

\* Significatiu amb α = 0.05 després de la correcció de Holm. Totes les diferències ho són.

### 6.3. Anàlisi

**El genètic és el millor optimitzador amb tres dels quatre predictors.** Amb `ridge_log`, `rf_log` i `gb_log` el rànquing és sempre genètic > simulated annealing > bayesià, i totes les diferències són significatives. L'avantatge del genètic sobre el simulated annealing és petit (0.013–0.017 de `loss`) però consistent; el que tenen sobre el bayesià és gran (0.06–0.14).

**El bayesià troba solucions aviat però cares.** És el que té més èxit (99.5%) i el millor `anytime_auc` (0.975): la mediana de la primera solució dins del pressupost és la segona consulta, davant de la 8a del genètic i la 9a del simulated annealing. En canvi, té el pitjor `cost_gap` (0.12) i gairebé mai no arriba a la millor solució coneguda (3.5%), i les seves solucions canvien 6.5–7.9 característiques de `x0`, davant de 2.3–4.6 del genètic. És la conseqüència directa de l'espai de cerca de l'apartat 3.3: els primers *trials* renuncien a molts serveis, cosa que fa caure el preu sota el pressupost immediatament, i 150 avaluacions no són prou perquè el TPE aprengui a recuperar serveis un per un en un espai de ~100 dimensions binàries. El genètic i el simulated annealing fan el camí invers: parteixen de `x0` i fan moviments petits, de manera que les solucions que troben són a prop de la sol·licitud.

**Amb `knn_log` el rànquing s'inverteix.** El bayesià és el millor (0.198), seguit del genètic (0.227) i del simulated annealing (0.283). És el predictor amb el paisatge de preus més irregular (vegeu *Predictors de preu*, apartat 5.2): un sol moviment pot canviar completament els dos veïns més propers i fer saltar el preu en qualsevol direcció, i les variables binàries no escalades fan que els canvis de barri dominin la distància. Les cerques locals avancen a cegues en aquest paisatge (`success` del 90% en el genètic i del 92% en el simulated annealing), mentre que el bayesià, que no depèn de la continuïtat local, continua resolent gairebé totes les sol·licituds (98.4%). Ara bé, fins i tot amb `knn_log` el genètic troba solucions més barates quan en troba (`cost_gap` 0.037 davant de 0.099): la diferència de `loss` prové dels fracassos.

**El factor de pressupost amplia les diferències.** Amb un pressupost del 90% del preu, el genètic i el simulated annealing gairebé sempre troben una solució amb una relaxació mínima (`loss` de 0.044 i 0.069). Amb el 60%, cal relaxar molt més, els seus fracassos augmenten (`success` del 93–94%) i la `loss` dels tres algorismes convergeix (0.175–0.196). Com més difícil és la sol·licitud, més valor té la capacitat del bayesià de trobar sempre alguna solució.

**El genètic aprofita menys avaluacions.** El 16% de les seves execucions s'aturen abans de les 150 avaluacions per `patience` (sobretot amb `rf_log`, 121.6 avaluacions de mitjana), i tot i així obté la millor `loss`. El simulated annealing i el bayesià sempre esgoten el pressupost d'avaluacions.

**Recomanació.** Per al predictor per defecte (`gb_log`, *Decision Register*, **D-019**), el **genètic** és l'optimitzador recomanat: té la menor `loss` (0.038), el 99.9% d'èxit i la solució més propera a la sol·licitud, amb 2.3 canvis de mitjana. Si es canvia a `knn_log`, és preferible el **bayesià**, i també ho és si es vol garantir una resposta dins del pressupost amb molt poques consultes, a canvi de relaxar més. La recomanació i les seves limitacions es documenten al *Decision Register*, a l'entrada **D-032**.