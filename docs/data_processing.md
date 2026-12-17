# Data processing

## 1. Origen del dataset

- **Font:** Kaggle, *Barcelona Airbnb listings – Inside Airbnb*:
  https://www.kaggle.com/datasets/zakariaeyoussefi/barcelona-airbnb-listings-inside-airbnb
- **Font original:** Inside Airbnb, http://insideairbnb.com/get-the-data/
- **Fitxer:** `Cleaned_airbnb_barcelona.csv`, 19.833 files i 25 columnes.
- **Llicència:** CC0 (domini públic), segons la pàgina de Kaggle.
- **Citació:** La pàgina de Kaggle no indica autor, citació ni DOI. Referència que s'usa: títol del dataset, plataforma i enllaç.
- **Procedència:** El fitxer ja ve preprocessat per qui el va publicar, amb criteris que no consten. Es va descarregar el dataset l'octubre del 2026.

Cada observació representa les característiques d'un allotjament publicat a *Airbnb*, amb ubicació, serveis, preu, dades sobre l'anunci...

## 2. Descripció inicial del dataset
L'arxiu CSV inicial consta de 19.833 registres i 25 columnes. Després d'analitzar les variables disponibles, se n'ha determinat la utilitat per als models i el tractament que rebrà cadascuna.

| Columna | Tipus de dada | Decisió final |
| :--- | :--- | :---: |
| `Unnamed: 0` | int | Excloure |
| `id` | int | Només identificador |
| `host_id` | int | Excloure |
| `host_is_superhost` | boolean | Feature booleana |
| `host_listings_count` | float | Excloure |
| `neighbourhood` | string | Feature (One-Hot) |
| `zipcode` | int | Excloure |
| `latitude`, `longitude` | float | Excloure |
| `property_type` | string | Feature (One-Hot) |
| `room_type` | string | Feature (One-Hot) |
| `accommodates` | int | Feature numèrica |
| `bathrooms` | float | Feature numèrica (decimal) |
| `bedrooms` | float | Feature numèrica (entera) |
| `beds` | float | Feature numèrica (entera) |
| `amenities` | llista (text) | Feature (Multi-Hot) |
| `price` | string (amb `$`) | **Target** |
| `minimum_nights` | int | Feature numèrica |
| `has_availability` | boolean | Excloure |
| `availability_30/60/90/365` | int | Excloure |
| `number_of_reviews_ltm` | int | Excloure |
| `review_scores_rating` | float | Excloure, justificació a **D-002** |

Les justificacions de les decisions d'exclusió de variables es recullen al document *Decision Register*, a l'entrada **D-001**.

## 3. Neteja de dades

La neteja de les dades es realitza mitjançant una funció: `clean_data()`.

Aquesta funció encapsula 3 funcions amb objectius diferents:

- `clean_cols_and_rows()`: S'eliminen les columnes que s'han descartat i, sobre el dataset resultant s'eliminen totes les files amb un valor nul a qualsevol columna que s'ha decidit mantenir. S'assegura en passos intermedis que no hi hagi ni columnes duplicades ni ID duplicats.

- `type_conversion()`: Es realitzen les conversions de tipus que s'han identificat necessàries. 

- `filter_values()`: Es filtren els valors restants per assegurar que totes les files tenen valors dins el rang de definició de les columnes.

Durant tot el procés es manté un registre de la forma del dataset, per observar les pèrdues que es generen en realitzar cadascuna de les diferents neteges.

### 3.1. `clean_cols_and_rows()`

La funció `clean_cols_and_rows()` s'encarrega de seleccionar les columnes que es conservaran i eliminar els registres que no compleixen els requisits bàsics de qualitat de les dades.

En primer lloc, elimina les columnes descartades durant l'anàlisi inicial. A continuació, comprova si hi ha columnes duplicades i en conserva només una còpia.

Una particularitat del dataset és la columna `amenities`. Com que les llistes de serveis estan emmagatzemades com a cadenes de text dins del CSV, cal interpretar-ne el contingut per poder treballar-hi com a llistes de Python. Per fer-ho, s'utilitza `ast.literal_eval()`.

Durant la inspecció inicial es van detectar registres amb llistes de serveis buides, representades com `['']`. Aquests registres s'eliminen, ja que no aporten informació sobre els serveis de l'allotjament. També s'eliminen les llistes buides (`[]`).

Posteriorment, s'eliminen els registres amb identificadors (`id`) duplicats, conservant-ne la primera aparició.

Finalment, s'eliminen totes les files que contenen almenys un valor nul en qualsevol de les columnes que es conserven.

L'eliminació dels registres incomplets es realitza després de descartar les columnes no utilitzades, per evitar perdre observacions a causa de valors nuls en variables que no intervenen en el projecte. Aquesta decisió i la justificació de l'exclusió de `review_scores_rating` es documenten al *Decision Register*, a l'entrada **D-002**.

### 3.2. `type_conversion()`

Aquesta funció aplica les conversions de tipus necessàries per facilitar el tractament de les variables durant les fases posteriors del projecte.

Les operacions realitzades són les següents:

- **`price`:** la variable objectiu es troba inicialment emmagatzemada com una cadena de text amb el símbol del dòlar. S'aplica la funció auxiliar `clean_price()` per obtenir un valor numèric de tipus `float`.
- **`bedrooms`:** tot i que la columna original és de tipus `float`, s'ha comprovat que tots els valors observats són enters. Es verifica aquesta condició i es converteix la columna a `int`.
- **`beds`:** s'aplica el mateix procediment que a `bedrooms`, ja que els valors observats també són enters.
- **`host_is_superhost`:** els valors booleans originals estan representats per les cadenes de text `'t'` i `'f'`. Es transformen mitjançant un mapatge binari: `'f'` passa a 0 i `'t'` passa a 1.

La columna `bathrooms` es manté com a `float`, ja que conté valors decimals, concretament increments de 0,5. Per tant, no es considera adequat convertir-la a enter.

### 3.3. `filter_values()`

Aquesta funció aplica restriccions sobre els valors de determinades columnes per eliminar registres que contenen valors fora dels rangs considerats vàlids per al projecte.

Els rangs s'estableixen mitjançant la configuració del projecte i els seus límits són inclusius. Quan una fila incompleix el rang definit per almenys una de les columnes, s'elimina del dataset.

La funció també genera un recompte de les files que incompleixen el rang de cadascuna de les columnes, que s'incorpora al registre de resultats.

Aquest filtratge es basa exclusivament en els rangs definits per a les variables. No aplica cap selecció basada en la freqüència de les categories ni en altres mètriques estadístiques.

Els rangs son:
| Columna	| Valor mínim	| Valor màxim |
|accommodates	| 1	| 20 |
|bathrooms | 0 | 20 |
|bedrooms	| 0	| 20 |
|beds	| 0	| 50 |
|minimum_nights	| 1	| 365 |
| price	| 1	| Sense límit |

Aquests intervals s'han definit com a criteris de validesa per a les variables i es poden modificar mitjançant el fitxer de configuració YAML. La decisió d'establir aquests límits es documenta al *Decision Register*, a l'entrada **D-003**.


### 3.4. Resultats després de la neteja.

Durant la funció, es va fent un recull de la dimensionalitat del dataset que resta de les transformacions, i es recull en un *report.json*.

Els resultats després de cada pas son:

| Procès aplicat | Nombre de files | Nombre de columnes |
| --- | --- | --- |
| Forma original | 19833 | 25 | 
| Eliminació de les columnes no usades | 19833 | 12 |
| Eliminació de columnes duplicades | 19833 | 12 |
| Eliminació de serveis buits | 19799 | 12 |
| Eliminació de files duplicades per ID | 19799 | 12 |
| Eliminació de files amb valors nuls | 19711 | 12 | 
| Conversió de tipus | 19711 | 12 |
| Filtre de valors | 19710 | 12 |

En conjunt, el procés de neteja elimina 123 registres, aproximadament un 0,62% del dataset original. La reducció de columnes es produeix principalment en seleccionar les variables que es consideren útils per als models, passant de 25 a 12 columnes.

## 4. Anàlisi exploratòria de dades 

Un cop finalitzada la neteja, es realitza una anàlisi exploratòria del dataset per estudiar la distribució del preu, les característiques dels allotjaments i les relacions entre les variables explicatives i el target.

Per analitzar la freqüència de les categories de neighbourhood, property_type i room_type, així com la presència dels serveis de amenities, es genera una representació binària exploratòria mitjançant variables indicadors (one-hot encoding i codificació multietiqueta).

Aquesta representació amplia el dataset de 12 a 296 columnes. Cal distingir aquesta codificació exploratòria del procés definitiu de feature engineering, que es descriu en un apartat posterior

### 4.1. Distribució del **target**

| Estadístic | price |
|:---|---:|
| count | 19710 |
| mean | 129.283 |
| std | 424.529 |
| min | 7 |
| 1% | 15 |
| 5% | 22 |
| 10% | 27 |
| 25% | 40 |
| 50% | 65 |
| 75% | 112 |
| 90% | 199 |
| 95% | 300 |
| 99% | 999 |
| max | 9120 |
| skewness | 12.6409 |
| kurtosis (excés) | 180.184 |
| zero_count | 0 |
| negative_count | 0 |

La columna **target** presenta una distribució molt asimètrica, amb una cua superior molt llarga. La mitjana (129.28) és gairebé el doble de la mediana (65), i la desviació estàndard (424.53) supera més de tres vegades la mitjana. Aquesta cua està formada per pocs anuncis amb preus extrems: el 95 % dels preus és inferior a 300, però el màxim arriba a 9120. Aquests valors s'han decidit mantenir, amb la seva corresponent justificació al document *Decision Register*, a l'entrada **D-004**.

Aquesta distribució pot dificultar l'entrenament dels models predictors, especialment si s'usa una funció de perdua basada en l'error quadràtic, ja que els registres amb els preus molt elevats poden tenir una influencia desproporcionada en l'ajust.

Per reduir aquest efecte es considera treballar amb **log(target)**, que comprimeix la cua superior. Les estadístiques amb **log(target)** són:

| Estadístic | log(price) |
|:---|---:|
| count | 19710 |
| mean | 4.25646 |
| std | 0.852343 |
| min | 1.94591 |
| 1% | 2.70805 |
| 5% | 3.09104 |
| 10% | 3.29584 |
| 25% | 3.68888 |
| 50% | 4.17439 |
| 75% | 4.7185 |
| 90% | 5.2933 |
| 95% | 5.70378 |
| 99% | 6.90675 |
| max | 9.11823 |
| skewness | 1.11954 |
| kurtosis (excés) | 3.31765 |
| zero_count | 0 |
| negative_count | 0 |

La transformació logarítmica redueix notablement l'asimetria de la distribució: l'skewness passa de 12,64 a 1,12 i la curtosi en excés de 180,18 a 3,32. Tot i que la distribució transformada encara presenta una cua dreta, aquesta és considerablement menys pronunciada.

L'embolcall `LogTarget` transforma el target amb el logaritme durant l'entrenament i aplica l'exponencial a les prediccions per retornar-les a l'escala original. Aquesta operació permet entrenar els models en escala logarítmica i avaluar-ne les prediccions en unitats de preu. Cal tenir present que l'exponencial de la predicció en escala logarítmica no equival necessàriament a la mitjana condicional del preu original.

### 4.2. Anàlisi de les features

Després de la codificació exploratòria, el dataset conté 19.710 observacions i 294 features potencials, excloent `id` i `price`: 289 variables binàries, 5 variables numèriques, l'identificador `id` i el target `price`. Per tant, es disposa de 294 features potencials per al modelatge, ja que `id` es conserva únicament per a traçabilitat i no s'utilitza com a variable explicativa. No hi ha valors nuls.

#### 4.2.1. Features numèriques

| Feature | mitjana | std | min | mediana | p95 | max | skewness |
|:---|---:|---:|---:|---:|---:|---:|---:|
| accommodates | 3.35 | 2.19 | 1 | 2 | 8 | 18 | 1.65 |
| bathrooms | 1.32 | 0.64 | 0 | 1 | 2 | 16 | 4.06 |
| bedrooms | 1.57 | 1.01 | 0 | 1 | 3 | 16 | 2.11 |
| beds | 2.25 | 1.86 | 0 | 2 | 6 | 40 | 3.37 |
| minimum_nights | 8.50 | 16.85 | 1 | 2 | 32 | 365 | 7.42 |

Les cinc variables tenen asimetria positiva, i `minimum_nights` és la més marcada (mediana de 2 nits i màxim de 365). Els valors alts d'`accommodates`, `bedrooms`, `bathrooms` i `beds` corresponen probablement a allotjaments atípics (grans cases, hostals) i es mantenen perquè són reals. Les escales són molt diferents entre elles, cosa que obliga a estandarditzar-les per a Ridge i KNN. L'estandardització s'ajustarà només amb les dades d'entrenament. Els models d'arbres no la necessiten.

#### 4.2.2. Features binàries

![Prevalença de les columnes binàries](binary_features_prevalence.png)

| Prevalença | Nre. de features | % |
|:---|---:|---:|
| < 1 % | 154 | 53.3 % |
| 1 – 5 % | 60 | 20.8 % |
| 5 – 20 % | 38 | 13.1 % |
| 20 – 50 % | 21 | 7.3 % |
| ≥ 50 % | 16 | 5.5 % |

La distribució de freqüències mostra que una part important de les variables binàries són poc freqüents. En concret, 214 de les 289 variables (74 %) tenen valor 1 en menys del 5 % de les observacions, i 75 (26 %) apareixen en menys de 20 anuncis.

A l'altre extrem, algunes variables són gairebé constants. Per exemple, `amenity_wifi` apareix en el 97,8 % dels anuncis, mentre que `amenity_essentials` i `amenity_kitchen` ho fan en el 94,2 % i el 88,3 %, respectivament.

Les variables molt poc freqüents poden aportar informació limitada i dificultar l'estimació dels seus efectes. Per altra banda, les variables gairebé constants tenen poca capacitat de discriminació. Aquestes observacions motiven l'avaluació de llindars mínims de freqüència per reduir la dimensionalitat del dataset, que es descriu al punt 6.

#### 4.2.3. Relació amb el target 

Les correlacions es calculen sobre les 19710 observacions i es comparen en tres versions: Pearson amb `price`, Pearson amb `log(price)` i Spearman. Spearman només depèn dels rangs, així que és idèntic per a `price` i `log(price)`.

Es calculen tres mesures d'associació entre les features i el target: Pearson amb price, Pearson amb log(price) i Spearman. Aquesta última mesura es manté igual en les dues escales del target, ja que el logaritme és una transformació monòtona i no modifica l'ordre de les observacions.

Les correlacions de Pearson amb `price` són generalment baixes: el valor màxim és de 0,33 i la mitjana del valor absolut és de 0,02. Aquesta mesura és sensible als valors extrems, que poden influir notablement en l'associació lineal observada.

En utilitzar `log(price)`, les correlacions de Pearson augmenten en valor absolut per a 260 de les 294 features analitzades, i el valor màxim passa de 0,33 a 0,60. Per aquest motiu, s'utilitza també l'escala logarítmica per estudiar les associacions amb el preu, seguint la linea amb la transformació considerada per al modelatge.

| Feature | Spearman | Pearson log(price) | Pearson price |
|:---|---:|---:|---:|
| accommodates | 0.697 | 0.599 | 0.161 |
| room_entire_home/apt | 0.626 | 0.544 | 0.111 |
| beds | 0.592 | 0.490 | 0.141 |
| bedrooms | 0.542 | 0.479 | 0.135 |
| amenity_air_conditioning | 0.480 | 0.435 | 0.135 |
| amenity_tv | 0.342 | 0.306 | 0.078 |
| amenity_crib | 0.335 | 0.287 | 0.049 |
| amenity_familykid_friendly | 0.332 | 0.292 | 0.087 |
| amenity_high_chair | 0.317 | 0.287 | 0.089 |
| amenity_dishwasher | 0.292 | 0.276 | 0.089 |
| bathrooms | 0.248 | 0.246 | 0.108 |
| room_private_room | -0.608 | -0.530 | -0.121 |
| amenity_lock_on_bedroom_door | -0.218 | -0.199 | -0.061 |
| amenity_smoking_allowed | -0.168 | -0.157 | -0.068 |
| amenity_pets_live_on_this_property | -0.145 | -0.126 | -0.037 |
| amenity_first_aid_kit | -0.130 | -0.121 | -0.058 |

Les associacions més fortes s'observen en variables estructurals de l'allotjament, com `accommodates`, `room_type`, `beds` i `bedrooms`. En canvi, la majoria de les variables relacionades amb serveis presenten correlacions marginals més modestes (|ρ| mitjà aproximat de 0,07). Les variables de barri i tipus de propietat també presenten associacions generalment febles (mitjana aproximada de 0,03).

Algunes variables de serveis, com l'aire condicionat, els bressols o les trones, presenten associacions positives amb el preu. Aquestes relacions poden reflectir característiques associades a determinats tipus d'allotjament, com ara pisos més grans o orientats a famílies, i no necessàriament un efecte directe del servei sobre el preu.

Cal recordar que aquestes correlacions són marginals: no controlen l'efecte de les altres variables i no permeten establir relacions causals.


### 4.3. Conclusions de l'anàlisi exploratori de dades

- Les variables estructurals de l'allotjament presenten les associacions més fortes amb el preu. Per tant, és important conservar-les en el conjunt de features. Les variables d'amenities poden complementar aquesta informació, tot i que individualment presentin correlacions més modestes.

- S'intueix que amb un efecte marginal tan petit per a la majoria de serveis, el cost de relaxar un únic requeriment serà normalment baix, i l'optimitzador necessitarà relaxar-ne diversos o tocar variables estructurals per baixar el preu predit.

- Algunes amenities poden estar relacionades entre si o representar característiques similars. Aquesta possible redundància s'haurà de tenir en compte en el disseny de les restriccions de l'optimitzador.


## 5. Enginyeria de característiques

A partir de les dades netes, es transformen les variables categòriques i la llista de serveis (`amenities`) en variables numèriques mitjançant tècniques de codificació binària. També s'agrupen categories amb significats similars i es redueix la dimensionalitat del dataset, procurant conservar tanta informació rellevant com sigui possible.

La funció `feature_engineering()` encapsula tot aquest procés en cinc etapes:

- Codificació de les variables categòriques.
- Agrupació de serveis redundants.
- Agrupació de tipus de propietat poc freqüents.
- Eliminació de serveis poc freqüents.
- Assignació d'un ordre determinista a les columnes.

### 5.1. Codificació de les variables categòriques

Aquesta codificació es realitza mitjançant la funció `create_dummies()`.

S'aplica a les columnes `amenities`, `neighbourhood`, `property_type` i `room_type`. Abans d'aplicar la codificació es netejen els noms dels diferents valors de les variables per tal d'eliminar accents, substituir espais i guions, convertir a minúscules...

En el cas de les variables `neighbourhood` i `property_type`, els possibles valors nuls es converteixen en categories específiques: `fora_bcn` i `no_property_info`, respectivament. Aquest tractament permet gestionar eventuals valors absents sense perdre registres. En el dataset analitzat, però, no apareix cap observació amb aquestes categories.

Per a les variables `neighbourhood`, `property_type` i `room_type` s'utilitza *One-Hot Encoding*, generant una columna binària per a cada categoria.

En canvi, per a amenities s'utilitza *Multi-Hot Encoding*, ja que cada allotjament pot disposar de diversos serveis simultàniament. Es genera una columna binària per a cada servei, que pren el valor 1 si l'allotjament en disposa i 0 en cas contrari.

Totes les variables binàries generades es representen amb el tipus `int8` per reduir el consum de memòria.

La decisió d'utilitzar aquestes tècniques de codificació per transformar les variables categòriques i multietiqueta es documenta al *Decision Register*, a l'entrada **D-005**.

### 5.2. Agrupació de serveis redundants

Un procés que es realitza mitjançant la funció `group_redundant_amenities()`, que agrupa les columnes corresponents a serveis amb significats iguals o relacionats.

Abans de fer l'agrupació, s'eliminen dues columnes corresponents a serveis el nom dels quals s'ha perdut durant el procés de traducció i dels quals no es pot recuperar el significat. Aquesta eliminació no s'ha pogut fer en etapes anteriors, ja que encara no s'havien generat les columnes individuals dels serveis.

Els grups de variables de servei redundants es defineixen en un fitxer YAML de configuració.

Per a cada grup es genera una nova variable binària que pren el valor 1 si almenys un dels serveis que el formen és present a l'allotjament, i 0 si no n'hi ha cap. Un cop generada la nova variable, s'eliminen les columnes originals del grup.

Aquesta transformació redueix el nombre de variables i evita mantenir separadament indicadors que poden representar característiques molt semblants. Cal tenir present, però, que alguns grups inclouen serveis relacionats, però no necessàriament equivalents en tots els casos.

Els criteris utilitzats per seleccionar i agrupar aquests serveis es documenten al *Decision Register*, a l'entrada **D-006**.

### 5.3. Agrupació de tipus de propietats poc frequents

Una altra oportunitat identificada per reduir la dimensionalitat és l'agrupació de les categories de tipus de propietat amb una freqüència baixa.

S'ha observat que hi ha un nombre considerable de tipus de propietat amb una presència reduïda al dataset. Per aquest motiu, es considera convenient aplicar un filtre de freqüència.

El llindar mínim es defineix al fitxer de configuració YAML i s'ha establert en 20 observacions. Aquesta elecció és fruit de la comparació de diferents configuracions mitjançant validació creuada, que s'explica al punt 6.

Com que ja existia la categoria `property_other` abans d'aquest procés, s'ha decidit agrupar-hi les categories que no arriben al llindar establert. D'aquesta manera, en lloc d'eliminar completament aquestes observacions de la representació, se'n conserva la informació general que pertanyen a algun dels tipus de propietat agrupats.

La decisió d'agrupar les categories amb menys de 20 observacions i la justificació d'aquest criteri es documenten al *Decision Register*, a les entrades **D-007** i **D-009**.

### 5.4. Eliminació de serveis poc frequents

De manera anàloga al tractament dels tipus de propietat, s'ha identificat que es pot reduir la dimensionalitat eliminant els serveis amb una freqüència molt baixa.

A partir de l'anàlisi exploratòria de dades, s'ha observat que una proporció considerable dels serveis apareix en molt pocs allotjaments. Per determinar quins serveis es conserven, s'ha establert un llindar mínim de freqüència de 100 observacions, també seleccionat mitjançant validació creuada.

A diferència dels tipus de propietat, no existeix una categoria general `amenity_other` on agrupar els serveis poc freqüents. Per aquest motiu, s'ha optat per eliminar directament les columnes que no arriben al recompte mínim establert.

La decisió d'establir un llindar mínim de 100 observacions i eliminar les amenities que no l'assoleixen es documenta al *Decision Register*, a les entrades **D-008** i **D-009**.

### 5.5. Resultats despres de l'enginyeria de dades

D'igual manera que amb la funció `clean_data()`, la funció `feature_engineering()` també recull un registre del canvi en la dimensionalitat del dataset, i el guarda en el mateix arxiu *report.json*.

Els resultats despres de cada pas son:

| Procès aplicat | Nombre de files | Nombre de columnes |
| --- | --- | --- |
| Codificació de variables binàries | 19710 | 296 |
| Agrupació de serveis redundants | 19710 | 264 | 
| Agrupació de tipus de propietats poc frequents | 19710 | 253 |
| Eliminació de serveis poc frequents | 19710 | 190 |

En conjunt, el procés manté les 19.710 observacions i redueix el nombre de columnes de 296 a 190. Això representa una reducció neta de 106 columnes (aproximadament un 35,8 %).

La dimensió final reflecteix tant l'agrupació de variables com l'eliminació de categories poc freqüents. Finalment, s'assigna a les columnes l'ordre definit al fitxer YAML, per garantir un esquema consistent amb les etapes posteriors del projecte.

Els paràmetres utilitzats durant tot aquest procés es troben centralitzats al fitxer YAML de configuració. Aquesta decisió d'implementació es documenta al Decision Register, a l'entrada **D-010**.

## 6. Selecció dels llindars de freqüència mitjançant validació creuada

### 6.1. Objectiu 

Durant l'anàlisi exploratòria de dades s'ha identificat una elevada proporció de categories poc freqüents, tant en els tipus de propietat com en els serveis disponibles als allotjaments.

Per reduir la dimensionalitat del dataset, s'han plantejat diferents llindars mínims de freqüència. Però, una reducció excessiva de variables podria comportar una pèrdua d'informació rellevant per a la predicció del preu.

Per aquest motiu, s'ha realitzat un procés de validació creuada amb l'objectiu de comparar diferents combinacions de llindars i determinar quina ofereix un compromís adequat entre la reducció del nombre de variables i el rendiment predictiu dels models.

### 6.2. Configuracions avaluades

S'han definit dos conjunts de valors per als llindars de freqüència:

- min_count_property: 10, 20, 50 i 100 observacions.

- min_count_amenity: 10, 20, 50, 100 i 200 observacions.

S'han avaluat totes les combinacions possibles entre aquests valors, obtenint un total de 20 configuracions diferents d'enginyeria de característiques.

Per a cadascuna de les configuracions s'han avaluat els predictors següents:

| Predictor | Configuració d'hiperparàmetres |
| Mean | Sense hiperparàmetres |
| Median | Sense hiperparàmetres | 
| Ridge (Log) | alpha: 0.01, 0.1, 1, 10, 100 i 1000 | 
| KNN (Log) | k: d'1 a 40 |
| Random Forest (Log) | n_trees: 25, 50 i 100; max_depth: 4, 6, 8 i 12; min_samples_leaf: 1, 3, 5, 7 i 10 |
| Gradient Boosting (Log) | n_estimators: 100 i 300; learning_rate: 0.05, 0.1 i 0.2; max_depth: 3, 4, 5 i 6; subsample: 0.75 i 0.9 | 

Els predictors Ridge, KNN, Random Forest i Gradient Boosting s'han avaluat utilitzant la transformació logarítmica del target. Els predictors Mean i Median s'han inclòs com a models de referència (baselines), per disposar d'una referència senzilla amb què comparar els resultats dels models més complexos.

En total, s'han avaluat 156 configuracions de predictors i hiperparàmetres per cadascuna de les 20 configuracions d'enginyeria de característiques, és a dir, 3.120 configuracions de model.

La decisió d'utilitzar la validació creuada per seleccionar els llindars de freqüència i els criteris emprats en aquesta comparació es documenten al *Decision Register*, a l'entrada **D-009**.

### 6.3. Metodologia de validació

L'avaluació s'ha realitzat mitjançant validació creuada K-Fold, amb cinc particions, barrejant aleatòriament les observacions abans de generar-les i utilitzant una llavor fixa per garantir la reproductibilitat dels resultats.

Abans d'iniciar la validació creuada, el dataset es divideix aleatòriament en dos subconjunts: un 80 % destinat a l'entrenament i la validació creuada, i un 20 % reservat com a conjunt de test independent. La partició es realitza amb una llavor fixa (GLOBAL_SEED = 42).

La validació creuada s'aplica exclusivament al subconjunt d'entrenament. En cada fold, quatre de les cinc particions s'utilitzen per entrenar el predictor i la restant per validar-lo. La llavor 42 també s'utilitza en la generació dels folds i en els components aleatoris dels predictors, per facilitar la reproductibilitat dels experiments.

En els predictors amb transformació logarítmica del target (ridge_log, knn_log, rf_log i gb_log), el model s'entrena utilitzant el logaritme del preu. Un cop obtingudes les prediccions, s'aplica la funció exponencial per recuperar els valors en l'escala original. D'aquesta manera, tots els predictors es poden avaluar sobre la mateixa escala.

El rendiment de cada configuració es calcula a partir dels resultats obtinguts en les cinc particions.

### 6.4. Mètrica d'avaluació

La mètrica principal utilitzada per comparar els predictors és el *MAE*, que calcula la mitjana dels errors absoluts entre els preus predits i els preus reals.

Aquesta mètrica permet interpretar directament l'error mitjà en les unitats originals del preu i facilita la comparació entre diferents configuracions de predictors.

Un valor de MAE més baix indica un millor rendiment predictiu.

### 6.5. Consideracions metodològiques

Cal tenir en compte que les transformacions basades en freqüència s'han aplicat abans de generar les particions de validació creuada. Per tant, els recomptes utilitzats per decidir quines categories es conserven s'han calculat sobre tot el subconjunt d'entrenament, incloent-hi les observacions que posteriorment formen part de les particions de validació.

Aquesta circumstància introdueix una certa contaminació d'informació entre les particions (data leakage), ja que les dades de validació intervenen indirectament en la selecció de les variables. Tot i que no s'utilitza la variable objectiu per prendre aquestes decisions, els resultats de la validació creuada poden ser lleugerament optimistes.

Aquesta limitació s'ha identificat durant la revisió metodològica del projecte. Es considera convenient corregir-la en una futura revisió del pipeline, calculant els llindars de freqüència exclusivament a partir de les dades d'entrenament de cada partició. Tanmateix, aquesta modificació implicaria repetir el procés de validació creuada, que té un cost computacional elevat. Tenint en compte les limitacions de temps i les altres tasques pendents del projecte, s'ha decidit mantenir els resultats actuals i deixar aquesta correcció com una millora futura. Aquesta limitació queda documentada al *Decision Register*, a l'entrada **D-009**.

## 7. Dataset final

### 7.1. Composició del dataset

Després d'aplicar els processos de neteja i enginyeria de característiques descrits als apartats anteriors, s'obté el dataset final, format per **19.710 registres i 189 columnes**. Aquestes columnes corresponen a 188 variables predictores i una variable objectiu, `price`, que representa el preu de l'allotjament.

La columna identificadora `id` s'elimina del dataset final, ja que no aporta informació predictiva necessària per al model. Les variables predictores inclouen les variables numèriques originals, les variables binàries generades mitjançant la codificació One-Hot i Multi-Hot i les variables agrupades durant el procés d'enginyeria de característiques.

### 7.2. Generació i emmagatzematge

La generació del dataset processat es duu a terme mitjançant un script independent que executa seqüencialment les funcions `clean_data()`, `feature_engineering()` i `create_processed_file()`.

Els paràmetres de configuració, inclosos els llindars de freqüència seleccionats durant la validació creuada, es recuperen del fitxer YAML. D'aquesta manera, la generació del dataset final utilitza la configuració establerta després del procés d'avaluació dels diferents llindars.

El resultat es desa en un fitxer CSV, a la ubicació especificada al fitxer YAML mitjançant les claus `processed_path` i `processed_file`. Aquest fitxer conté el conjunt complet de dades processades, sense haver aplicat encara la separació entre entrenament i test.

La decisió de separar la generació del dataset processat dels scripts d'avaluació i emmagatzemar-ne el resultat en un fitxer CSV es documenta al *Decision Register*, a l'entrada **D-011**.