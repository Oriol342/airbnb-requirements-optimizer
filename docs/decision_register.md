# Decision Register

This document records and justifies the decisions made throughout the project. It also examines their implications and limitations.

## D-001. Exclusió de variables administratives i identificadores

Durant l'exploració inicial del dataset es va decidir excloure diverses columnes del conjunt original. Els motius d'exclusió són diferents segons la naturalesa de cada variable i es detallen a continuació.

| Columna | Decisió final | Justificació |
| :--- | :---: | :--- |
| `Unnamed: 0` | Excloure | Correspon a un índex de fila generat durant l'exportació del fitxer original i no aporta informació rellevant per al problema. |
| `host_id` | Excloure | És un identificador de l'amfitrió. No es considera una característica necessària per descriure l'allotjament ni un requisit habitual en les consultes dels usuaris. |
| `host_listings_count` | Excloure | Indica el nombre d'anuncis gestionats per un amfitrió. No descriu directament les característiques de l'allotjament ni es considera una informació habitualment necessària en les consultes dels usuaris. |
| `zipcode` | Excloure | Tot i que aporta informació geogràfica, s'ha prioritzat la representació de la ubicació mitjançant el barri (`neighbourhood`), ja que és una referència més natural i habitual per als usuaris. |
| `latitude`, `longitude` | Excloure | Permeten identificar la ubicació geogràfica amb més precisió, però s'ha optat per representar-la mitjançant el barri. Aquesta aproximació s'ajusta millor a la manera habitual com els usuaris especifiquen la ubicació desitjada. |
| `has_availability` | Excloure | Indica si l'anunci té disponibilitat en el moment de la consulta de les dades. És una característica temporal de l'anunci i no una propietat intrínseca de l'allotjament. |
| `availability_30/60/90/365` | Excloure | Representen la disponibilitat de l'allotjament en diferents horitzons temporals. Són variables dinàmiques que depenen de l'estat de les reserves i no de les característiques pròpies de l'allotjament. |
| `number_of_reviews_ltm` | Excloure | Indica el nombre de ressenyes rebudes durant els darrers dotze mesos. Es considera una mètrica d'activitat de l'anunci, no una característica pròpia de l'allotjament. |
| `review_scores_rating` | Excloure | En les proves preliminars amb Ridge sobre el logaritme del preu, la incorporació d'aquesta variable pràcticament no va modificar el MAE (57,73 sense la variable i 57,72 amb la variable). A més, aproximadament un 24 % dels registres no disposaven d'aquesta informació, fet que hauria comportat una reducció considerable de les observacions disponibles si s'haguessin eliminat les files incompletes. |

## D-002. Eliminació de registres incomplets

S'ha decidit eliminar tots els registres que continguin algun valor nul en les columnes conservades del dataset. Aquesta operació es duu a terme després d'eliminar les columnes excloses, per evitar descartar registres a causa de valors nuls en variables que no s'utilitzaran en les fases posteriors del projecte.

Durant aquest procés es va observar que la columna `review_scores_rating` contenia un nombre considerable de valors nuls. Si s'hagués mantingut aquesta variable, l'eliminació dels registres incomplets hauria comportat la pèrdua d'aproximadament un 24 % de les observacions.

Aquesta manca de puntuació pot estar relacionada amb diferents situacions, com ara anuncis nous que encara no han rebut ressenyes o registres en què aquesta informació no està disponible.

Tot i que la valoració dels allotjaments podria semblar una característica rellevant per a la predicció del preu, s'ha decidit excloure `review_scores_rating` per evitar una reducció tan significativa de la mida del dataset. Aquesta decisió també és coherent amb les proves preliminars, en què la incorporació de la variable pràcticament no va millorar el MAE.

## D-003. Definició dels intervals de filtratge

Durant el preprocessament s'ha decidit establir intervals de validesa per a determinades variables numèriques del dataset, amb l'objectiu d'excloure registres amb valors que no es consideren admissibles per al problema plantejat.

Els intervals s'han definit mitjançant el fitxer de configuració YAML i s'apliquen a les variables `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights` i `price`.

Aquesta decisió permet controlar els valors que entren en el procés d'entrenament i evitar que registres amb valors fora dels intervals establerts condicionin els resultats dels models.

Els límits són inclusius i es poden modificar centralitzadament mitjançant la configuració, sense haver de modificar el codi del pipeline.

## D-004. Tractament dels valors extrems

Durant l'anàlisi exploratòria de dades es van identificar valors extrems en la variable objectiu `price`, que contribueixen a generar una distribució fortament asimètrica i amb una cua dreta molt pronunciada.

S'ha decidit conservar aquests registres en el dataset, ja que no es disposa de criteris objectius que permetin classificar-los com a errors o valors invàlids. En lloc d'eliminar-los, s'ha optat per aplicar una transformació logarítmica sobre la variable objectiu en aquells predictors que ho requereixen.

Aquesta transformació redueix considerablement l'asimetria de la distribució, tot i que aquesta continua presentant una cua dreta. D'aquesta manera, es conserva la informació dels allotjaments amb preus elevats sense que aquests valors tinguin una influència tan desproporcionada durant l'entrenament dels models que utilitzen aquesta transformació.

Cal tenir en compte que la presència de valors extrems pot influir especialment en les mètriques basades en errors quadràtics, com ara el MSE i el RMSE, que penalitzen de manera més intensa els errors grans. Per aquest motiu, s'ha prioritzat el MAE com a mètrica principal d'avaluació, ja que és menys sensible a aquests valors extrems.

## D-005. Codificació de variables categòriques

S'ha decidit transformar les variables categòriques del dataset en variables numèriques binàries mitjançant tècniques de codificació One-Hot i Multi-Hot.

En concret, s'utilitza One-Hot Encoding per a les variables `neighbourhood`, `property_type` i `room_type`, mentre que les amenities es transformen mitjançant Multi-Hot Encoding, ja que cada allotjament pot disposar de múltiples serveis simultàniament.

Aquesta representació permet incorporar les característiques categòriques als models de machine learning sense introduir una relació d'ordre artificial entre les diferents categories.

Com a conseqüència, el nombre de columnes del dataset augmenta considerablement respecte del conjunt original.

## D-006. Agrupació d'amenities relacionades

Durant l'anàlisi de les amenities s'ha observat que algunes representen característiques molt similars o serveis relacionats. Per aquest motiu, s'ha decidit agrupar determinats conjunts d'amenities en variables comunes.

Per exemple, les variables `air_conditioning` i `central_air_conditioning` s'agrupen en una única variable `amenity_air_conditioning`. El mateix criteri s'aplica a altres conjunts de serveis, com ara les connexions a internet, els televisors o les rentadores.

L'agrupació es realitza mitjançant una operació de màxim entre les variables binàries originals. Per tant, la nova variable pren el valor 1 quan almenys una de les amenities del grup és present.

Aquesta decisió permet reduir la dimensionalitat del dataset i consolidar característiques relacionades. Tanmateix, comporta una pèrdua de granularitat, ja que deixa de distingir entre les diferents variants d'un mateix servei.

## D-007. Agrupació de tipus d'allotjament poc freqüents

S'ha decidit agrupar en una única categoria, `property_other`, els tipus d'allotjament que apareixen menys de 20 vegades al dataset.

Aquesta decisió respon a la baixa freqüència d'algunes categories, que podria dificultar l'estimació dels seus efectes durant l'entrenament dels models.

Mitjançant aquesta agrupació es redueix el nombre de variables binàries generades durant la codificació One-Hot, alhora que es conserva la informació general sobre l'existència d'aquests tipus d'allotjament.

Com a conseqüència, es perd la distinció entre les categories agrupades, però s'evita mantenir variables associades a un nombre molt reduït d'observacions.

## D-008. Eliminació d'amenities poc freqüents

S'ha decidit eliminar les amenities que apareixen en menys de 100 allotjaments del dataset.

Aquesta decisió es basa en la baixa freqüència de moltes amenities observada durant l'anàlisi exploratòria. Les variables binàries amb molt poques observacions positives poden dificultar l'estimació de patrons predictius fiables i incrementar la dimensionalitat sense aportar necessàriament informació útil.

El llindar de freqüència permet conservar les amenities amb una presència suficient en el conjunt de dades i descartar les més minoritàries.

Com a conseqüència, es redueix el nombre de variables predictores, però també es descarta informació sobre serveis poc habituals que podrien tenir capacitat predictiva en determinats casos.

## D-009. Selecció dels llindars de freqüència mitjançant validació creuada

Els llindars utilitzats per agrupar els tipus d'allotjament i eliminar les amenities poc freqüents condicionen directament la composició i la dimensionalitat del dataset. Per aquest motiu, s'ha decidit avaluar diferents combinacions de llindars mitjançant validació creuada.

S'han considerat quatre valors possibles per al llindar de freqüència dels tipus d'allotjament (`10`, `20`, `50` i `100`) i cinc valors per al llindar de les amenities (`10`, `20`, `50`, `100` i `200`). Això dona lloc a un total de 20 configuracions diferents.

Les configuracions s'han comparat mitjançant una validació creuada K-Fold de cinc particions, utilitzant el MAE com a mètrica principal d'avaluació. La selecció s'ha basat en el rendiment mitjà obtingut pels predictors avaluats.

Finalment, s'han establert els llindars de 20 ocurrències per als tipus d'allotjament i 100 per a les amenities.

Cal tenir present que durant aquest procés s'ha identificat una limitació metodològica: els filtres de freqüència es van calcular sobre el conjunt d'entrenament complet abans de generar les particions de validació creuada. Per tant, la selecció de variables també va rebre informació de les observacions que posteriorment formaven part dels subconjunts de validació. Aquesta limitació es documenta com una possible contaminació d'informació (*data leakage*) i queda identificada com una millora futura del projecte.

## D-010. Centralització de la configuració del pipeline

S'ha decidit centralitzar els paràmetres de configuració del preprocessament en un fitxer YAML, en lloc de definir-los directament dins del codi de les funcions.

Aquesta configuració inclou, entre d'altres, els intervals de filtratge, els llindars de freqüència, les columnes que s'han d'excloure i la selecció i ordenació de les variables predictores.

Aquesta decisió permet modificar el comportament del pipeline sense haver de modificar-ne la implementació, facilita l'experimentació amb diferents configuracions i millora la reproductibilitat dels resultats.

També permet mantenir una configuració comuna entre els diferents scripts que intervenen en el preprocessament i la generació del dataset final.

## D-011. Generació i emmagatzematge del dataset processat

S'ha decidit separar la generació del dataset processat dels scripts utilitzats per a la validació creuada i l'avaluació dels predictors.

Per aquest motiu, s'ha implementat un script independent que executa seqüencialment les funcions `clean_data()`, `feature_engineering()` i `create_processed_file()`, utilitzant els paràmetres definits al fitxer YAML.

Aquest script aplica els llindars seleccionats després de la validació creuada sobre el dataset complet i desa el resultat en un fitxer CSV. La ubicació i el nom del fitxer es defineixen mitjançant les claus `processed_path` i `processed_file` del YAML.

El dataset resultant conté 19.710 registres i 189 columnes, incloent-hi la variable objectiu `price` i excloent-ne l'identificador `id`.

Aquesta separació permet disposar d'un dataset processat únic i reproduïble, que es podrà utilitzar posteriorment en les fases d'entrenament, validació i avaluació dels models.

## D-012. Selecció dels predictors avaluats

S'ha decidit avaluar quatre predictors entrenables, tots amb transformació logarítmica del target: `ridge_log`, `knn_log`, `rf_log` i `gb_log`. També s'inclouen dos predictors constants, `mean` i `median`, com a referència.

Els quatre predictors representen famílies de models amb supòsits diferents: un model lineal regularitzat, un model basat en veïns, un conjunt d'arbres per *bagging* i un conjunt d'arbres per *boosting*. Això permet comparar no només la precisió, sinó també el tipus de paisatge de preus que cada model ofereix a l'optimitzador.

Les referències constants estableixen el rendiment mínim exigible: un model que no les supera no aprèn cap relació útil entre les característiques i el preu. La mediana és la referència més exigent en MAE, ja que és la predicció constant que minimitza l'error absolut.

Les versions dels predictors sense transformació logarítmica (`ridge`, `knn`, `random_forest`, `gradient_boosting`) continuen disponibles al registre de models, però no s'han inclòs en la validació creuada, d'acord amb la decisió de treballar amb el logaritme del preu (**D-004**).

## D-013. Protocol de validació dels predictors

S'ha decidit separar un 20 % de les dades com a conjunt de test abans de qualsevol experiment, i seleccionar els hiperparàmetres mitjançant una validació creuada de 5 particions sobre el 80 % restant. La partició i la generació dels folds utilitzen la llavor fixa 42.

El conjunt de test no intervé en cap decisió de modelatge: ni en la selecció d'hiperparàmetres dels predictors ni en la dels optimitzadors. D'aquesta manera, l'avaluació final (**D-017**) és una estimació independent de l'error sobre dades no vistes.

La validació creuada permet utilitzar totes les observacions d'entrenament tant per entrenar com per validar, i obtenir una estimació de la variabilitat del rendiment entre particions.

Com a limitació, les particions són aleatòries. Si hi ha allotjaments duplicats o gairebé idèntics, poden quedar repartits entre entrenament i validació, i afavorir els models que reprodueixen observacions concretes. L'abast d'aquest efecte s'avalua a l'entrada **D-018**. A més, els llindars de freqüència de les variables es van calcular abans de generar les particions, una limitació ja documentada a l'entrada **D-009**.

## D-014. MAE com a criteri de selecció d'hiperparàmetres

S'ha decidit utilitzar el MAE, calculat en l'escala original del preu (dòlars), com a únic criteri per seleccionar els hiperparàmetres dels predictors. La resta de mètriques (RMSE, Median AE, MAPE, R², *within 20 %*, *under rate* i mediana del residu logarítmic) es calculen per descriure el comportament dels models, però no intervenen en la selecció.

El MAE s'expressa en les mateixes unitats que el preu, cosa que en facilita la interpretació, i és menys sensible als valors extrems que les mètriques quadràtiques, un aspecte rellevant en una distribució amb una cua dreta tan pronunciada (**D-004**).

A més, el criteri és coherent amb la transformació logarítmica del target. Un model entrenat sobre el logaritme del preu prediu aproximadament la mediana condicionada, i la mediana és precisament l'estimació que minimitza l'error absolut.

Com a conseqüència, la selecció no té en compte explícitament l'asimetria del cost dels errors: infravalorar el preu es considera més costós que sobreestimar-lo, però el MAE penalitza igual els dos tipus d'error. La *under rate* es reporta per fer visible aquest aspecte.

## D-015. Ampliació incremental de les graelles d'hiperparàmetres

S'ha decidit construir les graelles de cerca de manera incremental. Quan la millor configuració d'un predictor es trobava en un extrem de l'interval de valors provat per a un hiperparàmetre, s'hi afegien valors addicionals en aquella direcció i es reprenia la validació creuada.

Aquest procediment permet comprovar si els límits inicials de la graella condicionaven els resultats sense haver de definir d'entrada una graella molt àmplia, amb un cost computacional elevat. El sistema de checkpoints permet afegir configuracions sense repetir les ja avaluades.

Com a limitació, en les graelles finals el millor valor de `max_depth` del `rf_log` (16) i de `max_depth` i `n_estimators` del `gb_log` (7 i 400) continua a l'extrem superior de l'interval provat. Per tant, no es pot descartar que valors més grans millorin lleugerament el MAE de validació. En el cas del `rf_log`, el valor mínim de `min_samples_leaf` (1) ja és el mínim possible.

## D-016. Regla d'un error estàndard aparellada per escollir la configuració

S'ha decidit no escollir directament la configuració amb el MAE mitjà més baix de cada predictor, sinó aplicar la regla d'un error estàndard aparellada. Es consideren equivalents a la millor configuració totes aquelles la diferència de MAE de les quals no supera un error estàndard, calculat sobre les diferències fold a fold, i d'entre les equivalents s'escull la més simple.

Amb només 5 particions, diferències d'un o dos dòlars en el MAE mitjà no es poden distingir de la variabilitat deguda a la partició. Com que totes les configuracions s'avaluen sobre els mateixos folds, l'error estàndard de les diferències aparellades és més precís que el de cada mitjana per separat.

Escollir la configuració més simple d'entre les equivalents redueix el risc de sobreajust i el cost de predicció. Aquest segon aspecte és especialment rellevant per a l'optimitzador, que consulta el predictor centenars de vegades per a cada sol·licitud.

Com a conseqüència, la configuració escollida pot tenir un MAE de validació lleugerament superior al de la millor configuració. En els resultats obtinguts, la diferència és de 0,5 dòlars en el `rf_log` i d'1,5 dòlars en el `gb_log`.

## D-017. Avaluació final única sobre el conjunt de test

S'ha decidit avaluar els predictors sobre el conjunt de test una sola vegada, un cop fixades les configuracions escollides a la validació creuada. Cada predictor s'entrena amb tot el conjunt d'entrenament i s'avalua amb les mateixes mètriques que a la validació creuada.

Per al MAE es calcula un interval de confiança del 95 % per *bootstrap* (2.000 remostrejos), així com l'interval de la diferència aparellada respecte del millor model. Com que tots els models s'avaluen sobre els mateixos remostrejos, aquest interval permet determinar si la diferència entre dos models és significativa.

Els resultats del test no s'utilitzen per tornar a seleccionar models ni hiperparàmetres. Si es fes, el conjunt de test passaria a formar part del procés de selecció i deixaria de ser una estimació independent de l'error.

## D-018. Tractament dels allotjaments duplicats

S'ha decidit no eliminar del dataset els allotjaments amb un vector de característiques idèntic, sinó quantificar-ne l'efecte en l'avaluació final. Per a cada observació de test es comprova si existeix alguna observació d'entrenament amb exactament les mateixes característiques, i les mètriques es calculen tant sobre tot el conjunt de test com excloent aquestes observacions.

La neteja de dades ja elimina els registres amb identificadors duplicats, però diversos anuncis diferents poden descriure allotjaments iguals, per exemple quan un mateix amfitrió publica diversos pisos idèntics. Aquests anuncis són reals i no es poden considerar errors, de manera que eliminar-los alteraria la distribució de les dades.

L'anàlisi mostra que un 5,5 % de les observacions de test tenen un bessó exacte a l'entrenament i un 5,6 % de les d'entrenament estan duplicades dins del mateix conjunt. Els duplicats no expliquen el rendiment general dels models, però sí l'avantatge del `knn_log` sobre el `gb_log` en el test complet: si s'exclouen, l'ordre entre els dos models s'inverteix, tot i que la diferència no és significativa en cap dels dos casos.

Com a limitació, la comprovació només detecta duplicats exactes. No identifica allotjaments gairebé idèntics que difereixin en alguna característica, que també poden afavorir els models més locals. Una partició agrupada per amfitrió permetria controlar aquest efecte, però l'identificador `host_id` es va excloure del dataset (**D-001**).

## D-019. Predictor per defecte de l'optimitzador

S'ha decidit utilitzar el `gb_log` com a predictor per defecte de l'optimitzador, tot i que el `knn_log` obté el MAE més baix tant a la validació creuada com al test.

En el conjunt de test, la diferència de MAE entre tots dos (1,49 dòlars) no és significativa, i l'avantatge del `knn_log` prové dels allotjaments amb un bessó exacte a l'entrenament (**D-018**). Sobre la resta d'observacions, el `gb_log` obté un MAE inferior. A més, el `gb_log` té el MAPE més baix de tots els models i és el millor en les franges de preu fins a 114 dòlars, que representen el 75 % del conjunt de test.

L'optimitzador no prediu el preu d'allotjaments existents, sinó de perfils modificats a partir d'una sol·licitud. La capacitat del `knn_log` de reproduir el preu d'allotjaments ja vistos és, per tant, menys rellevant en aquest ús. A més, el `knn_log` defineix un paisatge de preus irregular: modificar una sola característica pot canviar completament els veïns més propers i fer variar el preu en una direcció inesperada.

El predictor per defecte es defineix al fitxer de configuració `predictors.yaml` i es pot canviar sense modificar el codi. La resta de predictors continuen disponibles i es comparen en l'experiment conjunt d'optimitzadors i predictors, que és el que ha de confirmar o revisar aquesta decisió.

## D-020. Relaxacions definides relatives a la sol·licitud i en la direcció que abarateix

S'ha decidit definir totes les relaxacions respecte de la sol·licitud (`x0`) i permetre-les només en la direcció que, en principi, abarateix l'allotjament. Les variables numèriques només poden baixar (places, banys, dormitoris, llits) o, en el cas de `minimum_nights`, pujar fins a 365 nits. Els serveis només es poden eliminar, mai afegir, i els grups de categories (`room_type`, `property_type`, `neighbourhood`) permeten canviar de categoria. Només `host_is_superhost` es pot canviar en qualsevol sentit. A més, s'imposen les relacions `bedrooms ≤ accommodates` i `bedrooms ≤ beds` entre variables numèriques.

El motiu és que l'optimitzador busca un perfil que **relaxi** els requisits de l'usuari perquè càpiga en el pressupost. Un candidat que millorés la sol·licitud en alguna característica numèrica o que afegís un servei no demanat no seria una relaxació, i faria el problema trivial: el preu només es pot abaixar renunciant a alguna cosa. Definir l'espai de cerca relatiu a `x0` fa que les regles es compleixin per construcció en els algorismes que l'exploren directament, i dona un significat directe al cost de relaxació. Les relacions entre variables numèriques eviten perfils incoherents, com ara un allotjament amb més dormitoris que places.

Com a conseqüència, el candidat no pot ser mai "millor" que la sol·licitud, i la validació d'un candidat (`is_feasible_by_definition`) es pot fer sense consultar el predictor. Com a limitació, la direcció que abarateix és una suposició: si el predictor assigna un preu més baix a un perfil amb més serveis o amb més places, aquests perfils no s'exploren. Tampoc es consideren els canvis que podrien interessar l'usuari però que no són una relaxació. Les relacions numèriques no estan garantides pels moviments (**D-024**), de manera que alguns veïns generats no són vàlids i es descarten sense gastar cap avaluació.


## D-021. Cost de relaxació amb un cost fix per tocar una característica

S'ha decidit que el cost de relaxar una variable numèrica tingui dues parts: un cost fix pel fet de tocar-la i un cost proporcional a quant s'allunya del límit de relaxació. Concretament, `w · (ρ + (1 − ρ) · d)`, amb `d = |x − x0| / |límit − x0|` i `ρ = 0.5` (`rho` a `spec.yaml`). El cost dels grups de categories, dels serveis i de les variables independents és el pes de la característica si es canvia.

Amb `ρ = 0.5`, baixar un sol dormitori ja costa la meitat del pes, i relaxar-lo fins al límit en costa el pes sencer. D'aquesta manera es prefereixen les solucions que canvien poques característiques i es penalitzen les moltes petites relaxacions repartides, que són més difícils d'entendre per a l'usuari. Un cost purament proporcional faria equivalent repartir la relaxació entre moltes variables o concentrar-la en una de sola.

Com a conseqüència, el cost no és additiu en el nombre de passos, i el valor `ρ = 0.5` és una decisió de disseny que no s'ha validat amb usuaris ni s'ha inclòs a cap graella. Un `ρ` diferent canviaria el balanç entre canviar poques característiques molt i moltes poc, i podria alterar el rànquing dels optimitzadors. El cost és exacte i barat de calcular, de manera que el problema queda formulat com la minimització d'una funció coneguda sota una restricció de caixa negra (el pressupost).


## D-022. Matriu de costos dirigida entre zones

S'ha decidit que canviar de barri tingui un cost que depèn de la distància, representat per una matriu `M` dirigida, on `M[i, j]` és el cost de passar de la zona demanada `i` a l'acceptada `j`. Les 68 columnes `neighbourhood_*` barregen tres nivells geogràfics (10 districtes, 57 barris i 1 subzona, `el_born`), i la matriu es construeix a partir d'un graf de contigüitat entre barris, en què dos barris són veïns si comparteixen una frontera de longitud positiva. El cost es mesura en passos del graf (barri → barri: distància al graf; districte → barri: distància des de la vora del districte; barri → districte: distància al barri més llunyà més 0.5; subzona → x: 0.5 més el cost des del barri pare; x → subzona: cost fins al barri pare).

Un canvi a un barri contigu no s'hauria de penalitzar igual que un canvi a l'altra punta de la ciutat. A més, la relació és asimètrica: acceptar qualsevol barri d'un districte quan es demanava un barri concret és una relaxació, i fer-ho a l'inrevés (demanar un districte i acceptar-ne només un barri) en canvi no ho és. Per això la matriu és dirigida i no una simple distància. El script que la genera valida les entrades i el resultat (finita, diagonal zero, bloc barri-barri simètric i cap drecera, és a dir, desigualtat triangular en totes les ternes).

La matriu es desa en passos (el cost màxim és de 9.5, del Poble-sec al districte de Nou Barris) i es divideix pel màxim en carregar-la, de manera que `M ∈ [0, 1]`: un barri contigu costa 1/9.5 ≈ 0.105 vegades el pes, i el canvi de zona més llunyà, el pes sencer. Normalitzar-la fa que el cost de canviar de zona sigui comparable amb el de la resta de famílies, que valen com a màxim el seu pes.

Com a limitació, la proximitat es mesura només per contigüitat administrativa i no per similitud de preu, d'atractiu turístic o de comunicacions. Dos barris contigus poden tenir preus molt diferents, i dos barris llunyans poden ser força similars des del punt de vista de l'usuari. Els costos de 0.5 per als canvis de nivell (barri → districte, subzona) són convencions de disseny.

## D-023. Criteri comú per comparar candidats

S'ha decidit que tots els optimitzadors comparin els candidats amb el mateix criteri, basat en les regles de factibilitat de Deb. Un candidat dins del pressupost és sempre millor que un de fora. Entre dos candidats dins del pressupost, guanya el de menor cost de relaxació. Entre dos candidats fora del pressupost, guanya el de menor violació relativa, `(preu − pressupost) / pressupost`, i el cost de relaxació només desempata.

Aquest criteri evita haver de combinar el cost i la violació en un sol valor escalar amb un pes arbitrari, i es pot aplicar a qualsevol algorisme, tant a la tria de la millor solució com a l'ordenació de la població del genètic. Si cap candidat cap en el pressupost, l'optimitzador retorna el que s'hi acosta més en lloc de no retornar res. Com que la millor solució es tria sempre amb el mateix criteri, les comparacions entre algorismes són coherents: la diferència entre ells és l'estratègia de cerca, no la manera de jutjar el resultat. La `loss` del benchmark (**D-029**) segueix el mateix ordre.

Com a conseqüència, el criteri només dona una ordenació, i els algorismes que necessiten un escalar (el simulated annealing) han de definir-ne un a part, que només guia la cerca (**D-026**). Entre dos candidats fora del pressupost, el cost de relaxació no es té en compte, de manera que la cerca es dirigeix primer cap al pressupost i només després cap a costos més baixos.


## D-024. Conjunt de moviments compartit entre optimitzadors

S'ha decidit que els tres optimitzadors comparteixin el mateix conjunt de moviments (`MoveSet`), que depèn només de l'especificació i de la sol·licitud i rep el generador aleatori de l'optimitzador. Els moviments són els següents: una variable numèrica avança o retrocedeix passos dins de `[x0, límit]`; un grup `choice` salta a una altra categoria; un grup `remove` treu o restaura un servei demanat; i una variable independent s'inverteix. El genètic en fa servir la mutació i l'encreuament uniforme per famílies, i el simulated annealing el moviment de veïnatge. Tres decisions de disseny en defineixen el comportament:

- **Selecció primer de la família.** S'escull primer una família i després una columna dins d'ella. Les famílies numèriques, `choice` i `independent` pesen 1, i el grup de serveis pesa `√(nombre de serveis demanats)`. Si s'escollís una columna directament a l'atzar, els serveis (fins a 94 columnes) s'endurien gairebé tots els moviments. El pes d'arrel quadrada és un punt intermedi: dona als serveis més presència que a una família sola, però sense que dominin.
- **Moviments reversibles.** Tots els moviments es poden desfer, de manera que la cerca no està obligada a relaxar cada cop més i pot recuperar una característica abandonada.
- **Salts de barri esbiaixats pel cost.** La probabilitat de saltar del barri `i` al barri `j` és proporcional a `exp(−M[i, j] / neighbourhood_scale)`. Amb l'escala per defecte (0.2) i la matriu actual (**D-022**), un barri contigu és unes 1.7 vegades més probable que un a dos passos. Això manté els salts propers a la zona demanada sense prohibir cap destí.

Compartir el conjunt de moviments fa que les diferències entre algorismes no provinguin de com es genera el veïnatge. Com a limitació, els moviments respecten l'estructura de cada grup però no les relacions numèriques de la **D-020**, i el pes `√n`, l'escala de barri de 0.2 i el límit de 50 intents són valors fixats sense graella de validació. Si es modifiquen els moviments, caldria repetir la validació creuada dels optimitzadors.


## D-025. Selecció dels tres algorismes d'optimització

S'ha decidit comparar tres algorismes que representen famílies diferents de cerca: el *simulated annealing* (cerca local estocàstica d'una sola solució), un algorisme genètic (metaheurística poblacional) i l'optimització bayesiana amb un *Tree-structured Parzen Estimator* (TPE, via `TPESampler` d'Optuna).

El problema és minimitzar un cost conegut sota una restricció de caixa negra, amb un espai mixt de variables enteres, categòriques i uns 100 binaris, i amb un predictor que és car de consultar. Les dues primeres famílies són les alternatives clàssiques per a espais combinatoris i només necessiten comparar candidats. L'optimització bayesiana és la família estàndard quan cada avaluació és cara, i permet comprovar si modelar el paisatge de preus compensa respecte de les cerques sense model.

Dins de l'optimització bayesiana, s'ha escollit el TPE en lloc d'un procés gaussià. El TPE modela `p(x | bo)` i `p(x | dolent)` amb estimadors de densitat i proposa els punts que maximitzen el quocient. Per això treballa directament sobre l'espai mixt (enters, categories, molts binaris) sense haver de codificar `X`, a diferència d'un procés gaussià, que modelaria el preu directament. El TPE també admet la violació del pressupost com a restricció (`constraints_func`), de manera que els *trials* infactibles es classifiquen per com s'acosten al pressupost.

Com a limitació, els *trials* aleatoris inicials del TPE mostregen cada `keep:<servei>` amb probabilitat 0.5, de manera que renuncien de mitjana a la meitat dels serveis demanats. El seu preu cau molt per sota del pressupost, però amb un cost de relaxació alt. Aquest comportament explica bona part dels resultats del bayesià (primers èxits ràpids però amb molta relaxació). No s'ha comparat amb un procés gaussià, de manera que no es pot afirmar que el TPE sigui millor en aquest problema, només que és més directe d'aplicar.


## D-026. Energia penalitzada del simulated annealing

S'ha decidit que el *simulated annealing* utilitzi una energia escalar penalitzada, `E = cost de relaxació + violation_weight · violació relativa del pressupost`, per decidir l'acceptació dels veïns. Si `violation_weight` no s'indica, val 5 × `max_relaxation_cost()`, de manera que s'adapta a l'escala dels pesos de cada sol·licitud.

El simulated annealing necessita un sol valor per comparar candidats i per aplicar el criteri de Metropolis. Per als candidats dins del pressupost, `E` és el cost de relaxació, i per als de fora domina el terme de violació, que empeny la cerca cap al pressupost. El factor 5 és un compromís: si el pes fos massa petit, la cerca no arribaria al pressupost quan cal relaxar gairebé tot, i si fos massa gran, el paisatge d'energia seria molt abrupte.

L'energia només guia el passeig. La millor solució no s'escull per l'energia, sinó amb el criteri comú (**D-023**), que s'actualitza després de cada avaluació independentment de si el veí s'accepta o no. Com a limitació, el factor 5 no s'ha inclòs a la validació creuada i s'ha mantingut fix, de manera que no es coneix la sensibilitat dels resultats a aquest valor.


## D-027. Pressupost relatiu al preu predit i exclusió dels predictors constants

S'ha decidit definir el pressupost de cada sol·licitud del benchmark com `factor × preu predit de x0`, amb `factor ∈ {0.9, 0.75, 0.6}` (de fàcil a difícil), en lloc de fer-ho respecte del preu real. S'han exclòs del benchmark els predictors constants (`mean` i `median`) i s'han mantingut `ridge_log`, `knn_log`, `rf_log` i `gb_log`.

Amb un pressupost relatiu al preu predit, `x0` mai no cap en el pressupost (el factor és inferior a 1), de manera que totes les sol·licituds requereixen relaxació, i la dificultat és la mateixa per a tots els predictors. Amb un pressupost relatiu al preu real, la dificultat dependria de l'error de cada predictor sobre l'allotjament, i algunes sol·licituds podrien tenir `x0` ja dins del pressupost. Els tres factors permeten observar com canvia el rànquing quan augmenta la dificultat. A la validació creuada, pràcticament totes les sol·licituds són resolubles (prevalença 0.992), de manera que els factors donen senyal a tots els predictors.

Els predictors constants s'exclouen perquè el seu preu no canvia amb cap relaxació: qualsevol pressupost inferior al valor constant faria la sol·licitud irresoluble per a tots els optimitzadors, i només afegiria còmput.

Com a limitació, les sol·licituds no són idèntiques entre predictors: un predictor que sobreestima un allotjament dona un pressupost més generós. Les comparacions entre predictors s'han d'interpretar amb aquesta reserva, mentre que les comparacions entre optimitzadors per a un mateix predictor no en queden afectades. A més, el pressupost es compara amb el preu predit, que és aproximadament la mediana condicionada (**D-014**), i els optimitzadors no apliquen cap marge de seguretat.


## D-028. Pressupost dur d'avaluacions, llavors aparellades i memòria cau

S'ha decidit comparar els optimitzadors en igualtat de condicions amb tres mecanismes. El primer és un **pressupost dur de 150 crides al predictor** per execució, incloent-hi la de `x0`, que s'implementa amb subclasses (`HardQueryBudget`) que aturen l'optimitzador just abans de la crida 151. El segon són **llavors aparellades**: la llavor de cada execució depèn només de l'allotjament, del factor i de la repetició, i no del predictor, de l'algorisme ni de la configuració. El tercer és una **memòria cau de prediccions** compartida per totes les configuracions d'una mateixa tasca (predictor i allotjament).

Les crides al predictor són l'operació cara i la mesura natural del cost, de manera que fixar-ne el nombre és més just que fixar el temps o les iteracions, que depenen de la implementació i de la màquina. Com que els límits de l'optimitzador són suaus (una iteració que travessa el límit s'acaba, i una generació sencera en el genètic), calia el límit dur perquè cap algorisme no pogués fer més avaluacions que els altres. Les llavors aparellades fan que totes les configuracions es comparin sobre els mateixos nombres aleatoris i permeten fer tests aparellats. La memòria cau només accelera el càlcul: el comptador d'avaluacions de cada optimitzador no canvia. Cada execució comprova que les crides comptades coincideixin amb les observades al predictor, i un *manifest* amb el hash dels fitxers d'entrada impedeix barrejar resultats calculats amb configuracions diferents.

Com a limitació, les conclusions es refereixen a 150 avaluacions. Amb molt més pressupost, el bayesià tindria temps d'aprendre a recuperar serveis, i les diferències de cost podrien reduir-se. A més, la comparació és per avaluacions i no per temps: el bayesià té un cost propi (ajustar el TPE) que el genètic i el simulated annealing no tenen. En el simulated annealing, això fa que el límit sigui sempre el d'avaluacions i que el que canviï entre configuracions sigui la temperatura en què acaba la cerca.


## D-029. Pèrdua penalitzada com a criteri de selecció i referència de millor cost conegut

S'ha decidit utilitzar com a criteri principal de selecció i comparació una pèrdua (`loss`) que combina èxit i cost en un sol valor. Un èxit compta el seu cost de relaxació normalitzat, a [0, 1]. Un fracàs compta `1 + min(violació relativa, 1)`, de manera que sempre és pitjor que qualsevol èxit i un fracàs més proper al pressupost és millor. Els costos es divideixen per `max_relaxation_cost()` de la sol·licitud. La resta de mètriques (`success`, `solve_rate`, `cost_gap`, `best_known_rate`, `anytime_auc`, etc.) es calculen per descriure el comportament, però no intervenen en la selecció.

L'objectiu és trobar una solució dins del pressupost i que relaxi poc, i cap de les dues mètriques per separat ho captura. Només mirar l'èxit premiaria els algorismes que renuncien a gairebé tot, i només mirar el cost entre els èxits compararia cada optimitzador sobre conjunts de sol·licituds diferents. La `loss` segueix el mateix ordre que el criteri comú (**D-023**). La normalització per `max_relaxation_cost()` evita que les sol·licituds amb molts serveis (entre 6.75 i 60.75 de cost màxim, mitjana 25.9, amb la matriu de barris dels experiments) pesin més que les altres.

Com que l'espai de cerca no es pot enumerar, no es coneix l'òptim de cada sol·licitud. En lloc d'això, es calculen dues referències a partir de totes les execucions sobre la mateixa sol·licitud: `solvable` (alguna execució ha trobat un candidat dins del pressupost) i `best_known` (el cost mínim trobat per qualsevol execució).

Com a limitació, el `cost_gap` i el `best_known_rate` es mesuren respecte de la millor solució trobada, no respecte de l'òptim real. Un algorisme que trobés solucions millors que tots els altres milloraria la referència, però no el seu propi `cost_gap`. A més, `solvable = 0` no demostra que una sol·licitud no tingui solució. La combinació d'èxit i cost en un sol valor implica una ponderació implícita: un fracàs sempre costa més que qualsevol èxit, i la `loss` no permet ajustar quant es valora haver de relaxar poc davant d'assegurar una resposta.


## D-030. Validació creuada dels optimitzadors sobre el conjunt d'entrenament i test només a l'experiment final

S'ha decidit seleccionar els hiperparàmetres dels optimitzadors sobre un subconjunt fix del 20 % del conjunt d'entrenament (subconjunt de validació), i utilitzar el conjunt de test només a l'experiment final. La validació creuada i la comparació final llegeixen la mateixa secció `protocol` de `configs/optimizer_benchmark.yaml` i resolen els problemes amb el mateix codi, de manera que les configuracions s'escullen en les mateixes condicions en què després es comparen. Els allotjaments base es trien estratificats per preu real en 4 quantils, amb el mateix nombre d'allotjaments a cada estrat, i només es conserven els que formen una sol·licitud vàlida.

Aquesta decisió és coherent amb el protocol dels predictors (**D-013**): el conjunt de test no ha intervingut ni en l'entrenament dels predictors ni en la selecció dels hiperparàmetres dels optimitzadors, i per tant l'experiment final és una estimació independent. L'estratificació per preu assegura que s'inclouen tant allotjaments econòmics com cars, en lloc de dependre de com queda repartida la mostra.

Com a limitació, els allotjaments de la validació creuada provenen del conjunt d'entrenament dels predictors, de manera que les prediccions hi són una mica optimistes. Els *folds* de la validació creuada són només grups d'allotjaments que serveixen per estimar l'error estàndard de les mitjanes, i no particions d'entrenament i validació.


## D-031. Configuració dels optimitzadors seleccionada per a cada predictor a l'experiment final

S'ha decidit que l'experiment final no utilitzi la configuració global de cada optimitzador (la de `configs/optimizers.yaml`, la de menor `loss` mitjana entre predictors, amb desempat per menys avaluacions), sinó la **millor configuració de cada optimitzador per a cada predictor**, segons les `loss` per predictor de la validació creuada.

Els hiperparàmetres òptims depenen molt del predictor. Amb `ridge_log`, `rf_log` i `gb_log` el simulated annealing funciona millor amb la configuració més freda, i amb `knn_log` aquesta configuració és de les pitjors i funciona millor la més exploratòria. En el genètic, amb `knn_log` convé més mutació, mentre que amb la resta de predictors convé la mutació més suau. Una configuració única penalitzaria injustament els algorismes amb alguns dels predictors, i el rànquing dependria més de la configuració global que de l'algorisme.

Com a limitació, escollir la millor configuració per a cada predictor utilitza la mateixa validació creuada que la selecció global i, per tant, no introdueix cap fuita cap al test. Tanmateix, multiplica per quatre el nombre de configuracions escollides i augmenta lleugerament el risc de sobreajust a la validació. `configs/optimizers.yaml` conté la configuració global, que és la que s'utilitza si no se n'especifica cap altra.


## D-032. Optimitzador recomanat segons el predictor

S'ha decidit recomanar el **genètic** com a optimitzador per al predictor per defecte (`gb_log`, **D-019**) i el **bayesià** si es canvia a `knn_log`. El recomanat depèn, per tant, del predictor, i no hi ha un únic optimitzador millor.

Amb `gb_log` el genètic obté la menor `loss` (0.038), el 99.9 % d'èxit i la solució més propera a la sol·licitud (2.3 canvis de mitjana). Amb `ridge_log`, `rf_log` i `gb_log` el rànquing és sempre genètic > simulated annealing > bayesià, amb diferències significatives. Amb `knn_log` el rànquing s'inverteix: el paisatge de preus irregular fa que les cerques locals avancin a cegues, mentre que el bayesià, que no depèn de la continuïtat local, resol més sol·licituds. Si l'objectiu és garantir una resposta dins del pressupost amb molt poques consultes (per exemple, una interfície interactiva amb un límit de temps estricte), el bayesià també és la millor opció, a canvi de relaxar més.

Com a limitació, la recomanació es basa en la `loss` (**D-029**) amb pesos uniformes, 150 avaluacions i un pressupost relatiu al preu predit (**D-027**, **D-028**). Amb pesos reals dels usuaris o amb un pressupost d'avaluacions molt superior, el rànquing podria variar. Si es canvia el predictor per defecte, la recomanació s'ha de revisar.
