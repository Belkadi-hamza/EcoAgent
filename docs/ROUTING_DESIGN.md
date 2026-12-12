# Agent 2 — Optimiseur-Tournées

## Décision de provenance géographique

### Options évaluées

| Option | Rigueur académique | Complexité setup | Reproductibilité | Impact démo |
|---|---|---|---|---|
| **A — OSMnx + OSRM auto-hébergé** | Élevée pour coûts routiers réels, si le graphe OSM, son extraction, le profil routier et les coordonnées des dépôts/collectes sont versionnés. OSMnx/OSRM ne fournissent pas les points de collecte. | Élevée : extraction réseau, serveur OSRM et source distincte de coordonnées d’activité. | Bonne si l’extrait, les versions et paramètres sont figés; réseau susceptible d’évoluer. | Réaliste, mais préparation et infrastructure importantes. |
| **B — OpenRouteService** | Bonne pour coûts réels si les coordonnées d’entrée et le service sont tracés; ne résout pas l’absence actuelle de points de collecte. | Faible à moyenne : clé, quota, réseau et limites du forfait. | Moyenne : dépend du service et de ses données courantes. | Rapide, mais fragile aux quotas et à la connectivité. |
| **C — grille synthétique déclarée** | Ne permet aucune conclusion sur les distances ou performances réelles; rigoureuse uniquement comme test fonctionnel déclaré synthétique. | Faible. | Forte avec données, générateur et seed figés. | Stable, sans clé ni service réseau; retenue pour le squelette et la première démo. |

**Décision validée : C pour la première démo; A est la cible proposée pour l’évaluation géographique réelle.** Le dataset NYC DSNY contient des tonnages, pas des coordonnées. Les points C seront des coordonnées générées, pas des sites DSNY ou des bacs existants. La bbox ne transforme pas ces points en lieux réels et aucun coût routier réel n’est calculé à cette phase.

### Provenance, licence et données synthétiques

- La bbox de validation correspond à la bounding box de la relation administrative Casablanca **OSM relation 4072985**, retournée par Nominatim : latitude `33.4933420–33.6409103`, longitude `-7.7512380–-7.4574165`.
- Provenance : OpenStreetMap contributors, relation consultée via Nominatim le 2026-12-11. Les données OSM sont sous **Open Database License (ODbL) 1.0**; attribution à `© OpenStreetMap contributors` et respect de l’ODbL sont requis. Source/attribution : <https://www.openstreetmap.org/copyright> et <https://nominatim.openstreetmap.org/>.
- Il s’agit du rectangle englobant administratif, pas du polygone exact, d’une limite opérationnelle, d’un réseau routier ou d’une liste de collectes. La validation synthétique ne garantit que l’appartenance au rectangle déclaré.
- Le générateur `backend/agents/routing/synthetic.py` produit par défaut **50** points sur une grille régulière **5×10**, avec jitter gaussien d’écart-type `0.001°` et seed `42`; toutes les coordonnées sont bornées à la bbox. Le dépôt synthétique est au centroïde bbox.
- Les charges sont tirées uniformément dans `[50, 300]` kg. Les priorités utilisent une distribution contrôlée par la même seed : **10 % high, 70 % normal, 20 % low**. `numpy.random.default_rng(seed)` contrôle les variations du générateur.
- La commande `./.venv311/bin/python scripts/generate_routing_demo.py --n-points 50 --n-vehicles 3 --seed 42 --out data/synthetic/routing_demo.json` sérialise un `RoutingRequest` reproductible. Toutes les données restent déclarées synthétiques; elles ne décrivent pas des lieux ou charges observés. Le générateur ne calcule pas de distances et n’appelle pas le solveur.
- Toute demande porte `data_source="synthetic"` et `is_synthetic=true`; les résultats futurs devront aussi porter `is_synthetic=true`.
- Le squelette ne contient aucun point de production ni distance fabriquée. Les coordonnées fictives des tests sont isolées dans les fixtures de test.

## Implémentation du solveur

- CVRP avec OR-Tools `RoutingModel`, stratégie initiale `FirstSolutionStrategy.PATH_CHEAPEST_ARC`, puis amélioration `GUIDED_LOCAL_SEARCH`.
- Contraintes : capacité véhicule en kg, maximum d’arrêts par véhicule, disponibilité des véhicules et priorités low/normal/high (pondération/coût à définir et évaluer).
- Le solveur v1 est implémenté dans `backend/agents/routing/service.py` avec OR-Tools `RoutingModel`, `PATH_CHEAPEST_ARC`, `GUIDED_LOCAL_SEARCH`, seed `42`, et dimensions de capacité (grammes entiers) et d’arrêts. La limite dure de recherche est 30 s; le budget de latence v1 arrête la recherche après 4 s et retourne la meilleure solution trouvée. `partial` indique qu'au moins un point reste sans affectation, pas que l'amélioration de la solution s'est arrêtée.
- Avant de construire la matrice ou lancer OR-Tools, le service détecte les cas structurellement infaisables : demande totale supérieure à la capacité totale disponible, nombre de points supérieur au total des limites d'arrêts, ou point trop lourd pour chaque véhicule disponible. Dans ces cas, il retourne immédiatement `partial=true`, tous les IDs dans `unassigned_points`, et un message `Infeasible` décrivant les bornes; la capacité agrégée est la somme des capacités des véhicules, sans multiplication par leur nombre d'arrêts.
- Après résolution, le texte de `message` distingue explicitement `ROUTING_FAIL_TIMEOUT` (budget de recherche réellement atteint), `ROUTING_FAIL`/`ROUTING_INFEASIBLE` (aucune solution) et une solution contenant des points rejetés sous les contraintes véhicules. Une solution complète avec statut `ROUTING_SUCCESS` ne reçoit pas de message de timeout, même si le solveur a fini son amélioration plus tôt que la limite dure.
- La matrice v1 est calculée par la formule haversine dans `backend/agents/routing/distances.py`, arrondie en mètres entiers. **Ce sont des distances à vol d’oiseau estimées, PAS des distances de routes OSRM ni des mesures routières réelles.** L’écart en milieu urbain peut être important; la précision de ±5 % n’est pas garantie.
- Les coûts de durée sont calculés à partir de la distance haversine et d’une vitesse constante de 30 km/h : ils ne modélisent ni trafic ni temps de service. L’objectif `time` est équivalent à `distance` sous cette hypothèse; `cost` est rejeté tant que les coûts d’exploitation ne sont pas définis.
- Les charges individuelles qui ne peuvent être affectées en raison des capacités ou limites d’arrêts sont retournées dans `RoutingResponse.unassigned_points`; `partial` et `message` signalent la couverture incomplète ou l'absence de véhicule.
- Les entrées `data_source` autres que `synthetic` sont rejetées par le solveur tant qu’une matrice OSRM/OpenRouteService n’est pas effectivement intégrée.

## Contrat API

Les trois endpoints v1 sont :

- `POST /v1/routing/optimize` : reçoit un `RoutingRequest` avec dépôt, points, véhicules, objectif et `data_source` obligatoire; retourne un `RoutingResponse` versionné `1.1`, avec routes, unités, provenance, points non assignés et indicateur `partial`.
- `POST /v1/routing/demo?n_points=50&n_vehicles=3` : génère puis optimise une requête synthétique avec seed fixe `42`. Les limites `n_points` et `n_vehicles` doivent être positives.
- `GET /v1/routing/health` : indique `ready`, la version OR-Tools détectée et l'identifiant du solveur `cvrp_guided_local_search`.

La validation FastAPI retourne **422** pour un corps invalide ou un objectif/coût non pris en charge. **503** indique un solveur indisponible ou un timeout global de 35 s; le solveur peut s'arrêter à son budget de recherche et retourne alors sa meilleure solution. `partial=true` signifie que certains points n'ont pas été affectés. Le démarrage de l'application échoue si OR-Tools est absent. Le rate limiting est une amélioration future et n'est pas implémenté en v1.

## Limites connues

- Pas de fenêtres temporelles (`time windows`) en v1.
- Pas de multi-dépôt en v1.
- Pas d’intégration d’une matrice routière réelle; haversine ne représente pas des routes et aucune précision urbaine ≤5 % n’est promise.
- Les priorités influencent les pénalités de points non affectés, mais ne sont pas des contraintes de délai.
- Pas de coordonnées de bacs ou de dépôts Casablanca fournies par le dataset NYC DSNY.

## TODO d’implémentation réelle

1. Obtenir et documenter les coordonnées opérationnelles réelles, ou utiliser le générateur synthétique distinct avec étiquetage explicite.
2. Choisir et versionner la source de matrice (A recommandé pour une évaluation contrôlée; B pour prototype connecté) et définir son attribution/licence, coûts et gestion d’erreurs.
3. Intégrer et tester une matrice de temps/distances routières réelles avec unités, indisponibilités et cache.
4. Ajouter time windows, multi-depot et critères de coûts seulement avec des données opérationnelles définies.
5. Exposer `POST /v1/routing/optimize`, validation, logs structurés, métriques de latence et tests API.
6. Comparer les routes synthétiques et réelles sans mélanger leurs résultats ni leur provenance.
