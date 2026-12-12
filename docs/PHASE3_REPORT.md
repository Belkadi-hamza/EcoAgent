# Phase 3 — Agent 2 Routing : Résumé

## Statut de clôture

La Phase 3 livre un premier solveur de tournées CVRP, ses contrats Pydantic,
une API versionnée et un jeu de données de démonstration explicitement
synthétique. Cette phase valide le fonctionnement logiciel et non la qualité
de trajets opérationnels à Casablanca.

## Algorithme

- Problème résolu : Capacitated Vehicle Routing Problem (CVRP), avec un dépôt.
- Bibliothèque : Google OR-Tools `9.15.6755`.
- Stratégie de première solution : `PATH_CHEAPEST_ARC`.
- Métaheuristique d'amélioration : `GUIDED_LOCAL_SEARCH`.
- Graine du solveur : `42`; un seul worker est configuré pour favoriser la
  reproductibilité.
- Contraintes : capacité des véhicules, nombre maximal d'arrêts par véhicule
  et disponibilité des véhicules.
- Les priorités augmentent le coût de rejet d'un point; elles ne constituent
  pas des fenêtres temporelles.
- Le service distingue les demandes structurellement infaisables avant de
  construire la matrice et d'invoquer OR-Tools.
- Une demande infaisable retourne `partial=true`, les points non assignés et un
  message expliquant les contraintes agrégées concernées.
- Après résolution, les statuts OR-Tools `ROUTING_SUCCESS`, `ROUTING_FAIL`,
  `ROUTING_FAIL_TIMEOUT` et `ROUTING_INFEASIBLE` guident le message de sortie.

## Distances et durées

- Les coûts du solveur sont calculés par la formule haversine sur une sphère.
- Les distances sont des estimations à vol d'oiseau, arrondies en mètres
  entiers pour OR-Tools.
- **Aucune distance de route réelle n'est calculée dans cette version.**
- Les durées retournées supposent une vitesse constante de 30 km/h.
- Trafic, sens uniques, accès, voirie, temps de collecte et détours ne sont pas
  modélisés.
- Il n'y a pas de garantie de précision de ±5 % en contexte urbain.
- Une future évaluation opérationnelle devra intégrer une matrice issue d'une
  source routière documentée et attribuée.

## Provenance des données

- Les points et les charges sont synthétiques et identifiés comme tels dans
  les requêtes/réponses.
- Le générateur utilise la bbox administrative OpenStreetMap de Casablanca,
  relation OSM `4072985`, comme enveloppe géographique.
- La bbox est un rectangle englobant, pas le polygone administratif exact,
  une limite d'exploitation ni une liste de sites de collecte réels.
- Les données OSM sont soumises à l'ODbL 1.0; l'attribution OpenStreetMap reste
  requise lorsque cette source est réutilisée.
- La graine par défaut `42` rend les charges, priorités et positions générées
  reproductibles dans l'environnement logiciel donné.
- La grille s'adapte au nombre de points demandé; 500 points donnent 500
  coordonnées distinctes.
- Le jeu de données NYC DSNY utilisé par l'Agent 1 contient des tonnages, pas
  de coordonnées de bacs ou de dépôts à Casablanca.

## Performance vérifiée

| Cas | Résultat observé |
|---|---|
| 50 points / 3 véhicules | 4,05 s; 50/50 points affectés; environ 135,11 km haversine |
| 500 points / 3 véhicules | 0,048 s; fast-fail d'infaisabilité; 500 points non affectés |

Pour le cas à 500 points, la demande synthétique observée est d'environ
87 418 kg, contre 15 000 kg de capacité totale et 60 arrêts possibles. Le
solveur n'est donc pas lancé; le message mentionne explicitement la capacité
et la limite d'arrêts, pas un timeout.

Les durées sont des mesures ponctuelles de l'environnement de développement et
ne constituent pas des garanties de latence sur une autre machine.

## Contrat API v1

### `POST /v1/routing/optimize`

Reçoit un `RoutingRequest` avec dépôt, points, véhicules, objectif et source
des données déclarée. Retourne un `RoutingResponse` versionné `1.1`, avec les
routes, distances/durées estimées, provenance, points non assignés et état
`partial`.

### `POST /v1/routing/demo`

Génère et optimise une demande synthétique reproductible. Les paramètres
`n_points` et `n_vehicles` sont positifs; la graine est fixée à `42`.

Exemple :

```bash
curl -X POST 'http://127.0.0.1:8000/v1/routing/demo?n_points=50'
```

### `GET /v1/routing/health`

Vérifie l'import d'OR-Tools et retourne le statut, sa version installée et
l'identifiant `cvrp_guided_local_search`.

```bash
curl http://127.0.0.1:8000/v1/routing/health
```

### Codes d'erreur et limites API

- `422` : entrée invalide, valeurs de requête invalides ou objectif non pris en
  charge.
- `503` : solveur indisponible ou timeout global API de 35 secondes.
- Le solveur a sa propre limite de recherche; si une meilleure solution existe,
  elle est retournée. `partial` signifie qu'au moins un point reste non affecté,
  pas simplement que la recherche s'est arrêtée.
- Le démarrage de l'application échoue si OR-Tools est absent.
- Le rate limiting n'est pas implémenté en v1.

## Limites connues v1

- Pas de fenêtres temporelles (`time windows`).
- Pas de multi-dépôt.
- Pas de matrice de distance ou de durée routière réelle.
- Pas de trafic, de coûts d'exploitation ou de temps de service modélisés.
- Les données synthétiques de démonstration ne représentent pas des sites
  d'activité réels.
- L'objectif `cost` reste indisponible tant que les coûts d'exploitation ne
  sont pas définis.
- La sélection de points sous contraintes et la métaheuristique n'offrent pas
  de preuve d'optimalité pour les grandes instances.

## Vérification

- Suite rapide complète : **73 tests réussis**, un test `slow` exclu par défaut.
- Tests routing spécialisés (solveur, générateur et API) : **33 tests**.
- Les tests de capacité vérifient que `total_load_kg` de chaque route ne
  dépasse pas la capacité du véhicule correspondant.
- Les tests couvrent les états infaisables, le timeout forcé, l'unicité de la
  grille à 500 points, la sérialisation Pydantic et les endpoints HTTP.

Commandes de validation :

```bash
./.venv311/bin/python -m pytest tests/test_routing_solver.py -v
./.venv311/bin/python -m pytest tests/test_routing_synthetic.py -v
./.venv311/bin/python -m pytest tests/test_api_routing_v1.py -v
./.venv311/bin/python -m pytest -q
```

## Démarrage et génération de démo

Le script `scripts/bootstrap.sh` prépare les données de forecasting, compare les
modèles et entraîne les modèles sélectionnés. Il **n'inclut pas** la génération
du fichier de démo routing.

Pour générer ce fichier séparément :

```bash
./.venv311/bin/python scripts/generate_routing_demo.py \
  --n-points 50 --n-vehicles 3 --seed 42 \
  --out data/synthetic/routing_demo.json
```

L'API `/v1/routing/demo` génère sa demande à la volée et n'a pas besoin de ce
fichier.

## Commits principaux

- `6476601` — matrice de distances haversine.
- `b3cca84` — solveur CVRP OR-Tools avec Guided Local Search.
- `47d5af6` — endpoints API routing v1, health et démo.
- `985580f` — tests d'intégration API routing v1.
- `92b38b9` — schéma versionné, infaisabilité et génération de grille corrigés.

## Conclusion

La Phase 3 est clôturée comme démonstrateur technique. La Phase suivante peut
commencer avec la séparation explicite entre validation logicielle synthétique
et éventuelle validation métier sur des coordonnées et coûts routiers réels.
