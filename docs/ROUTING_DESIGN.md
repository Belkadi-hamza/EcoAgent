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
- La commande `python scripts/generate_routing_demo.py --n-points 50 --n-vehicles 3 --seed 42 --out data/synthetic/routing_demo.json` sérialise un `RoutingRequest` reproductible. Toutes les données restent déclarées synthétiques; elles ne décrivent pas des lieux ou charges observés. Le générateur ne calcule pas de distances et n’appelle pas le solveur.
- Toute demande porte `data_source="synthetic"` et `is_synthetic=true`; les résultats futurs devront aussi porter `is_synthetic=true`.
- Le squelette ne contient aucun point de production ni distance fabriquée. Les coordonnées fictives des tests sont isolées dans les fixtures de test.

## Algorithme cible

- CVRP avec OR-Tools `RoutingModel` et stratégie initiale `FirstSolutionStrategy.PATH_CHEAPEST_ARC`.
- Contraintes : capacité véhicule en kg, maximum d’arrêts par véhicule, disponibilité des véhicules et priorités low/normal/high (pondération/coût à définir et évaluer).
- La matrice doit être produite par une source déclarée : OSRM auto-hébergé ou OpenRouteService pour coûts routiers réels; matrice synthétique reproductible uniquement pour tests/démonstrations synthétiques. Ne jamais convertir des coordonnées en distance routière par supposition.
- Timeout cible par défaut : 30 s. Les points non assignables seront explicitement retournés dans `unassigned_points`.

## Contrat API prévu

`POST /v1/routing/optimize`, en miroir de l’API Forecast v1. Le client fournit dépôt, points, véhicules, objectif et `data_source` obligatoire. La réponse contient les routes, les totaux avec unités, l’algorithme, le temps de résolution, la provenance, `is_synthetic` par route et `schema_version`.

## Limites connues

- Pas de fenêtres temporelles (`time windows`) en v1.
- Pas de multi-dépôt en v1.
- Pas d’intégration de matrice réelle ou de solveur à cette étape.
- Pas de coordonnées de bacs ou de dépôts Casablanca fournies par le dataset NYC DSNY.

## TODO d’implémentation réelle

1. Obtenir et documenter les coordonnées opérationnelles réelles, ou utiliser le générateur synthétique distinct avec étiquetage explicite.
2. Choisir et versionner la source de matrice (A recommandé pour une évaluation contrôlée; B pour prototype connecté) et définir son attribution/licence, coûts et gestion d’erreurs.
3. Implémenter et tester les matrices asymétriques, unités, indisponibilités et cache.
4. Ajouter OR-Tools `RoutingModel`, capacité, max stops, priorités et timeout 30 s.
5. Formaliser et tester les points non assignés, incluant la comparaison demande/capacité.
6. Exposer `POST /v1/routing/optimize`, validation, logs structurés, métriques de latence et tests API.
7. Comparer les routes synthétiques et réelles sans mélanger leurs résultats ni leur provenance.
