# Rapport de clôture — Phase 5bis

## Résumé

L'Agent 4, Évaluateur-Circularité, est un calculateur déterministe sans modèle
ML, dataset intégré ni masses par défaut. L'API v1 expose son évaluation et ses
seuils de règles pour inspection.

## Décision de données

Option C est retenue : l'appelant fournit les flux et la période. Les rapports
DSNY disponibles ont des périmètres différents et ne constituent pas encore
une série mensuelle harmonisée des destinations nécessaires. Aucun jeu de
données synthétique ou réel n'est inclus.

## Formules et invariants

Pour `T`, somme des seules masses déclarées en kg :

- `recycling_rate = recycled / T`
- `recovery_rate = (recycled + composted + incinerated_with_energy) / T`
- `landfill_rate = landfilled / T`
- `diversion_rate = 1 - landfill_rate`

Le recyclage est inclus dans la récupération et les flux récupérés sont
détournés de l'enfouissement. Les taux ne somment donc pas à 1.
`recycling_rate <= recovery_rate <= diversion_rate`; quand les flux sont
mutuellement exclusifs et complets,
`recycling_rate + landfill_rate <= 1`.

Les entrées exigent des masses finies et non négatives, les flux `recycled` et
`landfilled`, ainsi qu'un total strictement positif. Les flux omis ne sont pas
imputés à zéro et produisent `data_quality="partial"`.

## Seuils et recommandations

Seuils d'avertissement initiaux, configurables par environnement :

| Variable | Défaut |
|---|---:|
| `ECOAGENT_RECYCLING_WARN_THRESHOLD` | 0.20 |
| `ECOAGENT_LANDFILL_WARN_THRESHOLD` | 0.60 |
| `ECOAGENT_RECOVERY_WARN_THRESHOLD` | 0.30 |

Les recommandations sont déterministes et n'altèrent ni les flux ni les taux.
Ces seuils sont des déclencheurs de revue, pas des standards locaux calibrés.

## API et validation

- `POST /v1/circularity/evaluate`
- `GET /v1/circularity/health`
- `GET /v1/circularity/thresholds`
- 25 tests unitaires du calculateur et 8 tests API : **33 tests verts**.
- Suite projet après intégration : 148 tests verts attendus, 1 test lent
  désélectionné.

## Commits

- `b6671e9` — implémentation du calculateur et règles transparentes.
- `22f6cea` — endpoints API v1 et tests d'intégration.
- Le commit de clôture documentaire ajoute ce rapport et la documentation
  API; son identifiant apparaît dans l'historique Git avec ce fichier.

## Hors périmètre

- Aucun dataset DSNY, tonnage réel préchargé ni donnée synthétique.
- Aucune affirmation d'accuracy ou d'impact observé.
- L'intégration et l'harmonisation DSNY restent prévues pour v2.
