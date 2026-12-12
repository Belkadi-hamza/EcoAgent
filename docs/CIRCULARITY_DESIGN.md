# Agent 4 — Évaluateur-Circularité

## Why Option C

L'Agent 4 est un calculateur pur : aucune donnée DSNY, donnée synthétique ou
valeur par défaut n'est intégrée. L'appelant fournit les tonnages par flux et
période. Les résultats décrivent uniquement ces entrées et leur qualité; ils
ne constituent pas une mesure indépendante de la circularité d'une ville.

DSNY publie des données de tonnage mensuel et des rapports de collecte et
diversion annuels/FYTD. Ces ressources ont leurs propres périmètres et ne
constituent pas, à ce stade, une série mensuelle harmonisée des sept flux
requis. Une intégration future devra établir les définitions et sources de
chaque flux avant tout calcul. Aucun dataset synthétique n'est fourni.

Sources :
[DSNY Annual Collection & Diversion Totals](https://www.nyc.gov/site/dsny/resources/statistics/total-annual-collection-diversion.page),
[DSNY Collection & Diversion FYTD](https://www.nyc.gov/site/dsny/resources/statistics/dsny-collection-diversion-fytd.page),
[DSNY Monthly Tonnage Data](https://catalog.data.gov/dataset/dsny-monthly-tonnage-data).

## Contrat d'entrée

`CircularityInput` contient une période `YYYY-MM` et une map de masses en
kilogrammes. Les flux sont `recycled`, `composted`,
`incinerated_with_energy`, `incinerated_without_energy`, `landfilled`,
`disposed` et `unknown`. Les valeurs négatives sont refusées; le total doit
être strictement positif. `recycled` et `landfilled` sont obligatoires pour
calculer les taux correspondants.

Une clé absente signifie « non déclaré »; une valeur `0` signifie « déclaré,
mesuré à zéro ». Les taux et `total_kg` sont calculés sur la somme des seuls
flux fournis. Le rapport indique `data_quality="partial"` lorsque certains
flux sont omis; aucun flux manquant n'est remplacé par zéro. La qualité est
`complete` lorsque les sept flux sont présents. `unknown` est réservé à
l'absence de données et n'est jamais produit par une entrée valide.

## The 3 corrections

1. **Destinations explicites :** les sept flux distinguent
   `incinerated_with_energy` de `incinerated_without_energy`; aucun flux
   `recovered` ambigu n'est utilisé.
2. **Indicateurs qui se recouvrent :** le recyclage est inclus dans la
   récupération, elle-même comprise dans la diversion. Ces taux ne sont pas
   censés sommer à 1.
3. **Entrée cohérente :** tous les tonnages doivent être finis et non négatifs,
   `recycled` et `landfilled` sont obligatoires et le total doit être strictement
   positif. Un total nul est rejeté avant le calcul; aucune division par zéro
   n'est possible.

## Formulas

Soit `T = somme des tonnages explicitement fournis`. Toutes les masses sont
exprimées en kg; chaque ratio est sans unité et borné entre 0 et 1.

- `recycling_rate = recycled / T` — numérateur : kg recyclés; dénominateur :
  total kg rapporté.
- `recovery_rate = (recycled + composted + incinerated_with_energy) / T` —
  numérateur : kg recyclés, compostés et incinérés avec récupération
  énergétique; dénominateur : total kg rapporté.
- `landfill_rate = landfilled / T` — numérateur : kg mis en décharge;
  dénominateur : total kg rapporté.
- `diversion_rate = 1 - landfill_rate` — équivalent à
  `(T - landfilled) / T`; dénominateur : total kg rapporté.

Les indicateurs se recouvrent : le recyclage est inclus dans la récupération,
et les flux récupérés sont détournés de la décharge. Ils ne somment donc pas
à 1. Pour des flux mutuellement exclusifs et complets,
`recycling_rate <= recovery_rate <= diversion_rate` et
`recycling_rate + landfill_rate <= 1.0`. Avec des flux partiels, ces mêmes
formules s'appliquent au seul total déclaré; `data_quality` prévient que le
périmètre est incomplet. Les recommandations ne reclassent pas de flux et
n'ajoutent aucune masse.

## Invariants

Pour tous les flux explicites et non négatifs :
`recycling_rate <= recovery_rate <= diversion_rate` et
`recycling_rate + landfill_rate <= 1.0`. Le total et les taux sont calculés
sur les flux fournis; les clés absentes donnent un rapport `partial` au lieu
d'être imputées à zéro.

## Thresholds

Les seuils sont des avertissements configurables, pas des standards
réglementaires :

| Variable d'environnement | Défaut | Règle déclenchée |
|---|---:|---|
| `ECOAGENT_RECYCLING_WARN_THRESHOLD` | 0.20 | recyclage sous le seuil |
| `ECOAGENT_LANDFILL_WARN_THRESHOLD` | 0.60 | enfouissement au-dessus du seuil |
| `ECOAGENT_RECOVERY_WARN_THRESHOLD` | 0.30 | récupération sous le seuil |

Une faible valeur de recyclage recommande d'auditer les matières recyclables
et l'accès au tri à la source. Une forte dépendance à l'enfouissement demande
d'évaluer les filières de réemploi, recyclage, compostage et récupération
énergétique. Une faible récupération invite à examiner la collecte séparée et
les capacités locales autorisées. Les seuils doivent être calibrés selon le
contexte local et des données opérationnelles représentatives.

## Business rules

Chaque avertissement produit une recommandation déterministe correspondante.
Les seuils sont des déclencheurs initiaux de revue, pas des objectifs
réglementaires ni des résultats mesurés. Aucun conseil ne modifie les entrées
ou les métriques calculées.

## Accuracy contract

Il n'y a pas de modèle appris ni de métrique de performance revendiquée.
Chaque taux est directement recalculable depuis les tonnages fournis; la
traçabilité des unités, du périmètre et des flux omis relève de l'appelant.

## API contract

Le routeur `backend/api/circularity.py` expose :

- `POST /v1/circularity/evaluate` — `CircularityInput` en entrée et
  `CircularityReport` en sortie.
- `GET /v1/circularity/health` — statut `ready`, version du schéma et seuils.
- `GET /v1/circularity/thresholds` — valeurs actives pour recycling, landfill
  et recovery.

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/v1/circularity/evaluate \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-circularity-001" \
  -d '{"period":"2024-01","flows_kg":{"recycled":1000,"composted":500,"incinerated_with_energy":0,"incinerated_without_energy":500,"landfilled":7000,"disposed":500,"unknown":500}}'
```

Réponse (abrégée) :

```json
{
  "metrics": {
    "recycling_rate": 0.1,
    "recovery_rate": 0.15,
    "landfill_rate": 0.7,
    "diversion_rate": 0.3,
    "total_kg": 10000.0,
    "period": "2024-01"
  },
  "weak_points": [
    "Low recycling rate",
    "High landfill dependency",
    "Poor recovery"
  ],
  "recommendations": [
    "Audit recyclable materials in the reported waste stream and improve source separation and collection access.",
    "Identify feasible reuse, recycling, composting, or energy-recovery routes before landfilling.",
    "Assess separate collection and locally permitted recovery capacity for recyclable and compostable materials."
  ],
  "data_quality": "complete",
  "is_synthetic": false,
  "schema_version": "1.0"
}
```

Les entrées invalides (période, flux requis, masse négative ou total nul)
retournent `422`. Une erreur interne inattendue retourne `500`; les calculs
valides retournent `200`. L'endpoint synchrone ne charge aucun état ni dataset.

## TODO

1. Revoir la sémantique métier des destinations et valider les formules avec
   des spécialistes locaux avant une intégration opérationnelle.
2. **v2 — intégration DSNY réelle :** documenter le périmètre de la source et
   vérifier la correspondance des destinations avant tout calcul.
3. Ajouter des exemples d'usage réels seulement lorsque l'utilisateur fournit
   des tonnages traçables.
