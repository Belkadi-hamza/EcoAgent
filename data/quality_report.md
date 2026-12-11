# Rapport de qualité des données

## Périmètre
- Source: DSNY Monthly Tonnage Data (New York City)
- Limitation: ces données concernent New York, pas Casablanca
- Nombre de lignes brutes: 25,414
- Période: 1990-01 à 2026-11
- Fréquence: monthly
- Unités: US short tons in source; kilograms after normalization (1 ton = 907.18474 kg)

## Valeurs manquantes
Les valeurs manquantes de la source ne sont pas remplacées par zéro.

| Colonne | NaN dans la source | Valeurs négatives | Valeurs égales à zéro |
|---|---:|---:|---:|
| `refusetonscollected` | 0 | 0 | 0 |
| `papertonscollected` | 2,434 | 0 | 1 |
| `mgptonscollected` | 2,077 | 0 | 1 |
| `resorganicstons` | 21,552 | 0 | 0 |
| `schoolorganictons` | 22,651 | 0 | 0 |
| `leavesorganictons` | 24,529 | 0 | 0 |
| `xmastreetons` | 23,729 | 0 | 0 |
| `otherorganicstons` | 24,072 | 0 | 2 |

## Cohérence
- Mois invalides après conversion: 0
- Doublons mois-borough-district: 0
- Zones disponibles: 59
- Types disponibles: refuse, paper, mgp, organics
- Lignes organiques avec sous-catégories partielles: 7,562

Les premiers identifiants de zone disponibles:

- `Bronx_1`
- `Bronx_10`
- `Bronx_11`
- `Bronx_12`
- `Bronx_2`
- `Bronx_3`
- `Bronx_4`
- `Bronx_5`
- `Bronx_6`
- `Bronx_7`
- `Bronx_8`
- `Bronx_9`
- `Brooklyn_1`
- `Brooklyn_10`
- `Brooklyn_11`
- `Brooklyn_12`
- `Brooklyn_13`
- `Brooklyn_14`
- `Brooklyn_15`
- `Brooklyn_16`
