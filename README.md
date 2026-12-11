# EcoAgent

Agent d’optimisation circulaire de la gestion des déchets urbains.

## Structure

- `backend/`: API FastAPI, configuration, schémas et agents spécialisés.
- `backend/agents/forecasting/`: Agent 1 — Prévisionniste-Génération.
- `frontend/`: interface Streamlit initiale.
- `data/`: données brutes, traitées et synthétiques.
- `scripts/`: téléchargement/préparation du dataset et exécution des prévisions.
- `tests/`: tests API et tests unitaires de prévision.
- `docs/`: documentation des données et limites méthodologiques.

## Installation (Kali Linux / Linux)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## API

```bash
uvicorn backend.main:app --reload
```

- Health: http://127.0.0.1:8000/health
- Swagger: http://127.0.0.1:8000/docs

## Agent 1 — Prévisionniste-Génération

Télécharger et normaliser le dataset public NYC DSNY :

```bash
python scripts/prepare_data.py
```

Lister les zones disponibles :

```bash
python - <<'PY'
import pandas as pd
df = pd.read_csv("data/processed/waste_monthly_long.csv")
print(df[["area_id", "waste_type"]].drop_duplicates().to_string(index=False))
PY
```

Lancer une prévision (remplacer la zone par une valeur réellement présente) :

```bash
python scripts/run_forecast.py --area-id Manhattan_101 --waste-type refuse --horizon 3
```

Le modèle actuel est une baseline Seasonal Naive, évaluée chronologiquement. Il ne s’agit pas encore d’un modèle final. Le dataset mesure les tonnages collectés à New York, et non les déchets générés à Casablanca. MGP regroupe métal, verre et plastique : ce n’est pas une mesure du plastique seul. Voir `docs/DATASET_AND_SCOPE.md`.

## Tests

```bash
pytest -q
```

## Docker

```bash
cp .env.example .env
docker compose up --build
```

## Sécurité

Ne jamais committer `.env`, clés API ou données privées. Les données synthétiques doivent rester identifiées comme synthétiques et ne doivent pas être utilisées comme données réelles dans l’évaluation.
