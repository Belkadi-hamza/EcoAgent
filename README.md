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

## Python 3.11 required

Installer Python 3.11 et ses outils de développement sous Kali/Debian :
```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev
python3.11 --version
python3.11 -m venv .venv311
source .venv311/bin/activate
python --version
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
pip check
python -c "import sklearn, xgboost, ortools, fastapi, pycocotools, PIL; print('all OK')"
```

Si les paquets Python 3.11 ne sont pas disponibles dans les dépôts apt, installer
pyenv selon sa documentation officielle, puis créer l'environnement :

```bash
pyenv install 3.11.17
pyenv local 3.11.17
python -m venv .venv311
source .venv311/bin/activate
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
```

`.venv` (Python 3.14) est deprecated et sera supprimé après la période de
transition. Utiliser `.venv311` pour tout le projet. Python 3.11 et OR-Tools
`9.15.6755` sont la configuration supportée; `.venv311` est aussi sélectionné
comme interpréteur VS Code.

PyTorch et torchvision sont installés avec les wheels CPU-only officielles
(environ 190 MB au total, sans les dépendances déjà installées), et non les
wheels CUDA d’environ 2,5 GB :

```bash
./.venv311/bin/pip install torch==2.3.0 torchvision==0.18.0 \
  --index-url https://download.pytorch.org/whl/cpu
```

Les mêmes versions CPU-only sont également déclarées dans `requirements.txt`.
Les versions PyTorch 2.3/torchvision 0.18 évitent l'avertissement ABI NumPy 2
observé avec la version précédente.

Après l'installation :

```bash
cp .env.example .env
```

## API

```bash
uvicorn backend.main:app --reload
```

- Health: http://127.0.0.1:8000/health
- Swagger: http://127.0.0.1:8000/docs

### Démarrage en 1 commande

Préparer les données, comparer les modèles et persister les estimateurs sélectionnés :

```bash
./scripts/bootstrap.sh
```

The v1 endpoints are `POST /v1/forecast`, `GET /v1/forecast/models` and
`GET /v1/forecast/health`. Models are loaded once at startup. The former
`POST /agents/forecast` route remains temporarily available and returns a
deprecation header. V1 returns `404` for missing models, `409` for models older
than 90 days and `503` for unavailable runtime/inference timeouts (10 seconds).

```bash
curl -X POST http://127.0.0.1:8000/v1/forecast \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-forecast-001' \
  -d '{"area_id":"Brooklyn","waste_type":"refuse","horizon":3}'
curl http://127.0.0.1:8000/v1/forecast/models
curl http://127.0.0.1:8000/v1/forecast/health
```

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

Commande de démonstration borough-level :

```bash
python scripts/run_forecast.py --borough BROOKLYN --waste_type refuse
```

### Politique de lacunes

- Les valeurs absentes ne sont jamais remplacées par zéro. En entraînement, seuls les trous d’au plus deux mois consécutifs sont interpolés vers l’avant; les valeurs du holdout restent intactes et n’influencent pas l’entraînement.
- Un trou de plus de six mois consécutifs déclenche une cascade de repli : district → borough → NYC. Si l’agrégat a encore un long trou historique, seule sa dernière période continue est utilisée.
- Chaque réponse expose `data_quality` (`ok`, `interpolated` ou `fallback`), `n_missing_months` et `forecast_level` pour distinguer une prévision de district d’un repli agrégé.
- Les totaux organiques peuvent être partiels lorsque des sous-catégories DSNY manquent; `is_partial_aggregate` les signale et ils ne doivent pas être interprétés comme des totaux complets.

### Comparaison et limites

La comparaison Seasonal Naive / Random Forest / XGBoost utilise des fenêtres temporelles rolling-origin, seed 42 et des ensembles de 100 arbres. Exécuter `python scripts/compare_models.py` pour régénérer le tableau [model_comparison.csv](data/processed/model_comparison.csv). Sur le dataset courant, le WAPE médian des meilleurs modèles organiques est d’environ 30,5 % (plage 26,2–45,0 %), nettement supérieur aux autres catégories : les données organiques sont partielles et plus bruitées. Les 100 arbres fixent un compromis reproductible entre stabilité et temps d’exécution; ce n’est pas une garantie de performance hors échantillon.

Le dataset porte sur les tonnages collectés à New York, pas sur les déchets générés à Casablanca. MGP regroupe métal, verre et plastique : ce n’est pas une mesure du plastique seul. Voir [docs/DATASET_AND_SCOPE.md](docs/DATASET_AND_SCOPE.md) pour le protocole et les limites méthodologiques.

## Agent 2 — Routing

L'API v1 expose le solveur CVRP et une démo de demande synthétique reproductible :

```bash
curl -X POST 'http://127.0.0.1:8000/v1/routing/demo?n_points=50'
curl http://127.0.0.1:8000/v1/routing/health
```

Le solveur utilise les distances haversine à vol d'oiseau, **pas** des distances de routes réelles
OSRM. Les durées sont estimées à vitesse constante de 30 km/h; trafic et voirie ne sont pas
modélisés. La latence attendue est inférieure à 5 s pour 50 points sur un laptop standard.
Les requêtes et réponses portent une provenance synthétique explicite. Voir
[docs/ROUTING_DESIGN.md](docs/ROUTING_DESIGN.md) pour les limites et le contrat API, et
[docs/PHASE3_REPORT.md](docs/PHASE3_REPORT.md) pour le rapport de clôture de la Phase 3.

Le script `scripts/bootstrap.sh` utilise explicitement `.venv311/bin/python` et
prépare uniquement les données et modèles de forecasting;
il ne génère pas le fichier routing. Pour créer une demande locale de démonstration :

```bash
./.venv311/bin/python scripts/generate_routing_demo.py --n-points 50 --n-vehicles 3 --seed 42
```

## Agent 3 — Classificateur-Tri

Le classifieur utilise EfficientNet-B0 pré-entraîné ImageNet avec backbone gelé et
sept classes TACO; `organic` est exclue car TACO ne contient que huit
annotations `Food waste`. Pour télécharger, préparer les crops et entraîner le
modèle CPU (validation pour l'arrêt anticipé, test indépendant pour le rapport) :

```bash
./.venv311/bin/python -m scripts.download_taco --use-zenodo-archive
./.venv311/bin/python -m scripts.prepare_taco --seed 42 --min-area-px 1024
./.venv311/bin/python -m scripts.train_classifier --epochs 15 --device cpu --num-workers 4
```

Le téléchargement complet via Zenodo est d'environ 2,7 GB. Pour traiter
uniquement des images déjà téléchargées, utiliser
`./.venv311/bin/python -m scripts.prepare_taco --subset-available` avant
l'entraînement; les rapports enregistrent les effectifs réels de ce sous-ensemble.

Le checkpoint et les métriques réellement mesurées sont écrits sous
`models/classification/` (ignoré par Git). L'API expose
`POST /v1/classification/classify`, `GET /v1/classification/health` et
`GET /v1/classification/info`. Les images et leurs licences doivent être
revérifiées avant toute redistribution; les annotations TACO incluent des
licences manquantes ou génériques. Voir
[docs/CLASSIFICATION_DESIGN.md](docs/CLASSIFICATION_DESIGN.md).

L'entraînement utilise RandAugment, MixUp, OneCycleLR et un arrêt anticipé.
Si la validation TACO est sous 30 % (ou le téléchargement/prétraitement échoue),
le script bascule automatiquement vers le fallback TrashNet. Le test set n'est
jamais un critère de sélection; son résultat est rapporté après la décision.
Le score TrashNet n'est pas garanti et les droits des images doivent être
vérifiés individuellement.

## Agent 4 — Circularity

L'Agent 4 calcule des indicateurs transparents à partir des tonnages fournis
par le client. Aucune source de données ni valeur synthétique n'est intégrée.
Les masses sont en kg; une clé omise signifie que le flux n'est pas déclaré.
`recycled` et `landfilled` sont obligatoires et le total doit être positif.

Exemple de requête :

```bash
curl -X POST http://127.0.0.1:8000/v1/circularity/evaluate \
  -H "Content-Type: application/json" \
  -d '{"period":"2024-01","flows_kg":{"recycled":3000,"composted":1000,"landfilled":5000,"incinerated_with_energy":1000}}'
```

Les quatre taux se recouvrent et ne somment pas à 1. Pour illustrer les
avertissements, une entrée complète avec recyclage faible et enfouissement
élevé peut retourner :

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

Consultez `/v1/circularity/health` pour l'état et les seuils actifs, ou
`/v1/circularity/thresholds` pour les seuils seuls. Les variables
`ECOAGENT_RECYCLING_WARN_THRESHOLD`, `ECOAGENT_LANDFILL_WARN_THRESHOLD` et
`ECOAGENT_RECOVERY_WARN_THRESHOLD` permettent de configurer les avertissements.
Voir [docs/CIRCULARITY_DESIGN.md](docs/CIRCULARITY_DESIGN.md).

## Orchestrateur — Phase 6

L'orchestrateur LangGraph sélectionne les agents et présente leurs résultats;
il ne calcule pas de métriques. Le runtime utilise OpenAI `gpt-4o-mini`.
Configurez `OPENAI_API_KEY` dans `.env`; sans clé, l'application démarre mais
`GET /v1/orchestrate/health` retourne `unavailable`. Les tests utilisent un
LLM déterministe mocké et n'effectuent aucun appel réseau au fournisseur.

Exemple de demande (les arguments quantitatifs doivent être explicitement
fournis; sinon l'orchestrateur demande une clarification) :

```bash
curl -X POST http://127.0.0.1:8000/v1/orchestrate/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Prévois refuse pour Bronx_1 sur horizon 3 mois."}'
```

Le chat accepte également `conversation_id`, `history` (messages user/assistant)
et un `image_base64` optionnel pour la classification. Aucun historique n'est
persisté côté serveur; `/v1/orchestrate/clear` renvoie un marqueur de réinitialisation.
Voir [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md) pour le contrat et les limites.

## Tests

```bash
./.venv311/bin/python -m pytest -q
```

## Docker

```bash
cp .env.example .env
docker compose up --build
```

## Sécurité

Ne jamais committer `.env`, clés API ou données privées. Les données synthétiques doivent rester identifiées comme synthétiques et ne doivent pas être utilisées comme données réelles dans l’évaluation.
