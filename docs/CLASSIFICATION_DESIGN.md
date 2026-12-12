# Agent 3 — Classificateur-Tri

## Dataset provenance — décision validée : TACO

| Option | Licence et contenu | Rigueur et reproductibilité | Effort |
|---|---|---|---|
| **A — TrashNet** | 2 527 images, 6 classes (glass, paper, cardboard, plastic, metal, trash). La licence MIT du dépôt couvre le code; elle ne prouve pas les droits des images. Leur licence doit être clarifiée avant toute utilisation. | Labels simples et benchmark direct, mais prises de vue contrôlées et diversité limitée. Reproductible si archive, version et split sont conservés. | Faible à moyen. |
| **B — TACO (retenu)** | Publication de référence : 1 500 images et 4 784 annotations, 60 catégories hiérarchiques. Le record Zenodo v1.0 indique CC BY 4.0 pour le dépôt; les droits individuels des images doivent néanmoins être vérifiés. Dans le fichier d'annotations épinglé, plusieurs champs image-level `license` sont nuls ou génériques (`CC`, `ODBL ...`) : cette valeur n'est pas une preuve suffisante d'autorisation de redistribution. | Images de déchets en contexte. Adapté à une évaluation plus réaliste; pour classifier des objets, il faut extraire les crops des bounding boxes, mapper les catégories et séparer les splits par image source. Version, métadonnées et manifeste des images retenues assureront la reproductibilité. | Moyen à élevé : COCO annotations, mapping, crops et contrôle des licences. |
| **C — sous-ensemble Open Images/Wikimedia** | 100 images par classe ciblée; licences variables à contrôler image par image. Open Images avertit que les droits doivent être vérifiés individuellement. | Démo de pipeline seulement, sans prétention de performance; URLs et disponibilité des fichiers limitent la reproductibilité. | Moyen : curation et attribution. Les images téléchargées ne sont pas synthétiques; elles devraient porter `is_demo_subset=true` et `is_synthetic=false`. |

La décision B privilégie la diversité des scènes, sous réserve d'une provenance
traçable. L'audit du JSON épinglé a trouvé 715 images sans licence, 319 avec la
valeur générique `CC` et 466 avec `ODBL (c) OpenLitterMap & Contributors`.
Ces libellés ne suffisent pas à eux seuls à établir les droits de chaque photo.
L'archive et les manifestes restent locaux et ne doivent pas être redistribués;
les restrictions et attributions doivent être revérifiées avant publication.
TACO n'a que 8 annotations `Food waste`; le modèle entraîné exclut donc
`organic` et utilise sept classes.

Sources :
[TrashNet README](https://github.com/garythung/trashnet),
[licence du dépôt TrashNet](https://github.com/garythung/trashnet/blob/master/LICENSE),
[archive TrashNet resized](https://huggingface.co/datasets/garythung/trashnet),
[publication TACO](https://arxiv.org/abs/2003.06975),
[TACO v1.0 sur Zenodo](https://doi.org/10.5281/zenodo.3587843),
[dépôt officiel TACO](https://github.com/pedropro/TACO),
[Open Images — licences](https://github.com/openimages/dataset/blob/main/READMEV3.md).

## Model target

- Baseline v1 : `ResNet18_Weights.IMAGENET1K_V1`. Le classifieur actif v2
  utilise `EfficientNet_B0_Weights.IMAGENET1K_V1`; dans les deux cas, le
  backbone reste gelé et seule la tête finale est optimisée.
- Préprocessing : augmentation train (`RandomResizedCrop(224)`, flip horizontal,
  `RandAugment(num_ops=2,magnitude=9)`, `ColorJitter(0.2)`) avec MixUp
  (`alpha=0.2`) sur les batches; validation/test (`Resize(256)`, `CenterCrop(224)`),
  conversion RGB et normalisation ImageNet.
- Optimisation v2 : AdamW et OneCycleLR; early stopping sur validation
  (patience 3), quatre workers de chargement par défaut.
- Classes entraînables : glass, paper, cardboard, plastic, metal, trash et
  unknown. `organic` reste dans l'ontologie API mais est exclue des splits
  d'apprentissage et d'évaluation, faute d'exemples suffisants.
- L'exécution et les checkpoints sont CPU-only; PyTorch 2.3.0/torchvision 0.18.0
  sont utilisés avec NumPy 2.x.
- Le seuil de review proposé est `0.70`, configurable par
  `ECOAGENT_REVIEW_THRESHOLD`. Il n'est pas calibré et ne constitue pas un
  seuil de performance.

## Accuracy contract

Les métriques ci-dessous sont celles mesurées sur le test set indépendant
indiqué dans le rapport généré. Elles ne constituent pas une garantie de
performance hors de la source de données ni du domaine représenté par ce test.

Les partitions train, validation et test sont séparées par image source avant
génération des crops afin d'éviter une fuite entre annotations d'une même photo.
Le test set reste tenu à l'écart de l'entraînement et de la sélection du modèle.

## Baseline training results — ResNet18 v1

Sortie mesurée de `./.venv311/bin/python -m scripts.train_classifier --epochs 5 --device cpu` :

> Honest accuracy: top1=22.38% top3=50.35% on independent test set

Le résultat est sous la cible indicative de 40 % top-1; il est publié tel quel,
sans tuning basé sur le test set. L'évaluation du test a eu lieu après la
sélection du checkpoint selon l'accuracy validation. Le test n'a pas servi à
l'entraînement ou au choix du modèle.

Cette mesure porte sur le sous-ensemble local disponible, soit 450 images
sources sur les 1 500 de TACO, et non sur la collection complète. Il a produit
1 590 crops (199 boîtes sous le seuil d'aire ignorées); les cinq crops
`organic` sont écartés. Les 1 016/283/286 exemples des splits ci-dessous sont
donc les sept classes retenues après exclusion de cette catégorie.

| Partition | Échantillons | Accuracy top-1 |
|---|---:|---:|
| Train | 1 016 | — |
| Validation | 283 | 22.61 % |
| Test indépendant | 286 | 22.38 % |

Hyperparamètres et modèle du baseline : ResNet18 ImageNet `IMAGENET1K_V1`, backbone gelé,
tête linéaire seule entraînée, CPU, 5 epochs, batch size 32, learning rate
0.001, seed 42, seuil d'aire 1 024 px². `organic` est exclue; les sept classes
sont évaluées dans l'ordre `glass`, `paper`, `cardboard`, `plastic`, `metal`,
`trash`, `unknown`.

F1 par classe sur le test indépendant :

| Classe | Support test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| glass | 39 | 0.417 | 0.128 | 0.196 |
| paper | 16 | 0.061 | 0.375 | 0.104 |
| cardboard | 16 | 0.193 | 0.688 | 0.301 |
| plastic | 124 | 0.000 | 0.000 | 0.000 |
| metal | 30 | 0.400 | 0.467 | 0.431 |
| trash | 32 | 0.449 | 0.688 | 0.543 |
| unknown | 29 | 0.176 | 0.207 | 0.190 |

Matrice de confusion test (lignes = classe réelle, colonnes = prédiction;
ordre identique à la liste de classes ci-dessus) :

| Réel \ Prédit | glass | paper | cardboard | plastic | metal | trash | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| glass | 5 | 11 | 3 | 0 | 3 | 12 | 5 |
| paper | 1 | 6 | 6 | 0 | 1 | 1 | 1 |
| cardboard | 0 | 3 | 11 | 0 | 1 | 1 | 0 |
| plastic | 4 | 57 | 31 | 0 | 14 | 5 | 13 |
| metal | 1 | 3 | 5 | 0 | 14 | 3 | 4 |
| trash | 0 | 5 | 0 | 0 | 0 | 22 | 5 |
| unknown | 1 | 14 | 1 | 0 | 2 | 5 | 6 |

![Matrice de confusion du test indépendant](../models/classification/test_confusion_matrix.png)

Les résultats révèlent notamment que le modèle ne prédit jamais `plastic` en
top-1 malgré sa fréquence élevée; ce modèle ne doit donc pas être présenté
comme prêt pour un tri opérationnel. La petite taille du dataset, les
déséquilibres, les labels `unknown` et les licences individuelles non
confirmées limitent l'interprétation. Les métriques complètes et métadonnées
sont produites localement dans
[`evaluation_report.json`](../models/classification/evaluation_report.json);
le checkpoint et les rapports sous `models/` sont ignorés par Git.

## Phase 4quater fallback

L'entraînement utilise RandAugment, MixUp (`alpha=0.2`), OneCycleLR et
early stopping (patience 3), avec quatre workers CPU. Le script bascule
automatiquement sur TrashNet si la validation TACO est sous 30 % ou si le
téléchargement/préparation TACO échoue. Le choix du modèle ne dépend jamais du
test set : celui-ci n'est évalué qu'après la décision prise à partir de la
validation. Une mesure de test inférieure à 40 % est un signal de performance
à documenter, pas un critère permettant de sélectionner un autre modèle après
avoir consulté le test.

TrashNet est un jeu de six classes en scènes contrôlées. La licence MIT du
dépôt couvre le code, mais le dataset Hugging Face ne fournit pas de licence
explicite par photo. Les fichiers restent locaux et les droits des images
doivent être vérifiés avant publication ou redistribution. Le score TACO est
conservé dans le rapport lors d'un fallback, afin de comparer les métriques
sans confondre les jeux de test.
`scripts/download_trashnet.py` vérifie le SHA-256 publié pour
`dataset-resized.zip` avant extraction et conserve les splits source-image.

## Review workflow

Si `top_confidence < review_threshold`, la sortie porte `needs_review=true` et
doit aller en triage manuel. Le seuil proposé n'est pas une calibration de
probabilité; son réglage futur utilisera une validation séparée et documentera
le compromis entre erreurs par classe et charge de revue.

## Contrat API

`POST /v1/classification/classify` reçoit un `ClassificationRequest` contenant
une image base64, un identifiant optionnel et un indice de source optionnel.
La réponse `ClassificationResult` contient jusqu'à trois prédictions triées,
la décision et le seuil de revue, la version du modèle, `trained_classes`,
`missing_classes`, la provenance du dataset et `schema_version="1.0"`.
L'endpoint est implémenté dans
`backend/api/classification.py`. Les payloads invalides/corrompus retournent
422; une inférence dépassant 5 secondes ou un checkpoint absent retourne 503.
`/health` expose `ready` ou `unavailable`. Le lifespan précharge un checkpoint
présent; l'absence laisse l'API disponible pour exposer l'état indisponible
plutôt que de rendre `/health` inaccessible.

## TODO restant

1. Revoir les droits des images auprès des sources d'origine avant de
   réutiliser, redistribuer des images/crops ou les publier dans un artefact.
2. Examiner les erreurs de validation et le mapping sans réutiliser le test
   set; toute nouvelle architecture exige un nouveau test indépendant.
3. Réévaluer les performances sur un domaine externe avant tout déploiement réel.

## TACO preprocessing pipeline

1. `./.venv311/bin/python -m scripts.download_taco` télécharge le JSON COCO épinglé à la
   révision Git `70479ad9adc3da971a8ae75ac97eb1026910eec7`, vérifie son SHA-256,
   puis télécharge les images aux URLs officielles contenues dans ce JSON.
   En cas d'erreur HTTP/connexion sur les URLs par image, il bascule sur
   l'archive Zenodo et vérifie le MD5 publié; `--use-zenodo-archive` force ce
   chemin directement.
   Chaque image téléchargée reçoit son propre SHA-256 dans
   `data/external/taco/download_manifest.json`. Les fichiers externes ne sont
   pas versionnés par Git.
2. `./.venv311/bin/python -m scripts.prepare_taco` charge les annotations via `pycocotools`,
   mappe explicitement les 60 catégories TACO v1 vers l'ontologie EcoAgent et
   extrait les crops en JPEG sous `data/processed/taco_crops/`. `organic` est
   exclue du classifieur (8 annotations sources seulement). Les crops dont la
   boîte rognée fait moins de 1 024 pixels sont écartés.
3. Le manifeste `data/processed/taco_crops_manifest.json` conserve le chemin
   relatif du crop, l'image source, la catégorie TACO et EcoAgent, la bbox,
   l'aire et la valeur de licence déclarée. Le pipeline s'arrête si une des
   sept classes entraînables contient moins de dix crops au total; le script
   d'entraînement impose aussi ce minimum par classe dans train et test.
4. Les fichiers `taco_split_{train,val,test}.json` sont créés avec la seed 42;
   les comptes par catégorie sont équilibrés au plus près des ratios 70/15/15.
   Les contraintes de groupes peuvent empêcher une égalité exacte.

Pour afficher les sources et paramètres sans télécharger ni créer de dataset :
`./.venv311/bin/python -m scripts.prepare_taco --dry-run`. Ce mode n'est pas une validation
des fichiers distants et ne génère pas les manifestes.

### Installation des dépendances de preprocessing

Le projet cible Python 3.11. Un environnement `.venv311` a été validé avec
`pycocotools==2.0.10`, `Pillow==10.2.0` et NumPy 2.0 ou supérieur. La
version précédente `pycocotools==2.0.7` avait une incompatibilité ABI avec
NumPy 2; elle a été remplacée afin de rester compatible avec OR-Tools, qui
requiert NumPy `>=2.0.2`.

Suivre les instructions d'installation de [README.md](../README.md), puis
exécuter les scripts/tests via `.venv311/bin/python`.

Les dépendances CPU PyTorch et torchvision sont déclarées dans
`requirements.txt`; les wheels officielles CPU sont d'environ 190 MB, contre
environ 2,5 GB pour les wheels CUDA. Le couple PyTorch 2.3.0/torchvision 0.18.0
est vérifié à l'import avec NumPy 2.x sans l'avertissement ABI observé sur
PyTorch 2.2.2.

## License audit

`scripts/download_taco.py` génère `data/external/taco/LICENSE_ATTRIBUTION.md`
avec la citation TACO, la provenance de la licence CC BY 4.0 du dépôt
d'annotations et l'avertissement de droits image distincts. La version v1.0
de l'archive Zenodo fait 2,7 Go et publie le MD5
`e9149407d883e21a8d224feef8210920`; aucun SHA-256 éditeur de cette archive
n'est publié. Le script ne prétend donc pas vérifier le hash de cette archive : il
vérifie le SHA-256 de l'annotation JSON figé, et calcule les SHA-256 d'images
individuels à réception.

Les annotations épinglées ne contiennent pas une licence explicite pour chaque
image : les valeurs `images[].license` incluent des valeurs nulles et des
étiquettes non spécifiques. Elles sont conservées verbatim quand disponibles;
les valeurs manquantes sont consignées comme `unspecified by TACO annotations`.
Cette mention assure la traçabilité, pas l'autorisation de réutilisation.
Avant toute publication/redistribution, vérifier la source d'origine, la
licence et les obligations d'attribution de chaque image/crop; ne pas utiliser
un crop dont les droits ne sont pas établis hors de l'environnement local.

## Data leakage prevention

Le split est fait **par `source_image_id`**, jamais par crop. Les crops d'une
même photographie restent donc tous dans train, validation ou test. Le modèle
Pydantic `SplitManifest` valide cette isolation à la construction. La
stratification category-aware équilibre les comptes de crops par classe, mais
les ratios restent des objectifs et non une garantie exacte, surtout si une
image source porte plusieurs catégories ou si une classe est rare. Les trois
manifests conservent la même seed pour reproduire l'affectation.

## Résultats mesurés — Phase 4quater

L'exécution complète TACO a utilisé 1 500 images sources et 4 196 crops.
Après exclusion des 8 crops `organic`, les partitions ont compté 2 621 crops
d'entraînement, 785 de validation et 782 de test. EfficientNet-B0 a arrêté
l'entraînement à l'epoch 14 (meilleure validation à l'epoch 11).

TACO n'a pas franchi le seuil de sélection fixé sur validation (30 %). Mesures
du checkpoint, conservées à titre de comparaison :

| Jeu | Validation top-1 / top-3 | Test top-1 / top-3 |
|---|---:|---:|
| TACO complet, 7 classes | 19,75 % / 40,76 % | 21,36 % / 47,06 % |

Le repli TrashNet a utilisé les 2 527 images (1 732 train, 398 validation,
397 test), avec six classes. Sortie exacte du script :

> Honest accuracy: top1=80.60% top3=98.24% on independent TrashNet test set

| Classe | Support test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| glass | 77 | 0.807 | 0.922 | 0.861 |
| paper | 88 | 0.908 | 0.670 | 0.771 |
| cardboard | 67 | 0.951 | 0.866 | 0.906 |
| plastic | 77 | 0.921 | 0.753 | 0.829 |
| metal | 67 | 0.885 | 0.806 | 0.844 |
| trash | 21 | 0.339 | 0.952 | 0.500 |

Matrice de confusion du test TrashNet (lignes = réel, colonnes = prédit;
ordre : `glass`, `paper`, `cardboard`, `plastic`, `metal`, `trash`) :

| Réel \ Prédit | glass | paper | cardboard | plastic | metal | trash |
|---|---:|---:|---:|---:|---:|---:|
| glass | 71 | 0 | 0 | 4 | 2 | 0 |
| paper | 1 | 59 | 3 | 0 | 1 | 24 |
| cardboard | 0 | 6 | 58 | 0 | 0 | 3 |
| plastic | 9 | 0 | 0 | 58 | 3 | 7 |
| metal | 7 | 0 | 0 | 1 | 54 | 5 |
| trash | 0 | 0 | 0 | 0 | 1 | 20 |

![Matrice de confusion du test TrashNet](../models/classification/trashnet_test_confusion_matrix.png)

Les partitions TrashNet sont séparées par image source; le test a été évalué
après sélection du checkpoint sur validation. La validation TACO (19,75 %)
suffisait à déclencher le repli sous le seuil de 30 %; son score test n'a pas
influé sur la sélection. Le script applique maintenant le repli avant de lire
le test si la validation échoue. Les rapports complets
sont générés localement dans
[`evaluation_report.json`](../models/classification/evaluation_report.json)
et [`taco_evaluation_report.json`](../models/classification/taco_evaluation_report.json);
les matrices et checkpoints sous `models/` ne sont pas suivis par Git.

Le score TrashNet est mesuré sur des images contrôlées et n'est pas une
estimation de performance en rue. La classe `trash` n'a que 21 exemples de
test et son F1 est 0,500; les droits par photo restent incertains. Ce résultat
ne rend pas le classifieur prêt pour la production et ne doit pas être
transposé aux déchets urbains réels sans validation externe.
