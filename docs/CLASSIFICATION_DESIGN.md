# Agent 3 — Classificateur-Tri

## Dataset provenance — décision validée : TACO

| Option | Licence et contenu | Rigueur et reproductibilité | Effort |
|---|---|---|---|
| **A — TrashNet** | 2 527 images, 6 classes (glass, paper, cardboard, plastic, metal, trash). La licence MIT du dépôt couvre le code; elle ne prouve pas les droits des images. Leur licence doit être clarifiée avant toute utilisation. | Labels simples et benchmark direct, mais prises de vue contrôlées et diversité limitée. Reproductible si archive, version et split sont conservés. | Faible à moyen. |
| **B — TACO (retenu)** | Publication de référence : 1 500 images et 4 784 annotations, 60 catégories hiérarchiques. Le record Zenodo v1.0 indique CC BY 4.0 pour le dépôt; les droits individuels des images doivent néanmoins être vérifiés. Dans le fichier d'annotations épinglé, plusieurs champs image-level `license` sont nuls ou génériques (`CC`, `ODBL ...`) : cette valeur n'est pas une preuve suffisante d'autorisation de redistribution. | Images de déchets en contexte. Adapté à une évaluation plus réaliste; pour classifier des objets, il faut extraire les crops des bounding boxes, mapper les catégories et séparer les splits par image source. Version, métadonnées et manifeste des images retenues assureront la reproductibilité. | Moyen à élevé : COCO annotations, mapping, crops et contrôle des licences. |
| **C — sous-ensemble Open Images/Wikimedia** | 100 images par classe ciblée; licences variables à contrôler image par image. Open Images avertit que les droits doivent être vérifiés individuellement. | Démo de pipeline seulement, sans prétention de performance; URLs et disponibilité des fichiers limitent la reproductibilité. | Moyen : curation et attribution. Les images téléchargées ne sont pas synthétiques; elles devraient porter `is_demo_subset=true` et `is_synthetic=false`. |

La décision B privilégie la diversité des scènes et une provenance documentable.
Seules les images dont la licence et l'attribution sont traçables pourront être
utilisées. Les images et annotations ne sont pas encore téléchargées dans
`data/external/`; aucun modèle n'est entraîné. PyTorch n'est pas ajouté aux
dépendances du squelette.

Sources :
[TrashNet README](https://github.com/garythung/trashnet),
[licence du dépôt TrashNet](https://github.com/garythung/trashnet/blob/master/LICENSE),
[publication TACO](https://arxiv.org/abs/2003.06975),
[TACO v1.0 sur Zenodo](https://doi.org/10.5281/zenodo.3587843),
[dépôt officiel TACO](https://github.com/pedropro/TACO),
[Open Images — licences](https://github.com/openimages/dataset/blob/main/READMEV3.md).

## Model target

- Transfer learning : ResNet18 ou EfficientNet-B0 pré-entraîné sur ImageNet;
  choix final à évaluer, aucun modèle n'est livré à cette étape.
- Préprocessing prévu : décodage contrôlé, resize `224×224`, conversion RGB et
  normalisation avec moyenne/écart-type ImageNet.
- Classification cible : glass, paper, cardboard, plastic, metal, organic,
  trash et unknown. Les catégories TACO devront être mappées explicitement;
  catégories sans équivalence fiable ne seront pas forcées dans une classe.
- Le seuil de review proposé est `0.70`, configurable par
  `ECOAGENT_REVIEW_THRESHOLD`. Il n'est pas calibré et ne constitue pas un
  seuil de performance.
- Le squelette ne dépend pas de torch, torchvision ou PIL.

## Accuracy contract

> No accuracy claimed until evaluation on separate test set. Metric target:
> top-1 accuracy + confusion matrix.

Les partitions train, validation et test devront être séparées par image source
avant génération des crops afin d'éviter une fuite entre annotations d'une
même photo. Aucun chiffre de qualité ne sera rapporté avant évaluation sur le
test set tenu à l'écart de l'entraînement et de la sélection du seuil.

## Review workflow

Si `top_confidence < review_threshold`, la sortie porte `needs_review=true` et
doit aller en triage manuel. Le seuil proposé n'est pas une calibration de
probabilité; son réglage futur utilisera une validation séparée et documentera
le compromis entre erreurs par classe et charge de revue.

## Contrat API prévu

`POST /v1/classification/classify` recevra un `ClassificationRequest` contenant
une image base64, un identifiant optionnel et un indice de source optionnel.
La réponse `ClassificationResult` contiendra jusqu'à trois prédictions triées,
la décision de revue, la version du modèle, la provenance du dataset et
`schema_version="1.0"`. Ce contrat est prévisionnel; aucun endpoint n'est
implémenté par le squelette.

## TODO d'implémentation réelle

1. Télécharger/versionner TACO dans `data/external/`, conserver la licence et
   l'attribution par image, et exclure les fichiers dont les droits sont
   incertains.
2. Construire un manifeste reproductible des annotations/crops, mapper les
   catégories et créer les splits par image source.
3. Ajouter PyTorch/torchvision et éventuellement Pillow à des dépendances
   appropriées, en documentant le coût d'installation et la plateforme cible.
4. Implémenter le décodeur d'images, le preprocessing ImageNet et des tests de
   formats/corruption/taille.
5. Implémenter ResNet18 ou EfficientNet-B0 transfer learning, le chargement du
   modèle versionné et une boucle d'entraînement reproductible.
6. Calibrer `ECOAGENT_REVIEW_THRESHOLD` sur validation, puis évaluer top-1 et
   matrice de confusion une seule fois sur le test set indépendant.
7. Ajouter le service d'inférence, l'endpoint API, les logs et les tests
   d'intégration sans exposer de métriques non évaluées.

## TACO preprocessing pipeline

1. `python scripts/download_taco.py` télécharge le JSON COCO épinglé à la
   révision Git `70479ad9adc3da971a8ae75ac97eb1026910eec7`, vérifie son SHA-256,
   puis télécharge les images aux URLs officielles contenues dans ce JSON.
   Chaque image téléchargée reçoit son propre SHA-256 dans
   `data/external/taco/download_manifest.json`. Les fichiers externes ne sont
   pas versionnés par Git.
2. `python scripts/prepare_taco.py` charge les annotations via `pycocotools`,
   mappe explicitement les 60 catégories TACO v1 vers les huit catégories
   EcoAgent et extrait les bounding boxes en JPEG sous `data/processed/taco_crops/`.
   Les crops dont la boîte rognée fait moins de 1 024 pixels sont écartés.
3. Le manifeste `data/processed/taco_crops_manifest.json` conserve le chemin
   relatif du crop, l'image source, la catégorie TACO et EcoAgent, la bbox,
   l'aire et la valeur de licence déclarée. Le pipeline s'arrête si une classe
   EcoAgent contient moins de dix crops.
4. Les fichiers `taco_split_{train,val,test}.json` sont créés avec la seed 42;
   les comptes par catégorie sont équilibrés au plus près des ratios 70/15/15.
   Les contraintes de groupes peuvent empêcher une égalité exacte.

Pour afficher les sources et paramètres sans télécharger ni créer de dataset :
`python scripts/prepare_taco.py --dry-run`. Ce mode n'est pas une validation
des fichiers distants et ne génère pas les manifestes.

### Installation des dépendances de preprocessing

Le projet cible Python 3.11. Dans l'environnement disponible pour cette
implémentation, `pycocotools==2.0.7` s'est installé sur Python 3.14, mais
`Pillow==10.2.0` n'a pas pu être construit depuis sa source. Utiliser un
environnement Python 3.11 isolé :

```bash
python3.11 -m venv .venv311
.venv311/bin/python -m pip install -r requirements.txt
.venv311/bin/python -m pytest tests/test_classification_data.py -v
```

Le script `prepare_taco.py` dépend de Pillow et pycocotools pour le vrai
traitement. Le mode `--dry-run` ne nécessite aucune de ces dépendances.
Python 3.11 n'était pas disponible sur l'environnement de travail, donc
l'installation combinée de ces versions sur Python 3.11 reste à valider.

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
