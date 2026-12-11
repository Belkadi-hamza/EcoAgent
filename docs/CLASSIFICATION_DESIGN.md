# Agent 3 — Classificateur-Tri

## Dataset provenance — décision validée : TACO

| Option | Licence et contenu | Rigueur et reproductibilité | Effort |
|---|---|---|---|
| **A — TrashNet** | 2 527 images, 6 classes (glass, paper, cardboard, plastic, metal, trash). La licence MIT du dépôt couvre le code; elle ne prouve pas les droits des images. Leur licence doit être clarifiée avant toute utilisation. | Labels simples et benchmark direct, mais prises de vue contrôlées et diversité limitée. Reproductible si archive, version et split sont conservés. | Faible à moyen. |
| **B — TACO (retenu)** | Publication de référence : 1 500 images et 4 784 annotations, 60 catégories hiérarchiques. Annotations CC BY 4.0; les images ont des licences individuelles dans les métadonnées et doivent être vérifiées et attribuées une par une. | Images de déchets en contexte. Adapté à une évaluation plus réaliste; pour classifier des objets, il faut extraire les crops des bounding boxes, mapper les catégories et séparer les splits par image source. Version, métadonnées et manifeste des images retenues assureront la reproductibilité. | Moyen à élevé : COCO annotations, mapping, crops et contrôle des licences. |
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
[licences TACO](http://tacodataset.org/),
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
