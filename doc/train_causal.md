# Entraînement causal (*from scratch*) — `src/train/`

## 1. Objectif (Niveau 3 : de la corrélation à la causalité)

Les résultats du Niveau 1 reposent sur des modèles ImageNet-1K pré-entraînés (**approche observationnelle**) : même en contrôlant statistiquement la profondeur, le nombre de paramètres et la recette, comparer `ResNet-50`, `ConvNeXt-T`, `RepLKNet-31B` et `UniRepLKNet-T` fait varier plusieurs éléments à la fois (normalisation, activations, blocs inversés, recettes légèrement différentes).

Le dossier `src/train/` implémente l'expérience **causale** : entraîner nos propres CNN *from scratch* sur un même jeu de données (**ImageNet-100-RB**), avec **exactement la même architecture** (`ConvNeXtMicro`) et **exactement la même recette d'entraînement**, en ne faisant varier qu'**un seul facteur à la fois**.

---

## 2. Architecture et matrice des 6 runs (`R1`..`R6`)

L'architecture de base (`src/train/convnext_micro.py`) est un **ConvNeXt « micro »** à 4 étages (`dims=(48, 96, 192, 384)`, `depths=(2, 2, 4, 2)`), composé d'un stem `4×4` stride 4 puis de blocs résiduels (`Conv spatiale → LayerNorm → MLP 1×1 GELU ×4 → LayerScale`).

| Run | Facteur modifié | Noyau | Dilatation | Depthwise | Params | RF théorique | Ce que ça isole |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`R1`** | Référence (baseline) | `3×3` | `1` | Oui | 4.19 M | 336 px | Baseline contrôlée |
| **`R2`** | Taille de noyau | `7×7` | `1` | Oui | 4.26 M | 944 px | Effet pur de la taille du noyau |
| **`R3`** | Taille de noyau | `13×13` | `1` | Oui | 4.48 M | **1856 px** | Effet pur de la taille du noyau |
| **`R4`** | Taille de noyau | `31×31` | `1` | Oui | 5.92 M | 4592 px | Très grand noyau (type RepLKNet) |
| **`R5`** | **RF large sans grand noyau** | `3×3` | **`6`** | Oui | 4.19 M | **1856 px** | **`R3` vs `R5`** : sépare « grand RF » vs « grand noyau » |
| **`R6`** | **Dense vs Depthwise** | `3×3` | `1` | **Non** | 8.36 M | 336 px | **`R1` vs `R6`** : isole l'effet pur du *depthwise* |

> **Vérification mathématique de `R5`** : une convolution `3×3` avec dilatation `d = 6` a un noyau effectif de $(3 - 1) \times 6 + 1 = 13$, donc un champ réceptif théorique strictement égal à celui de `R3` (**1856 px**), tout en conservant exactement le même nombre de paramètres que `R1` (`4.19 M`).

---

## 3. Données : ImageNet-100-RB (`prepare_imagenet100_rb.py`)

* **Composition** : les **24 WNIDs** d'ImageNet-1K correspondant aux 20 classes de `REFINED-BIAS` (13 WNIDs `shape` + 11 WNIDs `texture`, car `clock`, `camera` et `elephant` regroupent plusieurs synsets) + **76 autres WNIDs** tirés aléatoirement avec graine fixe (`seed=42`) = **100 classes** (**67 097 images d'entraînement**, **5 000 images de validation**).
* **Jeu effectivement utilisé** : les runs `R1`..`R6` ont été entraînés sur un téléchargement **partiel** fait avec `scripts/download_imagenet_2.py` depuis Hugging Face (`ILSVRC/imagenet-1k`), soit environ la moitié des ~128 000 images d'entraînement de ces 100 classes. La commande exacte n'a pas été conservée et la répartition des images entre classes n'est pas documentée : un téléchargement complet, ou `prepare_imagenet100_rb.py` sur une copie locale d'ImageNet-1K, ne reproduit pas exactement ce jeu.
* **Pré-redimensionnement** : toutes les images sont redimensionnées une seule fois (côté court = `160 px`, JPEG qualité 90, multi-thread) et stockées dans `data/imagenet100_rb/` avec un fichier `classes.json`. Sans cette étape, le décodage JPEG sur CPU bride le GPU.
* **Prérequis** : disposer d'une copie locale d'ImageNet-1K (`train/<wnid>/` et `val/<wnid>/`).

---

## 4. Recette d'entraînement fixe (`train_causal.py`)

Strictement identique pour tous les runs afin de ne pas mélanger d'effet d'augmentation :

* **Optimiseur** : `AdamW` (`lr = 1e-3`, `weight_decay = 0.05`)
* **Schedule** : *cosine decay* jusqu'à `1e-6` avec **5 époques de warmup** linéaire
* **Durée & résolution** : **60 époques** en `128×128`
* **Augmentations légères** : `RandomResizedCrop(128, scale=(0.5, 1.0))` + `RandomHorizontalFlip()` uniquement (pas de Mixup, CutMix ni RandAugment)
* **Précision mixte** : AMP automatique (`bfloat16` sur RTX Ada Lovelace, sinon `float16`)
* **Reproductibilité** : graine fixe (`--seed 42`)
* **Sorties** : meilleur checkpoint sauvegardé dans `checkpoints/causal/<run>_seed<seed>.pt` et courbe d'entraînement dans `results/causal/<run>_seed<seed>_log.csv`.

---

## 5. Évaluation (`eval_causal.py`)

Pour chaque checkpoint dans `checkpoints/causal/` :

1. **Enveloppement `NormalizedModel`** : identique aux modèles pré-entraînés du Niveau 1 (normalisation ImageNet intégrée).
2. **Scores `REFINED-BIAS` (100 classes)** : calcul du MRR (`Shape-Sens`, `Texture-Sens`, `Shape-Pref`) sur les 3 000 images `shape` et 3 000 images `texture` redimensionnées en `160×160` (configurable via `--img-size`), en utilisant le mapping exact des 24 WNIDs.
3. **Mesure de l'ERF** : calcul des rayons `erf_r50_px` et `erf_r90_px` (et heatmaps optionnelles avec `--plot-erf`) sur les mêmes 100 images fixes (`results/erf_images.txt`) via `src/erf.py`.
4. **Export** : tableau consolidé dans `results/causal/causal_results.csv`.

> **Attention méthodologique** : le MRR du Niveau 3 est calculé sur **100 classes** (et non 1 000). Les scores des runs `R1`..`R6` sont donc comparables **entre eux**, mais ne doivent pas être comparés directement aux valeurs absolues du Niveau 1.

---

## 6. Guide d'exécution pas à pas

```bash
# 1. Construire et pré-redimensionner ImageNet-100-RB (une seule fois, ~10-15 min)
.venv/bin/python src/train/prepare_imagenet100_rb.py \
    --imagenet-dir /chemin/vers/imagenet1k \
    --out-dir data/imagenet100_rb \
    --short-side 160 --seed 42 --workers 8

# 2. Benchmark rapide sur votre GPU (mesure le vrai temps avant de lancer)
.venv/bin/python src/train/train_causal.py --all --benchmark --batch-size 256 --img-size 128

# 3. Entraîner un run précis (ex. R1) ou tous les runs
.venv/bin/python src/train/train_causal.py --run R1 --data-dir data/imagenet100_rb --epochs 60 --batch-size 256 --seed 42
.venv/bin/python src/train/train_causal.py --all --data-dir data/imagenet100_rb --epochs 60 --batch-size 256 --seed 42

# (Optionnel) Si R4 dépasse la VRAM : réduire batch-size et compenser par grad-accum
.venv/bin/python src/train/train_causal.py --run R4 --batch-size 128 --grad-accum 2

# 4. Évaluer tous les checkpoints sur REFINED-BIAS (100 classes) + ERF
.venv/bin/python src/train/eval_causal.py --img-size 160 --plot-erf
```

---

## 7. Budget GPU estimé (RTX 2000 Ada — 16 Go VRAM)

Estimations pour 60 époques × 67 097 images en `128×128`, `batch_size=256`, AMP `bf16` (marge data-loading + validation incluse) :

| Run | Temps estimé (RTX 2000 Ada 16 Go) | Remarque |
| :--- | :--- | :--- |
| **`R1`** (`3×3 DW`) | **~45 min – 1 h** | Très rapide (kernel cuDNN optimisé) |
| **`R2`** (`7×7 DW`) | **~50 min – 1 h 10** | Rapide |
| **`R6`** (`3×3 Dense`) | **~1 h – 1 h 20** | Tensor Cores bien exploités |
| **`R5`** (`3×3 DW d=6`) | **~1 h 15 – 1 h 45** | Même RF que `R3`, ~3× plus rapide |
| **`R3`** (`13×13 DW`) | **~3 h – 4 h 30** | Hors chemin rapide cuDNN (`k > 7`) |
| **`R4`** (`31×31 DW`) | **~12 h – 18 h** *(PyTorch vanilla)* | Lent sans kernel CUDA custom `iGEMM` |

* **Total `R1 + R2 + R3 + R5 + R6` (sans `R4`)** : **~7 à 9 h** (tient en **1 nuit** et couvre déjà toutes les comparaisons causales).
* **Total avec `R4` (`31×31`)** : **~20 à 26 h** (2 nuits en PyTorch vanilla ; nettement moins avec le kernel CUDA `iGEMM` de UniRepLKNet ou un noyau `21×21`).
