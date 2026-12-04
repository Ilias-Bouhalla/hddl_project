# Do CNNs Rely on Texture Rather Than Shape?


Manque l'analyse de performance le TOP1 acc.
Pour comparere encore plus proprement les modèles.

## Question

**Quel est l'impact du champ réceptif sur le biais de texture des CNN ?**

On se place dans le cadre de [REFINED-BIAS](https://arxiv.org/pdf/2603.10834).

On remplace le [cue-conflict](https://arxiv.org/pdf/1811.12231) par un jeu de données séparé.

L'idée sous-jacente : il existe une corrélation entre la taille du champ réceptif (RF) et le biais de texture des CNN.

## Positionnement & Research Gap (état de l'art jusqu'en 2026)

Si les briques individuelles existent dans la littérature, **aucune étude publiée jusqu'en 2026 ne combine l'évaluation `REFINED-BIAS`, la mesure de l'ERF sur CNN modernes à grands noyaux, l'isolation statistique des confondants et un protocole causal *from scratch*** :

| Axe | Ce qui existe dans la littérature | Limite / *Gap* adressé par ce projet |
| :--- | :--- | :--- |
| **Benchmark `REFINED-BIAS`** (Kim et al., ECCV 2026) | Corrélation forte entre **RF théorique** et `Shape-Sens` / `Texture-Sens` sur **14 CNN classiques**. | Présenté comme *plausible mais non causal* ; **aucun CNN moderne** (ConvNeXt, RepLKNet, UniRepLKNet), pas d'**ERF mesuré**, pas de contrôle statistique des confondants. |
| **Grands noyaux & ERF** (Ding et al., CVPR 2022/2024 ; PeLK, CVPR 2024) | Montrent que les grands noyaux (`31×31`+) élargissent l'ERF et augmentent le biais de forme. | Évalués sur l'ancien protocole **`cue-conflict`** (remis en cause en 2025–2026), sans isoler la recette moderne du noyau ni tester la dilatation à recette fixe. |
| **Recette vs architecture** (Hermann et al., NeurIPS 2020) | Montrent l'impact majeur des augmentations et de la recette sur le biais de forme. | Évalué sur `cue-conflict`, avant l'arrivée des CNN modernes à grands noyaux et sans mesure d'ERF. |
| **Critiques récentes de `cue-conflict`** (Burgert et al., NeurIPS 2025 ; Doshi et al., NeurIPS 2025) | Confirment que les CNN ne sont pas simplement « biaisés texture » (suppression contrôlée ; *Visual Anagrams*). | N'étudient pas le rôle causal du champ réceptif, de la taille de noyau ou de la dilatation sous `REFINED-BIAS`. |

**Contribution ciblée de ce projet :**
1. **Étendre `REFINED-BIAS` aux CNN modernes** (`ConvNeXt-T`, `RepLKNet-31B`, `UniRepLKNet-T`, `MobileNetV2/V3`, `ResNet-50 A1`) en substituant l'**ERF mesuré** (`r50`, `r90`) au RF théorique qui sature.
2. **Isoler statistiquement les facteurs confondants** (corrélations partielles de Spearman sur la profondeur, les paramètres, la recette `tv1` vs moderne et le type de convolution *depthwise* `3×3` vs grands noyaux).
3. **Valider causalement *from scratch* (`MicroConvNeXt` sur `ImageNet-100-RB`)** sous `REFINED-BIAS` afin de séparer proprement **grand RF (dilatation `R5`)** vs **grand noyau (`R3`)** et ***depthwise* (`R1`) vs dense (`R6`)**.



## Utilisation

### Cloner

Pour cloner le repo :

```bash

git clone https://github.com/Ilias-Bouhalla/hddl_project.git

```


Pour cloner avec les submodules (REFINED-BIAS) :

```bash

git clone  --recurse-submodules https://github.com/Ilias-Bouhalla/hddl_project.git

```

### Setup de l'environnement

```bash
cd hddl_project
uv sync
```

### Télécharger les modèles (grands noyaux & référence)

Les poids de `RepLKNet-31B` (`checkpoints/RepLKNet-31B_ImageNet-1K_224.pth`), `UniRepLKNet-T` (`checkpoints/unireplknet_t_in1k_224_acc83.21.pth`) et le cache `convnext_tiny.fb_in1k` ne sont pas versionnés dans Git. Pour les récupérer automatiquement :

```bash
chmod +x scripts/*.sh
./scripts/download_checkpoints.sh
```




## Plan

On va tester plusieurs hypothèses (en fonction de notre temps) :

1. Sur des CNN entraînés sur ImageNet-1k, la taille du RF effectif est corrélée positivement à `Shape-Sens` et négativement à `Texture-Sens`, y compris pour les CNN modernes.
2. À recette d'entraînement comparable, les CNN à grands noyaux (RepLKNet, UniRepLKNet, ConvNeXt) ont une `Shape-Sens` plus élevée que ResNet-50.
3. Le `cue-conflict` et `REFINED-BIAS` classent les modèles différemment ($\tau$ de Kendall faible).
4. Dans un CNN contrôlé, faire varier uniquement la taille des noyaux (ou une convolution *depthwise*, ou la dilatation) modifie `Shape-Sens`. Si R5 (RF large, petit noyau) se comporte comme R3, c'est le RF qui compte, pas le noyau.

*(Les étapes 3 et 4 sont interchangeables en fonction du temps.)*


![alt text](doc/illustration/schema_pensee.png)


### I. Sur des CNN entraînés sur ImageNet-1k, la taille du RF effectif est corrélée positivement à `Shape-Sens` et négativement à `Texture-Sens`, y compris pour les CNN modernes

Définir les CNN modernes, réutiliser le cadre expérimental de `REFINED-BIAS` et constater la corrélation entre le RF et le biais de texture.

#### 1. Évaluation forme / texture (MRR)

Avec `src/evaluation_pipeline.py`, chaque modèle est évalué en `224×224` (avec sa propre normalisation encapsulée dans `NormalizedModel`) sur les 3 000 images `shape` et les 3 000 images `texture` de `REFINED-BIAS`. Plutôt que le top-1, on relève le rang du vrai label parmi les 1 000 classes ImageNet-1k (`results/ranks.csv`) et on calcule la moyenne de $1/\text{rang}$ (MRR). Sur `ResNet-50`, on retrouve exactement les scores du papier (`0.5630` en forme, `0.5684` en texture).

![Protocole visuel REFINED-BIAS](doc/illustration/refined_bias_visual.png)

![Scores MRR et corrélation RF](doc/illustration/ranks/02_mrr_by_model_and_rf.png)

#### 2. Mesure du champ réceptif effectif (ERF)

Le RF théorique sature vite au-delà de `224 px` et traite tous les pixels de la même façon, alors qu'en pratique les pixels du centre pèsent beaucoup plus. Pour mesurer l'ERF (`src/erf.py`, méthode de Luo et al., 2016) :

1. On récupère la dernière carte de features spatiale `[B, C, H, W]` juste avant le pooling global.
2. On somme les canaux au point central `(H//2, W//2)` et on fait un `backward()` jusqu'à l'image d'entrée.
3. On prend `|gradient|`, on somme sur RGB et on moyenne sur 100 images fixes (`results/erf_images.txt`, 50 forme + 50 texture).
4. On mesure les rayons `erf_r50_px` et `erf_r90_px` du plus petit carré centré contenant 50 % et 90 % de la masse du gradient (`results/erf.csv`).

![Principe du calcul de l'ERF](doc/illustration/erf_method.png)

Sur les **BagNet**, dont le champ réceptif est strictement borné par construction à 9, 17 et 33 px, la carte de chaleur suit exactement cette progression (`r90` = `3.7`, `7.1`, `14.2 px`) :

![Illustration BagNet-33](doc/illustration/bagnet33.png)

| BagNet-9 (`r90 = 3.7 px`) | BagNet-17 (`r90 = 7.1 px`) | BagNet-33 (`r90 = 14.2 px`) |
| :---: | :---: | :---: |
| ![ERF BagNet-9](results/figures/erf_bagnet9.png) | ![ERF BagNet-17](results/figures/erf_bagnet17.png) | ![ERF BagNet-33](results/figures/erf_bagnet33.png) |

En comparaison, sur des CNN plus profonds ou à grands noyaux, l'ERF s'étale sur presque toute l'image `224×224` (avec un profil plus lisse sur `RepLKNet-31B` et `UniRepLKNet-T` que le quadrillage dû aux strides sur `ResNet-50`) :

| ResNet-50 (`r50 = 59.2 px`, `r90 = 98.8 px`) | RepLKNet-31B (`r50 = 60.3 px`, `r90 = 103.1 px`) | UniRepLKNet-T (`r50 = 51.2 px`, `r90 = 100.5 px`) |
| :---: | :---: | :---: |
| ![ERF ResNet-50](results/figures/erf_resnet50.png) | ![ERF RepLKNet-31B](results/figures/erf_replknet31b.png) | ![ERF UniRepLKNet-T](results/figures/erf_unireplknet_t.png) |

#### 3. Isoler l'effet du RF / ERF (profondeur et paramètres contrôlés)

Avec `src/testHypothese/rf_vs_depth_params.py`, on teste si la corrélation observée vient bien du champ réceptif et non simplement de la profondeur ou du nombre de paramètres :

* **Sur les 16 CNN à recette `tv1`/classique homogène** :
  * La profondeur seule ($\rho = +0.307$, $p = 0.25$) et le nombre de paramètres seul ($\rho = +0.259$, $p = 0.33$) ne sont **pas** significativement corrélés à `Shape-Sens`.
  * En **corrélation partielle de Spearman** (après retrait statistique de la profondeur et des paramètres) :
    * `RF théorique` ($n = 14$) : **Shape $\rho = +0.947$** ($p = 2.9\times 10^{-6}$), **Texture $\rho = -0.901$** ($p = 6.3\times 10^{-5}$).
    * `ERF r50` ($n = 16$) : **Shape $\rho = +0.864$** ($p = 6.9\times 10^{-5}$), **Texture $\rho = -0.840$** ($p = 1.7\times 10^{-4}$).
    * `ERF r90` ($n = 16$) : **Shape $\rho = +0.768$** ($p = 1.4\times 10^{-3}$), **Texture $\rho = -0.746$** ($p = 2.2\times 10^{-3}$).
    * À l'inverse, `profondeur | ERF, params` n'est pas significative ($\rho = +0.466$, $p = 0.093$).
* **À paramètres équivalents** :
  * *~12–28 M* : `bagnet9` (15.7 M, `r90=3.7`) `Shape=0.052` vs `resnet50` (25.6 M, `r90=98.8`) `Shape=0.563` vs `legacy_xception` (22.9 M, `r90=101.1`) `Shape=0.579` vs `inception_v3` (27.2 M, `r90=97.6`) `Shape=0.676`.
  * *~60 M* : `alexnet` (61.1 M, `r90=64.0`) `Shape=0.362` vs `resnet152` (60.2 M, `r90=101.3`) `Shape=0.638`.
  * *~133–144 M (VGG)* : `vgg11_bn` (`r90=50.2`) `Shape=0.452` → `vgg19_bn` (`r90=73.2`) `Shape=0.613`.
* **Grands noyaux (`ConvNeXt-T`, `RepLKNet-31B`, `UniRepLKNet-T`)** : ils atteignent les plus hauts `Shape-Sens` (`0.844` à `0.878`), avec un effet combiné de la recette moderne et des grands noyaux (isolé ci-dessous en section 5 avec `resnet50.a1_in1k`).

![Corrélations brutes vs partielles](results/figures/hypotheses/h1_h2_partial_correlations.png)

![Comparaisons iso-paramètres](results/figures/hypotheses/h2_iso_params_rf.png)

#### 4. Zones activées et effet de bord (centre vs coin)

* **Grad-CAM & SmoothGrad** (`src/testHypothese/explain_concepts.py`) : sur des images de contours (`clock_0`, `balloon_0`), `bagnet17` ne regarde que des motifs locaux isolés (ex. traits de graduation ou segments de grille) et se trompe de classe, alors que `replknet31b` et `unireplknet_t` se concentrent sur la structure globale (aiguilles + cadran, nacelle + enveloppe).
* **Décalage de la forme vers le bord** (`src/testHypothese/shift_border_test.py`, 200 images `shape` réduites en `112×112` au centre vs dans un coin) :
  * `bagnet17` est insensible à la position (`-0.0003` entre centre et coin) car son RF est minuscule et sans padding.
  * `vgg16_bn` et `resnet50` perdent `-5.9` et `-5.2` points au bord : sur `resnet50`, `Shape-Sens` tombe à `0.410` (nettement sous `Texture-Sens = 0.568`), ce qui confirme la fragilité de la forme face aux effets de bord (*zero-padding* et biais de centrage).
  * `replknet31b` (`0.757 > 0.721`) et `unireplknet_t` (`0.738 > 0.628`) baissent aussi au bord (`-1.8` et `-6.7` points) mais restent dominés par la forme même dans un coin.

![Grad-CAM comparatif](results/figures/concepts/gradcam_comparison.png)

![Effet du décalage vers le bord](results/figures/hypotheses/shift_border_effect.png)

#### 5. Impact de la recette d'entraînement & différence de corrélation RF vs ERF

##### Les différents types de recettes d'entraînement comparés

* **`tv1` (`TorchVision V1`, `IMAGENET1K_V1`)** : recette historique standard de `torchvision` utilisée pour les 14 CNN classiques (`BagNet`, `AlexNet`, `VGG`, `ResNet`, `Inception-v3`). Entraînement court (**90 époques** en **SGD** + momentum, décroissance par paliers du *learning rate*), loss **Cross-Entropy** standard, et augmentations minimales (`RandomResizedCrop` + flip horizontal uniquement — aucun Mixup, CutMix, RandAugment ni Label Smoothing).
* **`A1` (`timm` *ResNet Strikes Back*, Wightman et al., 2021 — ex. `resnet50.a1_in1k`)** : recette moderne de référence pour ré-entraîner des ResNet classiques sur ImageNet-1K : **600 époques**, optimiseur **LAMB** + *cosine decay*, loss **Binary Cross-Entropy (BCE)**, augmentations fortes (**RandAugment**, **Mixup**, **CutMix**, *Repeated Augmentation*) et **Stochastic Depth** (DropPath). *(Note : `tv2` / `IMAGENET1K_V2` est l'équivalent modernisé de `torchvision` inspiré de `A1`/`A2`, avec ~600 époques, Mixup/CutMix, TrivialAugment, Random Erasing et EMA.)*
* **Recettes modernes « 2020s » (`ConvNeXt-T`, `RepLKNet-31B`, `UniRepLKNet-T`)** : proches de `A1` / DeiT : **300 époques**, optimiseur **AdamW** + *cosine schedule*, **Mixup + CutMix + RandAugment + Random Erasing**, **Label Smoothing**, **Stochastic Depth** et **EMA** (*Exponential Moving Average*).

##### Résultats : recette vs champ réceptif

Sur nos **21 modèles** centralisés dans `src/models_list.py` (16 `tv1`/classiques + 5 `modern`, récapitulatif complet dans [`results/models_summary.md`](results/models_summary.md) et [`results/models_summary.csv`](results/models_summary.csv)), on sépare clairement l'effet de la **recette** de celui du **champ réceptif** :

* **Corrélation à la recette (`tv1` vs `modern`, $n = 21$)** :
  * Sur `Shape-Sens` : moyenne `tv1 = 0.4757` vs `modern = 0.8029` (**Pearson $r = +0.641$, $p = 1.7\times 10^{-3}$** ; **Spearman $\rho = +0.702$, $p = 3.9\times 10^{-4}$** ; Mann-Whitney $p = 3.9\times 10^{-4}$).
  * À **architecture identique (`ResNet-50`)**, passer de `tv1` à `A1` fait bondir `Shape-Sens` de `0.5630 → 0.7846` (**+22.2 pts**) et `Texture-Sens` de `0.5684 → 0.6869` (**+11.9 pts**) *sans* augmenter l'ERF (`r90` : `98.8 → 95.0 px`).
  * **Les deux effets s'additionnent** : même en contrôlant la recette, la profondeur et les paramètres sur les 21 modèles, l'ERF reste fortement corrélé (`ERF r50` partiel : **Shape $\rho = +0.814$, $p = 3.9\times 10^{-5}$** ; **Texture $\rho = -0.772$, $p = 1.7\times 10^{-4}$**). Et à recette moderne comparable, les grands noyaux (`ConvNeXt-T = 0.856`, `RepLKNet-31B = 0.844`, `UniRepLKNet-T = 0.878`) dépassent encore `ResNet-50 A1` (`0.785`) de **+5.9 à +9.3 pts**.
* **Pourquoi la corrélation diffère entre RF théorique et ERF ?**
  * Sur `tv1`, le RF théorique ($n = 14$) affiche $\rho = +0.950$ (Shape) / $-0.902$ (Texture), contre $\rho = +0.744$ / $-0.803$ pour `ERF r50` ($n = 16$, partiel : `+0.864` / `-0.840`) et $+0.674$ / $-0.729$ pour `ERF r90` ($n = 16$, partiel : `+0.768` / `-0.746`).
  * Trois raisons expliquent cet écart :
    1. **Saturation de `ERF r90` à `224×224`** : au-delà de `ResNet-18`, tous les grands CNN plafonnent autour de `95–103 px` (presque tout le cadre), ce qui écrase leur classement — `ERF r50` sature moins vite et corrèle donc mieux que `r90`.
    2. **Structure des blocs (*BasicBlock* vs *Bottleneck*)** : `ResNet-18/34` ont un ERF plus étalé (`r50 ≈ 65–67 px`) que `ResNet-101/152` (`r50 ≈ 59–61 px`), alors que leur RF théorique est 2 à 3 fois plus petit.
    3. **Généralité de l'ERF** : contrairement au RF théorique (purement géométrique et insensible aux poids appris), l'ERF est mesurable sur n'importe quelle architecture moderne (`ConvNeXt`, `RepLKNet`, `UniRepLKNet`) et montre que la recette `A1` améliore `Shape-Sens` sans agrandir l'ERF.

![Effet de la recette et comparaison RF vs ERF](results/figures/hypotheses/h3_recipe_and_rf_vs_erf.png)

#### 6. Modèles, types de convolutions et impact sur `Shape-Sens` vs `Texture-Sens` (H4)

##### Types de convolutions utilisés par les 21 modèles évalués

Tous les modèles sont centralisés dans `src/models_list.py` (`ALL_CNN_MODELS`), chargés via `src/model_interface.py` dans `NormalizedModel`, et résumés avec leurs poids et métriques dans [`results/models_summary.md`](results/models_summary.md) ([CSV](results/models_summary.csv)).

| Type de convolution | Modèles ($n = 21$) | Mécanisme spatial |
| :--- | :--- | :--- |
| **Pointwise `1×1` bornée** | `bagnet9`, `bagnet17`, `bagnet33` ($n=3$) | Architecture ResNet-50 dont la plupart des `3×3` sont remplacées par des **`1×1`** (sans padding) pour borner strictement le RF à 9, 17 ou 33 px. |
| **Dense standard (`Conv2d`)** | `alexnet`, `vgg11_bn/16/16_bn/19_bn`, `resnet18/34/50/101/152`, `resnet50.a1_in1k` ($n=11$) | Convolutions denses classiques (`3×3`, plus `11×11`/`5×5` sur AlexNet) couplant espace et canaux ; *BasicBlock* (`3×3 → 3×3`) ou *Bottleneck* (`1×1 → 3×3 → 1×1`) sur ResNet. |
| ***Depthwise Separable* petits noyaux (`3×3`)** | `mobilenet_v2` (`tv1`), `legacy_xception` (`tv1`), `mobilenetv3_large_100.ra_in1k` (`modern`) ($n=3$) | Convolution ***depthwise*** (`groups = C`, un filtre spatial `3×3` ou `5×5` par canal) suivie d'une projection ***pointwise*** `1×1` ; blocs *inverted residual* (MobileNetV2/V3) ou séparables purs (Xception). |
| **Factorisée asymétrique & multi-échelle** | `inception_v3` ($n=1$) | Branches parallèles multi-tailles combinant des convolutions **séparables spatialement** asymétriques (`1×7` suivie de `7×1`, `1×3` suivie de `3×1`). |
| ***Depthwise Separable* à grands noyaux** | `convnext_tiny.fb_in1k` (`7×7`), `replknet31b` (`31×31`) ($n=2$) | Convolution ***depthwise*** à grand noyau suivie de projections ***pointwise*** `1×1` (MLP). `RepLKNet-31B` utilise une reparamétrisation structurelle (`31×31` + `5×5` fusionnées à l'inférence). |
| ***Depthwise* reparamétrée multi-dilatée** | `unireplknet_t` (`13×13` + branches dilatées) ($n=1$) | *Dilated Reparam Block* : grand noyau *depthwise* `13×13` fusionné à l'inférence avec plusieurs petites branches *depthwise* **dilatées** (dilatations `1, 2, 3`) + bloc *Squeeze-and-Excitation* (SE). |
| **Convolutions déformables (*DCN*)** | *Non disponibles en natif dans `timm`/`torchvision`* (ex. `InternImage` / DCNv3 nécessite des kernels CUDA custom) | Décalages (*offsets*) spatiaux appris par pixel pour adapter dynamiquement la grille du noyau à la géométrie de l'objet. |

##### Test de l'hypothèse 4 (impact du type de convolution)

Testé dans `src/testHypothese/rf_vs_depth_params.py` (`test_h4_conv_type`, $n = 21$) :

* **Moyennes par catégorie** : `pointwise_1x1` (`Shape = 0.132`, `Texture = 0.775`) < `standard_dense` (`0.568` / `0.605`) ≈ **`depthwise_3x3` (`0.578` / `0.594`)** < `factorized_asym` (`0.676` / `0.488`) < `depthwise_lk` (`0.859` / `0.688`).
* **Le *depthwise* `3×3` seul ne suffit pas** :
  * **En `tv1` (~23–26 M, `r90` ~99–101 px)** : `legacy_xception` (*depthwise* `3×3`, `Shape = 0.579`) est **quasi identique** à `ResNet-50` (dense `3×3`, `Shape = 0.563`, soit seulement `+1.6 pts`), et `mobilenet_v2` (`0.501`) reste même en dessous. En revanche, `Inception-v3` (factorisée `1×7`/`7×1`) gagne **+11.3 pts** en forme (`0.676`) et perd **-8.0 pts** en texture (`0.488`).
  * **En `modern` (`r90` ~95–103 px)** : `mobilenetv3_large_100.ra_in1k` (*depthwise* `3×3/5×5`, `Shape = 0.653`) reste nettement sous `ResNet-50 A1` (dense `3×3`, `0.785`), alors que les *depthwise* à **grands noyaux** (`ConvNeXt-T = 0.856`, `RepLKNet-31B = 0.844`, `UniRepLKNet-T = 0.878`) dépassent `ResNet-50 A1` de **+5.9 à +9.3 pts**.
* **Corrélation partielle (`n = 21`, contrôle `is_modern`, `erf_r90`, `depth`, `params_M`)** :
  * `is_depthwise` n'a **pas** d'effet propre significatif (`Shape` $\rho = -0.316, p = 0.22$ ; `Texture` $\rho = +0.263, p = 0.31$).
  * **Conclusion H4** : séparer les canaux (*depthwise separable* `3×3`) ne modifie pas en soi le biais forme/texture. Ce qui booste réellement `Shape-Sens`, c'est **l'élargissement spatial des noyaux** (grands noyaux `7×7`–`31×31` ou factorisés `1×7`/`7×1`, et branches dilatées sur `UniRepLKNet-T`) combiné à un **ERF large** et une **recette moderne**.

![Impact du type de convolution](results/figures/hypotheses/h4_conv_type_impact.png)

#### 7. Contrôle à précision Top-1 équivalente (H5) & matrices de corrélation globales

Pour vérifier que le biais forme/texture n'est pas un simple artefact du niveau de précision ImageNet-1K (`top1` issu de [`results/meta.csv`](results/meta.csv)), `test_h5_iso_accuracy` (`src/testHypothese/rf_vs_depth_params.py`) compare les modèles par tranches de Top-1 équivalente et calcule les corrélations partielles en contrôlant `top1` :

* **À précision Top-1 équivalente (ou inversée), le RF / l'ERF pilote clairement le biais** :
  * **~57–59 %** : `alexnet` (`56.55 %`, `r90=64.0`) est légèrement *moins* précis que `bagnet17` (`58.65 %`, `r90=7.1`), mais affiche **3.7× plus de `Shape-Sens`** (`0.362` vs `0.099`), **-23.8 pts de `Texture-Sens`** (`0.565` vs `0.803`) et `Shape-Pref` `0.390` vs `0.110`.
  * **~70 %** : `resnet18` (`69.75 %`, `r90=102.5`) vs `vgg11_bn` (`70.37 %`, `r90=50.2`) → **+12.2 pts en forme**, **-16.8 pts en texture** (`Shape-Pref` `0.503` vs `0.381`).
  * **~73.3 %** : `resnet34` (`73.30 %`, `r90=103.0`) vs `vgg16_bn` (`73.35 %`, `r90=62.5`) → exactement la même Top-1, mais **-10.4 pts en texture** (`Shape-Pref` `0.502` vs `0.453`).
* **Corrélations partielles en contrôlant `top1` (recette `tv1` homogène)** :
  * **`RF théorique | top1`** ($n = 14$) : **Shape $\rho = +0.798$** ($p = 1.1\times 10^{-3}$), **Texture $\rho = -0.866$** ($p = 1.3\times 10^{-4}$), **`Shape-Pref` $\rho = +0.923$** ($p = 7.0\times 10^{-6}$).
  * À l'inverse, **`top1 | RF théorique`** devient **non significatif** (`Shape` $p = 0.17$, `Texture` $p = 0.08$, `Shape-Pref` $\rho = -0.068, p = 0.82$).
  * **`ERF r50 | top1`** ($n = 16$) reste significatif sur **`Texture-Sens`** ($\rho = -0.647, p = 9.1\times 10^{-3}$) et **`Shape-Pref`** ($\rho = +0.667, p = 6.6\times 10^{-3}$). Une fois l'ERF saturé (`> 95 px`), la hausse de `top1` (via capacité ou recette moderne) continue surtout à augmenter `Shape-Sens` sans réduire `Texture-Sens`.

![Biais Forme/Texture à précision Top-1 équivalente](results/figures/hypotheses/h5_iso_accuracy_rf_erf.png)

##### Matrices de corrélation globales (Spearman $\rho$, $n = 21$)

Les deux matrices ci-dessous synthétisent l'ensemble des corrélations entre tous les facteurs architecturaux/d'entraînement (`RF théorique`, `ERF r50/r90`, `Top-1`, `Recette moderne`, `Grands noyaux`, `Depthwise`, `Profondeur`, `Paramètres`) et respectivement le **biais de forme** (`Shape-Sens` / `Shape-Bias`) et le **biais de texture** (`Texture-Sens` / `Texture-Bias`, avec `*` $p<0.05$, `**` $p<0.01$, `***` $p<0.001$) :

| Matrice de corrélation — Forme (`Shape-Sens` / `Shape-Bias`) | Matrice de corrélation — Texture (`Texture-Sens` / `Texture-Bias`) |
| :---: | :---: |
| ![Matrice de corrélation Shape](results/figures/hypotheses/corr_matrix_shape.png) | ![Matrice de corrélation Texture](results/figures/hypotheses/corr_matrix_texture.png) |


### II. À recette d'entraînement comparable, les CNN à grands noyaux (`RepLKNet`, `UniRepLKNet`, `ConvNeXt`) ont une `Shape-Sens` plus élevée que `ResNet-50`

#### 1. Pourquoi un témoin à recette moderne (`ResNet-50 A1`) est indispensable

Comparer directement les CNN à grands noyaux (`Shape-Sens` entre `0.844` et `0.878`) au `ResNet-50 tv1` du papier (`0.563`) donnerait un écart apparent de **+28 à +31.5 pts**, mais cet écart confond deux effets : la **recette d'entraînement moderne** et les **grands noyaux**. En évaluant `resnet50.a1_in1k` (même architecture `ResNet-50` `3×3` dense, mais entraîné avec la recette moderne `A1` de *ResNet Strikes Back*), on isole les deux contributions :

| Modèle | Recette | Convolution & noyaux | Params | ERF `r90` | `Shape-Sens` | `Texture-Sens` | `Shape-Pref` | Écart `Shape` vs `ResNet-50 A1` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet50` | `tv1` (SGD 90ep) | Dense `3×3` | 25.6 M | 98.8 px | 0.5630 | 0.5684 | 0.498 | -22.2 pts |
| **`resnet50.a1_in1k`** *(témoin)* | **`A1` moderne** | **Dense `3×3`** | **25.6 M** | **95.0 px** | **0.7846** | **0.6869** | **0.533** | **0.0 pt** |
| `mobilenetv3_large_100.ra_in1k` | `RA` moderne | *Depthwise* `3×3/5×5` | 5.5 M | 102.6 px | 0.6526 | 0.6313 | 0.508 | -13.2 pts |
| **`replknet31b`** | Moderne (300ep) | *Depthwise* `31×31` | 79.9 M | 103.1 px | **0.8437** | 0.7211 | 0.539 | **+5.9 pts** |
| **`convnext_tiny.fb_in1k`** | Moderne (300ep) | *Depthwise* `7×7` | 28.6 M | 103.1 px | **0.8557** | 0.7132 | 0.545 | **+7.1 pts** |
| **`unireplknet_t`** | Moderne (300ep) | *Depthwise* `13×13` + dilaté | 31.7 M | 100.5 px | **0.8780** | **0.6281** | **0.583** | **+9.3 pts** |

#### 2. Conclusions sur l'Hypothèse 2

* **Hypothèse 2 validée** : même face au témoin moderne `ResNet-50 A1`, les trois CNN à grands noyaux (`ConvNeXt-T`, `RepLKNet-31B`, `UniRepLKNet-T`) obtiennent tous une `Shape-Sens` nettement supérieure (**+5.9 à +9.3 pts**, moyenne `0.8591` vs `0.7846`), ainsi qu'un ERF `r90` plus large (`100.5–103.1 px` vs `95.0 px`).
* **Avantage particulier de `UniRepLKNet-T`** : grâce à ses branches *depthwise* **dilatées** reparamétrées et ses blocs SE, il atteint à la fois la plus haute `Shape-Sens` (`0.8780`) et la plus basse `Texture-Sens` des modèles modernes (`0.6281`, soit `Shape-Pref = 0.583`).
* **Effet des grands noyaux vs *depthwise* seul** : en recette moderne, `mobilenetv3_large_100.ra_in1k` (*depthwise* petits noyaux `3×3/5×5`) reste à `0.6526`, ce qui confirme que le gain provient bien de l'élargissement spatial des noyaux (et non du simple passage au *depthwise*).
* **Robustesse spatiale confirmée** : lors du test de décalage de la forme vers un coin (`src/testHypothese/shift_border_test.py`), `RepLKNet-31B` (`0.757 > 0.721`) et `UniRepLKNet-T` (`0.738 > 0.628`) restent dominés par la forme, contrairement à `ResNet-50` (`0.410 < 0.568`).
* **Limite résiduelle** : de légères différences subsistent entre `A1` (LAMB 600 époques, BCE) et les recettes auteurs des grands noyaux (AdamW 300 époques, LayerNorm, GELU) — d'où l'expérience causale *from scratch* présentée en section IV (`doc/train_causal.md`).

### III

WIP

### IV. Entraînement contrôlé (*from scratch*) : MicroConvNeXt (partie causale)

Pour dépasser l'analyse observationnelle sur modèles pré-entraînés (où architecture, normalisation et recette d'entraînement varient conjointement), nous mettons en place un protocole **causal contrôlé** : entraîner nos propres CNN *from scratch* en ne faisant varier **qu'un seul facteur architectural à la fois** dans la convolution spatiale.

![Architecture MicroConvNeXt](doc/illustration/micro_convnext.png)

#### 1. Données & pré-traitement (`ImageNet-100-RB`)

* **Sous-ensemble** : les **20 classes** de `REFINED-BIAS` + **80 classes** d'ImageNet-1K tirées aléatoirement avec une graine fixe (~130 000 images d'entraînement ; validation officielle ImageNet sur ces 100 classes).
* **Résolution** : images pré-redimensionnées une fois pour toutes (côté court à `160 px`) pour éviter le goulot CPU au décodage JPEG, puis entraînées en `128×128`.

#### 2. Architecture `MicroConvNeXt` & matrice des 6 runs

Architecture compacte inspirée de ConvNeXt (**4 étages**, ~5 à 10 M de paramètres) : *Stem* `4×4` (`stride=4`) + `LayerNorm`, suivis de blocs résiduels (`Conv spatiale → LayerNorm → Pointwise 1×1 (C→4C) → GELU → Pointwise 1×1 (4C→C) + x`) et d'une tête `GAP + LayerNorm + Linear(100)`. Seule la **convolution spatiale** varie entre les runs :

| Run | Facteur testé | Convolution spatiale | Dilatation | Objectif de comparaison |
| :--- | :--- | :--- | :---: | :--- |
| **R1** | Référence | *Depthwise* `3×3` | `1` | Baseline contrôlée |
| **R2** | Taille de noyau | *Depthwise* `7×7` | `1` | Effet de l'élargissement du noyau |
| **R3** | Taille de noyau | *Depthwise* `13×13` | `1` | Grand noyau |
| **R4** | Taille de noyau | *Depthwise* `31×31` | `1` | Très grand noyau |
| **R5** | **RF large sans grand noyau** | *Depthwise* `3×3` dilatée | `RF = R3` | **R3 vs R5** : sépare « grand RF » vs « grand noyau » |
| **R6** | ***Depthwise* vs Dense** | **Dense `3×3`** | `1` | **R1 vs R6** : isole l'effet propre du *depthwise* |

#### 3. Recette d'entraînement & évaluation

* **Recette strictement identique** pour tous les runs : optimiseur **AdamW**, **60 époques** à `128×128`, précision mixte (**AMP**), même graine aléatoire, et **augmentations légères** (`RandomResizedCrop` + flip horizontal uniquement, sans Mixup/CutMix/RandAugment afin de ne pas confondre l'effet des augmentations avec celui du champ réceptif).
* **Reproductibilité** : **2 graines** sur `R1` et `R4` pour quantifier la variance inter-graines ; suivi du nombre de paramètres et des FLOPs.
* **Évaluation** : `Shape-Sens` et `Texture-Sens` (MRR sur les **100 classes** de `ImageNet-100-RB`) + mesure de l'**ERF** (`r50`, `r90`) sur chaque run. *(Ces scores sont comparés uniquement entre modèles du protocole contrôlé, et non directement avec les scores sur 1 000 classes de la partie I.)*


## Glossaire

* **`cue-conflict`** : protocole de Geirhos et al. (2019) qui superpose la texture d'une classe sur la forme d'une autre (via transfert de style) pour mesurer si un modèle prédit plutôt selon la forme ou la texture.
* **`REFINED-BIAS`** : benchmark de Kim et al. (2026) qui remplace le `cue-conflict` par deux jeux d'images séparés (contours seuls pour la forme, mosaïques de patchs mélangés pour la texture) évalués par rang moyen (MRR) sur les 1 000 classes.
* **`Shape-Sens`** : sensibilité à la forme mesurée par `REFINED-BIAS` sur des images réduites aux contours de l'objet.
* **`Texture-Sens`** : sensibilité à la texture mesurée par `REFINED-BIAS` sur des mosaïques de patchs où la structure globale est détruite.
* **`Receptive Field`** : région spatiale d'une image source qui influence l'activation d'un neurone. Le RF théorique est calculé comme suit : $r_l = r_{l-1}+(k_l -1)\cdot \prod^{l-1}_{i=1}s_i$ où $r_l$ est la taille du RF au niveau $l$, $k_l$ est la taille du *kernel* au niveau $l$, et $s_i$ est le *stride* au niveau $i$.
* **`tv1` (recette TorchVision V1)** : recette d'entraînement historique de `torchvision` (`IMAGENET1K_V1`) : 90 époques en SGD, Cross-Entropy, avec uniquement `RandomResizedCrop` et flip horizontal (sans Mixup, CutMix, RandAugment ni Label Smoothing).
* **`A1` (recette `timm` *ResNet Strikes Back*)** : recette moderne de Wightman et al. (2021) pour ImageNet-1K : 600 époques, optimiseur LAMB, loss BCE, RandAugment + Mixup + CutMix + Stochastic Depth. Utilisée par `resnet50.a1_in1k` comme témoin moderne face à `tv1`.
* **`Test de corrélation de Pearson ($r$)`** : mesure la force d'une relation **linéaire** entre deux variables $X$ et $Y$, comprise entre $-1$ (anticorrélation parfaite) et $+1$ (corrélation parfaite), $0$ signifiant aucune relation linéaire : $r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$. La $p$-value associée indique la probabilité d'observer un tel $r$ par hasard (significatif si $p < 0.05$). Lorsque la relation est monotone mais non linéaire (comme avec le RF qui varie sur plusieurs ordres de grandeur), on applique **Pearson sur les rangs**, ce qui correspond à la **corrélation de Spearman ($\rho$)** ; en corrélation **partielle**, on retire d'abord par régression linéaire l'effet des variables confondantes (ex. profondeur, paramètres) avant de calculer Pearson sur les résidus.


## Sources

* **REFINED-BIAS** : Kim et al., *On the Reliability of Cue Conflict and Beyond*, ECCV 2026 (Spotlight / Oral) — [arXiv:2603.10834](https://arxiv.org/abs/2603.10834) · [GitHub](https://github.com/PumjunKim/REFINED-BIAS)
* **Cue-conflict** : Geirhos et al., *ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness*, ICLR 2019 — [arXiv:1811.12231](https://arxiv.org/abs/1811.12231)
* **Recette & biais de texture** : Hermann, Chen & Kornblith, *The Origins and Prevalence of Texture Bias in CNNs*, NeurIPS 2020 — [arXiv:1911.09071](https://arxiv.org/abs/1911.09071)
* **ResNet Strikes Back (recette `A1`)** : Wightman, Touvron & Jégou, *ResNet Strikes Back: An Improved Training Procedure in timm*, 2021 — [arXiv:2110.00476](https://arxiv.org/abs/2110.00476)
* **Critiques récentes de `cue-conflict`** :
  * Burgert et al., *ImageNet-trained CNNs are not biased towards texture: Revisiting feature reliance through controlled suppression*, NeurIPS 2025 — [arXiv:2509.20234](https://arxiv.org/abs/2509.20234)
  * Doshi, Fel, Konkle & Alvarez, *Visual Anagrams Reveal Hidden Differences in Holistic Shape Processing Across Vision Models*, NeurIPS 2025
* **Effective Receptive Field (ERF)** : Luo et al., *Understanding the Effective Receptive Field in Deep CNNs*, NeurIPS 2016
* **ConvNeXt** : Liu et al., *A ConvNet for the 2020s*, CVPR 2022 — [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
* **RepLKNet** : Ding et al., *Scaling Up Your Kernels to 31×31*, CVPR 2022 — [GitHub](https://github.com/DingXiaoH/RepLKNet-pytorch)
* **UniRepLKNet** : Ding et al., *UniRepLKNet*, CVPR 2024 — [GitHub](https://github.com/AILab-CVC/UniRepLKNet)
* **PeLK** : Chen et al., *PeLK: Parameter-efficient Large Kernel ConvNets with Peripheral Convolution*, CVPR 2024
* **Plan détaillé du projet** : [doc/plan.md](doc/plan.md)



