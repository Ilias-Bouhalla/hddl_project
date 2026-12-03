# Do CNNs Rely on Texture Rather Than Shape?

## Question

**Quel est l'impact du champ réceptif sur le biais de texture des CNN ?**

On se place dans le cadre de [REFINED-BIAS](https://arxiv.org/pdf/2603.10834).

On remplace le [cue-conflict](https://arxiv.org/pdf/1811.12231) par un jeu de données séparé.

L'idée sous-jacente : il existe une corrélation entre la taille du champ réceptif (RF) et le biais de texture des CNN.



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

### I. Sur des CNN entraînés sur ImageNet-1k, la taille du RF effectif est corrélée positivement à `Shape-Sens` et négativement à `Texture-Sens`, y compris pour les CNN modernes

Définir les CNN modernes, réutiliser le cadre expérimental de `REFINED-BIAS` et constater la corrélation entre le RF et le biais de texture.

#### 1. Évaluation forme / texture (MRR)

Avec `src/evaluation_pipeline.py`, chaque modèle est évalué en `224×224` (avec sa propre normalisation encapsulée dans `NormalizedModel`) sur les 3 000 images `shape` et les 3 000 images `texture` de `REFINED-BIAS`. Plutôt que le top-1, on relève le rang du vrai label parmi les 1 000 classes ImageNet-1k (`results/ranks.csv`) et on calcule la moyenne de $1/\text{rang}$ (MRR). Sur `ResNet-50`, on retrouve exactement les scores du papier (`0.5630` en forme, `0.5684` en texture).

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

* **Sur les 14 CNN à recette `tv1` homogène** :
  * La profondeur seule ($\rho = +0.209$, $p = 0.47$) et le nombre de paramètres seul ($\rho = +0.253$, $p = 0.38$) ne sont **pas** significativement corrélés à `Shape-Sens`.
  * En **corrélation partielle de Spearman** (après retrait statistique de la profondeur et des paramètres) :
    * `RF théorique` : **Shape $\rho = +0.947$** ($p = 2.9\times 10^{-6}$), **Texture $\rho = -0.901$** ($p = 6.3\times 10^{-5}$).
    * `ERF r50` : **Shape $\rho = +0.907$** ($p = 4.7\times 10^{-5}$), **Texture $\rho = -0.868$** ($p = 2.5\times 10^{-4}$).
    * `ERF r90` : **Shape $\rho = +0.853$** ($p = 4.1\times 10^{-4}$), **Texture $\rho = -0.828$** ($p = 8.8\times 10^{-4}$).
    * À l'inverse, `profondeur | ERF, params` n'est pas significative ($\rho = +0.475$, $p = 0.12$).
* **À paramètres équivalents** :
  * *~12–28 M* : `bagnet9` (15.7 M, `r90=3.7`) `Shape=0.052` vs `resnet50` (25.6 M, `r90=98.8`) `Shape=0.563` vs `inception_v3` (27.2 M, `r90=97.6`) `Shape=0.676`.
  * *~60 M* : `alexnet` (61.1 M, `r90=64.0`) `Shape=0.362` vs `resnet152` (60.2 M, `r90=101.3`) `Shape=0.638`.
  * *~133–144 M (VGG)* : `vgg11_bn` (`r90=50.2`) `Shape=0.452` → `vgg19_bn` (`r90=73.2`) `Shape=0.613`.
* **Grands noyaux (`RepLKNet-31B`, `UniRepLKNet-T`)** : ils atteignent les plus hauts `Shape-Sens` (`0.844` et `0.878`), mais leur recette d'entraînement moderne diffère de `tv1` (des points de contrôle `tv2`/`a2` seront ajoutés pour isoler proprement l'effet des grands noyaux).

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


### II


WIP

### III

WIP

#### IV
WIP


## Glossaire

* **`cue-conflict`** : protocole de Geirhos et al. (2019) qui superpose la texture d'une classe sur la forme d'une autre (via transfert de style) pour mesurer si un modèle prédit plutôt selon la forme ou la texture.
* **`REFINED-BIAS`** : benchmark de Kim et al. (2026) qui remplace le `cue-conflict` par deux jeux d'images séparés (contours seuls pour la forme, mosaïques de patchs mélangés pour la texture) évalués par rang moyen (MRR) sur les 1 000 classes.
* **`Shape-Sens`** : sensibilité à la forme mesurée par `REFINED-BIAS` sur des images réduites aux contours de l'objet.
* **`Texture-Sens`** : sensibilité à la texture mesurée par `REFINED-BIAS` sur des mosaïques de patchs où la structure globale est détruite.
* **`Receptive Field`** : région spatiale d'une image source qui influence l'activation d'un neurone. Le RF théorique est calculé comme suit : $r_l = r_{l-1}+(k_l -1)\cdot \prod^{l-1}_{i=1}s_i$ où $r_l$ est la taille du RF au niveau $l$, $k_l$ est la taille du *kernel* au niveau $l$, et $s_i$ est le *stride* au niveau $i$.
* **`tv1` (recette torchvision V1)** : recette d'entraînement historique de `torchvision` (`IMAGENET1K_V1`) : 90 époques en SGD avec uniquement `RandomResizedCrop` et flip horizontal (sans MixUp, CutMix, RandAugment ni Label Smoothing). À opposer à `tv2` (`IMAGENET1K_V2`) ou aux recettes modernes utilisées pour `RepLKNet` / `UniRepLKNet`.
* **`Test de corrélation de Pearson ($r$)`** : mesure la force d'une relation **linéaire** entre deux variables $X$ et $Y$, comprise entre $-1$ (anticorrélation parfaite) et $+1$ (corrélation parfaite), $0$ signifiant aucune relation linéaire : $r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$. La $p$-value associée indique la probabilité d'observer un tel $r$ par hasard (significatif si $p < 0.05$). Lorsque la relation est monotone mais non linéaire (comme avec le RF qui varie sur plusieurs ordres de grandeur), on applique **Pearson sur les rangs**, ce qui correspond à la **corrélation de Spearman ($\rho$)** ; en corrélation **partielle**, on retire d'abord par régression linéaire l'effet des variables confondantes (ex. profondeur, paramètres) avant de calculer Pearson sur les résidus.


## Sources

* **REFINED-BIAS** : Kim et al., *On the Reliability of Cue Conflict and Beyond*, 2026 — [arXiv:2603.10834](https://arxiv.org/abs/2603.10834) · [GitHub](https://github.com/PumjunKim/REFINED-BIAS)
* **Cue-conflict** : Geirhos et al., *ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness*, ICLR 2019 — [arXiv:1811.12231](https://arxiv.org/abs/1811.12231)
* **Effective Receptive Field (ERF)** : Luo et al., *Understanding the Effective Receptive Field in Deep CNNs*, NeurIPS 2016
* **ConvNeXt** : Liu et al., *A ConvNet for the 2020s*, CVPR 2022 — [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
* **RepLKNet** : Ding et al., *Scaling Up Your Kernels to 31×31*, CVPR 2022 — [GitHub](https://github.com/DingXiaoH/RepLKNet-pytorch)
* **UniRepLKNet** : Ding et al., *UniRepLKNet*, CVPR 2024 — [GitHub](https://github.com/AILab-CVC/UniRepLKNet)
* **Plan détaillé du projet** : [doc/plan.md](doc/plan.md)



