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
* **`Receptive Field`** : région spatial d'une image source qui influence l'activation d'un neurone. Le RF théorique est calculé comme suit : $r_l = r_{l-1}+(k_l -1)\cdot \prod^{l-1}_{i=1}s_i$ où $r_l$ est la taille du RF au niveau $l$, $k_l$ est la taille du *kernel* au niveau $l$, et $s_i$ est le *stride* au niveau $i$.


## Sources

* **REFINED-BIAS** : Kim et al., *On the Reliability of Cue Conflict and Beyond*, 2026 — [arXiv:2603.10834](https://arxiv.org/abs/2603.10834) · [GitHub](https://github.com/PumjunKim/REFINED-BIAS)
* **Cue-conflict** : Geirhos et al., *ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness*, ICLR 2019 — [arXiv:1811.12231](https://arxiv.org/abs/1811.12231)
* **Effective Receptive Field (ERF)** : Luo et al., *Understanding the Effective Receptive Field in Deep CNNs*, NeurIPS 2016
* **ConvNeXt** : Liu et al., *A ConvNet for the 2020s*, CVPR 2022 — [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
* **RepLKNet** : Ding et al., *Scaling Up Your Kernels to 31×31*, CVPR 2022 — [GitHub](https://github.com/DingXiaoH/RepLKNet-pytorch)
* **UniRepLKNet** : Ding et al., *UniRepLKNet*, CVPR 2024 — [GitHub](https://github.com/AILab-CVC/UniRepLKNet)
* **Plan détaillé du projet** : [doc/plan.md](doc/plan.md)



