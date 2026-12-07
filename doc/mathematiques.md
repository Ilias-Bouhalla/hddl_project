# Fondements Mathématiques & Statistiques du Projet

Ce document regroupe les définitions mathématiques et statistiques utilisées dans le projet (`REFINED-BIAS`, calcul du champ réceptif effectif, corrélations partielles et tests non paramétriques), avec leur lien direct avec le code.

---

## 1. Métriques d'évaluation (`REFINED-BIAS`)

### 1.1 Mean Reciprocal Rank (MRR) : `Shape-Sens` et `Texture-Sens`

Soit un modèle évalué sur un ensemble de $N$ images ($N = 3\,000$ pour la forme, $N = 3\,000$ pour la texture). Pour chaque image $i$, le modèle produit un vecteur de probabilités sur les $K = 1\,000$ classes d'ImageNet-1K. En triant ces classes par probabilité décroissante, on note $r_i \in \{1, \dots, 1000\}$ le **rang du vrai label** :

$$\text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{r_i} \in \left[\frac{1}{1000},\, 1\right]$$

* **Cas multi-WNID** : lorsqu'une classe conceptuelle $c$ correspond à plusieurs synsets WordNet $\mathcal{W}(c)$ (ex. `clock` regroupe 3 WNID), on retient le meilleur rang :
  $$r_i = \min_{w \in \mathcal{W}(c_i)} \text{rang}(w)$$
* **Intérêt par rapport au Top-1** : la précision Top-1 vaut $\frac{1}{N}\sum_{i=1}^N \mathbf{1}_{r_i = 1}$ (fonction indicatrice binaire). Une prédiction classée 2e vaut $0$ en Top-1 mais $0.5$ en MRR, ce qui rend la métrique continue et beaucoup plus discriminante sur des stimuli hors distribution (contours blancs sur fond noir).

On définit ainsi deux sensibilités indépendantes :
$$\text{Shape-Sens} = \text{MRR}_{\text{shape}}, \qquad \text{Texture-Sens} = \text{MRR}_{\text{texture}}$$

### 1.2 Préférence relative (`Shape-Pref` / `Texture-Pref`)

$$\text{Shape-Pref} = \frac{\text{Shape-Sens}}{\text{Shape-Sens} + \text{Texture-Sens}} \in [0, 1], \qquad \text{Texture-Pref} = 1 - \text{Shape-Pref}$$

* Un score de $0.5$ indique un équilibre parfait (ex. `ResNet-50 tv1` : $0.5630 / (0.5630 + 0.5684) = 0.498$).
* **Point de vigilance** : deux modèles peuvent avoir la même préférence relative ($0.5$) avec des niveaux absolus très différents (ex. $0.20 / 0.20$ vs $0.80 / 0.80$). Il faut donc toujours rapporter `Shape-Sens` et `Texture-Sens` séparément.

---

## 2. Champ Réceptif : Théorique (TRF) vs Effectif (ERF)

### 2.1 Champ Réceptif Théorique (TRF)

Pour une pile de couches convolutionnelles (ou de pooling) indexées par $l = 1, \dots, L$, de taille de noyau $k_l$, de pas (*stride*) $s_l$ et de dilatation $d_l$ :

$$k_l^{\text{eff}} = 1 + d_l (k_l - 1)$$

$$r_l = r_{l-1} + \left(k_l^{\text{eff}} - 1\right) \cdot j_{l-1}, \qquad j_l = \prod_{i=1}^{l} s_i$$

avec $r_0 = 1$ et $j_0 = 1$.

* **Limite du TRF** : il est purement géométrique (indépendant des poids appris) et suppose que tous les pixels de la fenêtre ont la même influence. Dès qu'il dépasse la taille de l'image ($224\text{ px}$), il sature.

### 2.2 Champ Réceptif Effectif (ERF — Luo et al., 2016)

Luo et al. montrent que la contribution réelle des pixels décroît approximativement comme une **gaussienne centrée** autour du centre du champ réceptif.

Soit $Y^{(n)} = f(X^{(n)}) \in \mathbb{R}^{C \times H \times W}$ la dernière carte de caractéristiques spatiales avant le pooling global pour l'image d'entrée $X^{(n)} \in \mathbb{R}^{3 \times H_0 \times W_0}$, et $(h_c, w_c) = (\lfloor H/2 \rfloor, \lfloor W/2 \rfloor)$ son neurone spatial central. On définit la carte d'influence moyenne sur $N = 100$ images fixes (`src/erf.py`) :

$$E(u, v) = \frac{1}{N} \sum_{n=1}^{N} \sum_{c \in \{R, G, B\}} \left| \frac{\partial}{\partial X_c^{(n)}(u, v)} \left( \sum_{k=1}^{C} Y_k^{(n)}(h_c, w_c) \right) \right|$$

En pratique, on fixe un gradient d'impulsion unité en $(h_c, w_c)$ (et nul ailleurs) puis on applique une passe `backward()` jusqu'à l'entrée.

### 2.3 Rayons scalaires $r_{50}$ et $r_{90}$

Pour résumer la carte 2D $E(u, v)$ en un scalaire comparable entre architectures, on normalise la masse totale $M = \sum_{u, v} E(u, v)$ et on calcule, pour un rayon $R \ge 0$ autour du centre $(u_c, v_c)$ de l'image, la fraction de masse contenue dans le carré centré $\mathcal{C}(R) = \{(u, v) : \max(|u - u_c|, |v - v_c|) \le R\}$ :

$$F(R) = \frac{1}{M} \sum_{(u, v) \in \mathcal{C}(R)} E(u, v)$$

Les métriques `erf_r50_px` et `erf_r90_px` sont définies par :

$$r_{50} = \inf \{ R \ge 0 : F(R) \ge 0.50 \}, \qquad r_{90} = \inf \{ R \ge 0 : F(R) \ge 0.90 \}$$

* **Remarque sur la saturation** : sur une image $224 \times 224$, le rayon maximal vaut $112\text{ px}$. Les grands CNN atteignent $r_{90} \approx 95\text{–}103\text{ px}$ (proche de la saturation du cadre), ce qui explique pourquoi $r_{50}$ discrimine parfois mieux les modèles profonds que $r_{90}$.

---

## 3. Corrélations & Contrôle des Facteurs Confondants

### 3.1 Corrélation linéaire de Pearson ($r$)

Pour deux variables quantitatives $X = (x_1, \dots, x_n)$ et $Y = (y_1, \dots, y_n)$ de moyennes $\bar{x}$ et $\bar{y}$ :

$$r(X, Y) = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \, \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \in [-1, 1]$$

* **Interprétation géométrique** : c'est le cosinus de l'angle entre les vecteurs centrés $X - \bar{x}\mathbf{1}$ et $Y - \bar{y}\mathbf{1}$.
* **Limites** : mesure uniquement une relation **linéaire** et est très sensible aux valeurs extrêmes (ex. `BagNet-9` avec un RF de $9\text{ px}$ face à `ResNet-152` à $1451\text{ px}$).

### 3.2 Corrélation de rangs de Spearman ($\rho$)

On remplace chaque observation par son **rang** (rang moyen en cas d'ex-æquo) : $\tilde{x}_i = \text{rang}(x_i)$ et $\tilde{y}_i = \text{rang}(y_i)$. La corrélation de Spearman est simplement la corrélation de Pearson calculée sur les rangs :

$$\rho(X, Y) = r(\tilde{X}, \tilde{Y})$$

*(En l'absence d'ex-æquo, cela se simplifie en $\rho = 1 - \frac{6 \sum_{i=1}^{n} (\tilde{x}_i - \tilde{y}_i)^2}{n(n^2 - 1)}$.)*

* **Pourquoi Spearman dans ce projet ?**
  1. Elle capture toute relation **monotone** (même non linéaire, comme `Shape-Sens` en fonction du RF qui varie sur plusieurs ordres de grandeur).
  2. Elle est **invariante par transformation monotone croissante** (ex. $\log(\text{RF})$ donne exactement le même $\rho$ que $\text{RF}$).
  3. Elle est robuste aux points extrêmes et adaptée aux petits échantillons ($n = 16$ ou $n = 21$ modèles).

### 3.3 Corrélation partielle de Spearman ($\rho_{XY \cdot Z}$)

**Problème** : une corrélation brute entre $X$ (`ERF`) et $Y$ (`Shape-Sens`) peut être induite par un ensemble de **variables confondantes** $Z = (Z_1, \dots, Z_k)$ (ex. profondeur, nombre de paramètres, recette d'entraînement).

**Méthode implémentée dans `src/analysis.py` (`partial_spearman`, utilisée aussi par `src/testHypothese/rf_vs_depth_params.py`)** :

1. **Passage en rangs** : on calcule $\tilde{x} = \text{rang}(X)$, $\tilde{y} = \text{rang}(Y)$, et la matrice de design $\tilde{\mathbf{Z}} = [\mathbf{1}, \text{rang}(Z_1), \dots, \text{rang}(Z_k)] \in \mathbb{R}^{n \times (k+1)}$.
2. **Projection orthogonale (retrait de l'effet de $Z$)** : on ajuste deux régressions linéaires par moindres carrés ordinaires :
   $$\hat{\beta}_x = \arg\min_{\beta} \|\tilde{x} - \tilde{\mathbf{Z}}\beta\|_2^2, \qquad \hat{\beta}_y = \arg\min_{\beta} \|\tilde{y} - \tilde{\mathbf{Z}}\beta\|_2^2$$
   puis on récupère les **résidus** (la part de $\tilde{x}$ et de $\tilde{y}$ non expliquée par $Z$) :
   $$e_x = \tilde{x} - \tilde{\mathbf{Z}}\hat{\beta}_x, \qquad e_y = \tilde{y} - \tilde{\mathbf{Z}}\hat{\beta}_y$$
3. **Corrélation sur les résidus** :
   $$\rho_{XY \cdot Z} = r(e_x, e_y)$$
4. **Test de significativité** (sous l'hypothèse nulle $H_0 : \rho_{XY \cdot Z} = 0$) :
   $$t = \rho_{XY \cdot Z} \sqrt{\frac{\nu}{1 - \rho_{XY \cdot Z}^2}} \sim \mathcal{T}(\nu), \qquad \nu = n - 2 - k$$
   où $\nu$ est le nombre de degrés de liberté (on perd $2$ degrés pour la corrélation et $k$ pour les $k$ covariables contrôlées). La $p$-value bilatérale vaut :
   $$p = 2 \cdot \mathbb{P}\left(T_\nu \ge |t|\right)$$

* **Lecture sur nos résultats** : sur les 16 CNN `tv1`, en contrôlant la profondeur et les paramètres ($k = 2$, $\nu = 12$), on obtient $\rho_{\text{ERF}_{r50}, \text{Shape} \cdot (\text{depth}, \text{params})} = +0.864$ ($p = 6.9 \times 10^{-5}$), tandis que $\rho_{\text{depth}, \text{Shape} \cdot (\text{ERF}, \text{params})} = +0.466$ ($p = 0.093$, non significatif).

---

## 4. Autres Tests Non Paramétriques Utilisés ou Prévus

### 4.1 Test $U$ de Mann-Whitney (comparaison de deux groupes)

Utilisé dans `test_h3_recipe_and_rf_vs_erf` pour comparer `Shape-Sens` entre les modèles `tv1` ($n_1 = 16$) et `modern` ($n_2 = 5$) sans supposer la normalité des distributions.

Si on regroupe et classe ensemble les $n_1 + n_2$ observations, et que $R_1$ est la somme des rangs du groupe 1 :

$$U_1 = R_1 - \frac{n_1 (n_1 + 1)}{2}, \qquad U_2 = n_1 n_2 - U_1, \qquad U = \min(U_1, U_2)$$

$U$ compte le nombre de paires $(a, b) \in G_1 \times G_2$ où $a$ dépasse $b$. Sous $H_0$ (mêmes distributions), $\mathbb{E}[U] = \frac{n_1 n_2}{2}$.

### 4.2 Corrélation de rangs $\tau$ de Kendall (comparaison de classements)

Prévu pour comparer le classement des modèles entre **`cue-conflict`** et **`REFINED-BIAS`**. Pour toutes les $\binom{n}{2} = \frac{n(n-1)}{2}$ paires de modèles $(i, j)$ avec $i < j$ :

* Une paire est **concordante** ($C$) si $(x_i - x_j)(y_i - y_j) > 0$ (les deux benchmarks classent les deux modèles dans le même ordre).
* Une paire est **discordante** ($D$) si $(x_i - x_j)(y_i - y_j) < 0$.

$$\tau = \frac{C - D}{\binom{n}{2}} \in [-1, 1]$$

Un $\tau$ faible indique que les deux benchmarks produisent des classements largement incompatibles.

### 4.3 Intervalles de confiance par Bootstrap

Pour estimer l'incertitude autour d'un score MRR sans hypothèse paramétrique, on tire $B = 1\,000$ échantillons avec remise, on recalcule la statistique $\hat{\theta}^{*(b)}$ sur chaque tirage, puis on prend les quantiles empiriques à $2.5\%$ et $97.5\%$ pour l'intervalle de confiance à $95\%$ :

$$\text{IC}_{95\%} = \left[\, Q_{0.025}\!\left(\{\hat{\theta}^{*(b)}\}_{b=1}^{B}\right),\; Q_{0.975}\!\left(\{\hat{\theta}^{*(b)}\}_{b=1}^{B}\right) \,\right]$$

* **Bootstrap par image** : mesure la variance liée au tirage des images dans les 10 classes.
* **Bootstrap par classe** : rééchantillonne les **10 classes** elles-mêmes ; plus conservateur et plus honnête face au faible nombre de classes du benchmark.

---

## 5. Rappel Critique : Corrélation partielle vs Causalité

Une corrélation partielle élevée ($\rho_{XY \cdot Z} = +0.81$, $p < 10^{-4}$) élimine les **confondants mesurés** ($Z$ : profondeur, paramètres, recette), mais ne protège pas contre des **confondants non mesurés** (ex. `LayerNorm` vs `BatchNorm`, `GELU` vs `ReLU`, précision Top-1).

C'est précisément pour passer d'une relation **observationnelle** à une preuve **causale** (intervention $do(k)$ ou $do(d)$) que le protocole `MicroConvNeXt` sur `ImageNet-100-RB` (partie IV du README) fige tous les autres paramètres et ne fait varier que la convolution spatiale.
