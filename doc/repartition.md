# Issues du projet

**Équipe** : P1, P2, P3. Chacun a une journée (9 h 00 – 17 h 30), et tout le travail se fait en inférence.

**Organisation de la journée** :

| Horaire | Quoi |
|---|---|
| 9 h 00 – 9 h 45 | Lancement commun (#0) |
| 9 h 45 – 15 h 00 | Trois volets en parallèle |
| 15 h 00 – 17 h 30 | Intégration, revue croisée, rédaction (#10 à #12) |

**Règle de parallélisme** : les trois volets ne communiquent que par des **fichiers CSV dont le format est fixé au #0**. Personne n'attend le code d'un autre pour avancer : P3 travaille sur des données factices, et P1 utilise une version minimale du registre de modèles.

**Règles de compréhension du code** (obligatoires) :
- Tout code produit avec une IA est relu ligne par ligne par son auteur avant le commit. Si une ligne n'est pas comprise, on demande à l'IA de l'expliquer, ou de la réécrire plus simplement.
- Chaque fichier reste court (environ 150 lignes au maximum) et sans généralisation inutile.
- Chaque pull request est relue par une autre personne, selon une rotation fixe : **P1 relit P2, P2 relit P3, P3 relit P1**. Le relecteur doit pouvoir répondre aux questions « À comprendre » de l'issue.
- Lors de la revue croisée (#11), chacun explique à voix haute le code d'un autre.

**GPU** : il n'y a qu'un seul GPU. Les évaluations prennent quelques minutes par modèle et l'ERF tourne aussi sur CPU. P1 est prioritaire sur le GPU le matin, P2 l'après-midi.

---

## #0 — Lancement : environnement et contrats de fichiers
**Assigné** : tous · **Durée** : 45 min · **Bloque** : toutes les autres issues

**Tâches**
- [ ] Créer le dépôt avec la structure du README (§7).
- [ ] Copier le dépôt officiel dans `third_party/refined-bias/` :
  ```
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/PumjunKim/refined-bias
  ```
  Il fait environ 630 Mo et contient les images.
- [ ] Écrire `requirements.txt` avec des versions figées (torch, torchvision, timm, pandas, scipy, matplotlib). Chacun installe l'environnement et vérifie `import timm`.
- [ ] Figer les **trois contrats CSV** ci-dessous dans `results/SCHEMA.md`.
- [ ] Figer la **liste des modèles** (README §4) et leurs noms exacts. Le même nom sert de clé partout.

**Contrats**

`results/ranks.csv` (produit par P1), une ligne par image et par modèle :

| Colonne | Contenu |
|---|---|
| `model` | nom de la liste §4 |
| `cue` | `shape` ou `texture` |
| `cls` | `clock`, `zebra`… |
| `grid` | `4`, `8`, `16`, `32` (vide pour la forme) |
| `file` | nom du fichier image |
| `rank` | entier de 1 à 1000 : rang du vrai label |

`results/erf.csv` (produit par P2), une ligne par modèle :

| Colonne | Contenu |
|---|---|
| `model` | nom de la liste §4 |
| `erf_r50_px` | rayon contenant 50 % de la masse du gradient |
| `erf_r90_px` | rayon contenant 90 % de la masse du gradient |
| `n_images` | nombre d'images utilisées |

`results/meta.csv` (produit par P3), une ligne par modèle :

| Colonne | Contenu |
|---|---|
| `model` | nom de la liste §4 |
| `family` | famille d'architecture |
| `recipe` | `tv1`, `tv2`, `a1`, `a2`, `fb`, `ra`, `official`… |
| `max_kernel` | taille du plus grand noyau |
| `depthwise` | 0 ou 1 |
| `params_M` | nombre de paramètres en millions |
| `top1` | précision top-1 publiée |
| `top1_source` | d'où vient ce chiffre |

**Terminé quand** : les trois personnes ont l'environnement qui marche et `SCHEMA.md` est commité.

---

## Volet A : évaluation (P1)

### #1 — Reproduire la référence ResNet-50 (critère d'arrêt)
**Assigné** : P1 · **Durée** : 1 h 30 · **Dépend de** : #0 · **Relecteur** : P3

**Tâches**
- [ ] Lancer le script officiel sur ResNet-50 torchvision (poids V1, top-1 76,13) pour `refined_bias_shape` et `refined_bias_texture`.
  - Le script officiel évalue toute une liste de modèles : réduire `get_model_list` à `resnet50` dans une copie, **sans modifier** `third_party/`.
- [ ] Vérifier qu'on obtient **Shape-Sens ≈ 0,5630 et Texture-Sens ≈ 0,5684**, à ±0,01 près.
- [ ] Si l'écart est plus grand : vérifier la version des poids (V1 contre V2), le redimensionnement, la normalisation. **Prévenir l'équipe tout de suite** : sans ces chiffres, le reste du projet n'a pas de valeur.

**À comprendre** (questions auxquelles P1 et son relecteur doivent savoir répondre)
- La transformation est `Resize(256)` → `CenterCrop(224)` → `ToTensor()`, **sans normalisation**. Où se fait la normalisation ? (Réponse : dans `NormalizedModel` de `models/model_zoo.py`.)
- Comment le rang est-il calculé ? (`ImageNetProbabilitiesTo1000ClassesMapping` trie les 1000 WNID par probabilité décroissante. `mrr_acc` prend la **première position** où apparaît le label.)
- Pourquoi « clock » correspond-il à 3 WNID, et « elephant » ou « camera » à 2 ? (Voir `set_class_mappings` : le rang retenu est celui du WNID le mieux classé.)
- Pourquoi MRR plutôt que top-1 ? (Une prédiction en 2e place vaut 0,5 au lieu de 0.)

**Terminé quand** : les deux chiffres sont reproduits et notés dans `results/baseline_check.md`.

### #2 — Script d'évaluation `src/eval_rb.py` → `ranks.csv`
**Assigné** : P1 · **Durée** : 2 h · **Dépend de** : #0, une version minimale de #3 (qui ne contient que `resnet50.tv_in1k`) · **Relecteur** : P3

**Tâches**
- [ ] Écrire un script court qui :
  - réutilise **la même transformation** et **le même mapping de classes** que le code officiel (importés depuis `third_party/`, pas recopiés) ;
  - charge un modèle via `get_model(nom)` ;
  - écrit **une ligne par image** dans `ranks.csv`. La colonne `grid` se lit dans le nom de fichier, par exemple `16x16_brain_coral_180.png` → 16.
- [ ] **Test de non-régression** : `mean(1/rank)` sur `resnet50.tv_in1k` doit donner exactement les chiffres du #1 (4 décimales).
- [ ] Lancer le script sur tous les modèles timm du registre, puis sur RepLKNet et UniRepLKNet dès que P2 les ajoute (#4).

**À comprendre**
- Pourquoi enregistrer le rang de chaque image plutôt que le MRR moyen ? (Pour que P3 puisse faire le bootstrap et l'analyse par grille sans relancer l'inférence.)
- Que se passe-t-il si un modèle attend une autre résolution ? (On force 224 pour tous : c'est un choix de comparabilité, à mentionner dans le rapport.)

**Terminé quand** : `ranks.csv` contient environ 6 000 lignes par modèle pour tous les modèles disponibles, et le test de non-régression passe.

### #3 — Registre de modèles, version timm (`src/models.py`)
**Assigné** : P2 (à faire **en premier**, pour débloquer P1) · **Durée** : 30 min · **Dépend de** : #0 · **Relecteur** : P1

**Tâches**
- [ ] Écrire `get_model(nom) -> nn.Module` en mode `eval()`, qui prend des images dans [0, 1] en 224 px. Pour timm : `timm.create_model(nom, pretrained=True)` enveloppé dans une normalisation qui utilise `model.pretrained_cfg["mean"]` et `["std"]`, sur le modèle de `NormalizedModel`.
- [ ] Ajouter les BagNets via `third_party/.../models/bagnets/pytorchnet.py`.
- [ ] Pousser une première version qui ne contient que `resnet50.tv_in1k` **dès qu'elle marche**, pour que P1 puisse avancer.

**À comprendre**
- Pourquoi chaque modèle doit-il garder sa propre moyenne et son propre écart-type ? (Certains checkpoints utilisent une normalisation de type CLIP ou ViT, différente de celle d'ImageNet.)

---

## Volet B : champ réceptif et modèles hors timm (P2)

### #4 — Intégrer RepLKNet-31B et UniRepLKNet-T dans le registre
**Assigné** : P2 · **Durée** : 2 h au maximum (1 h par modèle, **abandon au-delà**) · **Dépend de** : #3 · **Relecteur** : P1

**Tâches**
- [ ] Pour chaque modèle :
  - copier **le seul fichier de définition** du dépôt officiel dans `src/third_party_models/` ;
  - télécharger le checkpoint **IN-1K à 224 px** (RepLKNet-31B : 83,5 % ; UniRepLKNet-T : 83,2 %) ;
  - l'ajouter à `get_model`.
- [ ] Vérification rapide : sur environ 100 images texture de grille 4×4, le top-5 doit contenir le vrai label à un taux comparable à celui de `convnext_tiny.fb_in1k`. Si c'est proche du hasard, le checkpoint est mal chargé : vérifier les clés manquantes, `strict=True`, la normalisation.
- [ ] Prévenir P1 pour qu'il lance l'évaluation de ces modèles.

**À comprendre**
- RepLKNet utilise la *reparamétrisation structurelle* : à l'entraînement, chaque grand noyau a un petit noyau en parallèle, que l'on fusionne ensuite. Quelle forme du modèle charge-t-on, et cela change-t-il les prédictions ? (Non, si la fusion est correcte.)
- Pourquoi ne prend-on que les checkpoints IN-1K ? (Pour que tous les modèles aient vu les mêmes données d'entraînement : voir README §4.)

### #5 — RF effectif `src/erf.py` → `erf.csv`
**Assigné** : P2 · **Durée** : 2 h 30 · **Dépend de** : #3 · **Relecteur** : P1

**Méthode** (Luo et al., NeurIPS 2016)
1. Pour un modèle, prendre la dernière carte de caractéristiques spatiale **avant** le pooling global. Avec timm, c'est `model.forward_features(x)`, de forme `[B, C, H, W]`.
2. Prendre la position centrale `(H//2, W//2)`, sommer sur les canaux, puis faire un `backward()` jusqu'à l'image d'entrée.
3. Prendre `|gradient|`, le sommer sur les 3 canaux couleur, et le moyenner sur **N = 100 images fixes**. Ce sont les mêmes pour tous les modèles : 50 forme et 50 texture tirées avec une graine, liste commitée.
4. Calculer `r50` et `r90` : les rayons (en px) du plus petit carré centré qui contient 50 % et 90 % de la masse du gradient.

**Tâches**
- [ ] Implémenter les étapes ci-dessus, avec une fonction de visualisation (carte de chaleur de l'ERF) pour 3 modèles.
- [ ] **Vérifications de cohérence** :
  - pour les BagNets, il faut ERF(9) < ERF(17) < ERF(33), et `r90` du même ordre que 9, 17 et 33 px (leur RF théorique) ;
  - un ResNet-152 doit avoir un ERF plus grand qu'un ResNet-18.
- [ ] Lancer le calcul sur tous les modèles. Le CPU suffit si le GPU est pris : environ 100 rétropropagations par modèle.

**À comprendre**
- Pourquoi l'ERF est-il plus petit que le RF théorique ? (Luo et al. : l'influence des pixels décroît à peu près comme une gaussienne autour du centre.)
- Pourquoi les mêmes 100 images pour tous les modèles ? (L'ERF dépend de l'entrée : on fixe l'entrée pour comparer les architectures.)
- Que vaut l'ERF pour les transformers ? (Non défini avec cette méthode : on les exclut, comme le papier.)

**Terminé quand** : `erf.csv` est complet et les vérifications de cohérence passent.

---

## Volet C : métadonnées et analyse (P3)

### #6 — Métadonnées `results/meta.csv`
**Assigné** : P3 · **Durée** : 1 h · **Dépend de** : #0 · **Relecteur** : P2

**Tâches**
- [ ] Pour chaque modèle, remplir famille, recette, taille de noyau maximale, depthwise, nombre de paramètres (`sum(p.numel())`) et top-1 publié, **avec la source** :
  - pour timm : le fichier `results-imagenet.csv` du dépôt timm, ou la page Hugging Face du modèle ;
  - pour les dépôts officiels : leur README.
- [ ] Vérifier sur la documentation timm si les recettes `a2` (ResNet-50) et `a2h` (ConvNeXt « hnf ») sont bien comparables, et noter les différences.

**À comprendre**
- Pourquoi le top-1 sert-il de covariable ? (Les modèles plus précis pourraient avoir des sensibilités plus élevées sans que le RF y soit pour quelque chose.)

### #7 — Notebook d'analyse sur données factices
**Assigné** : P3 · **Durée** : 3 h · **Dépend de** : #0 · **Relecteur** : P2

**Tâches**
- [ ] Écrire un petit générateur de `ranks.csv` et `erf.csv` **factices** qui respectent les contrats, pour développer sans attendre P1 et P2.
- [ ] Coder les fonctions :
  - `sens(df)` : Shape-Sens et Texture-Sens = moyenne de `1/rank`, puis préférence = Shape-Sens / (Shape-Sens + Texture-Sens) ;
  - `sens_by_grid(df)` : Texture-Sens par taille de grille (H3) ;
  - `bootstrap_ci(df, level="image" | "class", B=1000)` : intervalle de confiance à 95 %, en rééchantillonnant les images dans chaque classe, ou les classes elles-mêmes ;
  - `spearman(x, y)` et `partial_spearman(df, x, y, ["top1"])`. Pour la corrélation partielle : on passe tout en rangs, on calcule les résidus de la régression linéaire sur z, puis Pearson sur les résidus ;
  - les comparaisons par paires (série BagNet, famille V2, paire A2, ConvNeXt contre `resnet50.a1_in1k`) avec leurs intervalles de confiance.
- [ ] Produire 3 figures :
  1. ERF contre Shape-Sens et contre Texture-Sens, points étiquetés par famille ;
  2. Texture-Sens en fonction de la taille de grille, une courbe par modèle ;
  3. barres Shape-Sens / Texture-Sens avec intervalles de confiance.
- [ ] **Écrire dans le notebook, avant d'avoir les vraies données**, la règle de décision de chaque hypothèse. Par exemple, H3 est rejetée si la corrélation ERF ↔ Texture-Sens n'est significative que pour les grilles 32×32.

**À comprendre**
- Pourquoi deux niveaux de bootstrap ? (Le niveau images mesure le bruit de l'échantillon. Le niveau classes mesure la dépendance à seulement 10 classes : c'est le plus honnête vu la faille n° 5.)
- Pourquoi Spearman plutôt que Pearson ? (Environ 19 points, des relations pas forcément linéaires, et des valeurs extrêmes comme les BagNets.)

**Terminé quand** : le notebook s'exécute de bout en bout sur les données factices.

---

## Bonus (à prendre par qui a fini, dans cet ordre)

### #8 — Comparaison avec le cue-conflict (H4)
**Durée** : 2 h. Faire passer les mêmes modèles sur le cue-conflict avec la toolbox `model-vs-human` (Geirhos et al. 2021), calculer leur shape bias, puis le τ de Kendall avec la préférence REFINED-BIAS.

### #9 — Modèles supplémentaires
**Durée** : 1 h chacun. InternImage-T (attention : opérateur DCNv3 à compiler), `convnextv2_tiny.fcmae_ft_in1k` (à traiter à part, car pré-entraîné en auto-supervisé), DeiT-S et Swin-T (hors analyse ERF).

---

## Fin de journée : tous

### #10 — Intégration
**Durée** : 45 min (15 h 00 – 15 h 45)
- [ ] Fusionner les branches et lancer le notebook sur les vrais CSV.
- [ ] Vérifier que la ligne `resnet50.tv_in1k` du notebook redonne 0,563 / 0,568.
- [ ] Lister les modèles manquants ou abandonnés, avec la raison.

### #11 — Revue croisée de compréhension
**Durée** : 45 min (15 h 45 – 16 h 30)
- [ ] P1 explique `erf.py`, P2 explique le notebook, P3 explique `eval_rb.py`. Chacun répond aux questions « À comprendre » du volet qu'il présente.
- [ ] Noter tout point mal compris, et le corriger ou le documenter.

### #12 — Rédaction des résultats
**Durée** : 1 h (16 h 30 – 17 h 30)
- [ ] Pour chaque hypothèse : le résultat, l'intervalle de confiance et la règle de décision appliquée, puis « confirmée », « rejetée » ou « non concluant ».
- [ ] Une réponse nuancée à la question du projet, en rappelant les limites (README §5).
- [ ] Mettre à jour le README avec les résultats et les figures.
