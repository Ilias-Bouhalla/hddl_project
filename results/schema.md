
# `results/ranks.csv` (Volet A) — 1 ligne par image et par modèle
| Colonne | Contenu |
|---|---|
| `model` | nom exact du modèle |
| `cue` | `shape` ou `texture` |
| `cls` | `clock`, `zebra`… |
| `grid` | `4`, `8`, `16`, `32` (vide pour `shape`) |
| `file` | nom du fichier image |
| `rank` | entier de 1 à 1000 : rang du vrai label |


# `results/erf.csv` (Volet B) — 1 ligne par modèle
| Colonne | Contenu |
|---|---|
| `model` | nom exact du modèle |
| `erf_r50_px` | rayon (px) contenant 50 % de la masse du gradient |
| `erf_r90_px` | rayon (px) contenant 90 % de la masse du gradient |
| `n_images` | nombre d'images utilisées |


# `results/meta.csv` (Volet C) — 1 ligne par modèle
| Colonne | Contenu |
|---|---|
| `model` | nom exact du modèle |
| `family` | famille d'architecture |
| `recipe` | `tv1`, `tv2`, `a1`, `a2`, `a2h`, `fb`, `ra`, `official`… |
| `max_kernel` | taille du plus grand noyau |
| `depthwise` | `0` ou `1` |
| `params_M` | nombre de paramètres en millions |
| `top1` | précision top-1 publiée |
| `top1_source` | source exacte du chiffre |


---

## Précisions de forme (issue #7, à valider en revue croisée)

Ces précisions ne changent pas les colonnes, elles disent **comment les remplir**.
Elles évitent que deux volets interprètent la même colonne différemment.

### Les trois contrats

| Fichier | Règle |
|---|---|
| `ranks.csv` | `grid` est **vide** pour `cue = shape` (les images « forme » n'ont pas de grille). `rank` = rang du vrai label dans les 1 000 WNID triés par probabilité décroissante, **1 = mieux classé**. Quand une classe correspond à plusieurs WNID (`clock` → 3), on garde le **meilleur**. |
| `erf.csv` | les rayons sont en **pixels de l'entrée 224×224**. Contrainte : `0 < erf_r50_px ≤ erf_r90_px ≤ 224`. |
| `meta.csv` | `top1` est une **fraction dans [0, 1]** (0,7613 et non 76,13). `family` est une **lignée d'architecture** figée à #0 : c'est un bloc de bootstrap, pas une étiquette. `recipe` est une covariable distincte. |

### Deux colonnes ajoutées à `meta.csv`

| Colonne | Contenu | Pourquoi |
|---|---|---|
| `timm_name` | le nom timm exact du checkpoint (vide si absent de timm) | `model` est la clé de jointure entre les trois CSV ; `timm_name` dit **quel poids** ont été utilisés, pour pouvoir recharger exactement le même modèle. |
| `max_kernel` inclut le stem | ResNet → 7 (le 7×7 d'entrée), ConvMixer → 14 (le patch embed) | c'est une **convention**, pas une taille de noyau « de bloc » : à écrire explicitement, sinon deux personnes lisent la même colonne différemment. |

### La source de vérité des clés

`src/models_list.py` fait foi : la clé `model` de `ranks.csv`, `erf.csv` et
`meta.csv` est **la clé du registre**. Si un modèle apparaît dans un fichier
et pas dans un autre, c'est un bug, pas un détail.

### Les 100 images de l'ERF

Pour que `erf_r50_px` et `erf_r90_px` soient comparables d'un modèle à
l'autre, l'ERF doit être mesuré **sur les mêmes images pour tous les
modèles** (Luo et al. 2016 : l'ERF dépend de l'entrée). La liste de ces
images est figée dans `results/erf_images.csv`, écrite avant les mesures.

### `results/erf_images.csv`

- 100 images figees : 5 par classe, 10 classes par cue (50 forme + 50 texture).
- Graine fixe `20261201`, tirage sur la liste des fichiers triee par nom : la selection est reproductible.
- Le fichier porte une empreinte SHA-256 (16 premiers caracteres) : deux personnes qui regenerent la liste obtiennent la meme, et on verifie d un coup d oeil que tout le monde mesure l ERF sur les memes images.
- Genere par `src/make_erf_images.py`.
