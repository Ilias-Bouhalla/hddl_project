# Contrats de fichiers — REFINDED-BIAS × champ réceptif

> Transcription du contrat défini dans l'issue #1, avec les points de forme précisés.
> **Source de vérité des clés de modèles** : [`results/models.csv`](models.csv).
> Aucun autre fichier ne doit inventer un nom de modèle : `model` est la clé de jointure
> entre `ranks.csv`, `erf.csv` et `meta.csv`.

---

## 1. `results/ranks.csv` — produit par le Volet A (`src/eval_rb.py`)

Une ligne par image et par modèle. Environ 6 000 lignes par modèle.

| Colonne | Type | Contenu |
|---|---|---|
| `model` | str | clé de `models.csv` (nom timm exact, ou nom de dépôt officiel) |
| `cue` | str | `shape` ou `texture` |
| `cls` | str | un des 20 noms de classe (dossier de l'image) |
| `grid` | int | `4`, `8`, `16`, `32` — **vide** pour `cue = shape` |
| `file` | str | nom du fichier image seul |
| `rank` | int | 1 à 1000 : rang du vrai label dans les 1 000 WNID triés par probabilité décroissante |

**Forme précisée**

- `rank = 1` signifie « le vrai label est le mieux classé ». Un rang est calculé **par WNID** ;
  quand une classe correspond à plusieurs WNID (`clock` → 3, `camera`/`elephant` → 2),
  le rang retenu est celui du **meilleur** WNID (le premier où le label apparaît dans le tri).
- `grid` se lit dans le nom de fichier, format `^(\d+x\d+)_([a-z_]+)_(\d+)\.png$` :
  l'indice final est un **compteur par classe**, pas par image.
- `grid` est **vide** (chaîne vide) pour la cue `shape` : les images « forme » n'ont pas de grille.
- Répartition : 90 images par classe en 4×4 et 8×8, 60 en 16×16 et 32×32 — soit 3 000 par cue.
- `1/rank` est recalculé par le Volet C en **float64** : la colonne `rank` reste un entier.

## 2. `results/erf.csv` — produit par le Volet B (`src/erf.py`)

Une ligne par modèle.

| Colonne | Type | Contenu |
|---|---|---|
| `model` | str | clé de `models.csv` |
| `erf_r50_px` | float | rayon (px) contenant 50 % de la masse du gradient |
| `erf_r90_px` | float | rayon (px) contenant 90 % de la masse du gradient |
| `n_images` | int | nombre d'images utilisées (100) |

**Forme précisée**

- Les rayons sont exprimés en **pixels de l'entrée 224×224**, jamais en pixels d'une autre résolution.
- Contrainte : `0 < erf_r50_px <= erf_r90_px <= 224`.
- Les 100 images doivent être **identiques pour tous les modèles** : l'ERF dépend de l'entrée,
  donc on fixe l'entrée pour comparer les architectures. La liste est figée dans
  `results/erf_images.csv` (cf. §5).

## 3. `results/meta.csv` — produit par le Volet C (`src/meta.py`)

Une ligne par modèle, **exactement** ces 8 colonnes et dans cet ordre.

| Colonne | Type | Contenu |
|---|---|---|
| `model` | str | clé de `models.csv` |
| `family` | str | famille d'architecture (voir §3.1) |
| `recipe` | str | recette d'entraînement (`tv1`, `tv2`, `a1`, `a2`, `a2h`, `fb`, `ra`, `ms`, `fcmae`, `in1k`, `official`) |
| `max_kernel` | int | taille du plus grand noyau de convolution |
| `depthwise` | 0/1 | 1 si le réseau utilise des convolutions depthwise |
| `params_M` | float | nombre de paramètres en millions |
| `top1` | float | précision top-1 publiée, **dans [0, 1]** (0,7613 et non 76,13) |
| `top1_source` | str | source exacte du chiffre (fichier + ligne, ou page HF, ou README officiel) |

### 3.1 — `family` : lignée d'architecture, pas recette

`family` sert de **bloc de bootstrap** (voir `notebooks/`) et de critère de *leave-one-family-out*.
Elle est donc une **entrée de l'analyse**, pas une étiquette cosmétique : elle est curée à la main
dans `results/models.csv` et figée à #0, **jamais recalculée** après le début des mesures.

`recipe` est une **covariable distincte** : elle sert de contrôle (la recette d'entraînement
déplace la préférence forme/texture à architecture fixée), pas de bloc.

## 4. `results/models.csv` — le registre

| Colonne | Contenu |
|---|---|
| `model` | la clé, utilisée telle quelle dans les 3 CSV |
| `family` | lignée d'architecture (bloc de bootstrap) |
| `recipe` | recette d'entraînement (covariable) |
| `origin` | `timm`, `official` (dépôt du modèle) ou `refined-bias` (BagNets) |
| `erf` | `yes` si le modèle entre dans l'analyse ERF, `no` sinon (transformers) |
| `notes` | information de traçabilité (checkpoint, écart au papier, traitement particulier) |

**Règle** : `len(models.csv) == len(meta.csv) == nombre de modèles de `ranks.csv` et `erf.csv``.
Un modèle absent d'un des trois fichiers est un **bug**, pas un détail.

## 5. Compléments proposés par le Volet C — à arbitrer en revue croisée

Ces trois fichiers ne sont **pas** dans le contrat de #1 : ils sont proposés pour lever des
ambiguïtés trouvées pendant la préparation de #7 et #8. Ils sont sans effet sur les volets A et B
tant qu'ils ne sont pas validés.

| Fichier | Rôle | Pourquoi |
|---|---|---|
| `results/erf_images.csv` | les 100 images figées : `path`, `cue`, `cls`, `grid`, avec la graine | c'est le canal d'accord entre le Volet A et le Volet B sur l'entrée de l'ERF ; sans lui, les r50/r90 de modèles différents ne sont pas comparables |
| `results/meta_manual.csv` | les lignes de `meta.csv` impossibles à calculer (BagNets, RepLKNet, UniRepLKNet, InternImage : pas dans timm) | garder les chiffres sourcés **hors du code** : ils sont relisibles sans lire Python |
| `results/expected_fake.json` | les sorties attendues du générateur factice, par jeu | test doré : le notebook doit produire exactement ces chiffres sur les données factices |

## 6. Décisions de forme à acter en #1

1. **`top1` en fraction dans [0, 1]**, pas en pourcentage (le CSV de timm donne 76,156 → 0,76156).
2. **`rank` = meilleur des WNID multiples**, 1 = mieux classé.
3. **`grid` vide** pour la cue `shape`.
4. **Le registre `results/models.csv` fait foi** pour les clés de modèles.
5. **`family` figée à #0**, `recipe` en covariable séparée.
