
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
