"""
Analyse finale : lien entre taille du champ réceptif effectif (ERF) et biais forme/texture.

Hypothèse testée : plus l'ERF d'un modèle est grand, plus il est sensible à la
forme (shape_sens ↑, pref_sens ↑) et moins à la texture (texture_sens ↓).

Entrées (dossier results/, validées par validate_contracts avant toute analyse) :
    ranks.csv  rangs de la bonne classe par modèle / image / condition
    erf.csv    rayons de l'ERF par modèle (erf_r50_px, erf_r90_px)
    meta.csv   métadonnées : famille, recette (tv1 / modern), top1

Sorties : affichage console uniquement, aucun fichier écrit.
    1. Scores de sensibilité par modèle (triés par shape_sens)
    2. Corrélations de Spearman ERF × scores sur les 21 modèles :
       brute, partielle (contrôle top1), pire cas leave-one-family-out, verdict
    3. Mêmes corrélations sans les BagNet (ERF extrêmement petits par construction)
    4. Comparaison des recettes : tv1 hors BagNet vs modern
    5. Corrélations ERF × texture_sens par taille de grille
    6. IC 95 % par bootstrap (B=1000, niveaux image et classe) pour 9 modèles clés

Usage :
    python scripts/<nom_du_fichier>.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import analysis as an
import validate_contracts as vc

RES = ROOT / "results"
assert vc.validate(RES) == []

ranks = pd.read_csv(RES / "ranks.csv")
erf = pd.read_csv(RES / "erf.csv")
meta = pd.read_csv(RES / "meta.csv")

s = an.sens(ranks)
df = s.merge(erf, on="model").merge(meta, on="model")

print("=== SCORES PAR MODELE ===")
cols = ["model", "family", "recipe", "top1", "erf_r50_px", "erf_r90_px", "shape_sens", "texture_sens", "pref_sens"]
print(df[cols].sort_values("shape_sens").to_string(index=False))

print("\n=== CORRELATIONS GLOBALES (n=21) ===")
for x in ["erf_r50_px", "erf_r90_px"]:
    for y in ["shape_sens", "texture_sens", "pref_sens"]:
        sign = -1 if y == "texture_sens" else 1
        r = an.spearman(df[x], df[y])
        pr = an.partial_spearman(df[x], df[y], df["top1"])
        loo_min, loo_fam = an.leave_one_family_out(df, x, y, expected_sign=sign)
        b, title = an.decision(r, loo_min, df[x].nunique(), expected_sign=sign)
        print(f"{x:10s} vs {y:12s} | rho={r:+.3f} | partiel(top1)={pr:+.3f} | worstLOO={loo_min:+.3f} ({loo_fam}) | [{b}]")

no_bag = df[df["family"] != "bagnet"]
print(f"\n=== SANS BAGNET (n={len(no_bag)}) ===")
for x in ["erf_r50_px", "erf_r90_px"]:
    for y in ["shape_sens", "texture_sens", "pref_sens"]:
        r = an.spearman(no_bag[x], no_bag[y])
        pr = an.partial_spearman(no_bag[x], no_bag[y], no_bag["top1"])
        print(f"{x:10s} vs {y:12s} | rho={r:+.3f} | partiel(top1)={pr:+.3f}")

mod = df[df["recipe"] == "modern"]
tv1 = df[(df["recipe"] == "tv1") & (df["family"] != "bagnet")]
print(f"\n=== RECETTE : TV1 hors bagnet (n={len(tv1)}) vs MODERN (n={len(mod)}) ===")
for label, sub in [("tv1_no_bag", tv1), ("modern", mod)]:
    r_s = an.spearman(sub["erf_r50_px"], sub["shape_sens"])
    r_t = an.spearman(sub["erf_r50_px"], sub["texture_sens"])
    print(f"{label:10s} | shape_moy={sub['shape_sens'].mean():.3f} | tex_moy={sub['texture_sens'].mean():.3f} | rho_r50_shape={r_s:+.3f} | rho_r50_tex={r_t:+.3f}")

print("\n=== ANALYSE PAR GRILLE (Texture-Sens) ===")
g = an.sens_by_grid(ranks).merge(erf, on="model").merge(meta, on="model")
for gr in sorted(g["grid"].unique()):
    sub = g[g["grid"] == gr]
    sub_nb = sub[sub["family"] != "bagnet"]
    r_all = an.spearman(sub["erf_r50_px"], sub["texture_sens"])
    pr_all = an.partial_spearman(sub["erf_r50_px"], sub["texture_sens"], sub["top1"])
    r_nb = an.spearman(sub_nb["erf_r50_px"], sub_nb["texture_sens"])
    pr_nb = an.partial_spearman(sub_nb["erf_r50_px"], sub_nb["texture_sens"], sub_nb["top1"])
    print(f"grille {int(gr):2d}x{int(gr):2d} | all: rho={r_all:+.3f} partiel={pr_all:+.3f} | sans_bag: rho={r_nb:+.3f} partiel={pr_nb:+.3f}")

print("\n=== BOOTSTRAP IC 95% (B=1000) : PAIRES CLES ===")
ci_img = an.bootstrap_ci(ranks, level="image", B=1000, seed=0).set_index("model")
ci_cls = an.bootstrap_ci(ranks, level="class", B=1000, seed=0).set_index("model")
cibles = ["bagnet9", "bagnet33", "resnet50", "resnet50.a1_in1k", "convnext_tiny.fb_in1k", "unireplknet_t", "replknet31b", "mobilenet_v2", "mobilenetv3_large_100.ra_in1k"]
for m in cibles:
    ri = ci_img.loc[m]
    rc = ci_cls.loc[m]
    print(f"{m:28s} | shape={rc['shape_sens']:.3f} img[{ri['shape_lo']:.3f},{ri['shape_hi']:.3f}] cls[{rc['shape_lo']:.3f},{rc['shape_hi']:.3f}] | d_cls[{rc['d_lo']:+.3f},{rc['d_hi']:+.3f}] zero={rc['p_includes_zero']}")
