"""Fonctions d'analyse de l'issue #8 — partagées par le notebook et les tests.

Pourquoi un module et non des cellules de notebook : les règles de décision
doivent être écrites **avant** de voir les données, donc relisables sans
exécuter le notebook, et testables sur des jeux de données dont on connaît la
réponse. Le notebook devient une démonstration, pas l'implémentation.

Métriques, et ce qu'elles ne sont pas :

- `d_sens` = Shape-Sens − Texture-Sens. C'est la grandeur **primaire** : elle
  se bootstrap, donc elle porte un intervalle de confiance. Un ratio
  (Shape/(Shape+Texture)) n'a pas d'IC : on ne peut pas dire si 0,50 contre
  0,52 est un effet ou du bruit.
- `pref_sens` = Shape-Sens/(Shape-Sens+Texture-Sens) : la préférence de Kim
  (Eq. 2-3, p. 10). Conservée pour être comparable au papier, jamais en titre.
- `bias_acc` = ratio d'exactitude (Kim §3.2) : part des images classées en
  tête pour chaque cue. C'est l'ancre de comparabilité avec le papier.

`1/rank` est toujours calculé en float64 : en float32, `1/3` n'est pas
exactement le tiers, et la différence se voit dans les décimales.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Seuils des règles de décision (issues #8, pré-enregistrés avant les données).
RHO_CONFIRM = 0.60       # au-dessus : la relation est réelle
RHO_PUBLISHED = 0.938     # ampleur publiée par Kim et al. 2026
LOO_CONFIRM = 0.40        # leave-one-family-out minimal pour valider
LOO_REJECT = 0.20         # en dessous : la relation tient à une seule famille
LOO_COLLAPSE = 0.30       # perte de corrélation quand on exclut une famille
MIN_LEVELS = 5            # nombre minimal de niveaux distincts du prédicteur


def add_inv_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Copie du tableau avec la colonne `inv_rank` = 1/rank en float64."""
    out = df.copy()
    out["inv_rank"] = 1.0 / out["rank"].astype(np.float64)
    return out


def sens(df: pd.DataFrame) -> pd.DataFrame:
    """Sensibilités par modèle : shape_sens, texture_sens, d_sens, pref_sens, bias_acc."""
    data = add_inv_rank(df)
    by_cue = data.groupby(["model", "cue"])["inv_rank"].mean().unstack()
    correct = (
        data.assign(ok=(data["rank"] == 1).astype(float))
        .groupby(["model", "cue"])["ok"]
        .mean()
        .unstack()
    )
    out = pd.DataFrame(index=by_cue.index)
    out["shape_sens"] = by_cue["shape"]
    out["texture_sens"] = by_cue["texture"]
    out["d_sens"] = out["shape_sens"] - out["texture_sens"]
    out["pref_sens"] = out["shape_sens"] / (out["shape_sens"] + out["texture_sens"])
    out["bias_acc"] = correct["shape"] / (correct["shape"] + correct["texture"])
    return out.reset_index()


def sens_by_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Texture-Sens par modèle et par taille de grille (les cues « shape » n'ont pas de grille)."""
    data = add_inv_rank(df)
    texture = data[data["cue"] == "texture"]
    return (
        texture.groupby(["model", "grid"])["inv_rank"]
        .mean()
        .rename("texture_sens")
        .reset_index()
    )


def _class_means(data: pd.DataFrame) -> pd.DataFrame:
    """Moyenne de 1/rank par (modèle, classe, cue)."""
    return (
        data.groupby(["model", "cls", "cue"])["inv_rank"].mean().reset_index()
    )


def bootstrap_ci(
    df: pd.DataFrame,
    level: str = "image",
    B: int = 1000,
    seed: int = 20261201,
) -> pd.DataFrame:
    """IC à 95 % sur `d_sens` (et sur chaque sensibilité) par rééchantillonnage.

    level="image" : on rééchantillonne les images **dans chaque classe**.
    level="class" : on rééchantillonne les **classes** elles-mêmes (10 par côté),
        ce qui mesure la dépendance aux classes et non au bruit d'échantillon.
        C'est le niveau le plus honnête ici, et le plus prudent.

    Le rééchantillonnage des images se fait par multinomiale implicite : on
    tire les indices des réplicats en une matrice (B, n) par groupe.
    """
    if level not in {"image", "class"}:
        raise ValueError("level doit valoir 'image' ou 'class'")

    rng = np.random.default_rng(seed)
    data = add_inv_rank(df)
    rows = []

    for model, model_df in data.groupby("model"):
        if level == "image":
            boot = {}
            for cue, cue_df in model_df.groupby("cue"):
                per_class = []
                for _, class_df in cue_df.groupby("cls"):
                    values = class_df["inv_rank"].to_numpy()
                    idx = rng.integers(0, values.size, size=(B, values.size))
                    per_class.append(values[idx].mean(axis=1))
                boot[cue] = np.mean(np.stack(per_class), axis=0)
        else:
            boot = {}
            for cue, cue_df in model_df.groupby("cue"):
                per_class = cue_df.groupby("cls")["inv_rank"].mean().to_numpy()
                idx = rng.integers(0, per_class.size, size=(B, per_class.size))
                boot[cue] = per_class[idx].mean(axis=1)

        shape_boot, texture_boot = boot["shape"], boot["texture"]
        d_boot = shape_boot - texture_boot
        point = model_df.groupby("cue")["inv_rank"].mean()
        rows.append(
            {
                "model": model,
                "shape_sens": point["shape"],
                "texture_sens": point["texture"],
                "d_sens": point["shape"] - point["texture"],
                "d_lo": float(np.percentile(d_boot, 2.5)),
                "d_hi": float(np.percentile(d_boot, 97.5)),
                "shape_lo": float(np.percentile(shape_boot, 2.5)),
                "shape_hi": float(np.percentile(shape_boot, 97.5)),
                "texture_lo": float(np.percentile(texture_boot, 2.5)),
                "texture_hi": float(np.percentile(texture_boot, 97.5)),
                "p_includes_zero": bool(
                    np.percentile(d_boot, 2.5) <= 0 <= np.percentile(d_boot, 97.5)
                ),
                "level": level,
            }
        )
    return pd.DataFrame(rows)


def spearman(x, y) -> float:
    """Corrélation de rang de Spearman (et non Pearson : ~19 points, relations
    non linéaires, valeurs extrêmes comme les BagNets)."""
    rho = spearmanr(x, y).statistic
    return float(0.0 if np.isnan(rho) else rho)


def partial_spearman(x, y, z) -> float:
    """Spearman partiel : rangs → résidus de la régression linéaire sur z →
    Pearson sur les résidus. Contrôle une covariable (ici le top-1)."""
    x_rank = pd.Series(x).rank().to_numpy()
    y_rank = pd.Series(y).rank().to_numpy()
    z_values = np.asarray(z, dtype=np.float64)
    design = np.column_stack([np.ones_like(z_values), z_values])
    coef, *_ = np.linalg.lstsq(design, x_rank, rcond=None)
    x_resid = x_rank - design @ coef
    coef, *_ = np.linalg.lstsq(design, y_rank, rcond=None)
    y_resid = y_rank - design @ coef
    return spearman(x_resid, y_resid)


def leave_one_family_out(df: pd.DataFrame, x: str, y: str) -> tuple[float, str]:
    """ρ recalculé en excluant chaque famille à tour de rôle. Renvoie (min, pire famille).

    C'est le test qui distingue « relation générale » de « relation portée par
    trois points » : un cluster d'une seule famille peut faire monter ρ sans
    dire quoi que ce soit du reste des modèles.
    """
    families = df["family"].unique()
    rhos = {}
    for family in families:
        subset = df[df["family"] != family]
        rhos[family] = spearman(subset[x], subset[y])
    worst = min(rhos, key=rhos.get)
    return rhos[worst], worst


def decision(
    rho: float,
    min_loo: float,
    n_levels: int,
    rho_published: float = RHO_PUBLISHED,
) -> tuple[str, str]:
    """(branche, titre) — la règle de décision, écrite avant de voir les données.

    Les branches sont ordonnées : on s'arrête à la première qui s'applique.
    « non concluant » est une issue autorisée partout : une règle qui ne peut
    pas dire « non concluant » est une règle mal écrite.

    Ordre et motifs :

    1. **B4 — puissance insuffisante.** Si le prédicteur a moins de
       `MIN_LEVELS` niveaux distincts, la corrélation n'est pas estimable
       de façon informative : c'est le premier verdict, avant tout le reste.
    2. **T3 — relation portée par une famille.** Si exclure une famille fait
       s'effondrer la corrélation (min-LOO < 0,20 et perte ≥ 0,30), la
       relation apparente n'est pas générale. Ce motif ne dépend pas du
       niveau de ρ : avec ~24 modèles, trois points discordants ne peuvent
       pas porter un ρ de 0,60, la chute du ρ est donc le vrai signal.
    3. **T1 / T1' — relation réelle.** ρ ≥ 0,60, min-LOO ≥ 0,40, assez de
       niveaux : la relation existe. T1' si son ampleur reste sous celle
       publiée par Kim (0,938).
    4. **Fragile.** Même cas que T1/T1' mais min-LOO entre 0,20 et 0,40 : la
       relation est réelle mais fragile à l'exclusion d'une famille. C'est un
       suffixe mécanique du titre, pas une branche à part.
    5. **Non concluant.** Tout le reste.
    """
    if n_levels < MIN_LEVELS:
        return (
            "B4",
            "L'ampleur publiee n'est pas testable sur des CNN modernes, "
            "faute de variance du predicteur",
        )

    collapse = rho - min_loo
    if min_loo < LOO_REJECT and collapse >= LOO_COLLAPSE:
        return (
            "T3",
            "La correlation apparente ne repose pas sur une relation generale : "
            "elle disparait quand on exclut une famille",
        )

    if rho >= RHO_CONFIRM:
        fragile = min_loo < LOO_CONFIRM
        if rho < rho_published:
            title = "Relation reelle, d'ampleur inferieure a la publiee"
            branch = "T1'"
        else:
            title = "Le RF effectif predit-il la sensibilite forme/texture ?"
            branch = "T1"
        if fragile:
            title += " (relation fragile a l'exclusion d'une famille)"
        return branch, title

    return (
        "non concluant",
        "Non concluant : la relation ne se distingue pas du bruit",
    )
