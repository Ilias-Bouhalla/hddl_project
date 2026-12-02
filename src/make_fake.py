"""Génère les jeux de données factices de l'issue #8.

Pourquoi des données factices : les volets A et B ne livrent pas leurs CSV
avant la fin de la journée. Le notebook doit donc être écrit et **validé**
avant, sur des données dont on connaît la réponse. Un jeu factice ne prouve
rien du monde ; il prouve que le code d'analyse sait distinguer une relation
générale d'un artefact.

Les six jeux, et ce que le notebook doit en dire (règles pré-enregistrées) :

| jeu | construction | verdict attendu |
|---|---|---|
| `signal_partage` | la différence forme/texture suit le RF, répartie sur toutes les familles | confirmée (T1) |
| `signal_famille` | la relation n'existe que pour les 3 BagNets | portée par une famille (T3) |
| `grille_inverse` | le pic de texture est en 32×32, pas en 4×4 | statistique locale pure, pas un artefact |
| `nul` | aucune relation nulle part | non concluant |
| `erf_degenere` | la relation existe, mais le prédicteur n'a que 3 niveaux | puissance insuffisante (B4) |
| `contrat_viole` | fichiers hors contrat | le validateur doit refuser (pas le notebook) |

Méthode d'échantillonnage : pour atteindre une sensibilité cible s
(moyenne de 1/rank), on tire chaque image soit au rang 1 (probabilité p),
soit dans une queue lourde (rangs 2 à 1000, poids ∝ 1/r³). Comme la moyenne
de la queue est connue, p se calcule exactement : p = (s − E_queue)/(1 − E_queue).

Usage :  python src/make_fake.py [--game NOM] [--gold]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis import decision, leave_one_family_out, sens, spearman  # noqa: E402

FAKE_DIR = ROOT / "results" / "fake"
GOLD_PATH = ROOT / "results" / "expected_fake.json"
SEED = 20261201
TAIL_RANKS = np.arange(2, 1001)
TAIL_WEIGHTS = 1.0 / TAIL_RANKS**3
TAIL_P = TAIL_WEIGHTS / TAIL_WEIGHTS.sum()
TAIL_MEAN = float((TAIL_P / TAIL_RANKS).sum())


def _build_ranks(rng, registry, targets, grid_factors) -> pd.DataFrame:
    """targets : {model: (shape_sens, texture_sens)} ; grid_factors : {grid: facteur}."""
    frames = []
    for model, (shape_target, texture_target) in targets.items():
        for cue in ("shape", "texture"):
            grids = [None] if cue == "shape" else [4, 8, 16, 32]
            for grid in grids:
                for cls in sorted(registry[registry["cue"] == cue]["cls"].unique()):
                    n = 300 if grid is None else (90 if grid in (4, 8) else 60)
                    class_factor = float(rng.lognormal(0.0, 0.18))
                    base = shape_target if cue == "shape" else texture_target
                    if grid is not None:
                        base *= grid_factors.get(grid, 1.0)
                    # cibles individuelles : dispersion entre images d'une classe
                    targets_i = base * class_factor * rng.lognormal(0.0, 0.25, size=n)
                    p_i = np.clip((targets_i - TAIL_MEAN) / (1.0 - TAIL_MEAN), 0.0, 1.0)
                    hit = rng.random(n) < p_i
                    ranks = np.where(hit, 1, TAIL_RANKS[rng.choice(len(TAIL_RANKS), size=n, p=TAIL_P)])
                    names = (
                        [f"{cls}_{i}.png" for i in range(n)]
                        if grid is None
                        else [f"{grid}x{grid}_{cls}_{i}.png" for i in range(n)]
                    )
                    frames.append(
                        pd.DataFrame(
                            {
                                "model": model,
                                "cue": cue,
                                "cls": cls,
                                "grid": "" if grid is None else grid,
                                "file": names,
                                "rank": ranks.astype(np.int64),
                            }
                        )
                    )
    return pd.concat(frames, ignore_index=True)


def _registry() -> pd.DataFrame:
    """Le registre du projet : src/models_list.py (memes cles que ranks.csv)."""
    from models_list import PAPER_CNN_MODELS

    return pd.DataFrame(
        [{"model": key, "family": entry["family"], "recipe": entry["recipe"]}
         for key, entry in PAPER_CNN_MODELS.items()]
    )


def _classes() -> pd.DataFrame:
    """Les 20 classes et leur cue, d'après le contrat."""
    shape = ["balloon", "book", "camera", "cassette", "clock", "hourglass", "ipod", "mouse", "revolver", "soccer_ball"]
    texture = ["brain_coral", "broccoli", "cheetah", "dishrag", "elephant", "honeycomb", "porcupine", "strawberry", "tiger", "zebra"]
    rows = [{"cls": c, "cue": "shape"} for c in shape]
    rows += [{"cls": c, "cue": "texture"} for c in texture]
    return pd.DataFrame(rows)


def _targets(game: str, registry: pd.DataFrame, rng) -> tuple[dict, dict, dict]:
    """(sensibilités cibles par modèle, ERF par modèle, facteurs de grille)."""
    models = list(registry["model"])
    n = len(models)
    erf = {m: 12 + 9 * i for i, m in enumerate(models)}

    if game == "signal_partage":
        lo, hi = min(erf.values()), max(erf.values())
        targets = {}
        for m in models:
            d = -0.35 + 0.70 * (erf[m] - lo) / (hi - lo)
            targets[m] = (0.5 + d / 2, 0.5 - d / 2)
        return targets, erf, {}

    if game == "signal_famille":
        targets = {}
        for m in models:
            if m.startswith("bagnet"):
                base = {"bagnet9": 0.05, "bagnet17": 0.10, "bagnet33": 0.24}[m]
                targets[m] = (base, 0.75)
            else:
                value = float(rng.uniform(0.52, 0.58))
                targets[m] = (value, value)
        # Les 3 BagNets sont les 3 plus petits ERF, et les 21 autres sont
        # nettement au-dessus : la relation globale est portée par eux seuls.
        # (Si un autre modèle se retrouvait entre 9 et 33, le rang de
        # Spearman serait dilué et le test ne verrait plus rien.)
        for m, value in zip(("bagnet9", "bagnet17", "bagnet33"), (9, 17, 33)):
            erf[m] = value
        others = [m for m in models if not m.startswith("bagnet")]
        for i, m in enumerate(others):
            erf[m] = 100.0 + 5.0 * i
        return targets, erf, {}

    if game == "grille_inverse":
        targets = {m: (0.55, 0.55) for m in models}
        factors = {4: 0.92, 8: 0.96, 16: 1.00, 32: 1.08}
        return targets, erf, factors

    if game == "nul":
        targets = {}
        for m in models:
            value = float(rng.uniform(0.48, 0.56))
            targets[m] = (value, value)
        return targets, erf, {}

    if game == "erf_degenere":
        lo, hi = min(erf.values()), max(erf.values())
        targets = {}
        for m in models:
            d = -0.35 + 0.70 * (erf[m] - lo) / (hi - lo)
            targets[m] = (0.5 + d / 2, 0.5 - d / 2)
        # le prédicteur ne garde que 3 niveaux : la relation existe, l'axe est mort
        levels = [min(erf.values()), (min(erf.values()) + max(erf.values())) / 2, max(erf.values())]
        for i, m in enumerate(models):
            erf[m] = levels[min(i * 3 // len(models), 2)]
        return targets, erf, {}

    raise ValueError(f"jeu inconnu : {game}")


def build_game(game: str, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ranks.csv, erf.csv) du jeu demandé."""
    rng = np.random.default_rng(seed)
    registry = _classes()
    models = _registry()
    base_game = "signal_partage" if game == "contrat_viole" else game
    targets, erf, factors = _targets(base_game, models, rng)
    ranks = _build_ranks(rng, registry, targets, factors)
    erf_df = pd.DataFrame(
        {
            "model": list(erf.keys()),
            "erf_r50_px": [float(v) for v in erf.values()],
            "erf_r90_px": [min(float(v) * 1.6, 224.0) for v in erf.values()],
            "n_images": 100,
        }
    )
    return ranks, erf_df


def corrupt(ranks: pd.DataFrame, erf_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Le jeu « contrat_viole » : trois violations, pour éprouver le validateur.

    1. un modèle présent dans meta.csv manque dans ranks.csv et erf.csv ;
    2. un rang sort de [1, 1000] ;
    3. un modèle n'a que 5 999 lignes au lieu de 6 000.
    """
    ranks = ranks.copy()
    erf_df = erf_df.copy()
    missing = ranks["model"].iloc[0]
    ranks = ranks[ranks["model"] != missing]
    ranks.loc[ranks.index[1], "rank"] = 0  # rang hors intervalle, ligne conservée
    ranks = ranks.drop(ranks.index[5])  # 5 999 lignes
    erf_df = erf_df[erf_df["model"] != missing]
    return ranks, erf_df


def write_game(game: str, seed: int = SEED) -> Path:
    directory = FAKE_DIR / game
    directory.mkdir(parents=True, exist_ok=True)
    ranks, erf_df = build_game(game, seed)
    if game == "contrat_viole":
        ranks, erf_df = corrupt(ranks, erf_df)
    ranks.to_csv(directory / "ranks.csv", index=False)
    erf_df.to_csv(directory / "erf.csv", index=False)
    meta = pd.read_csv(ROOT / "results" / "meta.csv")
    meta.to_csv(directory / "meta.csv", index=False)
    return directory


def gold(game: str, seed: int = SEED) -> dict:
    """Les sorties attendues de l'analyse sur un jeu (test doré)."""
    ranks, erf_df = build_game(game, seed)
    meta = pd.read_csv(ROOT / "results" / "meta.csv")
    merged = meta.merge(erf_df, on="model", how="inner")
    merged = merged.merge(sens(ranks), on="model", how="inner")
    rho = spearman(merged["erf_r50_px"], merged["d_sens"])
    min_loo, worst = leave_one_family_out(merged, "erf_r50_px", "d_sens")
    n_levels = int(merged["erf_r50_px"].nunique())
    branch, title = decision(rho, min_loo, n_levels)
    return {
        "rho": round(rho, 6),
        "min_loo": round(min_loo, 6),
        "worst_family": worst,
        "n_levels": n_levels,
        "branch": branch,
        "title": title,
        "d_sens": {m: round(v, 6) for m, v in zip(merged["model"], merged["d_sens"])},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", default=None)
    parser.add_argument("--gold", action="store_true", help="regenere results/expected_fake.json")
    args = parser.parse_args()

    games = ["signal_partage", "signal_famille", "grille_inverse", "nul", "erf_degenere", "contrat_viole"]
    if args.game:
        games = [args.game]

    for game in games:
        directory = write_game(game)
        print(f"{game} : {directory}")

    if args.gold:
        expected = {game: gold(game) for game in games if game != "contrat_viole"}
        GOLD_PATH.write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
        print(f"{GOLD_PATH} écrit ({len(expected)} jeux)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
