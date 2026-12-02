"""Fige la liste des 100 images servant à mesurer l'ERF (canal d'accord A <-> B).

Pourquoi ce fichier existe, et pourquoi il est dans le volet C :

l'ERF dépend de l'entrée (Luo et al. 2016). Si le volet B mesure l'ERF du
ResNet-50 sur 100 images et celui du ConvNeXt sur 100 autres, les deux
nombres ne sont pas comparables, et la corrélation ERF <-> sensibilité ne
veut rien. Il faut donc **les mêmes images pour tous les modèles**, choisies
une fois et commitées.

Tirage : 5 images par classe, dans les 10 classes de chaque cue, soit
50 images « forme » et 50 images « texture ». Le choix se fait sur la liste
des fichiers **triée par nom**, avec une graine fixe : le résultat est
reproductible et ne dépend pas de l'ordre du système de fichiers.

Le fichier produit contient aussi l'empreinte SHA-256 de la sélection : deux
personnes qui régénèrent la liste obtiennent le même fichier, et on peut
vérifier d'un coup d'œil que tout le monde mesure l'ERF sur les mêmes images.

Usage :  python src/make_erf_images.py [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "third_party" / "refined-bias" / "refined_bias" / "datasets"
OUTPUT = ROOT / "results" / "erf_images.csv"

SEED = 20261201
PER_CLASS = 5
CUES = {"shape": "refined_bias_shape", "texture": "refined_bias_texture"}
COLUMNS = ["path", "cue", "cls", "grid", "seed"]


def collect_images() -> list[dict[str, str]]:
    """Les 100 images retenues, dans un ordre déterministe."""
    rng = random.Random(SEED)
    rows: list[dict[str, str]] = []
    for cue, directory in CUES.items():
        root = DATASETS / directory
        if not root.is_dir():
            raise FileNotFoundError(
                f"{root} introuvable : le sous-module third_party/refined-bias "
                f"n'est pas récupéré (git submodule update --init)."
            )
        classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        for cls in classes:
            files = sorted(p.name for p in (root / cls).iterdir() if p.suffix == ".png")
            if len(files) < PER_CLASS:
                raise ValueError(f"{cls} : {len(files)} images, il en faut {PER_CLASS}")
            for name in rng.sample(files, PER_CLASS):
                grid = ""
                if cue == "texture":
                    grid = name.split("_")[0]
                rows.append(
                    {
                        "path": f"{directory}/{cls}/{name}",
                        "cue": cue,
                        "cls": cls,
                        "grid": grid,
                        "seed": str(SEED),
                    }
                )
    return rows


def fingerprint(rows: list[dict[str, str]]) -> str:
    """Empreinte de la sélection : elle change si la liste change."""
    content = "\n".join(row["path"] for row in rows)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="affiche sans ecrire")
    args = parser.parse_args()

    try:
        rows = collect_images()
    except FileNotFoundError as exc:
        print(f"Impossible de figer les images : {exc}")
        return 1

    empreinte = fingerprint(rows)
    print(f"{len(rows)} images retenues (graine {SEED}, {PER_CLASS} par classe)")
    print(f"empreinte SHA-256 (16 premiers caracteres) : {empreinte}")

    if args.check:
        for row in rows[:5]:
            print("  ", row["path"])
        return 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{OUTPUT} ecrit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
