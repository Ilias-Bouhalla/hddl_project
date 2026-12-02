"""Valide les trois CSV contre les contrats de `results/SCHEMA.md`.

Pourquoi un validateur plutôt qu'une relecture à l'œil : les trois volets
n'écrivent jamais dans le même fichier, et rien ne les oblige à produire la
même chose. Un CSV qui ne respecte pas le contrat ne le signale pas tout
seul — l'erreur apparaît plus tard, dans l'analyse, sous forme d'un résultat
faux. Le validateur est donc écrit une fois, utilisé par le notebook, par les
tests et par chaque membre avant de commit.

Il est volontairement strict : une erreur doit être signalée, pas tolérée.

Usage :  python src/validate_contracts.py [dossier_des_csv]
         (par défaut results/)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

RANKS_COLUMNS = ["model", "cue", "cls", "grid", "file", "rank"]
ERF_COLUMNS = ["model", "erf_r50_px", "erf_r90_px", "n_images"]
META_COLUMNS = [
    "model",
    "family",
    "recipe",
    "max_kernel",
    "depthwise",
    "params_M",
    "top1",
    "top1_source",
    "timm_name",
]

SHAPE_CLASSES = [
    "balloon", "book", "camera", "cassette", "clock",
    "hourglass", "ipod", "mouse", "revolver", "soccer_ball",
]
TEXTURE_CLASSES = [
    "brain_coral", "broccoli", "cheetah", "dishrag", "elephant",
    "honeycomb", "porcupine", "strawberry", "tiger", "zebra",
]
GRIDS = [4, 8, 16, 32]
FILE_PATTERN = re.compile(r"^(\d+x\d+)_([a-z_]+)_(\d+)\.png$")
EXPECTED_ROWS_PER_MODEL = 6000  # 3000 shape + 3000 texture


def check_ranks(df: pd.DataFrame, errors: list[str]) -> None:
    if list(df.columns) != RANKS_COLUMNS:
        errors.append(f"ranks.csv : colonnes {list(df.columns)} != {RANKS_COLUMNS}")
        return

    if not df["rank"].between(1, 1000).all():
        errors.append("ranks.csv : rank hors de [1, 1000]")
    if not df["rank"].map(lambda r: float(r).is_integer()).all():
        errors.append("ranks.csv : rank n'est pas entier")

    unknown_cue = set(df["cue"].unique()) - {"shape", "texture"}
    if unknown_cue:
        errors.append(f"ranks.csv : cue inattendu {unknown_cue}")

    shape = df[df["cue"] == "shape"]
    texture = df[df["cue"] == "texture"]
    if not shape["grid"].isna().all() and not (shape["grid"].astype(str) == "").all():
        errors.append("ranks.csv : grid doit etre vide pour la cue shape")
    if not set(texture["grid"].dropna().unique()).issubset(set(GRIDS)):
        errors.append(f"ranks.csv : grid hors {GRIDS}")

    known = set(SHAPE_CLASSES) | set(TEXTURE_CLASSES)
    unknown_cls = set(df["cls"].unique()) - known
    if unknown_cls:
        errors.append(f"ranks.csv : cls inconnu {sorted(unknown_cls)}")

    if df.duplicated(["model", "file"]).any():
        errors.append("ranks.csv : doublon (model, file)")

    per_model = df.groupby("model").size()
    wrong = per_model[per_model != EXPECTED_ROWS_PER_MODEL]
    if len(wrong):
        errors.append(
            f"ranks.csv : {len(wrong)} modele(s) sans {EXPECTED_ROWS_PER_MODEL} lignes "
            f"(ex. {wrong.head(3).to_dict()})"
        )

    # le grid écrit dans la ligne doit correspondre au nom de fichier
    sample = df[df["cue"] == "texture"].head(2000)
    for row in sample.itertuples():
        match = FILE_PATTERN.match(str(row.file))
        if not match:
            errors.append(f"ranks.csv : nom de fichier hors motif : {row.file}")
            break
        if int(match.group(1).split("x")[0]) != int(row.grid):
            errors.append(
                f"ranks.csv : grid {row.grid} incoherent avec le nom {row.file}"
            )
            break


def check_erf(df: pd.DataFrame, errors: list[str]) -> None:
    if list(df.columns) != ERF_COLUMNS:
        errors.append(f"erf.csv : colonnes {list(df.columns)} != {ERF_COLUMNS}")
        return
    if df.duplicated(["model"]).any():
        errors.append("erf.csv : plusieurs lignes pour un meme modele")
    if not (df["erf_r50_px"] > 0).all():
        errors.append("erf.csv : erf_r50_px doit etre > 0")
    if not (df["erf_r50_px"] <= df["erf_r90_px"]).all():
        errors.append("erf.csv : erf_r50_px > erf_r90_px")
    if not (df["erf_r90_px"] <= 224).all():
        errors.append("erf.csv : erf_r90_px > 224 (l'ERF est mesure en px de l'entree 224)")
    if not (df["n_images"] == 100).all():
        errors.append("erf.csv : n_images doit valoir 100 pour tous les modeles")


def check_meta(df: pd.DataFrame, errors: list[str]) -> None:
    if list(df.columns) != META_COLUMNS:
        errors.append(f"meta.csv : colonnes {list(df.columns)} != {META_COLUMNS}")
        return
    if df.duplicated(["model"]).any():
        errors.append("meta.csv : plusieurs lignes pour un meme modele")
    if not df["top1"].between(0, 1).all():
        errors.append("meta.csv : top1 hors de [0, 1] (unite : fraction, pas pourcentage)")
    if not df["depthwise"].isin([0, 1]).all():
        errors.append("meta.csv : depthwise doit valoir 0 ou 1")
    if not (df["params_M"] > 0).all():
        errors.append("meta.csv : params_M doit etre > 0")
    if df["top1_source"].astype(str).str.strip().eq("").any():
        errors.append("meta.csv : top1_source vide")


def validate(directory: Path) -> list[str]:
    """Renvoie la liste des erreurs (vide si tout est conforme)."""
    errors: list[str] = []
    frames: dict[str, pd.DataFrame] = {}

    for name, checker in (
        ("ranks.csv", check_ranks),
        ("erf.csv", check_erf),
        ("meta.csv", check_meta),
    ):
        path = directory / name
        if not path.exists():
            errors.append(f"{name} : fichier absent ({path})")
            continue
        try:
            frames[name] = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name} : illisible ({exc})")
            continue
        checker(frames[name], errors)

    if len(frames) == 3:
        models = {name: set(df["model"]) for name, df in frames.items()}
        reference = models["ranks.csv"]
        for name, keys in models.items():
            if keys != reference:
                only_a = sorted(reference - keys)
                only_b = sorted(keys - reference)
                errors.append(
                    f"cles de modeles differentes entre ranks.csv et {name} : "
                    f"manquant {only_a[:5]} / en trop {only_b[:5]}"
                )
    return errors


def main() -> int:
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    errors = validate(directory)
    if errors:
        print(f"{len(errors)} erreur(s) de contrat dans {directory} :")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"Contrats valides dans {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
