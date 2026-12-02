"""Construit results/meta.csv (issue #7) — les métadonnées du registre.

Le registre est `src/models_list.py` (clé = celle utilisée dans `ranks.csv`),
pas un fichier du volet C : les clés de modèles doivent être **les mêmes**
dans `ranks.csv`, `erf.csv` et `meta.csv`, sinon la jointure est vide et
l'analyse ne produit rien.

D'où vient chaque colonne, et pourquoi pas autrement :

- `family`, `recipe` : lus dans le registre. `family` est un **bloc de
  bootstrap** (et de leave-one-family-out), pas une étiquette : elle est
  figée à #0 et n'est jamais recalculée. `recipe` est une covariable.
- `params_M` : `sum(p.numel()) / 1e6` sur le modèle réellement chargé, comme
  l'exige l'issue #7. Un chiffre recopié dans un tableur finit toujours par
  diverger du checkpoint.
- `max_kernel`, `depthwise` : introspection des `nn.Conv2d`. `depthwise` ⇔
  `groups == in_channels > 1`. Attention : le *stem* est compté (7 pour
  ResNet à cause du 7×7 d'entrée) — c'est une convention, pas une taille de
  noyau « de bloc ».
- `top1` : précision publiée, **en fraction dans [0, 1]**. Pour les modèles
  timm, on prend la ligne du CSV de résultats qui correspond à la résolution
  **native** du checkpoint, et on signale quand elle n'est pas 224 px.
- `top1_source` : la source exacte du chiffre.

Les modèles absents de timm (`bagnet9/17/33`, `alexnet`) viennent de
`results/meta_manual.csv` : leurs chiffres restent relisibles sans lire de
Python.

Usage :  python src/meta.py [--check]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import timm
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models_list import PAPER_CNN_MODELS  # noqa: E402

MANUAL = ROOT / "results" / "meta_manual.csv"
OUTPUT = ROOT / "results" / "meta.csv"
CACHE = ROOT / ".cache" / "timm_results-imagenet.csv"

TIMM_RESULTS_URL = (
    "https://raw.githubusercontent.com/huggingface/pytorch-image-models/"
    "main/results/results-imagenet.csv"
)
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


def load_timm_results() -> pd.DataFrame:
    """Résultats publiés de timm, mis en cache pour que le script soit rejouable."""
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TIMM_RESULTS_URL, timeout=60) as response:
            CACHE.write_bytes(response.read())
    return pd.read_csv(CACHE)


def pick_top1(results: pd.DataFrame, timm_name: str) -> tuple[float, str, str]:
    """(top-1 en [0, 1], source, avertissement) pour le checkpoint timm donné.

    On prend la ligne dont la résolution est celle du checkpoint. Si elle
    n'est pas 224 px, on le signale : forcer 224 change alors le
    pré-traitement par rapport à l'entraînement.
    """
    rows = results[results["model"] == timm_name]
    if rows.empty:
        raise ValueError(f"{timm_name} : aucune ligne dans results-imagenet.csv")

    native = timm.get_pretrained_cfg(timm_name).input_size[-1]
    exact = rows[rows["img_size"] == native]
    row = (exact if len(exact) else rows).iloc[0]
    source = f"timm results-imagenet.csv : {timm_name} @{int(row['img_size'])}px"
    warning = ""
    if int(row["img_size"]) != 224:
        warning = (
            f"{timm_name} : checkpoint {int(row['img_size'])} px, "
            f"alors que l'evaluation se fait a 224 px (le crop change)"
        )
    return float(row["top1"]) / 100.0, source, warning


def inspect_model(timm_name: str) -> tuple[float, int, int]:
    """(params_M, max_kernel, depthwise) lus dans le modèle lui-même."""
    net = timm.create_model(timm_name, pretrained=False)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    convs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    max_kernel = max(max(c.kernel_size) for c in convs)
    depthwise = int(any(c.groups == c.in_channels > 1 for c in convs))
    return params_m, int(max_kernel), depthwise


def build_meta() -> tuple[pd.DataFrame, list[str]]:
    """Assemble meta.csv à partir du registre, de timm et des lignes manuelles."""
    manual = pd.read_csv(MANUAL).set_index("model") if MANUAL.exists() else None
    results = load_timm_results()

    rows: list[dict] = []
    warnings: list[str] = []
    for model, entry in PAPER_CNN_MODELS.items():
        timm_name = entry.get("timm_name")
        if manual is not None and model in manual.index:
            item = manual.loc[model]
            rows.append(
                {
                    "model": model,
                    "family": entry["family"],
                    "recipe": entry["recipe"],
                    "max_kernel": int(item["max_kernel"]),
                    "depthwise": int(item["depthwise"]),
                    "params_M": float(item["params_M"]),
                    "top1": float(item["top1"]),
                    "top1_source": item["top1_source"],
                    "timm_name": timm_name or "",
                }
            )
            continue

        if not timm_name:
            warnings.append(f"{model} : ni timm ni meta_manual.csv")
            continue

        params_m, max_kernel, depthwise = inspect_model(timm_name)
        top1, source, warning = pick_top1(results, timm_name)
        if warning:
            warnings.append(warning)
        rows.append(
            {
                "model": model,
                "family": entry["family"],
                "recipe": entry["recipe"],
                "max_kernel": max_kernel,
                "depthwise": depthwise,
                "params_M": round(params_m, 3),
                "top1": round(top1, 5),
                "top1_source": source,
                "timm_name": timm_name,
            }
        )

    return pd.DataFrame(rows, columns=META_COLUMNS), warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="affiche sans ecrire")
    args = parser.parse_args()

    meta, warnings = build_meta()

    manquants = set(PAPER_CNN_MODELS) - set(meta["model"])
    if manquants:
        warnings.append(f"modeles du registre absents de meta.csv : {sorted(manquants)}")
    if not meta["top1"].between(0, 1).all():
        warnings.append("top1 hors de [0, 1]")

    if args.check:
        print(meta.to_string(index=False))
    else:
        meta.to_csv(OUTPUT, index=False)
        print(f"{OUTPUT} ecrit ({len(meta)} lignes)")

    if warnings:
        print("\nAVERTISSEMENTS :")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
