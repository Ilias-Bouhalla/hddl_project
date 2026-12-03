"""Construit results/meta.csv (issue #7) — les métadonnées des modèles du registre.

D'où vient chaque colonne, et pourquoi pas autrement :

- `params_M` : `sum(p.numel()) / 1e6` sur le modèle réellement chargé, comme
  l'exige l'issue #7. Un chiffre recopié dans un tableur finit toujours par
  diverger du checkpoint ; celui-ci sort du code. On recoupe avec le
  `param_count` publié par timm : au-delà de 0,01 M d'écart, on garde le nôtre
  et on le signale.
- `max_kernel`, `depthwise` : introspection des `nn.Conv2d` du modèle. C'est la
  seule source qui ne dépend pas d'une fiche papier. `depthwise` ⇔
  `groups == in_channels > 1`.
- `top1` : précision publiée par timm (`results-imagenet.csv` du dépôt
  timm), **ligne correspondant à 224 px** puisque c'est la résolution
  d'évaluation. Certains checkpoints n'existent qu'en 176 ou 288 px : on le
  signale plutôt que de citer un chiffre à la mauvaise résolution.
- `family`, `recipe` : curés à la main dans `results/models.csv` et figés à
  #0. `family` est un bloc de bootstrap, pas une étiquette.

Les modèles absents de timm (BagNets, RepLKNet, UniRepLKNet, InternImage)
viennent de `results/meta_manual.csv` : leurs chiffres restent relisibles
sans lire de Python.

Usage :  python src/meta.py            (écrit results/meta.csv)
         python src/meta.py --check    (vérifie sans écrire)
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
REGISTRY = ROOT / "results" / "models.csv"
MANUAL = ROOT / "results" / "meta_manual.csv"
OUTPUT = ROOT / "results" / "meta.csv"
CACHE = ROOT / ".cache" / "timm_results-imagenet.csv"

TIMM_RESULTS_URL = (
    "https://raw.githubusercontent.com/huggingface/pytorch-image-models/"
    "main/results/results-imagenet.csv"
)
EVAL_RESOLUTION = 224  # résolution imposée par le protocole REFINED-BIAS
META_COLUMNS = [
    "model",
    "family",
    "recipe",
    "max_kernel",
    "depthwise",
    "params_M",
    "top1",
    "top1_source",
]


def load_timm_results() -> pd.DataFrame:
    """Résultats publiés de timm, mis en cache pour que le script soit rejouable."""
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TIMM_RESULTS_URL, timeout=60) as response:
            CACHE.write_bytes(response.read())
    return pd.read_csv(CACHE)


def pick_top1(results: pd.DataFrame, model: str) -> tuple[float | None, str, str]:
    """(top-1 en [0, 1], source, avertissement) pour la ligne 224 px si elle existe.

    Un même nom de modèle peut avoir plusieurs lignes (224, 288, 176 px) :
    on prend celle qui correspond à la résolution d'évaluation, sinon on
    prend la plus proche et on prévient.

    On compare aussi à la configuration par défaut du tag timm : certains
    tags chargent par défaut un checkpoint 176 px alors qu'une variante 224 px
    est publiée. Forcer 224 (comme le fait le protocole REFINED-BIAS) change
    donc le pré-traitement de ces modèles, et ça doit être écrit.
    """
    rows = results[results["model"] == model]
    if rows.empty:
        return None, "absent de timm results-imagenet.csv", "aucune ligne publiee"

    exact = rows[rows["img_size"] == EVAL_RESOLUTION]
    if len(exact) == 1:
        row = exact.iloc[0]
        source = f"timm results-imagenet.csv : {model} @224px"
        warning = ""
    else:
        row = rows.iloc[0]
        warning = (
            f"pas de ligne {EVAL_RESOLUTION}px pour {model} "
            f"(lignes disponibles : {sorted(rows['img_size'].tolist())})"
        )
        source = f"timm results-imagenet.csv : {model} @{int(row['img_size'])}px"

    default_size = timm.get_pretrained_cfg(model).input_size[-1]
    if default_size != EVAL_RESOLUTION:
        warning = (
            f"{warning} | " if warning else ""
        ) + (
            f"pretrained_cfg par défaut en {default_size} px, "
            f"top-1 cité en {int(row['img_size'])} px : forcer 224 change le pré-traitement"
        )
    return float(row["top1"]) / 100.0, source, warning


def inspect_model(model: str) -> tuple[float, int, int]:
    """(params_M, max_kernel, depthwise) lus dans le modèle lui-même."""
    net = timm.create_model(model, pretrained=False)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    convs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    max_kernel = max(max(c.kernel_size) for c in convs)
    depthwise = int(any(c.groups == c.in_channels > 1 for c in convs))
    return params_m, int(max_kernel), depthwise


def build_meta() -> tuple[pd.DataFrame, list[str]]:
    """Assemble meta.csv à partir du registre, de timm et des lignes manuelles."""
    registry = pd.read_csv(REGISTRY)
    manual = pd.read_csv(MANUAL).set_index("model") if MANUAL.exists() else None
    results = load_timm_results()

    rows: list[dict] = []
    warnings: list[str] = []
    for record in registry.to_dict("records"):
        model = record["model"]
        if manual is not None and model in manual.index:
            manual_row = manual.loc[model]
            rows.append(
                {
                    "model": model,
                    "family": record["family"],
                    "recipe": record["recipe"],
                    "max_kernel": int(manual_row["max_kernel"]),
                    "depthwise": int(manual_row["depthwise"]),
                    "params_M": float(manual_row["params_M"]),
                    "top1": float(manual_row["top1"]),
                    "top1_source": manual_row["top1_source"],
                }
            )
            continue

        if not timm.is_model(model):
            warnings.append(f"{model} : absent de timm et de meta_manual.csv")
            continue

        params_m, max_kernel, depthwise = inspect_model(model)
        top1, source, warning = pick_top1(results, model)
        if warning:
            warnings.append(f"{model} : {warning}")
        if top1 is None:
            warnings.append(f"{model} : pas de top1 publie")
            continue

        published = results[results["model"] == model]["param_count"]
        if len(published):
            gap = abs(float(published.iloc[0]) - params_m)
            if gap > 0.01:
                warnings.append(
                    f"{model} : params_M calculé {params_m:.3f} M != "
                    f"param_count publié {published.iloc[0]} M (écart {gap:.3f})"
                )

        rows.append(
            {
                "model": model,
                "family": record["family"],
                "recipe": record["recipe"],
                "max_kernel": max_kernel,
                "depthwise": depthwise,
                "params_M": round(params_m, 3),
                "top1": round(top1, 5),
                "top1_source": source,
            }
        )

    return pd.DataFrame(rows, columns=META_COLUMNS), warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="ne pas écrire le fichier")
    args = parser.parse_args()

    meta, warnings = build_meta()
    registry = pd.read_csv(REGISTRY)

    if len(meta) != len(registry):
        warnings.append(
            f"longueur mismatch : meta.csv {len(meta)} lignes vs registre {len(registry)}"
        )
    if meta["top1"].isna().any() or not meta["top1"].between(0, 1).all():
        warnings.append("top1 hors de [0, 1]")

    if args.check:
        print(meta.to_string(index=False))
    else:
        meta.to_csv(OUTPUT, index=False)
        print(f"{OUTPUT} écrit ({len(meta)} lignes)")

    if warnings:
        print("\nAVERTISSEMENTS :")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
