"""
Ce fichier permet de produire les figures 
en tirant les résultats de rank.csv

"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RANKS_CSV = ROOT_DIR / "results" / "ranks.csv"


def compute_mrr(csv_path: str | Path = RANKS_CSV) -> dict[str, dict[str, float]]:
    sums: dict[tuple[str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    model_order: list[str] = []

    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            cue = row["cue"]
            if model not in model_order:
                model_order.append(model)
            sums[(model, cue)] += 1.0 / int(row["rank"])
            counts[(model, cue)] += 1

    results: dict[str, dict[str, float]] = {}
    for model in model_order:
        shape_mrr = (
            sums[(model, "shape")] / counts[(model, "shape")]
            if counts[(model, "shape")]
            else float("nan")
        )
        texture_mrr = (
            sums[(model, "texture")] / counts[(model, "texture")]
            if counts[(model, "texture")]
            else float("nan")
        )
        denom = shape_mrr + texture_mrr
        results[model] = {
            "shape_mrr": shape_mrr,
            "texture_mrr": texture_mrr,
            "shape_pref": shape_mrr / denom if denom > 0 else float("nan"),
            "texture_pref": texture_mrr / denom if denom > 0 else float("nan"),
        }
    return results


def main() -> None:
    results = compute_mrr()
    print(
        f"{'Modèle':<16} | {'Shape-Sens (MRR)':>16} | {'Texture-Sens (MRR)':>18} | {'Shape-Pref':>10}"
    )
    print("-" * 70)
    for model, m in results.items():
        print(
            f"{model:<16} | {m['shape_mrr']:>16.4f} | {m['texture_mrr']:>18.4f} | {m['shape_pref']:>10.4f}"
        )


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RANKS_CSV = ROOT_DIR / "results" / "ranks.csv"


def compute_mrr(csv_path: str | Path = RANKS_CSV) -> dict[str, dict[str, float]]:
    sums: dict[tuple[str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    model_order: list[str] = []

    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            cue = row["cue"]
            if model not in model_order:
                model_order.append(model)
            sums[(model, cue)] += 1.0 / int(row["rank"])
            counts[(model, cue)] += 1

    results: dict[str, dict[str, float]] = {}
    for model in model_order:
        shape_mrr = (
            sums[(model, "shape")] / counts[(model, "shape")]
            if counts[(model, "shape")]
            else float("nan")
        )
        texture_mrr = (
            sums[(model, "texture")] / counts[(model, "texture")]
            if counts[(model, "texture")]
            else float("nan")
        )
        denom = shape_mrr + texture_mrr
        results[model] = {
            "shape_mrr": shape_mrr,
            "texture_mrr": texture_mrr,
            "shape_pref": shape_mrr / denom if denom > 0 else float("nan"),
            "texture_pref": texture_mrr / denom if denom > 0 else float("nan"),
        }
    return results


def main() -> None:
    results = compute_mrr()
    print(
        f"{'Modèle':<16} | {'Shape-Sens (MRR)':>16} | {'Texture-Sens (MRR)':>18} | {'Shape-Pref':>10}"
    )
    print("-" * 70)
    for model, m in results.items():
        print(
            f"{model:<16} | {m['shape_mrr']:>16.4f} | {m['texture_mrr']:>18.4f} | {m['shape_pref']:>10.4f}"
        )


if __name__ == "__main__":
    main()
