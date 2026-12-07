"""
Ce code à pour but de produire la pipeline d'évaluation
pour calculer sur chaque model, le texture-sens, shape-sens, MRR-acc.

On reprend le code de REFINDED-BIAS

Ce code produit en sortie des entrées dans un fichier csv au format définis dans
results/schema.md
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
RB_DIR = ROOT_DIR / "third_party" / "refined-bias" / "refined_bias"
CSV_PATH = ROOT_DIR / "results" / "ranks.csv"
FIELDNAMES = ["model", "cue", "cls", "grid", "file", "rank"]

if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from utils import load_dataset, set_class_mappings

try:
    from src.model_interface import get_model
    from src.models_list import ALL_CNN_MODELS
except ImportError:
    from model_interface import get_model
    from models_list import ALL_CNN_MODELS


def existing_pairs(csv_path: Path) -> set[tuple[str, str]]:
    if not csv_path.is_file():
        return set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {(row["model"], row["cue"]) for row in reader}


def append_rows(csv_path: Path, rows: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def drop_rows(csv_path: Path, model_name: str, cue: str) -> None:
    if not csv_path.is_file():
        return
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        kept = [r for r in csv.DictReader(f) if (r["model"], r["cue"]) != (model_name, cue)]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(kept)


def evaluate_model(
    model_name: str,
    csv_path: Path = CSV_PATH,
    batch_size: int = 32,
    num_workers: int = 4,
    force: bool = False,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = set() if force else existing_pairs(csv_path)
    model = None
    scores: dict[str, float] = {}

    prev_cwd = os.getcwd()
    try:
        os.chdir(RB_DIR)
        for cue in ("shape", "texture"):
            if (model_name, cue) in done:
                print(f"[skip] {model_name} ({cue}) déjà présent dans {csv_path.name}")
                continue

            if model is None:
                model = get_model(model_name, device=device)

            dataset_name = f"refined_bias_{cue}"
            id_to_class, class_mapping = set_class_mappings(dataset_name)
            loader = load_dataset(
                dataset=dataset_name,
                batch_size=batch_size,
                num_workers=num_workers,
            )

            rows: list[dict] = []
            rr_values: list[float] = []

            for images, targets, paths in loader:
                with torch.no_grad():
                    logits = model(images.to(device))
                    probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()

                batch_preds = class_mapping(probs)
                for preds, target, path in zip(batch_preds, targets, paths):
                    mapped = [id_to_class.get(item, item) for item in preds]
                    rank = int(np.where(np.array(mapped) == target)[0][0] + 1)
                    filename = Path(path).name
                    grid = filename.split("x", 1)[0] if cue == "texture" else ""

                    rows.append(
                        {
                            "model": model_name,
                            "cue": cue,
                            "cls": target,
                            "grid": grid,
                            "file": filename,
                            "rank": rank,
                        }
                    )
                    rr_values.append(1.0 / rank)

            if force:
                drop_rows(csv_path, model_name, cue)
            append_rows(csv_path, rows)
            scores[cue] = float(np.mean(rr_values))
            print(f"{model_name} | {cue}-sens (MRR) : {scores[cue]:.4f}")
    finally:
        os.chdir(prev_cwd)

    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évalue les CNN sur REFINED-BIAS (shape & texture MRR) et écrit les rangs en CSV."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ALL_CNN_MODELS),
        help="Modèles à évaluer (par défaut : les 21 modèles de ALL_CNN_MODELS).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=CSV_PATH)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ré-évalue même si le modèle est déjà présent dans le CSV de sortie.",
    )
    args = parser.parse_args()

    for model_name in args.models:
        evaluate_model(
            model_name,
            csv_path=args.out,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            force=args.force,
        )


if __name__ == "__main__":
    main()
