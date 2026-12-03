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
    content = "\n".join(row["path"] for row in rows)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser()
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
