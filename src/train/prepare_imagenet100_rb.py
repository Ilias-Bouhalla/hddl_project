"""Prépare le sous-ensemble ImageNet-100-RB (24 WNIDs de REFINED-BIAS + 76 WNIDs
aléatoires d'ImageNet-1K = 100 classes) en pré-redimensionnant les images
(côté court = 160 px) pour éviter tout goulot d'étranglement CPU au décodage JPEG.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from PIL import Image

REFINED_BIAS_SHAPE_WNIDS: dict[str, str] = {
    "n02978881": "cassette",
    "n03584254": "ipod",
    "n02782093": "balloon",
    "n04086273": "revolver",
    "n03196217": "clock",
    "n02708093": "clock",
    "n04548280": "clock",
    "n03793489": "mouse",
    "n03976467": "camera",
    "n04069434": "camera",
    "n06596364": "book",
    "n04254680": "soccer_ball",
    "n03544143": "hourglass",
}

REFINED_BIAS_TEXTURE_WNIDS: dict[str, str] = {
    "n01917289": "brain_coral",
    "n03207743": "dishrag",
    "n02129604": "tiger",
    "n02346627": "porcupine",
    "n02391049": "zebra",
    "n07714990": "broccoli",
    "n02130308": "cheetah",
    "n02504458": "elephant",
    "n02504013": "elephant",
    "n07745940": "strawberry",
    "n03530642": "honeycomb",
}

REFINED_BIAS_WNIDS: dict[str, str] = {**REFINED_BIAS_SHAPE_WNIDS, **REFINED_BIAS_TEXTURE_WNIDS}


def _resize_one(args: tuple[Path, Path, int, int]) -> bool:
    src, dst, short_side, quality = args
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = short_side / min(w, h)
        if scale < 1.0:
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        img.save(dst, format="JPEG", quality=quality, optimize=True)
    return True


def select_wnids(train_dir: Path, total_classes: int = 100, seed: int = 42) -> list[str]:
    available = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    rb_wnids = sorted(REFINED_BIAS_WNIDS)
    missing = [w for w in rb_wnids if w not in available]
    if missing:
        raise FileNotFoundError(f"WNIDs REFINED-BIAS absents de {train_dir}: {missing}")

    others = [w for w in available if w not in REFINED_BIAS_WNIDS]
    rng = random.Random(seed)
    n_extra = total_classes - len(rb_wnids)
    picked = sorted(rb_wnids + rng.sample(others, n_extra))
    return picked


def prepare_dataset(
    imagenet_dir: Path,
    out_dir: Path,
    short_side: int = 160,
    total_classes: int = 100,
    seed: int = 42,
    workers: int = 8,
    quality: int = 90,
) -> None:
    wnids = select_wnids(imagenet_dir / "train", total_classes=total_classes, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": seed,
        "short_side": short_side,
        "wnids": wnids,
        "rb_shape_wnids": REFINED_BIAS_SHAPE_WNIDS,
        "rb_texture_wnids": REFINED_BIAS_TEXTURE_WNIDS,
    }
    (out_dir / "classes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for split in ("train", "val"):
        src_split = imagenet_dir / split
        if not src_split.is_dir():
            print(f"[warn] Split '{split}' introuvable dans {imagenet_dir}, ignoré.")
            continue
        jobs: list[tuple[Path, Path, int, int]] = []
        for wnid in wnids:
            for img_path in sorted((src_split / wnid).iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    dst = out_dir / split / wnid / (img_path.stem + ".jpg")
                    jobs.append((img_path, dst, short_side, quality))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            done = sum(ex.map(_resize_one, jobs))
        print(f"[{split}] {len(wnids)} classes | {len(jobs)} images ({done} nouvellement redimensionnées -> {short_side}px)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet-dir", type=Path, required=True, help="Dossier ImageNet-1K contenant train/ et val/")
    parser.add_argument("--out-dir", type=Path, default=Path("data/imagenet100_rb"))
    parser.add_argument("--short-side", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare_dataset(args.imagenet_dir, args.out_dir, short_side=args.short_side, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
