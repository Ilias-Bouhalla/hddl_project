"""Télécharge ImageNet-100-RB (24 WNIDs REFINED-BIAS + 76 WNIDs aléatoires)
en streaming depuis Hugging Face (`ILSVRC/imagenet-1k`), en redimensionnant
chaque image (côté court <= 160 px) directement sur disque.
"""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image
from timm.data.imagenet_info import ImageNetInfo
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.train.prepare_imagenet100_rb import (
    REFINED_BIAS_SHAPE_WNIDS,
    REFINED_BIAS_TEXTURE_WNIDS,
    REFINED_BIAS_WNIDS,
)

DATASET_ID = "ILSVRC/imagenet-1k"
OUT_DIR = ROOT_DIR / "data" / "imagenet100_rb"
TOTAL_CLASSES = 100
SHORT_SIDE = 160
JPEG_QUALITY = 90
SEED = 42


def get_imagenet1k_wnids() -> list[str]:
    info = ImageNetInfo("imagenet-1k")
    wnids = list(info.label_names())
    if len(wnids) != 1000 or wnids != sorted(wnids):
        raise RuntimeError(f"Liste WNID ImageNet-1K inattendue depuis timm (len={len(wnids)}).")
    return wnids


def verify_hf_label_alignment(hf_label_names: list[str], all_wnids: list[str]) -> None:
    if len(hf_label_names) != len(all_wnids):
        raise RuntimeError(
            f"Nombre de classes incohérent : Hugging Face={len(hf_label_names)}, attendu={len(all_wnids)}."
        )
    anchors = {
        0: ("n01440764", "tench"),
        481: ("n02978881", "cassette"),
        999: ("n15075141", "toilet"),
    }
    for idx, (expected_wnid, expected_substr) in anchors.items():
        if all_wnids[idx] != expected_wnid:
            raise RuntimeError(f"WNID inattendu à l'index {idx}: {all_wnids[idx]} != {expected_wnid}")
        hf_name = hf_label_names[idx].lower()
        if expected_substr not in hf_name and expected_wnid not in hf_name:
            raise RuntimeError(
                f"Alignement des labels HF invalide à l'index {idx}: "
                f"reçu {hf_label_names[idx]!r}, attendu contenant {expected_substr!r}."
            )


def select_target_wnids(all_wnids: list[str]) -> list[str]:
    rb_wnids = sorted(REFINED_BIAS_WNIDS)
    missing = [w for w in rb_wnids if w not in all_wnids]
    if missing:
        raise ValueError(f"WNIDs REFINED-BIAS absents d'ImageNet-1K: {missing}")

    remaining_pool = [w for w in all_wnids if w not in REFINED_BIAS_WNIDS]
    num_to_sample = TOTAL_CLASSES - len(rb_wnids)

    rng = random.Random(SEED)
    sampled_wnids = rng.sample(remaining_pool, num_to_sample)
    return sorted(rb_wnids + sampled_wnids)


def resize_short_side(img: Image.Image, short_side: int) -> Image.Image:
    w, h = img.size
    scale = short_side / min(w, h)
    if scale >= 1.0:
        return img
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def load_imagenet_split(split: str, target_label_ids: list[int]):
    try:
        ds = load_dataset(
            DATASET_ID,
            split=split,
            streaming=True,
            filters=[("label", "in", target_label_ids)],
        )
    except (TypeError, ValueError):
        ds = load_dataset(DATASET_ID, split=split, streaming=True)
    return ds.cast_column("image", HFImage(decode=False))


def save_resized_image(img_data: object, out_path: Path, short_side: int, quality: int) -> None:
    need_close = False
    if isinstance(img_data, Image.Image):
        img = img_data
    elif isinstance(img_data, dict):
        raw_bytes = img_data.get("bytes")
        raw_path = img_data.get("path")
        if raw_bytes is not None:
            img = Image.open(io.BytesIO(raw_bytes))
            need_close = True
        elif raw_path:
            img = Image.open(raw_path)
            need_close = True
        else:
            raise ValueError(f"Entrée image vide pour {out_path}")
    else:
        raise TypeError(f"Type d'image non supporté : {type(img_data)}")

    try:
        if img.mode == "P" and "transparency" in img.info:
            img = img.convert("RGBA")
        rgb = img.convert("RGB")
        rgb = resize_short_side(rgb, short_side)
        rgb.save(out_path, format="JPEG", quality=quality, optimize=True)
    finally:
        if need_close:
            img.close()


def build_imagenet100_rb_streaming() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_wnids = get_imagenet1k_wnids()
    sorted_wnids = select_target_wnids(all_wnids)
    wnid_to_idx = {wnid: idx for idx, wnid in enumerate(sorted_wnids)}
    target_label_ids = sorted(all_wnids.index(w) for w in sorted_wnids)
    target_label_set = set(target_label_ids)

    meta = {
        "seed": SEED,
        "short_side": SHORT_SIDE,
        "wnids": sorted_wnids,
        "wnid_to_idx": wnid_to_idx,
        "rb_shape_wnids": REFINED_BIAS_SHAPE_WNIDS,
        "rb_texture_wnids": REFINED_BIAS_TEXTURE_WNIDS,
    }
    (OUT_DIR / "classes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # On commence par "val" (5 000 images) pour valider rapidement auth + streaming avant "train" (~130 000 images)
    splits = [
        ("val", "validation"),
        ("train", "train"),
    ]

    verified = False
    for folder_name, hf_split in splits:
        for wnid in sorted_wnids:
            (OUT_DIR / folder_name / wnid).mkdir(parents=True, exist_ok=True)

        ds = load_imagenet_split(hf_split, target_label_ids)
        if not verified and ds.features and "label" in ds.features and hasattr(ds.features["label"], "names"):
            verify_hf_label_alignment(ds.features["label"].names, all_wnids)
            verified = True

        saved_count = 0
        skipped_count = 0
        for idx, item in enumerate(tqdm(ds, desc=f"Streaming {folder_name}")):
            label_id = item["label"]
            if label_id not in target_label_set:
                continue

            wnid = all_wnids[label_id]
            out_path = OUT_DIR / folder_name / wnid / f"{idx:08d}.jpg"
            if out_path.exists():
                skipped_count += 1
                continue

            save_resized_image(item["image"], out_path, SHORT_SIDE, JPEG_QUALITY)
            saved_count += 1

        print(f"[{folder_name}] Saved {saved_count} images (skipped existing: {skipped_count}).")


if __name__ == "__main__":
    build_imagenet100_rb_streaming()
