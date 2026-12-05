"""Téléchargement parallèle par shards Parquet d'ImageNet-100-RB (24 WNIDs
REFINED-BIAS + 76 WNIDs aléatoires) depuis Hugging Face (`ILSVRC/imagenet-1k`).

Télécharge plusieurs shards Parquet en parallèle dans `/tmp` (NVMe local),
filtre les 100 classes via PyArrow, redimensionne (côté court <= 160 px)
et supprime immédiatement chaque shard temporaire.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
import shutil
import sys
import tempfile
import threading
from pathlib import Path

# Rediriger le cache Xet sur /tmp (NVMe local) et activer le mode haute perf
# AVANT d'importer huggingface_hub (sans toucher à HF_HOME / token).
_XET_TMP_DIR = Path(tempfile.gettempdir()) / f"hf_xet_in100rb_{os.getpid()}"
os.environ.setdefault("HF_XET_CACHE", str(_XET_TMP_DIR))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, RevisionNotFoundError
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
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "imagenet100_rb"
DEFAULT_TMP_DIR = Path(tempfile.gettempdir()) / "imagenet100_rb_shards"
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


def verify_parquet_label_alignment(schema: pa.Schema, all_wnids: list[str]) -> None:
    if not schema.metadata or b"huggingface" not in schema.metadata:
        return
    try:
        hf_meta = json.loads(schema.metadata[b"huggingface"].decode("utf-8"))
        names = hf_meta["info"]["features"]["label"]["names"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return

    if len(names) != len(all_wnids):
        raise RuntimeError(f"Nombre de classes incohérent : HF={len(names)}, attendu={len(all_wnids)}.")

    anchors = {
        0: ("n01440764", "tench"),
        481: ("n02978881", "cassette"),
        999: ("n15075141", "toilet"),
    }
    for idx, (expected_wnid, expected_substr) in anchors.items():
        hf_name = str(names[idx]).lower()
        if expected_substr not in hf_name and expected_wnid not in hf_name:
            raise RuntimeError(
                f"Alignement des labels HF invalide à l'index {idx}: "
                f"reçu {names[idx]!r}, attendu contenant {expected_substr!r}."
            )


def list_split_parquet_files(api: HfApi, hf_split: str) -> tuple[str, list[str]]:
    last_err: Exception | None = None
    for revision in ("main", "refs/convert/parquet"):
        try:
            files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset", revision=revision)
        except (HfHubHTTPError, RevisionNotFoundError, OSError) as exc:
            last_err = exc
            continue
        parquet_files = sorted(
            f
            for f in files
            if f.endswith(".parquet")
            and (f"/{hf_split}-" in f or f.startswith(f"{hf_split}-") or f"/{hf_split}/" in f)
        )
        if parquet_files:
            return revision, parquet_files
    raise RuntimeError(
        f"Aucun shard Parquet trouvé pour le split '{hf_split}' dans {DATASET_ID}. "
        f"Vérifie ton authentification (`uv run hf auth login`) et l'accès au dataset. "
        f"(Dernière erreur: {last_err})"
    )


def resize_short_side(img: Image.Image, short_side: int) -> Image.Image:
    w, h = img.size
    scale = short_side / min(w, h)
    if scale >= 1.0:
        return img
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def encode_resized_jpeg(raw_bytes: bytes, short_side: int, quality: int) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode == "P" and "transparency" in img.info:
            img = img.convert("RGBA")
        rgb = img.convert("RGB")
        rgb = resize_short_side(rgb, short_side)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def count_existing_images(split_dir: Path) -> int:
    if not split_dir.is_dir():
        return 0
    total = 0
    for root, _, files in os.walk(split_dir):
        total += sum(1 for f in files if f.lower().endswith((".jpg", ".jpeg")))
    return total


def load_completed_shards(state_path: Path) -> dict[str, list[str]]:
    if not state_path.exists():
        return {"train": [], "val": []}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return {
            "train": list(data.get("train", [])),
            "val": list(data.get("val", [])),
        }
    except (json.JSONDecodeError, OSError):
        return {"train": [], "val": []}


def save_completed_shards(state_path: Path, state: dict[str, list[str]]) -> None:
    tmp_path = state_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp_path.replace(state_path)


def process_one_shard(
    *,
    shard_idx: int,
    shard_file: str,
    revision: str,
    split_out_dir: Path,
    tmp_root: Path,
    all_wnids: list[str],
    target_label_ids: list[int],
    short_side: int,
    quality: int,
    verify_once_lock: threading.Lock,
    verified_flag: list[bool],
) -> tuple[str, int, int]:
    shard_tmp = Path(tempfile.mkdtemp(prefix=f"shard_{shard_idx:05d}_", dir=tmp_root))
    saved = 0
    skipped = 0
    try:
        local_parquet = Path(
            hf_hub_download(
                repo_id=DATASET_ID,
                filename=shard_file,
                repo_type="dataset",
                revision=revision,
                cache_dir=str(shard_tmp),
            )
        )

        pf = pq.ParquetFile(local_parquet)
        with verify_once_lock:
            if not verified_flag[0]:
                verify_parquet_label_alignment(pf.schema_arrow, all_wnids)
                verified_flag[0] = True

        target_pa = pa.array(target_label_ids, type=pa.int64())
        row_counter = 0

        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=["image", "label"])
            labels_col = pc.cast(table["label"], pa.int64())
            mask = pc.is_in(labels_col, value_set=target_pa)
            filtered = table.filter(mask)
            if filtered.num_rows == 0:
                continue

            img_col = filtered["image"].to_pylist()
            lbl_col = filtered["label"].to_pylist()

            for img_entry, label_id in zip(img_col, lbl_col):
                wnid = all_wnids[int(label_id)]
                out_path = split_out_dir / wnid / f"s{shard_idx:05d}_{row_counter:06d}.jpg"
                row_counter += 1

                if out_path.exists():
                    skipped += 1
                    continue

                raw_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
                if raw_bytes is None:
                    continue

                jpeg_bytes = encode_resized_jpeg(raw_bytes, short_side, quality)
                out_path.write_bytes(jpeg_bytes)
                saved += 1

        return shard_file, saved, skipped
    finally:
        shutil.rmtree(shard_tmp, ignore_errors=True)


def download_split_parallel(
    *,
    api: HfApi,
    folder_name: str,
    hf_split: str,
    out_dir: Path,
    tmp_root: Path,
    all_wnids: list[str],
    sorted_wnids: list[str],
    target_label_ids: list[int],
    workers: int,
    start_shard: int,
    max_images: int,
    state_path: Path,
    completed_state: dict[str, list[str]],
    short_side: int,
    quality: int,
) -> None:
    split_out_dir = out_dir / folder_name
    for wnid in sorted_wnids:
        (split_out_dir / wnid).mkdir(parents=True, exist_ok=True)

    existing_count = count_existing_images(split_out_dir)
    if max_images > 0 and existing_count >= max_images:
        print(f"[{folder_name}] Déjà {existing_count} images (>= {max_images}), split ignoré.")
        return

    revision, parquet_files = list_split_parquet_files(api, hf_split)
    completed_set = set(completed_state.get(folder_name, []))
    pending = [
        (idx, f)
        for idx, f in enumerate(parquet_files)
        if idx >= start_shard and f not in completed_set
    ]

    print(
        f"[{folder_name}] {len(parquet_files)} shards Parquet (rev={revision}) | "
        f"déjà sur disque={existing_count} | à traiter={len(pending)} "
        f"(start_shard={start_shard}, workers={workers})"
    )
    if not pending:
        return

    verify_lock = threading.Lock()
    verified_flag = [False]
    total_images = existing_count
    total_saved = 0

    pbar = tqdm(total=len(pending), desc=f"Shards {folder_name}", unit="shard")
    pending_iter = iter(pending)
    in_flight: dict[concurrent.futures.Future, tuple[int, str]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        def submit_next() -> bool:
            if max_images > 0 and total_images >= max_images:
                return False
            try:
                shard_idx, shard_file = next(pending_iter)
            except StopIteration:
                return False
            fut = ex.submit(
                process_one_shard,
                shard_idx=shard_idx,
                shard_file=shard_file,
                revision=revision,
                split_out_dir=split_out_dir,
                tmp_root=tmp_root,
                all_wnids=all_wnids,
                target_label_ids=target_label_ids,
                short_side=short_side,
                quality=quality,
                verify_once_lock=verify_lock,
                verified_flag=verified_flag,
            )
            in_flight[fut] = (shard_idx, shard_file)
            return True

        for _ in range(workers):
            if not submit_next():
                break

        try:
            while in_flight:
                done, _ = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    _shard_idx, shard_file = in_flight.pop(fut)
                    _, saved, skipped = fut.result()
                    total_saved += saved
                    total_images += saved
                    completed_state[folder_name].append(shard_file)
                    save_completed_shards(state_path, completed_state)

                    pbar.update(1)
                    pbar.set_postfix(imgs=total_images, last_saved=saved, skipped=skipped)

                    submit_next()
        finally:
            pbar.close()

    print(
        f"[{folder_name}] Terminé | +{total_saved} nouvelles images | "
        f"total dans {split_out_dir} = {total_images}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Téléchargement parallèle par shards Parquet d'ImageNet-100-RB."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--workers", type=int, default=4, help="Nombre de shards en parallèle (4 à 8 conseillé)")
    parser.add_argument(
        "--split",
        choices=("both", "train", "val"),
        default="both",
        help="Split(s) à télécharger",
    )
    parser.add_argument(
        "--start-shard",
        type=int,
        default=0,
        help="Index du premier shard train à traiter (ex: 13 pour reprendre après ~5 000 images streaming)",
    )
    parser.add_argument(
        "--max-train-images",
        type=int,
        default=0,
        help="Arrêter train dès ce nombre total d'images (0 = tout télécharger, ~128k)",
    )
    parser.add_argument(
        "--no-skip-val",
        action="store_true",
        help="Forcer le traitement de val même si >= 5 000 images sont déjà présentes",
    )
    parser.add_argument("--short-side", type=int, default=SHORT_SIDE)
    parser.add_argument("--quality", type=int, default=JPEG_QUALITY)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    _XET_TMP_DIR.mkdir(parents=True, exist_ok=True)

    all_wnids = get_imagenet1k_wnids()
    sorted_wnids = select_target_wnids(all_wnids)
    wnid_to_idx = {wnid: idx for idx, wnid in enumerate(sorted_wnids)}
    target_label_ids = sorted(all_wnids.index(w) for w in sorted_wnids)

    meta = {
        "seed": SEED,
        "short_side": args.short_side,
        "wnids": sorted_wnids,
        "wnid_to_idx": wnid_to_idx,
        "rb_shape_wnids": REFINED_BIAS_SHAPE_WNIDS,
        "rb_texture_wnids": REFINED_BIAS_TEXTURE_WNIDS,
    }
    (args.out_dir / "classes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    state_path = args.out_dir / ".completed_shards.json"
    completed_state = load_completed_shards(state_path)
    api = HfApi()

    try:
        if args.split in ("both", "val"):
            val_existing = count_existing_images(args.out_dir / "val")
            if not args.no_skip_val and val_existing >= 5000:
                print(f"[val] Déjà {val_existing} images présentes (>= 5 000), val ignoré.")
            else:
                download_split_parallel(
                    api=api,
                    folder_name="val",
                    hf_split="validation",
                    out_dir=args.out_dir,
                    tmp_root=args.tmp_dir,
                    all_wnids=all_wnids,
                    sorted_wnids=sorted_wnids,
                    target_label_ids=target_label_ids,
                    workers=args.workers,
                    start_shard=0,
                    max_images=0,
                    state_path=state_path,
                    completed_state=completed_state,
                    short_side=args.short_side,
                    quality=args.quality,
                )

        if args.split in ("both", "train"):
            download_split_parallel(
                api=api,
                folder_name="train",
                hf_split="train",
                out_dir=args.out_dir,
                tmp_root=args.tmp_dir,
                all_wnids=all_wnids,
                sorted_wnids=sorted_wnids,
                target_label_ids=target_label_ids,
                workers=args.workers,
                start_shard=args.start_shard,
                max_images=args.max_train_images,
                state_path=state_path,
                completed_state=completed_state,
                short_side=args.short_side,
                quality=args.quality,
            )
    finally:
        shutil.rmtree(_XET_TMP_DIR, ignore_errors=True)
        try:
            if args.tmp_dir.exists() and not any(args.tmp_dir.iterdir()):
                args.tmp_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
