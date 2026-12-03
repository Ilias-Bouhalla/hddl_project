import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import kendalltau, spearmanr
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_interface import get_model
from models_list import ALL_CNN_MODELS

STIM_DIR = ROOT / ".cache" / "texture-vs-shape" / "stimuli" / "style-transfer-preprocessed-512"
WNID_FILE = ROOT / "third_party" / "refined-bias" / "refined_bias" / "decision_mapping" / "imagenet_categories.txt"
HC_FILE = ROOT / ".cache" / "human_categories.py"
OUT_CSV = ROOT / "results" / "cue_conflict.csv"

CATS = sorted([
    "knife", "keyboard", "elephant", "bicycle", "airplane",
    "clock", "oven", "chair", "bear", "boat", "cat",
    "bottle", "truck", "car", "bird", "dog",
])


def load_cat_idx() -> dict[str, list[int]]:
    ns = {}
    code = HC_FILE.read_text(encoding="utf-8")
    code = code.replace("from . import wordnet_functions as wf", "")
    exec(code, ns)
    hc = ns["HumanCategories"]
    wnids = [l.strip().split()[0] for l in WNID_FILE.read_text().splitlines() if l.strip()]
    out = {}
    for c in CATS:
        s = getattr(hc, c)
        out[c] = [i for i, w in enumerate(wnids) if w in s]
    return out


class CueDS(Dataset):
    def __init__(self, root: Path):
        self.items = []
        rx = re.compile(r"^([a-z]+)\d+-([a-z]+)\d+\.png$")
        for p in sorted(root.rglob("*.png")):
            m = rx.match(p.name)
            if not m:
                continue
            sh, tx = m.group(1), m.group(2)
            if sh != tx and sh in CATS and tx in CATS:
                self.items.append((p, sh, tx))
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, sh, tx = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.tf(img), sh, tx


def eval_mod(nom: str, loader: DataLoader, cat_idx: dict[str, list[int]], dev: str) -> dict:
    t0 = time.time()
    mod = get_model(nom, device=dev)
    nb_sh, nb_tx, nb_tot = 0, 0, 0
    with torch.no_grad():
        for x, shs, txs in loader:
            logits = mod(x.to(dev))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            scores = np.stack([probs[:, cat_idx[c]].mean(axis=1) for c in CATS], axis=1)
            preds = [CATS[j] for j in scores.argmax(axis=1)]
            for pr, sh, tx in zip(preds, shs, txs):
                nb_tot += 1
                if pr == sh:
                    nb_sh += 1
                elif pr == tx:
                    nb_tx += 1
    sb = nb_sh / (nb_sh + nb_tx) if (nb_sh + nb_tx) > 0 else float("nan")
    dt = time.time() - t0
    return {
        "model": nom,
        "n_conflict": nb_tot,
        "n_shape": nb_sh,
        "n_texture": nb_tx,
        "acc_cue": round((nb_sh + nb_tx) / nb_tot, 4),
        "shape_bias": round(sb, 4),
        "sec": round(dt, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        _orig_load = torch.load
        def _cpu_load(*a, **kw):
            if kw.get("map_location") is None:
                kw["map_location"] = "cpu"
            return _orig_load(*a, **kw)
        torch.load = _cpu_load

    cat_idx = load_cat_idx()
    ds = CueDS(STIM_DIR)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.workers)

    if args.models:
        cibles = args.models
    else:
        cibles = [m for m, info in ALL_CNN_MODELS.items() if info["source"] != "local_ckpt"]

    rows = []
    if OUT_CSV.exists():
        prev = pd.read_csv(OUT_CSV)
        rows = prev.to_dict("records")
        deja = set(prev["model"])
    else:
        deja = set()

    for m in cibles:
        if m in deja:
            print(f"[skip] {m}")
            continue
        r = eval_mod(m, loader, cat_idx, dev)
        rows.append(r)
        print(f"{r['model']:30s} | shape_bias={r['shape_bias']:.4f} | sh={r['n_shape']:4d} tx={r['n_texture']:4d} | {r['sec']}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)


if __name__ == "__main__":
    main()
