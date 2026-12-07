import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import timm
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models_list import ALL_CNN_MODELS

MANUAL = ROOT / "results" / "meta_manual.csv"
OUTPUT = ROOT / "results" / "meta.csv"
CACHE = ROOT / ".cache" / "timm_results-imagenet.csv"

TIMM_URL = (
    "https://raw.githubusercontent.com/huggingface/pytorch-image-models/"
    "main/results/results-imagenet.csv"
)
COLS = [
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


def load_timm_res() -> pd.DataFrame:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TIMM_URL, timeout=60) as r:
            CACHE.write_bytes(r.read())
    return pd.read_csv(CACHE)


def pick_top1(res: pd.DataFrame, tname: str) -> tuple[float, str, str]:
    rows = res[res["model"] == tname]
    if rows.empty:
        raise ValueError(f"{tname} introuvable dans results-imagenet.csv")

    nat = timm.get_pretrained_cfg(tname).input_size[-1]
    exact = rows[rows["img_size"] == nat]
    row = (exact if len(exact) else rows).iloc[0]
    src = f"timm results-imagenet.csv : {tname} @{int(row['img_size'])}px"
    warn = ""
    if int(row["img_size"]) != 224:
        warn = f"{tname} : ckpt {int(row['img_size'])}px vs eval 224px"
    return float(row["top1"]) / 100.0, src, warn


def inspect_mod(tname: str) -> tuple[float, int, int]:
    net = timm.create_model(tname, pretrained=False)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    convs = [
        m
        for name, m in net.named_modules()
        if isinstance(m, nn.Conv2d) and not name.startswith(("pre_logits", "head"))
    ]
    max_k = max(max(c.kernel_size) for c in convs)
    dw = int(any(c.groups == c.in_channels > 1 for c in convs))
    return params_m, int(max_k), dw


def build_meta() -> tuple[pd.DataFrame, list[str]]:
    man = pd.read_csv(MANUAL).set_index("model") if MANUAL.exists() else None
    res = load_timm_res()

    rows: list[dict] = []
    warns: list[str] = []
    for mod, info in ALL_CNN_MODELS.items():
        tname = info.get("timm_name")
        if man is not None and mod in man.index:
            it = man.loc[mod]
            rows.append(
                {
                    "model": mod,
                    "family": info["family"],
                    "recipe": info["recipe"],
                    "max_kernel": int(it["max_kernel"]),
                    "depthwise": int(it["depthwise"]),
                    "params_M": float(it["params_M"]),
                    "top1": float(it["top1"]),
                    "top1_source": it["top1_source"],
                    "timm_name": tname or "",
                }
            )
            continue

        if not tname:
            warns.append(f"{mod} : absent de timm et meta_manual.csv")
            continue

        params_m, max_k, dw = inspect_mod(tname)
        top1, src, w = pick_top1(res, tname)
        if w:
            warns.append(w)
        rows.append(
            {
                "model": mod,
                "family": info["family"],
                "recipe": info["recipe"],
                "max_kernel": max_k,
                "depthwise": dw,
                "params_M": round(params_m, 3),
                "top1": round(top1, 5),
                "top1_source": src,
                "timm_name": tname,
            }
        )

    return pd.DataFrame(rows, columns=COLS), warns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    meta, warns = build_meta()
    manq = set(ALL_CNN_MODELS) - set(meta["model"])
    if manq:
        warns.append(f"manquants : {sorted(manq)}")
    if not meta["top1"].between(0, 1).all():
        warns.append("top1 hors [0, 1]")

    if args.check:
        print(meta.to_string(index=False))
    else:
        meta.to_csv(OUTPUT, index=False)
        print(f"{OUTPUT} ok ({len(meta)} lignes)")

    if warns:
        print("\nWARNINGS :")
        for w in warns:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
