"""Évalue les checkpoints causaux (R1..R6) sur :
1. REFINED-BIAS (MRR sur les 100 classes d'ImageNet-100-RB, redimensionné à --img-size),
2. ERF (r50, r90) mesuré sur le même jeu de 100 images fixes via NormalizedModel.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RB_DIR = ROOT_DIR / "third_party" / "refined-bias" / "refined_bias"
for p in (ROOT_DIR, RB_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models.model_zoo import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    NormalizedModel,
)

from src.erf import build_erf_loader, compute_erf_map, erf_radii, save_erf_heatmap
from src.train.convnext_micro import RUN_CONFIGS, build_convnext_micro, theoretical_rf
from src.train.prepare_imagenet100_rb import (
    REFINED_BIAS_SHAPE_WNIDS,
    REFINED_BIAS_TEXTURE_WNIDS,
)


def load_causal_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[NormalizedModel, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    raw = build_convnext_micro(ckpt["run_id"], num_classes=len(ckpt["classes"]))
    raw.load_state_dict(ckpt["model_state"], strict=True)
    model = NormalizedModel(raw, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD).to(device).eval()
    return model, ckpt


@torch.no_grad()
def eval_refined_bias_100(
    model: torch.nn.Module,
    wnids: list[str],
    cue: str,
    img_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> float:
    wnid_map = REFINED_BIAS_SHAPE_WNIDS if cue == "shape" else REFINED_BIAS_TEXTURE_WNIDS
    idx_to_rb = [wnid_map.get(w, w) for w in wnids]

    ds_dir = RB_DIR / "datasets" / f"refined_bias_{cue}"
    tf = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])
    ds = datasets.ImageFolder(ds_dir, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    rr_vals: list[float] = []
    for images, target_ids in loader:
        probs = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
        order = np.argsort(-probs, axis=1)
        for row_ord, tid in zip(order, target_ids.tolist()):
            target_cls = ds.classes[tid]
            for rank, idx in enumerate(row_ord, start=1):
                if idx_to_rb[idx] == target_cls:
                    rr_vals.append(1.0 / rank)
                    break
    return float(np.mean(rr_vals))


def evaluate_checkpoints(
    ckpt_paths: list[Path],
    out_csv: Path,
    img_size: int = 160,
    plot_erf: bool = False,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    erf_loader = build_erf_loader(batch_size=4)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = out_csv.parent / "erf_figures"

    rows: list[dict] = []
    for ckpt_path in ckpt_paths:
        model, ckpt = load_causal_checkpoint(ckpt_path, device)
        run_id = ckpt["run_id"]
        wnids = ckpt["classes"]

        shape_mrr = eval_refined_bias_100(model, wnids, "shape", img_size, device)
        texture_mrr = eval_refined_bias_100(model, wnids, "texture", img_size, device)
        shape_pref = shape_mrr / (shape_mrr + texture_mrr)

        erf_map, _ = compute_erf_map(model, erf_loader, device=device)
        r50, r90 = erf_radii(erf_map)
        if plot_erf:
            save_erf_heatmap(erf_map, f"{run_id}_seed{ckpt['seed']}", r50, r90, out_dir=fig_dir)

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        row = {
            "run_id": run_id,
            "seed": ckpt["seed"],
            "description": RUN_CONFIGS[run_id].description,
            "params_M": f"{n_params:.2f}",
            "rf_theo_px": theoretical_rf(RUN_CONFIGS[run_id]),
            "val_acc": f"{ckpt['val_acc']:.4f}",
            "erf_r50_px": f"{r50:.2f}",
            "erf_r90_px": f"{r90:.2f}",
            "shape_mrr": f"{shape_mrr:.4f}",
            "texture_mrr": f"{texture_mrr:.4f}",
            "shape_pref": f"{shape_pref:.4f}",
        }
        rows.append(row)
        print(
            f"{run_id} (seed={ckpt['seed']}) | val={ckpt['val_acc']*100:.1f}% | "
            f"Shape={shape_mrr:.4f} | Texture={texture_mrr:.4f} | Pref={shape_pref:.3f} | "
            f"ERF r50={r50:.1f} r90={r90:.1f}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Résultats causaux sauvegardés dans : {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/causal"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/causal/causal_results.csv"))
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--plot-erf", action="store_true")
    args = parser.parse_args()

    ckpts = sorted(args.ckpt_dir.glob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"Aucun checkpoint .pt trouvé dans {args.ckpt_dir}")
    evaluate_checkpoints(ckpts, args.out_csv, img_size=args.img_size, plot_erf=args.plot_erf)


if __name__ == "__main__":
    main()
