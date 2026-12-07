"""Génère deux figures simples et lisibles pour le rapport INSA
directement à partir des résultats consolidés dans results/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.testHypothese.rf_vs_depth_params import load_merged_data

OUT_DIR = ROOT_DIR / "rapport" / "figures"

INSA_RED = "#D51F26"
INSA_DARK = "#1F2937"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def make_fig1_recette(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=220)

    order = [
        "resnet50",
        "resnet50.a1_in1k",
        "replknet31b",
        "convnext_tiny.fb_in1k",
        "unireplknet_t",
    ]
    labels = [
        "ResNet-50\n(tv1)",
        "ResNet-50\n(A1)",
        "RepLKNet\n(31×31)",
        "ConvNeXt\n(7×7)",
        "UniRepLK\n(13×13)",
    ]
    sub = df.set_index("model").loc[order].reset_index()
    x = np.arange(len(sub))
    w = 0.36

    b1 = ax.bar(x - w / 2, sub["shape_mrr"], width=w, color=INSA_DARK, label="Shape-Sens", zorder=3)
    b2 = ax.bar(x + w / 2, sub["texture_mrr"], width=w, color=INSA_RED, label="Texture-Sens", zorder=3)

    for bar, col in ((b1, INSA_DARK), (b2, INSA_RED)):
        for rect in bar:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=col,
            )

    ax.axvline(0.5, color="#64748B", linestyle=":", linewidth=1.2)
    _style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.tick_params(axis="y", labelsize=9.2)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("MRR (REFINED-BIAS)", fontsize=9.8)
    ax.legend(loc="upper left", fontsize=9.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2_causal(causal: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=220)

    c = causal.sort_values("run_id").reset_index(drop=True)
    labels = [
        "R1\n3×3 DW",
        "R2\n7×7 DW",
        "R3\n13×13 DW",
        "R4\n31×31 DW",
        "R5\n3×3 dil.",
        "R6\n3×3 Dense",
    ]
    x = np.arange(len(c))
    w = 0.36

    b1 = ax.bar(x - w / 2, c["shape_mrr"], width=w, color=INSA_DARK, label="Shape-Sens", zorder=3)
    b2 = ax.bar(x + w / 2, c["texture_mrr"], width=w, color=INSA_RED, label="Texture-Sens", zorder=3)

    for bar, col in ((b1, INSA_DARK), (b2, INSA_RED)):
        for rect in bar:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.014,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=col,
            )

    _style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.tick_params(axis="y", labelsize=9.2)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("MRR (ImageNet-100-RB)", fontsize=9.8)
    ax.legend(loc="upper right", fontsize=9.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    df = load_merged_data()
    causal = pd.read_csv(ROOT_DIR / "results" / "causal" / "causal_results.csv")

    f1 = OUT_DIR / "fig1_recette_noyaux.png"
    f2 = OUT_DIR / "fig2_causal.png"
    make_fig1_recette(df, f1)
    make_fig2_causal(causal, f2)
    print(f"Figures générées :\n  - {f1}\n  - {f2}")


if __name__ == "__main__":
    main()
