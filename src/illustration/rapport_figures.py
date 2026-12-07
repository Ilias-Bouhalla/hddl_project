"""Génère les deux figures synthétiques haute lisibilité du rapport exécutif INSA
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

import src.analysis as an
from src.testHypothese.rf_vs_depth_params import load_merged_data, partial_spearman

OUT_DIR = ROOT_DIR / "rapport" / "figures"

INSA_RED = "#D51F26"
INSA_DARK = "#18181B"
SLATE = "#64748B"
TEAL = "#0F766E"
AMBER = "#B45309"
LIGHT_BG = "#FAFAFA"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def make_fig1_observational(df: pd.DataFrame, ranks: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.15]}
    )

    # --- Panel A: Recipe (tv1 -> A1) vs Large Kernels ---
    order = [
        "bagnet9",
        "resnet50",
        "resnet50.a1_in1k",
        "replknet31b",
        "convnext_tiny.fb_in1k",
        "unireplknet_t",
    ]
    labels = [
        "BagNet-9\n(tv1, 1×1)",
        "ResNet-50\n(tv1, 3×3)",
        "ResNet-50\n(A1, 3×3)",
        "RepLKNet-31B\n(mod, 31×31)",
        "ConvNeXt-T\n(mod, 7×7)",
        "UniRepLK-T\n(mod, 13+dil)",
    ]
    sub = df.set_index("model").loc[order].reset_index()
    x = np.arange(len(sub))
    w = 0.36

    b1 = ax1.bar(
        x - w / 2, sub["shape_mrr"], width=w, color=INSA_DARK, label="Shape-Sens (MRR)", zorder=3
    )
    b2 = ax1.bar(
        x + w / 2, sub["texture_mrr"], width=w, color=INSA_RED, label="Texture-Sens (MRR)", zorder=3
    )

    for bar, col in ((b1, INSA_DARK), (b2, INSA_RED)):
        for rect in bar:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.016,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=col,
            )

    ax1.axvline(1.5, color=SLATE, linestyle=":", linewidth=1.1)
    ax1.annotate(
        "+0.22 MRR\n(méthode A1)",
        xy=(2 - w / 2, 0.82),
        xytext=(2.05, 0.93),
        fontsize=7.6,
        fontweight="bold",
        color=INSA_DARK,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": INSA_DARK, "lw": 1.0},
    )
    ax1.annotate(
        "+0.06 à +0.09 MRR (grands noyaux vs A1)",
        xy=(4.8, 0.89),
        xytext=(4.15, 0.97),
        fontsize=7.6,
        fontweight="bold",
        color=TEAL,
        ha="center",
    )

    _style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Sensibilité MRR (1 000 classes, 224×224)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. Effet de la méthode d'entraînement vs grands noyaux", fontsize=9.8, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # --- Panel B: ERF r50 vs Shape-Sens & Texture-Sens across the 21 CNNs ---
    ci_cls = an.bootstrap_ci(ranks, level="class", B=1000, seed=0).set_index("model")
    tv1 = df[df["recipe"] == "tv1"]
    mod = df[df["recipe"] == "modern"]

    ax2.scatter(
        tv1["erf_r50_px"],
        tv1["shape_mrr"],
        color=INSA_DARK,
        marker="o",
        s=58,
        label=f"Forme — recette classique tv1 (n={len(tv1)})",
        zorder=4,
    )
    ax2.scatter(
        mod["erf_r50_px"],
        mod["shape_mrr"],
        color=INSA_RED,
        marker="s",
        s=68,
        label=f"Forme — recette moderne (n={len(mod)})",
        zorder=5,
    )
    ax2.scatter(
        df["erf_r50_px"],
        df["texture_mrr"],
        color=SLATE,
        marker="^",
        s=38,
        alpha=0.55,
        label="Texture — 21 CNN (tendance décroissante)",
        zorder=3,
    )

    annots = {
        "bagnet9": (3, -2, "BagNet-9*"),
        "bagnet33": (4, -3, "BagNet-33*"),
        "vgg11_bn": (-42, 4, "VGG-11"),
        "alexnet": (4, -8, "AlexNet"),
        "vgg19_bn": (4, 3, "VGG-19"),
        "resnet50": (-48, -9, "ResNet-50"),
        "inception_v3": (4, 3, "Inception-v3*"),
        "mobilenet_v2": (4, -6, "MobNetV2"),
        "mobilenetv3_large_100.ra_in1k": (-54, 4, "MobNetV3"),
        "resnet50.a1_in1k": (-58, -3, "ResNet-50 A1"),
        "convnext_tiny.fb_in1k": (5, -2, "ConvNeXt-T*"),
        "replknet31b": (5, -10, "RepLKNet-31B"),
        "unireplknet_t": (-12, 7, "UniRepLKNet-T*"),
    }
    for _, r in df.iterrows():
        m = r["model"]
        if m in annots:
            dx, dy, txt = annots[m]
            col = INSA_RED if r["recipe"] == "modern" else INSA_DARK
            ax2.annotate(
                txt,
                (r["erf_r50_px"], r["shape_mrr"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.0,
                color=col,
                fontweight="bold" if "*" in txt else "normal",
            )

    _ = ci_cls
    box_txt = (
        "21 CNN ImageNet-1K (3 000 img forme + 3 000 texture)\n"
        "ERF mesuré sur 100 images fixes (r50 ∈ [2.3, 66.6 px])\n"
        "• Bootstrap IC 95 % par classe (10 classes/pôle, ×12 vs image) :\n"
        "  BagNets/VGG < 0 (texture) | ConvNeXt-T, UniRepLK-T > 0 (forme)"
    )
    ax2.text(
        0.03,
        0.97,
        box_txt,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": LIGHT_BG, "edgecolor": "#CBD5E1"},
        zorder=6,
    )

    _style_ax(ax2)
    ax2.grid(axis="x", linestyle=":", alpha=0.35, color="#CBD5E1")
    ax2.set_xlim(0, 76)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Champ réceptif effectif central — ERF r50 (px)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Sensibilité MRR", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. ERF r50 face aux sensibilités sur les 21 CNN (* IC 95 % classe ≠ 0)", fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.tight_layout(pad=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2_confounders_and_causal(df: pd.DataFrame, causal: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.35), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.22]}
    )

    # --- Panel A: Partial Spearman correlations controlling confounders ---
    tv1 = df[df["recipe"] == "tv1"].copy()
    specs = [
        (
            "ERF r50 | prof., params\n(tv1 homogène, n=16)",
            partial_spearman(tv1, "erf_r50_px", "shape_mrr", ["depth", "params_M"])[0],
            partial_spearman(tv1, "erf_r50_px", "texture_mrr", ["depth", "params_M"])[0],
        ),
        (
            "ERF r50 | recette, prof.,\nparams (tous, n=21)",
            partial_spearman(df, "erf_r50_px", "shape_mrr", ["is_modern", "depth", "params_M"])[0],
            partial_spearman(df, "erf_r50_px", "texture_mrr", ["is_modern", "depth", "params_M"])[0],
        ),
        (
            "ERF r50 | Top-1\n(tous mélangés, n=21)",
            an.partial_spearman(df["erf_r50_px"], df["shape_mrr"], df["top1"]),
            an.partial_spearman(df["erf_r50_px"], df["texture_mrr"], df["top1"]),
        ),
        (
            "Depthwise | recette,\nERF, prof., params (n=21)",
            partial_spearman(df, "is_depthwise", "shape_mrr", ["is_modern", "erf_r90_px", "depth", "params_M"])[0],
            partial_spearman(df, "is_depthwise", "texture_mrr", ["is_modern", "erf_r90_px", "depth", "params_M"])[0],
        ),
    ]

    labels = [s[0] for s in specs]
    s_vals = [s[1] for s in specs]
    t_vals = [s[2] for s in specs]
    x = np.arange(len(specs))
    w = 0.35

    b1 = ax1.bar(x - w / 2, s_vals, width=w, color=INSA_DARK, label="ρ partiel Shape-Sens", zorder=3)
    b2 = ax1.bar(x + w / 2, t_vals, width=w, color=INSA_RED, label="ρ partiel Texture-Sens", zorder=3)
    ax1.axhline(0, color=INSA_DARK, linewidth=0.9)

    for bar, col in ((b1, INSA_DARK), (b2, INSA_RED)):
        for rect in bar:
            v = rect.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.03 if v >= 0 else -0.03
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                v + off,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=7.7,
                fontweight="bold",
                color=col,
            )

    _style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3)
    ax1.set_ylim(-1.02, 1.08)
    ax1.set_ylabel("Corrélation partielle de Spearman (ρ)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. Isolation statistique des facteurs confondants", fontsize=9.8, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # --- Panel B: Causal from-scratch MicroConvNeXt (R1..R6) ---
    c = causal.sort_values("run_id").reset_index(drop=True)
    run_labels = [
        "R1\n3×3 DW\n(r90=72)",
        "R2\n7×7 DW\n(r90=103)",
        "R3\n13×13 DW\n(r90=103)",
        "R4\n31×31 DW\n(r90=104)",
        "R5\n3×3 dil. d=6\n(r90=106)",
        "R6\n3×3 Dense\n(r90=73)",
    ]
    xc = np.arange(len(c))
    wc = 0.27

    bs = ax2.bar(xc - wc, c["shape_mrr"], width=wc, color=INSA_DARK, label="Shape-Sens (MRR)", zorder=3)
    bt = ax2.bar(xc, c["texture_mrr"], width=wc, color=INSA_RED, label="Texture-Sens (MRR)", zorder=3)
    bp = ax2.bar(xc + wc, c["shape_pref"], width=wc, color=TEAL, label="Shape-Pref = S/(S+T)", zorder=3)

    for bar, col in ((bs, INSA_DARK), (bt, INSA_RED), (bp, TEAL)):
        for rect in bar:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.011,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=col,
            )

    for idx_r, row in c.iterrows():
        ax2.text(
            idx_r,
            0.025,
            f"val {row['val_acc']*100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#334155", "edgecolor": "none", "alpha": 0.85},
            zorder=5,
        )

    _style_ax(ax2)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(run_labels, fontsize=7.4)
    ax2.set_ylim(0, 0.79)
    ax2.set_ylabel("Scores sur ImageNet-100-RB (recette gelée, 60 ép.)", fontsize=8.6, fontweight="bold")
    ax2.set_title("B. Validation causale from scratch — ConvNeXtMicro (R1 à R6)", fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    df = load_merged_data()
    ranks = pd.read_csv(ROOT_DIR / "results" / "ranks.csv")
    causal = pd.read_csv(ROOT_DIR / "results" / "causal" / "causal_results.csv")

    f1 = OUT_DIR / "fig1_insa_observational.png"
    f2 = OUT_DIR / "fig2_insa_confounders_causal.png"
    make_fig1_observational(df, ranks, f1)
    make_fig2_confounders_and_causal(df, causal, f2)
    print(f"Figures générées :\n  - {f1}\n  - {f2}")


if __name__ == "__main__":
    main()
