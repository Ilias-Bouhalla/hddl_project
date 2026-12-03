from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG_OUT = RES / "figures" / "fig_h3_cue_vs_rb.png"


def boot_tau(x, y, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        t, _ = kendalltau(x[idx], y[idx])
        if not np.isnan(t):
            vals.append(t)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    cc = pd.read_csv(RES / "cue_conflict.csv")
    rb = pd.read_csv(RES / "models_summary.csv")
    df = cc.merge(rb, on="model", how="inner")

    df["rg_cc"] = df["shape_bias"].rank(ascending=False).astype(int)
    df["rg_rb"] = df["shape_pref"].rank(ascending=False).astype(int)
    df["d_rg"] = df["rg_cc"] - df["rg_rb"]

    cols = ["model", "family", "recipe", "erf_r50_px", "shape_bias", "shape_pref", "rg_cc", "rg_rb", "d_rg"]
    print(f"=== COMPARAISON CUE-CONFLICT vs REFINED-BIAS (n={len(df)}) ===")
    print(df[cols].sort_values("rg_cc").to_string(index=False))

    for nom, sub in [("TOUS", df), ("SANS BAGNET", df[df["family"] != "bagnet"])]:
        tau, p_t = kendalltau(sub["shape_bias"], sub["shape_pref"])
        lo, hi = boot_tau(sub["shape_bias"], sub["shape_pref"])
        rho, p_r = spearmanr(sub["shape_bias"], sub["shape_pref"])
        tau_erf, _ = kendalltau(sub["shape_bias"], sub["erf_r50_px"])
        print(
            f"\n[{nom} n={len(sub)}] "
            f"tau(cc, rb_pref)={tau:+.3f} IC95[{lo:+.3f}, {hi:+.3f}] (p={p_t:.3g}) | "
            f"spearman={rho:+.3f} (p={p_r:.3g}) | tau(cc, erf_r50)={tau_erf:+.3f}"
        )

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    coul = {
        "bagnet": "#b45309",
        "alexnet": "#64748b",
        "vgg": "#7c3aed",
        "resnet": "#1d4ed8",
        "inception": "#0f766e",
        "depthwise_3x3": "#059669",
        "large_k": "#dc2626",
    }
    for fam, grp in df.groupby("family"):
        ax.scatter(grp["shape_bias"], grp["shape_pref"], label=fam, s=70, color=coul.get(fam, "#333"), alpha=0.9)
    for _, r in df.iterrows():
        ax.annotate(r["model"], (r["shape_bias"], r["shape_pref"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

    tau_all, _ = kendalltau(df["shape_bias"], df["shape_pref"])
    lo_all, hi_all = boot_tau(df["shape_bias"], df["shape_pref"])
    nb = df[df["family"] != "bagnet"]
    tau_nb, _ = kendalltau(nb["shape_bias"], nb["shape_pref"])

    ax.axhline(0.5, color="#94a3b8", ls="--", lw=1)
    ax.axvline(0.5, color="#94a3b8", ls="--", lw=1)
    ax.set_xlabel("Cue-Conflict : Shape Bias (Geirhos et al.)")
    ax.set_ylabel("REFINED-BIAS : Shape Preference")
    ax.set_title(f"H3 : Cue-Conflict vs REFINED-BIAS (n={len(df)})\nKendall tau = {tau_all:.3f} IC95[{lo_all:.2f}, {hi_all:.2f}] | sans BagNet = {tau_nb:.3f}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=150)
    print(f"\nFigure sauvee : {FIG_OUT}")


if __name__ == "__main__":
    main()
