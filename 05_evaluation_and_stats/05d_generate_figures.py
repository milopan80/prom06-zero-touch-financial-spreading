import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/nvme/prom06_final_deliverable")
SUM_DIR = ROOT / "outputs/summary_tables"
FIG_DIR = ROOT / "outputs/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ARM_ORDER = [
    "gemini_flash",
    "gpt4o",
    "base_zeroshot",
    "qlora_v2",
    "qlora_v3",
    "qlora_v2_unconstrained",
]
ARM_LABELS = {
    "gemini_flash": "Gemini 3.5\nFlash-Lite",
    "gpt4o": "GPT-4o\n(2024-08-06)",
    "base_zeroshot": "Llama-3 8B\nZero-Shot+GBNF",
    "qlora_v2": "QLoRA v2\n+GBNF",
    "qlora_v3": "QLoRA v3\n+GBNF",
    "qlora_v2_unconstrained": "QLoRA v2\nUnconstrained",
}

def main():
    pareto = json.load(open(SUM_DIR / "hybrid_router_pareto_holdout100.json"))
    scale = json.load(open(SUM_DIR / "unit_scale_ablation_holdout100.json"))["results"]
    scale_map = {r["arm"]: r for r in scale}

    # Verified locked Stage 2 leaderboard metrics (N = 100, Tol <= £2)
    f1_map = {"gemini_flash": 83.58, "gpt4o": 81.07, "base_zeroshot": 65.82, "qlora_v2": 54.03, "qlora_v3": 48.23, "qlora_v2_unconstrained": 27.98}
    kf1_map = {"gemini_flash": 95.21, "gpt4o": 94.35, "base_zeroshot": 94.28, "qlora_v2": 93.36, "qlora_v3": 92.38, "qlora_v2_unconstrained": 54.26}
    gp_map = {"gemini_flash": 96.77, "gpt4o": 96.79, "base_zeroshot": 77.50, "qlora_v2": 58.13, "qlora_v3": 43.75, "qlora_v2_unconstrained": 60.71}
    bs_map = {"gemini_flash": 97.75, "gpt4o": 96.27, "base_zeroshot": 88.65, "qlora_v2": 79.17, "qlora_v3": 83.11, "qlora_v2_unconstrained": 84.72}

    # --- FIG 1: Multi-Arm F1-micro, Key-F1, and Accounting Identities ---
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    x = np.arange(len(ARM_ORDER))
    w = 0.20

    f1_vals = [f1_map[a] for a in ARM_ORDER]
    kf1_vals = [kf1_map[a] for a in ARM_ORDER]
    gp_vals = [gp_map[a] for a in ARM_ORDER]
    bs_vals = [bs_map[a] for a in ARM_ORDER]

    b1 = ax.bar(x - 1.5*w, f1_vals, w, label="Strict Value F1-micro (%)", color="#1f4e79")
    b2 = ax.bar(x - 0.5*w, kf1_vals, w, label="Schema Key-F1 (%)", color="#5b9bd5")
    b3 = ax.bar(x + 0.5*w, gp_vals, w, label="Gross Profit Identity (%)", color="#ed7d31")
    b4 = ax.bar(x + 1.5*w, bs_vals, w, label="Balance Sheet Identity (%)", color="#70ad47")

    ax.axhline(87.37, color="#c00000", linestyle="--", linewidth=1.3, label="Stage 1 Optical Ceiling (87.37%, ±£2)")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in ARM_ORDER])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Score (%)")
    ax.set_title("Stage 2 UK FRS 102 Benchmark: Strict Value F1, Schema Key-F1 & Accounting Identities (N = 100)")
    ax.legend(ncol=3, loc="upper center", frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIG_DIR / "fig1_multiarm_f1_and_identities.png")
    plt.close(fig)

    # --- FIG 2: 6-Class Error Taxonomy Breakdown ---
    err_data = {
        "gemini_flash":           {"value_or_ocr_error": 268,  "omission_fn": 235,  "structural_drop_fn": 0,    "hallucination_fp": 90,  "scale_1000_error": 102, "sign_error": 19, "column_shift_cy_py": 6},
        "gpt4o":                  {"value_or_ocr_error": 299,  "omission_fn": 305,  "structural_drop_fn": 0,    "hallucination_fp": 74,  "scale_1000_error": 107, "sign_error": 31, "column_shift_cy_py": 8},
        "base_zeroshot":          {"value_or_ocr_error": 810,  "omission_fn": 198,  "structural_drop_fn": 0,    "hallucination_fp": 199, "scale_1000_error": 92,  "sign_error": 55, "column_shift_cy_py": 30},
        "qlora_v2":               {"value_or_ocr_error": 1157, "omission_fn": 304,  "structural_drop_fn": 0,    "hallucination_fp": 146, "scale_1000_error": 65,  "sign_error": 92, "column_shift_cy_py": 19},
        "qlora_v3":               {"value_or_ocr_error": 1285, "omission_fn": 369,  "structural_drop_fn": 0,    "hallucination_fp": 142, "scale_1000_error": 92,  "sign_error": 82, "column_shift_cy_py": 22},
        "qlora_v2_unconstrained": {"value_or_ocr_error": 574,  "omission_fn": 1019, "structural_drop_fn": 1134, "hallucination_fp": 64,  "scale_1000_error": 29,  "sign_error": 19, "column_shift_cy_py": 15},
    }
    err_keys = [
        ("value_or_ocr_error", "Value / Digit Drift", "#1f4e79"),
        ("omission_fn", "Omission (FN)", "#ed7d31"),
        ("structural_drop_fn", "Structural Drop (Schema Fail)", "#c00000"),
        ("hallucination_fp", "Hallucination (FP)", "#7030a0"),
        ("scale_1000_error", "£'000 Scale Error", "#ffc000"),
        ("sign_error", "Sign Error", "#5b9bd5"),
        ("column_shift_cy_py", "CY/PY Column Shift", "#70ad47"),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    y = np.arange(len(ARM_ORDER))
    left = np.zeros(len(ARM_ORDER))
    for k, lbl, col in err_keys:
        vals = np.array([err_data[a][k] for a in ARM_ORDER])
        ax.barh(y, vals, left=left, label=lbl, color=col, height=0.58)
        left += vals
    for i, total in enumerate(left):
        ax.text(total + 35, i, f"{int(total):,}", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABELS[a].replace("\n", " ") for a in ARM_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Total Error Instances Across N = 100 Filings (21 Keys × CY/PY)")
    ax.set_title("Forensic Error Taxonomy Decomposition Across Experimental Arms")
    ax.set_xlim(0, 3250)
    ax.legend(ncol=2, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(FIG_DIR / "fig2_error_taxonomy_breakdown.png")
    plt.close(fig)

    # --- FIG 3: Hybrid Identity-Gated Router Pareto Frontier ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    fig.subplots_adjust(wspace=0.26)
    costs = [r["cost_per_1k_usd"] for r in pareto]
    lats = [r["mean_latency_s"] for r in pareto]
    f1s = [r["f1_micro_pct"] for r in pareto]
    short_lbls = ["Local Only\n(100% Local)", "Identity-Fail\n(57% Local)", "Multi-Chunk\n(45% Local)", "ID + Chunk\n(32% Local)", "Cloud Only\n(0% Local)"]
    cols = ["#5b9bd5", "#70ad47", "#ffc000", "#c00000", "#1f4e79"]

    ax1.plot(costs, f1s, color="#888888", linestyle="--", linewidth=1.2, zorder=1)
    offsets_a = [(0.14, 0.8), (0.14, -2.6), (0.14, -2.8), (-0.88, 1.3), (-0.65, 1.1)]
    for c, f, l, col, (dx, dy) in zip(costs, f1s, short_lbls, cols, offsets_a):
        ax1.scatter(c, f, s=110, color=col, zorder=3, edgecolors="black", linewidth=0.7)
        ax1.annotate(f"{l}\n{f:.2f}%", (c, f), xytext=(c + dx, f + dy), fontsize=8,
                     bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85))
    ax1.set_xlabel("Marginal Cloud API Cost ($ per 1,000 Filings)")
    ax1.set_ylabel("Strict Value F1-micro (%)")
    ax1.set_title("(a) Cost–Accuracy Pareto Frontier")
    ax1.set_xlim(-0.2, 3.9)
    ax1.set_ylim(63, 88)
    ax1.grid(alpha=0.25)

    ax2.plot(lats, f1s, color="#888888", linestyle="--", linewidth=1.2, zorder=1)
    offsets_b = [(-11.5, 1.0), (-11.0, 1.8), (1.8, -2.5), (1.8, 1.2), (1.8, -0.6)]
    for lt, f, l, col, (dx, dy) in zip(lats, f1s, short_lbls, cols, offsets_b):
        ax2.scatter(lt, f, s=110, color=col, zorder=3, edgecolors="black", linewidth=0.7)
        ax2.annotate(f"{l}\n{lt:.2f}s", (lt, f), xytext=(lt + dx, f + dy), fontsize=8,
                     bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85))
    ax2.set_xlabel("Mean Stage 2 Inference Latency (seconds / filing)")
    ax2.set_ylabel("Strict Value F1-micro (%)")
    ax2.set_title("(b) Latency–Accuracy Pareto Frontier")
    ax2.set_xlim(0, 41)
    ax2.set_ylim(63, 88)
    ax2.grid(alpha=0.25)

    fig.suptitle("Deterministic Hybrid Identity-Gated Router Pareto Analysis (N = 100)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig3_hybrid_router_pareto.png")
    plt.close(fig)

    # --- FIG 4: GBNF Ablation & QLoRA Negative Transfer ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.subplots_adjust(wspace=0.28)
    metrics = ["DOC-micro\n(%)", "Strict F1\n(%)", "Composite\nS(0.2) (%)"]
    on_vals = [100.0, 54.03, 54.03]
    off_vals = [67.0, 27.98, 21.38]
    xm = np.arange(len(metrics))
    b_on = ax1.bar(xm - 0.18, on_vals, 0.34, label="GBNF FSA ON (36.33s, 6.48 GB)", color="#1f4e79")
    b_off = ax1.bar(xm + 0.18, off_vals, 0.34, label="GBNF FSA OFF (20.80s, 6.48 GB)", color="#c00000")
    for bars in (b_on, b_off):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) GBNF Grammar Ablation\n(Wilcoxon p = 3.00e-11, d = +0.78)")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    sft_arms = ["Base Zero-Shot\n+GBNF", "QLoRA v2\n+GBNF", "QLoRA v3\n+GBNF"]
    sft_f1 = [65.82, 54.03, 48.23]
    sft_gp = [77.50, 58.13, 43.75]
    xs = np.arange(len(sft_arms))
    ax2.plot(xs, sft_f1, marker="o", linewidth=2.4, markersize=8, color="#1f4e79", label="Strict Value F1-micro (%)")
    ax2.plot(xs, sft_gp, marker="s", linewidth=2.4, markersize=8, color="#ed7d31", linestyle="--", label="Gross Profit Identity (%)")

    # Non-overlapping value labels
    f1_dy = [-4.2, -4.2, +2.6]
    gp_dy = [+2.4, +2.4, -4.5]
    for i, (f, g, df, dg) in enumerate(zip(sft_f1, sft_gp, f1_dy, gp_dy)):
        ax2.text(i, f + df, f"{f:.2f}%", ha="center", fontsize=8.5, color="#1f4e79", fontweight="bold")
        ax2.text(i, g + dg, f"{g:.2f}%", ha="center", fontsize=8.5, color="#ed7d31", fontweight="bold")

    ax2.annotate("−11.18 pp\n(p = 3.84e-12, d = 0.92)", xy=(0.5, 59.9), xytext=(1.35, 73.5), fontsize=8.2, ha="center",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc"),
                 arrowprops=dict(arrowstyle="->", color="#444444"))
    ax2.set_xticks(xs)
    ax2.set_xticklabels(sft_arms)
    ax2.set_xlim(-0.3, 2.3)
    ax2.set_ylim(34, 88)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Negative Transfer / Numerical\nAlignment Tax in QLoRA SFT")
    ax2.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.savefig(FIG_DIR / "fig4_gbnf_and_sft_ablation.png")
    plt.close(fig)

    # --- FIG 5: Unit-Scale Recovery & Stratification Forensics ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.subplots_adjust(wspace=0.26)
    s_arms = ["gemini_flash", "gpt4o", "base_zeroshot", "qlora_v2", "qlora_v3"]
    s_lbls = ["Gemini\nFlash", "GPT-4o", "Base\nZero-Shot", "QLoRA\nv2", "QLoRA\nv3"]
    xs = np.arange(len(s_arms))
    w = 0.25
    raw_v = [scale_map[a]["raw_f1_pct"] for a in s_arms]
    reg_v = [scale_map[a]["regex_f1_pct"] for a in s_arms]
    ora_v = [scale_map[a]["oracle_f1_pct"] for a in s_arms]

    ax1.bar(xs - w, raw_v, w, label="Raw Unscaled", color="#5b9bd5")
    ax1.bar(xs, reg_v, w, label="Naive Post-OCR Regex", color="#c00000")
    b_o = ax1.bar(xs + w, ora_v, w, label="Oracle £'000 Ceiling", color="#70ad47")
    for bar in b_o:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax1.axhline(87.37, color="#333333", linestyle=":", linewidth=1.2, label="Stage 1 Optical Ceiling (87.37%)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(s_lbls)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Strict Value F1-micro (%)")
    ax1.set_title("(a) £'000 Unit-Scale Recovery\n(EasyOCR Glyph-Corruption Effect)")
    ax1.legend(ncol=2, loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25)

    strata_lbls = ["Single-Chunk\n(N=45)", "Multi-Chunk\n(N=55)", "Standalone\n(N=74)", "Group s.408\n(N=26)"]
    q_str = [65.12, 47.37, 57.94, 44.63]
    g_str = [86.16, 81.99, 86.28, 77.01]
    xt = np.arange(len(strata_lbls))
    b_g = ax2.bar(xt - 0.18, g_str, 0.34, label="Gemini 3.5 Flash-Lite", color="#1f4e79")
    b_q = ax2.bar(xt + 0.18, q_str, 0.34, label="QLoRA v2 + GBNF", color="#ed7d31")
    for bars in (b_g, b_q):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(strata_lbls)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Strict Value F1-micro (%)")
    ax2.set_title("(b) Context Fragmentation &\nUK s.408 Group Penalty")
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(FIG_DIR / "fig5_unit_scale_and_stratification.png")
    plt.close(fig)

    print("Regenerated 5 clean 300 DPI figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("fig*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
