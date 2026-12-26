import csv, json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/mnt/nvme/prom06_final_deliverable")
POS_KEYS = {
    "cost_of_sales", "administrative_expenses", "tangible_assets",
    "creditors_due_within_one_year", "creditors_after_one_year",
    "trade_creditors", "bank_borrowings",
}
SEED = 3407
N_BOOT = 10000

def clean(v):
    if v in (None, "", 0, 0.0):
        return None
    try:
        x = float(v)
        return None if x == 0.0 else x
    except Exception:
        return None

def identity_failed(parsed):
    if not isinstance(parsed, list) or len(parsed) != 2:
        return True
    for yr in (0, 1):
        d = parsed[yr] or {}
        rev, cos, gp = clean(d.get("turnover_revenue")), clean(d.get("cost_of_sales")), clean(d.get("gross_profit"))
        if rev is not None and cos is not None and gp is not None:
            if abs((rev - abs(cos)) - gp) > 2.0:
                return True
        na, sf = clean(d.get("net_assets_liabilities")), clean(d.get("shareholders_funds"))
        if na is not None and sf is not None:
            if abs(na - sf) > 2.0:
                return True
    return False

def doc_f1(p, g):
    tp = fp = fn = 0
    if not isinstance(p, list) or len(p) != 2:
        for yr in (0, 1):
            fn += sum(1 for k, v in g[yr].items() if k != "period_type" and clean(v) is not None)
        return 0.0 if fn > 0 else None
    for yr in (0, 1):
        for k in g[yr]:
            if k == "period_type":
                continue
            gv, pv = clean(g[yr].get(k)), clean(p[yr].get(k))
            if gv is None and pv is None:
                continue
            if gv is None and pv is not None:
                fp += 1
            elif gv is not None and pv is None:
                fn += 1
            else:
                g_cmp, p_cmp = (abs(gv), abs(pv)) if k in POS_KEYS else (gv, pv)
                if abs(g_cmp - p_cmp) <= 2.0:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
    if (2 * tp + fp + fn) == 0:
        return None
    return 100.0 * (2 * tp) / (2 * tp + fp + fn)

def load_preds(arm):
    path = ROOT / f"outputs/raw_predictions/preds_{arm}_holdout100.jsonl"
    return {json.loads(l)["doc_id"]: json.loads(l).get("parsed_output") for l in open(path)}

def bootstrap_ci(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def compare(name_a, scores_a, name_b, scores_b, rng):
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    diff = a - b  # positive => A > B
    sw_stat, sw_p = stats.shapiro(diff)
    t_stat, t_p = stats.ttest_rel(a, b)
    nz = diff[diff != 0]
    if len(nz) > 0:
        w_stat, w_p = stats.wilcoxon(nz, zero_method="wilcox")
    else:
        w_stat, w_p = 0.0, 1.0
    ci_lo, ci_hi = bootstrap_ci(diff, rng)
    sd = float(np.std(diff, ddof=1))
    cohens_d = float(np.mean(diff) / sd) if sd > 0 else 0.0
    # Matched-pairs rank-biserial correlation
    n_pos = int(np.sum(diff > 0))
    n_neg = int(np.sum(diff < 0))
    return {
        "comparison": f"{name_a} vs {name_b}",
        "n_docs": int(len(diff)),
        "mean_a_pct": round(float(np.mean(a)), 2),
        "mean_b_pct": round(float(np.mean(b)), 2),
        "mean_diff_pp": round(float(np.mean(diff)), 2),
        "median_diff_pp": round(float(np.median(diff)), 2),
        "ci95_lo_pp": round(ci_lo, 2),
        "ci95_hi_pp": round(ci_hi, 2),
        "shapiro_w": round(float(sw_stat), 4),
        "shapiro_p": float(f"{sw_p:.4e}"),
        "wilcoxon_stat": round(float(w_stat), 1),
        "wilcoxon_p": float(f"{w_p:.4e}"),
        "ttest_t": round(float(t_stat), 3),
        "ttest_p": float(f"{t_p:.4e}"),
        "cohens_d": round(cohens_d, 3),
        "wins_a": n_pos,
        "wins_b": n_neg,
        "ties": int(len(diff) - n_pos - n_neg),
    }

def main():
    gt = json.load(open(ROOT / "data_manifests/holdout_ground_truth.json"))
    arms = ["gemini_flash", "gpt4o", "base_zeroshot", "qlora_v2", "qlora_v3", "qlora_v2_unconstrained"]
    preds = {arm: load_preds(arm) for arm in arms}

    # Build Hybrid Identity+Multi-Chunk Router predictions
    local_t = {}
    with open(ROOT / "outputs/telemetry_logs/telemetry_base_zeroshot_holdout100.csv") as f:
        for r in csv.DictReader(f):
            local_t[r["doc_id"]] = int(float(r.get("chunks") or r.get("num_chunks") or 1))
    preds["hybrid_id_chunk"] = {
        d: (preds["gemini_flash"][d] if (identity_failed(preds["base_zeroshot"].get(d)) or local_t.get(d, 1) > 1) else preds["base_zeroshot"][d])
        for d in gt
    }

    # Filter to documents with >=1 verifiable non-zero target (excludes 12620138_2023 cleanly)
    valid_docs = sorted(d for d in gt if doc_f1(preds["gemini_flash"].get(d), gt[d]) is not None)
    per_doc = {arm: [doc_f1(preds[arm].get(d), gt[d]) for d in valid_docs] for arm in list(preds.keys())}

    pairs = [
        ("qlora_v2", "qlora_v2_unconstrained"),
        ("base_zeroshot", "qlora_v2"),
        ("base_zeroshot", "qlora_v3"),
        ("qlora_v2", "qlora_v3"),
        ("gemini_flash", "base_zeroshot"),
        ("gemini_flash", "gpt4o"),
        ("hybrid_id_chunk", "base_zeroshot"),
        ("gemini_flash", "hybrid_id_chunk"),
    ]

    rng = np.random.default_rng(SEED)
    results = [compare(a, per_doc[a], b, per_doc[b], rng) for a, b in pairs]

    out_dir = ROOT / "outputs/summary_tables"
    with open(out_dir / "statistical_significance_tests.json", "w") as f:
        json.dump({"n_valid_docs": len(valid_docs), "bootstrap_resamples": N_BOOT, "seed": SEED, "tests": results}, f, indent=2)
    with open(out_dir / "statistical_significance_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(f"Paired Statistical Tests (N={len(valid_docs)} verifiable filings | 10,000 bootstrap resamples | seed={SEED})")
    print(f"{'COMPARISON':<40} | {'DIFF(pp)':>8} | {'95% CI':>15} | {'WILCOX p':>10} | {'COHEN d':>7} | {'W/L/T':>9}")
    print("-" * 102)
    for r in results:
        ci = f"[{r['ci95_lo_pp']:+.2f}, {r['ci95_hi_pp']:+.2f}]"
        wlt = f"{r['wins_a']}/{r['wins_b']}/{r['ties']}"
        print(f"{r['comparison']:<40} | {r['mean_diff_pp']:>+7.2f} | {ci:>15} | {r['wilcoxon_p']:>10.2e} | {r['cohens_d']:>+7.3f} | {wlt:>9}")

if __name__ == "__main__":
    main()
