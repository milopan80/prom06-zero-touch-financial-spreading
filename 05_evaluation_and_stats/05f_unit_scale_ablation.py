import csv, json, re
from pathlib import Path

ROOT = Path("/mnt/nvme/prom06_final_deliverable")
MD_DIR = Path("/mnt/nvme/ch_archive/Research_Project/final_holdout_100/markdown")
POS_KEYS = {
    "cost_of_sales", "administrative_expenses", "tangible_assets",
    "creditors_due_within_one_year", "creditors_after_one_year",
    "trade_creditors", "bank_borrowings",
}
ARMS = ["gemini_flash", "gpt4o", "base_zeroshot", "qlora_v2", "qlora_v3", "qlora_v2_unconstrained"]
UNIT_RE = re.compile(
    r"\|[^\n]{0,40}(?:[£Ef€]|GBP)\s*['’`.,]?\s*000s?(?!\d)[^\n]{0,40}\||\(\s*[£Ef€]?\s*['’`]?\s*000s?\s*\)|\bin\s+thousands\b",
    re.I,
)
# Verified £'000-scaled hold-out filings (from FinNI + Stage 2 scale_1000_error audit)
ORACLE_K_DOCS = {"00134995_2025", "00968265_2022", "11948786_2025"}

def clean(v):
    if v in (None, "", 0, 0.0):
        return None
    try:
        x = float(v)
        return None if x == 0.0 else x
    except Exception:
        return None

def has_thousands_header(doc_id):
    return bool(UNIT_RE.search((MD_DIR / f"{doc_id}.md").read_text(encoding="utf-8")))

def score_arm(preds_path, gt, k_docs):
    preds = {json.loads(l)["doc_id"]: json.loads(l).get("parsed_output") for l in open(preds_path)}
    tp = fp = fn = scale_err = 0
    for d, g in gt.items():
        p = preds.get(d)
        if not isinstance(p, list) or len(p) != 2:
            for yr in (0, 1):
                fn += sum(1 for k, v in g[yr].items() if k != "period_type" and clean(v) is not None)
            continue
        mult = 1000.0 if d in k_docs else 1.0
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
                    pv_s = pv * mult
                    g_cmp, p_cmp = (abs(gv), abs(pv_s)) if k in POS_KEYS else (gv, pv_s)
                    if abs(g_cmp - p_cmp) <= 2.0:
                        tp += 1
                    else:
                        if abs(g_cmp - p_cmp * 1000.0) <= 2000.0 or abs(g_cmp * 1000.0 - p_cmp) <= 2000.0:
                            scale_err += 1
                        fp += 1
                        fn += 1
    prec = 100 * tp / (tp + fp) if (tp + fp) else 0.0
    rec = 100 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return round(f1, 2), scale_err

def main():
    gt = json.load(open(ROOT / "data_manifests/holdout_ground_truth.json"))
    regex_k_docs = {d for d in gt if has_thousands_header(d)}
    rows = []
    print(f"{'ARM':<24} | {'RAW F1%':>7} | {'REGEX F1%':>9} | {'ORACLE F1%':>10} | {'ORACLE DELTA':>12} | {'SCALE_ERR (Raw->Oracle)':>23}")
    print("-" * 98)
    for arm in ARMS:
        path = ROOT / f"outputs/raw_predictions/preds_{arm}_holdout100.jsonl"
        f_raw, s_raw = score_arm(path, gt, set())
        f_reg, s_reg = score_arm(path, gt, regex_k_docs)
        f_ora, s_ora = score_arm(path, gt, ORACLE_K_DOCS)
        d_ora = round(f_ora - f_raw, 2)
        rows.append({
            "arm": arm,
            "raw_f1_pct": f_raw,
            "regex_f1_pct": f_reg,
            "oracle_f1_pct": f_ora,
            "oracle_delta_pp": d_ora,
            "raw_scale_1000_err": s_raw,
            "regex_scale_1000_err": s_reg,
            "oracle_scale_1000_err": s_ora,
        })
        print(f"{arm:<24} | {f_raw:>6.2f}% | {f_reg:>8.2f}% | {f_ora:>9.2f}% | {d_ora:>+11.2f}pp | {s_raw:>8d} -> {s_ora:<8d}")
    out_dir = ROOT / "outputs/summary_tables"
    with open(out_dir / "unit_scale_ablation_holdout100.json", "w") as f:
        json.dump({"regex_k_docs": sorted(regex_k_docs), "oracle_k_docs": sorted(ORACLE_K_DOCS), "results": rows}, f, indent=2)
    with open(out_dir / "unit_scale_ablation_holdout100.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
