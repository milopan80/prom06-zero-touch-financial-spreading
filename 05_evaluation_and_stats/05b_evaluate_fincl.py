import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import jsonschema

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import (
    FLOAT_TOLERANCE_GBP,
    MANIFEST_DIR,
    RAW_PRED_DIR,
    SCHEMA_PATH,
    SLM_TO_DB_KEY_MAP,
    STRICT_POSITIVE_DB_KEYS,
    SUMMARY_DIR,
    TELEMETRY_DIR,
)

SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
KEYS_21 = list(SLM_TO_DB_KEY_MAP.keys())


def clean_num(val):
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if f == 0.0 else f


def normalise_for_comparison(slm_key: str, val: float | None) -> float | None:
    if val is None:
        return None
    db_col = SLM_TO_DB_KEY_MAP[slm_key]
    return abs(val) if db_col in STRICT_POSITIVE_DB_KEYS else val


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_arm(pred_path: Path, gt_all: dict, schema: dict, tag: str) -> dict:
    preds_by_doc = {}
    arm_name = None
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            preds_by_doc[rec["doc_id"]] = rec
            arm_name = rec.get("arm", pred_path.stem)

    tel_by_doc = {}
    tel_path = TELEMETRY_DIR / f"telemetry_{arm_name}_{tag}.csv"
    if tel_path.exists():
        for r in csv.DictReader(tel_path.open(encoding="utf-8")):
            tel_by_doc[r["doc_id"]] = r

    per_doc_rows = []
    tot_tp = tot_fp = tot_fn = 0
    key_tp = key_fp = key_fn = 0
    valid_docs = 0
    parseable_docs = 0
    context_skipped = 0
    error_counts = Counter()

    gp_checked = gp_passed = 0
    bs_checked = bs_passed = 0

    for doc_id, gt_pair in sorted(gt_all.items()):
        gt_map = {obj["period_type"]: obj for obj in gt_pair}
        rec = preds_by_doc.get(doc_id)

        if rec is None:
            status = "MISSING_PRED"
            json_ok = False
            schema_ok = False
            pred_map = {}
        else:
            status = rec.get("status", "UNKNOWN")
            if status == "SKIPPED_CONTEXT_EXCEEDED":
                context_skipped += 1
            parsed = rec.get("parsed_output")
            json_ok = bool(rec.get("json_parseable", False))
            schema_ok = False
            if json_ok and parsed is not None:
                try:
                    jsonschema.validate(instance=parsed, schema=schema)
                    schema_ok = True
                except jsonschema.ValidationError:
                    schema_ok = False
            pred_map = {obj["period_type"]: obj for obj in parsed} if schema_ok else {}

        if json_ok:
            parseable_docs += 1
        if schema_ok:
            valid_docs += 1

        d_tp = d_fp = d_fn = 0
        d_ktp = d_kfp = d_kfn = 0
        d_errors = Counter()

        for ptype in ("current_year", "prior_year"):
            other_ptype = "prior_year" if ptype == "current_year" else "current_year"
            g_obj = gt_map.get(ptype, {})
            g_other = gt_map.get(other_ptype, {})
            p_obj = pred_map.get(ptype, {}) if schema_ok else {}

            if schema_ok:
                rev = clean_num(p_obj.get("turnover_revenue"))
                cos = clean_num(p_obj.get("cost_of_sales"))
                gp = clean_num(p_obj.get("gross_profit"))
                if rev is not None and cos is not None and gp is not None:
                    gp_checked += 1
                    if abs((rev - abs(cos)) - gp) <= FLOAT_TOLERANCE_GBP:
                        gp_passed += 1

                na = clean_num(p_obj.get("net_assets_liabilities"))
                sf = clean_num(p_obj.get("shareholders_funds"))
                if na is not None and sf is not None:
                    bs_checked += 1
                    if abs(na - sf) <= FLOAT_TOLERANCE_GBP:
                        bs_passed += 1

            for k in KEYS_21:
                g = clean_num(g_obj.get(k))
                g_alt = clean_num(g_other.get(k))
                p = clean_num(p_obj.get(k)) if schema_ok else None

                if g is not None and p is not None:
                    d_ktp += 1
                elif g is None and p is not None:
                    d_kfp += 1
                elif g is not None and p is None:
                    d_kfn += 1

                if g is None and p is None:
                    continue
                if g is not None and p is None:
                    d_fn += 1
                    d_errors["omission_fn" if schema_ok else "structural_drop_fn"] += 1
                elif g is None and p is not None:
                    d_fp += 1
                    d_errors["hallucination_fp"] += 1
                else:
                    p_norm = normalise_for_comparison(k, p)
                    if abs(p_norm - g) <= FLOAT_TOLERANCE_GBP:
                        d_tp += 1
                    else:
                        d_fp += 1
                        d_fn += 1
                        if abs(abs(p_norm) - abs(g)) <= FLOAT_TOLERANCE_GBP:
                            d_errors["sign_error"] += 1
                        elif g_alt is not None and abs(p_norm - g_alt) <= FLOAT_TOLERANCE_GBP:
                            d_errors["column_shift_cy_py"] += 1
                        elif (
                            abs(p_norm * 1000.0 - g) <= max(2000.0, 0.005 * abs(g))
                            or abs(p_norm / 1000.0 - g) <= FLOAT_TOLERANCE_GBP
                        ):
                            d_errors["scale_1000_error"] += 1
                        else:
                            d_errors["value_or_ocr_error"] += 1

        tot_tp += d_tp
        tot_fp += d_fp
        tot_fn += d_fn
        key_tp += d_ktp
        key_fp += d_kfp
        key_fn += d_kfn
        error_counts.update(d_errors)

        dp, dr, df1 = prf(d_tp, d_fp, d_fn)
        tel = tel_by_doc.get(doc_id, {})

        per_doc_rows.append({
            "doc_id": doc_id,
            "arm": arm_name,
            "status": status,
            "json_parseable": int(json_ok),
            "schema_valid": int(schema_ok),
            "tp": d_tp,
            "fp": d_fp,
            "fn": d_fn,
            "precision": round(dp, 4),
            "recall": round(dr, 4),
            "f1_micro": round(df1, 4),
            "omission_fn": d_errors["omission_fn"],
            "structural_drop_fn": d_errors["structural_drop_fn"],
            "hallucination_fp": d_errors["hallucination_fp"],
            "sign_error": d_errors["sign_error"],
            "column_shift_cy_py": d_errors["column_shift_cy_py"],
            "scale_1000_error": d_errors["scale_1000_error"],
            "value_or_ocr_error": d_errors["value_or_ocr_error"],
            "inference_sec": tel.get("inference_sec", ""),
            "peak_vram_gb": tel.get("peak_vram_gb", ""),
            "cost_usd": tel.get("cost_usd", "0.0"),
        })

    n_docs = len(gt_all)
    prec, rec, f1 = prf(tot_tp, tot_fp, tot_fn)
    k_prec, k_rec, k_f1 = prf(key_tp, key_fp, key_fn)
    doc_micro = valid_docs / n_docs if n_docs else 0.0
    json_rate = parseable_docs / n_docs if n_docs else 0.0

    comp_01 = f1 - 0.1 * (1.0 - doc_micro)
    comp_02 = f1 - 0.2 * (1.0 - doc_micro)
    comp_05 = f1 - 0.5 * (1.0 - doc_micro)

    per_doc_csv = SUMMARY_DIR / f"fincl_per_doc_{arm_name}_{tag}.csv"
    with open(per_doc_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_doc_rows[0].keys()))
        w.writeheader()
        w.writerows(per_doc_rows)

    latencies = [float(r["inference_sec"]) for r in per_doc_rows if r["inference_sec"] not in ("", None) and float(r["inference_sec"]) > 0]
    vrams = [float(r["peak_vram_gb"]) for r in per_doc_rows if r["peak_vram_gb"] not in ("", None)]
    costs = [float(r["cost_usd"]) for r in per_doc_rows if r["cost_usd"] not in ("", None)]

    return {
        "arm": arm_name,
        "n_docs": n_docs,
        "context_skipped": context_skipped,
        "json_parseable_pct": round(json_rate * 100, 2),
        "doc_micro_pct": round(doc_micro * 100, 2),
        "key_f1_micro_pct": round(k_f1 * 100, 2),
        "precision_pct": round(prec * 100, 2),
        "recall_pct": round(rec * 100, 2),
        "f1_micro_pct": round(f1 * 100, 2),
        "composite_l01_pct": round(comp_01 * 100, 2),
        "composite_l02_pct": round(comp_02 * 100, 2),
        "composite_l05_pct": round(comp_05 * 100, 2),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "gp_identity_pct": round((gp_passed / gp_checked) * 100, 2) if gp_checked else None,
        "gp_identity_n": gp_checked,
        "bs_identity_pct": round((bs_passed / bs_checked) * 100, 2) if bs_checked else None,
        "bs_identity_n": bs_checked,
        "mean_inference_sec": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "peak_vram_gb": round(max(vrams), 3) if vrams else None,
        "total_cost_usd": round(sum(costs), 4),
        "cost_per_1000_usd": round((sum(costs) / n_docs) * 1000.0, 2) if n_docs else 0.0,
        "error_taxonomy": dict(error_counts),
        "per_doc_csv": str(per_doc_csv),
    }


def main():
    parser = argparse.ArgumentParser(description="PROM06 Stage 2 FinCL Multi-Arm Evaluator")
    parser.add_argument("--tag", default="holdout100", help="Cohort tag matching preds_<arm>_<tag>.jsonl")
    parser.add_argument("--arm", default="", help="Optional single arm filter")
    args = parser.parse_args()

    gt_all = json.loads((MANIFEST_DIR / "holdout_ground_truth.json").read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    pattern = f"preds_{args.arm}_{args.tag}.jsonl" if args.arm else f"preds_*_{args.tag}.jsonl"
    pred_files = sorted(RAW_PRED_DIR.glob(pattern))
    assert pred_files, f"No prediction files matched {RAW_PRED_DIR / pattern}"

    summaries = [evaluate_arm(pf, gt_all, schema, args.tag) for pf in pred_files]

    summary_json = SUMMARY_DIR / f"fincl_benchmark_summary_{args.tag}.json"
    summary_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    summary_csv = SUMMARY_DIR / f"fincl_benchmark_summary_{args.tag}.csv"
    flat_fields = [k for k in summaries[0].keys() if k != "error_taxonomy"]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_fields)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s[k] for k in flat_fields})

    print("=" * 105)
    print(f"STAGE 2 FinCL BENCHMARK LEADERBOARD (Tag={args.tag} | 21 Keys x CY/PY | Tol <= £{FLOAT_TOLERANCE_GBP:.0f})")
    print("=" * 105)
    print(f"{'ARM':<24} {'DOC%':>6} {'Prec%':>7} {'Rec%':>7} {'F1%':>7} {'S(0.2)':>7} {'KeyF1%':>7} {'Lat(s)':>7} {'VRAM':>6} {'$/1k':>7}")
    print("-" * 105)
    for s in summaries:
        lat = f"{s['mean_inference_sec']:.2f}" if s["mean_inference_sec"] is not None else "N/A"
        vram = f"{s['peak_vram_gb']:.2f}" if s["peak_vram_gb"] is not None else "Cloud"
        print(
            f"{s['arm']:<24} {s['doc_micro_pct']:>6.1f} {s['precision_pct']:>7.2f} "
            f"{s['recall_pct']:>7.2f} {s['f1_micro_pct']:>7.2f} {s['composite_l02_pct']:>7.2f} "
            f"{s['key_f1_micro_pct']:>7.2f} {lat:>7} {vram:>6} {s['cost_per_1000_usd']:>7.2f}"
        )
    print("=" * 105)
    for s in summaries:
        print(f"  [{s['arm']}] Errors: {s['error_taxonomy']} | GP Id: {s['gp_identity_pct']}% (n={s['gp_identity_n']}) | BS Id: {s['bs_identity_pct']}% (n={s['bs_identity_n']})")
    print(f"\nSaved JSON -> {summary_json}")
    print(f"Saved CSV  -> {summary_csv}")


if __name__ == "__main__":
    main()