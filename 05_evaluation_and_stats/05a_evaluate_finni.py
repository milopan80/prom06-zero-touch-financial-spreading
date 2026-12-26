import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import (
    MANIFEST_DIR,
    SLM_TO_DB_KEY_MAP,
    SUMMARY_DIR,
    TELEMETRY_DIR,
)

MARKDOWN_DIR = Path("/mnt/nvme/ch_archive/Research_Project/final_holdout_100/markdown")
VISION_TEL_CSV = TELEMETRY_DIR / "telemetry_stage1_vision_holdout100.csv"
PER_DOC_OUT = SUMMARY_DIR / "finni_per_doc_holdout100.csv"
SUMMARY_OUT = SUMMARY_DIR / "finni_summary_holdout100.json"

SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def extract_numeric_tokens(md_text: str) -> set[int]:
    """Extracts candidate whole-number magnitudes from Markdown (handles commas, brackets, EasyOCR dot-separators)."""
    normalised = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", ",", md_text)
    raw_matches = re.findall(r"(?<!\d)(?:\d{1,3}(?:,\d{3})+|\d+)(?!\d)", normalised)
    nums = set()
    for token in raw_matches:
        try:
            nums.add(int(token.replace(",", "")))
        except ValueError:
            pass
    for m in re.findall(r"(?<!\d)1(\d{1,3}(?:,\d{3})+|\d+)\s*[\)\}]", normalised):
        try:
            nums.add(int(m.replace(",", "")))
        except ValueError:
            pass
    return nums


def match_status(expected_val: float, token_set: set[int]) -> str:
    target = int(round(abs(expected_val)))
    if target in token_set:
        return "EXACT"
    if any((target + d) in token_set for d in (-2, -1, 1, 2)):
        return "ROUNDING_2GBP"
    if target >= 1000:
        scaled = int(round(target / 1000.0))
        if scaled > 0 and any((scaled + d) in token_set for d in (-1, 0, 1)):
            return "SCALED_1000"
    return "MISSED"


def main():
    manifest = list(csv.DictReader((MANIFEST_DIR / "holdout_manifest.csv").open(encoding="utf-8")))
    gt_all = json.loads((MANIFEST_DIR / "holdout_ground_truth.json").read_text(encoding="utf-8"))

    vision_tel = {}
    if VISION_TEL_CSV.exists():
        for r in csv.DictReader(VISION_TEL_CSV.open(encoding="utf-8")):
            vision_tel[r["doc_id"]] = r

    keys = list(SLM_TO_DB_KEY_MAP.keys())
    per_doc_rows = []

    tot_targets = tot_exact = tot_round = tot_scaled = tot_missed = 0
    key_stats = {k: {"total": 0, "exact": 0, "round2": 0, "scaled": 0, "missed": 0} for k in keys}

    for row in manifest:
        doc_id = row["doc_id"]
        md_path = MARKDOWN_DIR / f"{doc_id}.md"
        if not md_path.exists():
            print(f"[WARN] Missing Markdown for {doc_id}; skipping.")
            continue

        md_text = md_path.read_text(encoding="utf-8")
        tokens = extract_numeric_tokens(md_text)

        d_tot = d_exact = d_round = d_scaled = d_missed = 0
        for period_obj in gt_all[doc_id]:
            for k in keys:
                val = period_obj.get(k)
                if val is None or val == 0.0:
                    continue
                d_tot += 1
                key_stats[k]["total"] += 1
                status = match_status(val, tokens)
                if status == "EXACT":
                    d_exact += 1
                    key_stats[k]["exact"] += 1
                elif status == "ROUNDING_2GBP":
                    d_round += 1
                    key_stats[k]["round2"] += 1
                elif status == "SCALED_1000":
                    d_scaled += 1
                    key_stats[k]["scaled"] += 1
                else:
                    d_missed += 1
                    key_stats[k]["missed"] += 1

        tot_targets += d_tot
        tot_exact += d_exact
        tot_round += d_round
        tot_scaled += d_scaled
        tot_missed += d_missed

        vt = vision_tel.get(doc_id, {})
        exact_pct = round((d_exact / d_tot) * 100, 2) if d_tot else 0.0
        tol_pct = round(((d_exact + d_round) / d_tot) * 100, 2) if d_tot else 0.0
        incl_scaled_pct = round(((d_exact + d_round + d_scaled) / d_tot) * 100, 2) if d_tot else 0.0

        per_doc_rows.append({
            "doc_id": doc_id,
            "original_pages": vt.get("original_pages", row["page_count"]),
            "kept_pages": vt.get("kept_pages", ""),
            "page_reduction_pct": vt.get("page_reduction_pct", ""),
            "total_targets": d_tot,
            "exact_matches": d_exact,
            "rounding_2gbp": d_round,
            "scaled_1000": d_scaled,
            "missed": d_missed,
            "finni_exact_pct": exact_pct,
            "finni_tol2_pct": tol_pct,
            "finni_incl_scaled_pct": incl_scaled_pct,
        })

    assert per_doc_rows, f"No Markdown files found in {MARKDOWN_DIR}"

    with open(PER_DOC_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_doc_rows[0].keys()))
        w.writeheader()
        w.writerows(per_doc_rows)

    summary = {
        "n_documents_evaluated": len(per_doc_rows),
        "total_verifiable_targets": tot_targets,
        "exact_matches": tot_exact,
        "rounding_2gbp_matches": tot_round,
        "scaled_1000_matches": tot_scaled,
        "missed_targets": tot_missed,
        "finni_exact_yield_pct": round((tot_exact / tot_targets) * 100, 2) if tot_targets else 0.0,
        "finni_tol2_yield_pct": round(((tot_exact + tot_round) / tot_targets) * 100, 2) if tot_targets else 0.0,
        "finni_incl_scaled_yield_pct": round(((tot_exact + tot_round + tot_scaled) / tot_targets) * 100, 2) if tot_targets else 0.0,
        "likely_scaled_1000_docs": [r["doc_id"] for r in per_doc_rows if r["scaled_1000"] >= 5],
        "low_yield_gating_audit_docs": sorted(per_doc_rows, key=lambda x: x["finni_incl_scaled_pct"])[:10],
        "per_key_yield": key_stats,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 68)
    print(f"STAGE 1 FinNI OPTICAL YIELD REPORT (Strict Single-Doc Binding | N={len(per_doc_rows)})")
    print("=" * 68)
    print(f"Total Non-Zero Ground-Truth Targets : {tot_targets}")
    print(f"Exact Match Yield                   : {summary['finni_exact_yield_pct']:.2f}% ({tot_exact}/{tot_targets})")
    print(f"Exact + £2 Rounding Yield           : {summary['finni_tol2_yield_pct']:.2f}% ({tot_exact + tot_round}/{tot_targets})")
    print(f"Incl. £'000-Scaled PDFs Yield       : {summary['finni_incl_scaled_yield_pct']:.2f}% ({tot_exact + tot_round + tot_scaled}/{tot_targets})")
    print(f"Detected £'000-Scaled Filings (>=5) : {len(summary['likely_scaled_1000_docs'])} docs")
    print("-" * 68)
    print("Lowest 10 Yield Filings (Check for Gating Drops or £'000 Scaling):")
    for r in summary["low_yield_gating_audit_docs"]:
        print(
            f"  {r['doc_id']} | pages {r['original_pages']}->{r['kept_pages']} | "
            f"exact={r['finni_exact_pct']}% | tol2={r['finni_tol2_pct']}% | "
            f"incl_scaled={r['finni_incl_scaled_pct']}% (scaled={r['scaled_1000']}, missed={r['missed']})"
        )
    print("=" * 68)


if __name__ == "__main__":
    main()
