import csv
import json
import logging
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import fitz
import psycopg2
import requests
from psycopg2.extras import RealDictCursor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import (
    ARCHIVE_ROOT,
    DB_CONFIG,
    DELIVERABLE_ROOT,
    MANIFEST_DIR,
    MAX_PAGE_SCOPE,
    SLM_TO_DB_KEY_MAP,
)

TARGET_N = 100
MIN_PAGE_SCOPE = 5
MIN_KEYS_PER_PERIOD = 6

FINAL_PDF_DIR = Path("/mnt/nvme/ch_archive/Research_Project/final_holdout_100/pdfs")
LOG_DIR = DELIVERABLE_ROOT / "logs"
LOG_FILE = LOG_DIR / "02c_build_holdout_split.log"

FINAL_PDF_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

CH_API_KEY = os.getenv("CH_API_KEY")
CH_BASE_URL = "https://api.company-information.service.gov.uk"
DB_COLS = list(SLM_TO_DB_KEY_MAP.values())


def extract_companies_from_dir(path: Path) -> set[str]:
    companies = set()
    if not path.exists():
        return companies
    for fp in path.iterdir():
        m = re.match(r"([A-Z]{2}[0-9]{6}|[0-9]{8})_([0-9]{4})", fp.name)
        if m:
            companies.add(m.group(1))
    return companies


def row_to_slm_dict(row: dict, period_type: str) -> dict:
    payload = {
        "period_type": period_type,
        "period_end_date": str(row["period_end_date"]),
    }
    for slm_key, db_col in SLM_TO_DB_KEY_MAP.items():
        val = row.get(db_col)
        payload[slm_key] = float(val) if val is not None else None
    return payload


def non_null_count(row: dict) -> int:
    return sum(1 for col in DB_COLS if row.get(col) is not None)


def is_full_comparative_pair(cy_row: dict | None, py_row: dict | None) -> bool:
    """Enforces complete comparative P&L and Balance Sheet ground truth in both CY and PY."""
    if not cy_row or not py_row:
        return False
    for r in (cy_row, py_row):
        if r["turnover_revenue"] is None or r["net_assets_liabilities"] is None:
            return False
        if non_null_count(r) < MIN_KEYS_PER_PERIOD:
            return False
    return True


def fetch_batch_rows_by_company(cur, company_numbers: list[str]) -> dict[str, list[dict]]:
    if not company_numbers:
        return {}
    cols_sql = ", ".join(["company_number", "period_end_date", "extracted_at"] + DB_COLS)
    cur.execute(
        f"""
        SELECT DISTINCT ON (company_number, period_end_date) {cols_sql}
        FROM local_deck.ocean_financials_v2
        WHERE origin_source = 'CH'
          AND company_number = ANY(%s)
        ORDER BY company_number, period_end_date DESC, extracted_at DESC
        """,
        (company_numbers,),
    )
    grouped = defaultdict(list)
    for row in cur.fetchall():
        grouped[row["company_number"]].append(row)
    return grouped


def resolve_cy_py(rows: list[dict], cy_date=None, cy_year=None):
    cy_row = None
    for r in rows:
        if cy_date is not None and r["period_end_date"] == cy_date:
            cy_row = r
            break
        if cy_year is not None and r["period_end_date"].year == cy_year:
            cy_row = r
            break
    if cy_row is None:
        return None, None

    cy_dt = cy_row["period_end_date"]
    py_row = None
    for r in rows:
        diff_days = (cy_dt - r["period_end_date"]).days
        if 250 <= diff_days <= 450:
            py_row = r
            break
    return cy_row, py_row


def verify_pdf_pages(pdf_path: Path) -> int | None:
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        return None
    try:
        with fitz.open(pdf_path) as doc:
            pages = len(doc)
        if MIN_PAGE_SCOPE <= pages <= MAX_PAGE_SCOPE:
            return pages
    except Exception:
        return None
    return None


def download_exact_ch_pdf(
    session: requests.Session,
    company_number: str,
    cy_period_end_str: str,
    dest_path: Path,
) -> tuple[bool, str]:
    time.sleep(0.55)
    url = f"{CH_BASE_URL}/company/{company_number}/filing-history?category=accounts&items_per_page=25"
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code == 429:
            log.warning("Companies House 429 rate limit on filing history; sleeping 30s...")
            time.sleep(30)
            return False, "rate_limited"
        if resp.status_code != 200:
            return False, f"history_http_{resp.status_code}"
        items = resp.json().get("items", [])
    except Exception as exc:
        return False, f"history_err_{type(exc).__name__}"

    target_doc_id = None
    for item in items:
        desc_vals = item.get("description_values") or {}
        if (
            desc_vals.get("made_up_date") == cy_period_end_str
            and "links" in item
            and "document_metadata" in item["links"]
        ):
            target_doc_id = item["links"]["document_metadata"].rstrip("/").split("/")[-1]
            break

    if not target_doc_id:
        return False, "no_matching_made_up_date"

    time.sleep(0.55)
    fetch_url = f"https://document-api.company-information.service.gov.uk/document/{target_doc_id}/content"
    try:
        r = session.get(fetch_url, headers={"Accept": "application/pdf"}, stream=True, timeout=25)
        if r.status_code == 429:
            log.warning("Companies House 429 rate limit on document download; sleeping 30s...")
            time.sleep(30)
            return False, "rate_limited"
        if r.status_code != 200 or "pdf" not in r.headers.get("Content-Type", "").lower():
            return False, f"doc_http_{r.status_code}"
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return True, "ok"
    except Exception as exc:
        if dest_path.exists():
            dest_path.unlink()
        return False, f"doc_err_{type(exc).__name__}"


def main():
    t_start = time.perf_counter()
    log.info(
        "Starting 02c_build_holdout_split.py (Target N=%d | Pages %d-%d | Min keys/period=%d)",
        TARGET_N,
        MIN_PAGE_SCOPE,
        MAX_PAGE_SCOPE,
        MIN_KEYS_PER_PERIOD,
    )

    # 1. Freeze training exclusion manifest
    train_h2 = extract_companies_from_dir(ARCHIVE_ROOT / "ocr_corpus" / "holdout_2")
    train_pdfs = extract_companies_from_dir(ARCHIVE_ROOT / "pdf_corpus" / "training_set")
    train_companies = sorted(train_h2 | train_pdfs)
    train_set = set(train_companies)

    train_manifest_path = MANIFEST_DIR / "train_manifest.csv"
    with open(train_manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company_number", "source"])
        for c in train_companies:
            w.writerow([c, "holdout_2_sft" if c in train_h2 else "training_set_pdf"])
    log.info("Locked training exclusion manifest: %d companies -> %s", len(train_set), train_manifest_path)

    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor(cursor_factory=RealDictCursor)

    selected_manifest = []
    ground_truth = {}
    used_companies = set()

    # 2. Pass 1: Batched scan of unseen local archive pools
    disk_pools = [
        ("holdout_6", ARCHIVE_ROOT / "pdf_corpus" / "holdout_6"),
        ("untouched", ARCHIVE_ROOT / "pdf_corpus" / "master_pool" / "untouched"),
        ("holdout_5", ARCHIVE_ROOT / "pdf_corpus" / "holdout_5"),
        ("holdout_4", ARCHIVE_ROOT / "pdf_corpus" / "holdout_4"),
        ("holdout_3", ARCHIVE_ROOT / "pdf_corpus" / "holdout_3"),
        ("holdout_1", ARCHIVE_ROOT / "pdf_corpus" / "holdout_1"),
    ]

    disk_candidates = []
    for pool_name, pool_dir in disk_pools:
        if not pool_dir.exists():
            continue
        for fp in sorted(pool_dir.glob("*.pdf")):
            m = re.match(r"([A-Z]{2}[0-9]{6}|[0-9]{8})_([0-9]{4})", fp.name)
            if not m:
                continue
            c_num, f_year = m.group(1), int(m.group(2))
            if c_num not in train_set:
                disk_candidates.append((c_num, f_year, pool_name, fp))

    disk_candidates.sort(key=lambda x: (x[0], -x[1]))
    disk_company_ids = sorted({c for c, _, _, _ in disk_candidates})
    log.info("Pass 1: Found %d unseen local PDFs across %d unique companies.", len(disk_candidates), len(disk_company_ids))

    disk_rows_map = fetch_batch_rows_by_company(cur, disk_company_ids)
    log.info("Pass 1: Retrieved CH iXBRL records for %d companies in %.2fs", len(disk_rows_map), time.perf_counter() - t_start)

    for c_num, f_year, pool_name, fp in disk_candidates:
        if len(selected_manifest) >= TARGET_N:
            break
        if c_num in used_companies or c_num not in disk_rows_map:
            continue

        cy_row, py_row = resolve_cy_py(disk_rows_map[c_num], cy_year=f_year)
        if not is_full_comparative_pair(cy_row, py_row):
            continue

        pages = verify_pdf_pages(fp)
        if pages is None:
            continue

        doc_id = f"{c_num}_{f_year}"
        dest_pdf = FINAL_PDF_DIR / f"{doc_id}.pdf"
        if not dest_pdf.exists():
            shutil.copy2(fp, dest_pdf)

        used_companies.add(c_num)
        selected_manifest.append({
            "doc_id": doc_id,
            "company_number": c_num,
            "filing_year": f_year,
            "cy_period_end_date": str(cy_row["period_end_date"]),
            "py_period_end_date": str(py_row["period_end_date"]),
            "page_count": pages,
            "cy_non_null_keys": non_null_count(cy_row),
            "py_non_null_keys": non_null_count(py_row),
            "source_pool": f"disk_{pool_name}",
            "pdf_path": str(dest_pdf),
        })
        ground_truth[doc_id] = [
            row_to_slm_dict(cy_row, "current_year"),
            row_to_slm_dict(py_row, "prior_year"),
        ]

    log.info("Pass 1 complete: %d/%d strict CY+PY filings locked from local disk.", len(selected_manifest), TARGET_N)

    # 3. Pass 2: Fast deterministic TABLESAMPLE top-up via Companies House API
    remaining = TARGET_N - len(selected_manifest)
    if remaining > 0:
        if not CH_API_KEY:
            raise RuntimeError("CH_API_KEY is missing from /home/milopan/datadeck/.env")

        log.info("Pass 2: Running deterministic TABLESAMPLE SYSTEM (1.0) REPEATABLE (3407)...")
        t_q = time.perf_counter()
        excluded_list = list(train_set | used_companies)
        cur.execute(
            """
            WITH sampled AS (
                SELECT company_number, period_end_date
                FROM local_deck.ocean_financials_v2 TABLESAMPLE SYSTEM (1.0) REPEATABLE (3407)
                WHERE origin_source = 'CH'
                  AND period_end_date BETWEEN '2022-01-01' AND '2025-12-31'
                  AND company_number NOT LIKE 'FC%%'
                  AND turnover_revenue IS NOT NULL
                  AND gross_profit IS NOT NULL
                  AND total_current_assets IS NOT NULL
                  AND net_assets_liabilities IS NOT NULL
            ),
            dedup AS (
                SELECT DISTINCT ON (company_number) company_number, period_end_date
                FROM sampled
                WHERE NOT (company_number = ANY(%s))
                ORDER BY company_number, period_end_date DESC
            )
            SELECT company_number, period_end_date
            FROM dedup
            ORDER BY md5(company_number)
            LIMIT 900;
            """,
            (excluded_list,),
        )
        db_candidates = cur.fetchall()
        log.info("Pass 2: Sampled %d candidates in %.2fs. Batch-fetching CY/PY truth...", len(db_candidates), time.perf_counter() - t_q)

        cand_ids = [c["company_number"] for c in db_candidates]
        cand_rows_map = fetch_batch_rows_by_company(cur, cand_ids)
        log.info("Pass 2: Batch-loaded truth for %d candidates. Starting CH API top-up...", len(cand_rows_map))

        session = requests.Session()
        session.auth = (CH_API_KEY, "")

        skipped_py = 0
        skipped_api = 0
        skipped_pages = 0

        for idx, cand in enumerate(db_candidates, 1):
            if len(selected_manifest) >= TARGET_N:
                break
            c_num = cand["company_number"]
            cy_dt = cand["period_end_date"]
            if c_num in used_companies or c_num in train_set or c_num not in cand_rows_map:
                continue

            cy_row, py_row = resolve_cy_py(cand_rows_map[c_num], cy_date=cy_dt)
            if not is_full_comparative_pair(cy_row, py_row):
                skipped_py += 1
                continue

            f_year = cy_dt.year
            doc_id = f"{c_num}_{f_year}"
            dest_pdf = FINAL_PDF_DIR / f"{doc_id}.pdf"

            if not dest_pdf.exists():
                ok, reason = download_exact_ch_pdf(session, c_num, str(cy_dt), dest_pdf)
                if not ok:
                    skipped_api += 1
                    if skipped_api % 10 == 0:
                        log.info("  [cand %d] API skips: %d (latest: %s -> %s)", idx, skipped_api, doc_id, reason)
                    continue

            pages = verify_pdf_pages(dest_pdf)
            if pages is None:
                skipped_pages += 1
                if dest_pdf.exists():
                    dest_pdf.unlink()
                log.info("  [cand %d] Skipped %s (outside %d-%dp or corrupt)", idx, doc_id, MIN_PAGE_SCOPE, MAX_PAGE_SCOPE)
                continue

            used_companies.add(c_num)
            selected_manifest.append({
                "doc_id": doc_id,
                "company_number": c_num,
                "filing_year": f_year,
                "cy_period_end_date": str(cy_row["period_end_date"]),
                "py_period_end_date": str(py_row["period_end_date"]),
                "page_count": pages,
                "cy_non_null_keys": non_null_count(cy_row),
                "py_non_null_keys": non_null_count(py_row),
                "source_pool": "ch_api_random_topup",
                "pdf_path": str(dest_pdf),
            })
            ground_truth[doc_id] = [
                row_to_slm_dict(cy_row, "current_year"),
                row_to_slm_dict(py_row, "prior_year"),
            ]
            log.info(
                "  [%d/%d] LOCKED %s (%dp | CY keys=%d | PY keys=%d)",
                len(selected_manifest),
                TARGET_N,
                doc_id,
                pages,
                non_null_count(cy_row),
                non_null_count(py_row),
            )

        session.close()
        log.info("Pass 2 summary: skipped_incomplete_PY=%d | skipped_api=%d | skipped_pages=%d", skipped_py, skipped_api, skipped_pages)

    cur.close()
    conn.close()

    # 4. Strict cohort & zero-leakage assertions
    assert len(selected_manifest) == TARGET_N, f"Expected {TARGET_N}, got {len(selected_manifest)}"
    overlap = used_companies & train_set
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {overlap}"
    assert len(used_companies) == len(selected_manifest), "Duplicate company detected!"

    # 5. Prune any unreferenced PDFs from earlier runs so folder matches manifest 1:1
    locked_filenames = {f"{r['doc_id']}.pdf" for r in selected_manifest}
    pruned = 0
    for pdf_file in FINAL_PDF_DIR.glob("*.pdf"):
        if pdf_file.name not in locked_filenames:
            pdf_file.unlink()
            pruned += 1
    if pruned:
        log.info("Pruned %d ineligible/orphan PDFs from %s (1:1 manifest parity verified).", pruned, FINAL_PDF_DIR)

    # 6. Write frozen manifests
    manifest_csv = MANIFEST_DIR / "holdout_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(selected_manifest[0].keys()))
        w.writeheader()
        w.writerows(selected_manifest)

    gt_json = MANIFEST_DIR / "holdout_ground_truth.json"
    with open(gt_json, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2)

    page_counts = sorted(r["page_count"] for r in selected_manifest)
    log.info("=" * 65)
    log.info("FROZEN HOLDOUT COHORT COMPLETE: N = %d unique companies (elapsed: %.1fs)", len(selected_manifest), time.perf_counter() - t_start)
    log.info("Leakage vs Training Set: 0 companies (verified)")
    log.info("Page Count Range: min=%d, median=%d, max=%d", page_counts[0], page_counts[len(page_counts) // 2], page_counts[-1])
    log.info("Saved: %s", manifest_csv)
    log.info("Saved: %s", gt_json)
    log.info("Ground Truth Sign Distribution (key: total | pos | neg):")
    for k in sorted(SLM_TO_DB_KEY_MAP):
        vals = [rec[k] for pair in ground_truth.values() for rec in pair if rec.get(k) is not None and rec[k] != 0]
        if vals:
            pos = sum(1 for v in vals if v > 0)
            neg = sum(1 for v in vals if v < 0)
            log.info("  %-38s total=%-4d pos=%-4d neg=%-4d", k, len(vals), pos, neg)
    log.info("=" * 65)


if __name__ == "__main__":
    main()