import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import jsonschema
from google import genai
from google.genai import types as genai_types
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import (
    DELIVERABLE_ROOT,
    RAW_PRED_DIR,
    SCHEMA_PATH,
    SLM_TO_DB_KEY_MAP,
    TELEMETRY_DIR,
)

# Published API list rates (USD per 1M tokens, Dec 2026)
CLOUD_ARMS = {
    "gpt4o": {
        "provider": "openai",
        "model_id": "gpt-4o-2024-08-06",
        "input_usd_per_1m": 2.50,
        "output_usd_per_1m": 10.00,
    },
    "gemini_flash": {
        "provider": "google",
        "model_id": "gemini-3.5-flash-lite",
        "input_usd_per_1m": 0.30,
        "output_usd_per_1m": 2.50,
    },
}

CLOUD_SYSTEM_PROMPT = (
    "You are an expert UK statutory accountant and financial data extraction engine. "
    "Parse the optical Markdown tables extracted from a UK FRS 102 statutory filing and map "
    "the Primary Financial Statements (Profit & Loss Account and Balance Sheet) strictly into "
    "the requested structured schema for both current_year (left-most numerical column) and "
    "prior_year (comparative right-hand column).\n\n"
    "RULES:\n"
    "1. Extract raw numbers strictly as printed on the page. Convert bracketed negatives such as (5,000) to -5000.\n"
    "2. If a financial metric is absent from the filing, output null. NEVER calculate, infer, or plug missing totals.\n"
    "3. Prioritise the primary Profit & Loss Account and Balance Sheet over Note breakdowns where duplicates occur."
)


class FinancialPeriod(BaseModel):

    turnover_revenue: Optional[float] = None
    cost_of_sales: Optional[float] = None
    gross_profit: Optional[float] = None
    administrative_expenses: Optional[float] = None
    operating_profit: Optional[float] = None
    tangible_assets: Optional[float] = None
    trade_debtors: Optional[float] = None
    debtors: Optional[float] = None
    cash_at_bank_in_hand: Optional[float] = None
    total_current_assets: Optional[float] = None
    trade_creditors: Optional[float] = None
    bank_borrowings: Optional[float] = None
    creditors_due_within_one_year: Optional[float] = None
    net_current_assets_liabilities: Optional[float] = None
    total_assets_less_current_liabilities: Optional[float] = None
    creditors_after_one_year: Optional[float] = None
    provisions_for_liabilities: Optional[float] = None
    net_assets_liabilities: Optional[float] = None
    called_up_share_capital: Optional[float] = None
    retained_earnings: Optional[float] = None
    shareholders_funds: Optional[float] = None


class FRS102ExtractionResponse(BaseModel):

    current_year: FinancialPeriod
    prior_year: FinancialPeriod


def extract_tables_only(markdown_text: str) -> str:
    """Identical post-OCR Markdown table filter used for local SLM arms (fair parity)."""
    lines = markdown_text.splitlines()
    kept = [line for line in lines if "|" in line or line.startswith("#")]
    return "\n".join(kept)


def to_canonical_array(parsed_model: FRS102ExtractionResponse) -> list[dict]:
    cy = {"period_type": "current_year", **parsed_model.current_year.model_dump()}
    py = {"period_type": "prior_year", **parsed_model.prior_year.model_dump()}
    return [cy, py]


def call_openai(client: OpenAI, model_id: str, user_content: str):
    resp = client.chat.completions.parse(
        model=model_id,
        temperature=0.0,
        messages=[
            {"role": "system", "content": CLOUD_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        response_format=FRS102ExtractionResponse,
    )
    msg = resp.choices[0].message
    parsed_model = msg.parsed
    raw_text = msg.content or (parsed_model.model_dump_json() if parsed_model else "")
    prompt_tok = resp.usage.prompt_tokens if resp.usage else 0
    comp_tok = resp.usage.completion_tokens if resp.usage else 0
    return parsed_model, raw_text, prompt_tok, comp_tok


def call_gemini(client: genai.Client, model_id: str, user_content: str):
    resp = client.models.generate_content(
        model=model_id,
        contents=user_content,
        config=genai_types.GenerateContentConfig(
            system_instruction=CLOUD_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=FRS102ExtractionResponse,
            thinking_config=genai_types.ThinkingConfig(thinking_level="minimal"),
        ),
    )
    raw_text = resp.text or ""
    parsed_model = resp.parsed
    if parsed_model is None and raw_text:
        parsed_model = FRS102ExtractionResponse.model_validate_json(raw_text)
    usage = getattr(resp, "usage_metadata", None)
    prompt_tok = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
    comp_tok = (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
    return parsed_model, raw_text, prompt_tok, comp_tok


def main():
    parser = argparse.ArgumentParser(description="PROM06 Cloud LLM Baselines (GPT-4o & Gemini 2.5 Flash)")
    parser.add_argument("--arm", required=True, choices=list(CLOUD_ARMS.keys()))
    parser.add_argument("--md-dir", required=True, help="Directory containing Stage 1 Markdown (.md) files")
    parser.add_argument("--tag", default="holdout100", help="Cohort tag (e.g. holdout100)")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing")
    parser.add_argument("--sleep", type=float, default=0.3, help="Polite delay between requests (sec)")
    args = parser.parse_args()

    cfg = CLOUD_ARMS[args.arm]
    log_file = DELIVERABLE_ROOT / "logs" / f"04c_{args.arm}_{args.tag}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger(__name__)

    if cfg["provider"] == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing from /home/milopan/datadeck/.env")
        client = OpenAI(api_key=api_key)
    else:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing from /home/milopan/datadeck/.env")
        client = genai.Client(api_key=api_key)

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    md_files = sorted(Path(args.md_dir).glob("*.md"))
    if args.limit > 0:
        md_files = md_files[: args.limit]
    assert md_files, f"No .md files found in {args.md_dir}"

    RAW_PRED_DIR.mkdir(parents=True, exist_ok=True)
    TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
    pred_out = RAW_PRED_DIR / f"preds_{args.arm}_{args.tag}.jsonl"
    tel_out = TELEMETRY_DIR / f"telemetry_{args.arm}_{args.tag}.csv"

    log.info("Starting cloud baseline arm=%s (%s) on %d Markdown files...", args.arm, cfg["model_id"], len(md_files))

    telemetry_rows = []
    total_cost = 0.0

    with open(pred_out, "w", encoding="utf-8") as pf:
        for idx, md_path in enumerate(md_files, 1):
            doc_id = md_path.stem
            raw_md = md_path.read_text(encoding="utf-8")
            filtered_md = extract_tables_only(raw_md)
            user_content = f"Extract the financial data from this Markdown table into the strict JSON schema:\n\n{filtered_md}"

            status = "OK"
            parsed_canonical = None
            raw_output = ""
            prompt_tok = 0
            comp_tok = 0
            json_ok = False
            schema_ok = False

            t0 = time.perf_counter()
            for attempt in range(1, 4):
                try:
                    if cfg["provider"] == "openai":
                        parsed_model, raw_output, prompt_tok, comp_tok = call_openai(client, cfg["model_id"], user_content)
                    else:
                        parsed_model, raw_output, prompt_tok, comp_tok = call_gemini(client, cfg["model_id"], user_content)

                    if parsed_model is not None:
                        parsed_canonical = to_canonical_array(parsed_model)
                        json_ok = True
                        jsonschema.validate(instance=parsed_canonical, schema=schema)
                        schema_ok = True
                    break
                except Exception as exc:
                    if attempt == 3:
                        status = f"API_ERR: {type(exc).__name__}: {exc}"
                        log.error("  [%d/%d] %s FAILED after 3 attempts -> %s", idx, len(md_files), doc_id, status)
                    else:
                        backoff = 2.0 ** attempt
                        log.warning("  [%d/%d] %s attempt %d error (%s); retrying in %.0fs...", idx, len(md_files), doc_id, attempt, type(exc).__name__, backoff)
                        time.sleep(backoff)

            infer_sec = round(time.perf_counter() - t0, 3)
            cost_usd = round(
                (prompt_tok / 1_000_000.0) * cfg["input_usd_per_1m"]
                + (comp_tok / 1_000_000.0) * cfg["output_usd_per_1m"],
                6,
            )
            total_cost += cost_usd

            pf.write(json.dumps({
                "doc_id": doc_id,
                "arm": args.arm,
                "model_id": cfg["model_id"],
                "status": status,
                "json_parseable": json_ok,
                "schema_valid": schema_ok,
                "parsed_output": parsed_canonical,
                "raw_output": raw_output,
            }) + "\n")
            pf.flush()

            telemetry_rows.append({
                "doc_id": doc_id,
                "arm": args.arm,
                "model_id": cfg["model_id"],
                "status": status,
                "raw_md_chars": len(raw_md),
                "filtered_md_chars": len(filtered_md),
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "json_parseable": json_ok,
                "schema_valid": schema_ok,
                "inference_sec": infer_sec,
                "peak_vram_gb": "",
                "cost_usd": cost_usd,
            })

            log.info(
                "  [%3d/%d] %s | %s | tok=%d->%d | %.2fs | $%.5f | schema=%s",
                idx, len(md_files), doc_id, status, prompt_tok, comp_tok, infer_sec, cost_usd, schema_ok,
            )
            if args.sleep > 0:
                time.sleep(args.sleep)

    with open(tel_out, "w", newline="", encoding="utf-8") as tf:
        w = csv.DictWriter(tf, fieldnames=list(telemetry_rows[0].keys()))
        w.writeheader()
        w.writerows(telemetry_rows)

    log.info("=" * 65)
    log.info("CLOUD BASELINE %s COMPLETE | Total Cost: $%.4f ($%.2f / 1,000 docs)", args.arm, total_cost, (total_cost / len(md_files)) * 1000.0)
    log.info("Saved predictions -> %s", pred_out)
    log.info("Saved telemetry   -> %s", tel_out)
    log.info("=" * 65)


if __name__ == "__main__":
    main()
