import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv("/home/milopan/datadeck/.env")

DELIVERABLE_ROOT = Path("/mnt/nvme/prom06_final_deliverable")
ARCHIVE_ROOT = Path("/mnt/nvme/ch_archive/Research_Project/experimental_set")

SCHEMA_PATH = DELIVERABLE_ROOT / "config" / "schema_frs102_21keys.json"
MANIFEST_DIR = DELIVERABLE_ROOT / "data_manifests"
OUTPUT_DIR = DELIVERABLE_ROOT / "outputs"
RAW_PRED_DIR = OUTPUT_DIR / "raw_predictions"
TELEMETRY_DIR = OUTPUT_DIR / "telemetry_logs"
SUMMARY_DIR = OUTPUT_DIR / "summary_tables"
FIGURES_DIR = OUTPUT_DIR / "figures_300dpi"

ADAPTER_V2_DIR = ARCHIVE_ROOT / "models" / "datadeck_ixbrl_adapter_v2"
ADAPTER_V3_DIR = ARCHIVE_ROOT / "models" / "datadeck_ixbrl_adapter_v3"
GGUF_V2_PATH = ADAPTER_V2_DIR / "unsloth.Q4_K_M.gguf"
GGUF_V3_PATH = ADAPTER_V3_DIR / "unsloth.Q4_K_M.gguf"

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "database": os.getenv("DB_NAME", "datadeck_db"),
    "user": os.getenv("DB_USER", "milo"),
    "password": os.getenv("DB_PASS"),
    "port": os.getenv("DB_PORT", "5432"),
}

# Exact 21 trained SLM keys -> local_deck.ocean_financials_v2 columns
SLM_TO_DB_KEY_MAP = {
    "turnover_revenue": "turnover_revenue",
    "cost_of_sales": "cost_of_sales",
    "gross_profit": "gross_profit",
    "administrative_expenses": "administrative_expenses",
    "operating_profit": "operating_profit",
    "tangible_assets": "tangible_assets",
    "trade_debtors": "trade_debtors",
    "debtors": "total_debtors",
    "cash_at_bank_in_hand": "cash_at_bank_in_hand",
    "total_current_assets": "total_current_assets",
    "trade_creditors": "trade_creditors",
    "bank_borrowings": "bank_borrowings",
    "creditors_due_within_one_year": "total_creditors_within_one_year",
    "net_current_assets_liabilities": "net_current_assets_liabilities",
    "total_assets_less_current_liabilities": "total_assets_less_current_liabilities",
    "creditors_after_one_year": "total_creditors_after_one_year",
    "provisions_for_liabilities": "provisions_for_liabilities",
    "net_assets_liabilities": "net_assets_liabilities",
    "called_up_share_capital": "called_up_share_capital",
    "retained_earnings": "retained_earnings",
    "shareholders_funds": "total_shareholders_funds",
}

# Expense/outflow keys stored as strict positive magnitudes in ocean_financials_v2
STRICT_POSITIVE_DB_KEYS = {
    "cost_of_sales",
    "administrative_expenses",
    "tangible_assets",
    "total_creditors_within_one_year",
    "total_creditors_after_one_year",
    "trade_creditors",
    "bank_borrowings",
}

# Statutory rounding anomaly tolerance (£1-£2 iXBRL vs PDF discrepancy)
FLOAT_TOLERANCE_GBP = 2.0
MAX_PAGE_SCOPE = 50
TARGET_LATENCY_SEC = 50.0
VRAM_CEILING_GB = 12.0

BASE_LLAMA3_DIR = ARCHIVE_ROOT / "models" / "base_llama3_8b_instruct"
GGUF_BASE_PATH = BASE_LLAMA3_DIR / "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf"
GBNF_PATH = DELIVERABLE_ROOT / "config" / "frs102_21keys.gbnf"
