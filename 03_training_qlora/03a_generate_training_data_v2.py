import os
import json
import psycopg2
from psycopg2.extras import RealDictCursor
import re
import glob
from dotenv import load_dotenv

# ================= ⚙️ CONFIGURATION =================
load_dotenv("/home/milopan/datadeck/.env")

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "datadeck_db"),
    "user": os.getenv("DB_USER", "milo"),
    "password": os.getenv("DB_PASS"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432")
}

# 🚨 Pointing to the new Markdown directory and the V2 output
MD_CORPUS_DIR = "/mnt/nvme/ch_archive/Research_Project/experimental_set/ocr_corpus/holdout_2"
OUTPUT_JSONL = "/mnt/nvme/ch_archive/Research_Project/experimental_set/train_v2.jsonl"

TAXONOMY_MAP = {
    'TurnoverRevenue': 'turnover_revenue',
    'CostSales': 'cost_of_sales',
    'GrossProfitLoss': 'gross_profit',
    'AdministrativeExpenses': 'administrative_expenses',
    'OperatingProfitLoss': 'operating_profit',
    'PropertyPlantEquipment': 'tangible_assets',
    'TradeDebtorsTradeReceivables': 'trade_debtors',
    'Debtors': 'debtors', # Adjusted to match inference keys if needed
    'CashBankOnHand': 'cash_at_bank_in_hand',
    'CurrentAssets': 'total_current_assets',
    'TradeCreditorsTradePayables': 'trade_creditors',
    'BankBorrowings': 'bank_borrowings',
    'CreditorsAmountsFallingDueWithinOneYear': 'creditors_due_within_one_year',
    'NetCurrentAssetsLiabilities': 'net_current_assets_liabilities',
    'TotalAssetsLessCurrentLiabilities': 'total_assets_less_current_liabilities',
    'CreditorsAmountsFallingDueAfterMoreThanOneYear': 'creditors_after_one_year',
    'ProvisionsForLiabilitiesBalanceSheetSubtotal': 'provisions_for_liabilities',
    'NetAssetsLiabilities': 'net_assets_liabilities',
    'CalledUpShareCapital': 'called_up_share_capital',
    'RetainedEarningsAccumulatedLosses': 'retained_earnings',
    'ShareholdersFunds': 'shareholders_funds'
}

def load_lexicon_map():
    """Loads semantic variance mappings from the database."""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    lexicon = {}
    try:
        cur.execute("SELECT pure_tag, raw_accountant_label FROM research.slm_lexicon_whitelist")
        for pure_tag, label in cur.fetchall():
            if pure_tag in TAXONOMY_MAP:
                datadeck_key = TAXONOMY_MAP[pure_tag]
                if datadeck_key not in lexicon:
                    lexicon[datadeck_key] = []
                lexicon[datadeck_key].append(label.lower().strip())
        return lexicon
    except Exception as e:
        print(f"DB Error Loading Lexicon: {e}")
        return {}
    finally:
        cur.close()
        conn.close()

def get_temporal_ground_truth(company_number, reporting_year):
    """Fetches purely the CY and PY integers for a specific filing year."""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor(cursor_factory=RealDictCursor)
    prior_year = reporting_year - 1
    
    try:
        cur.execute("""
            SELECT period_end_date, pure_tag, numeric_value
            FROM research.ixbrl_quant_raw_tags_v2 
            WHERE company_number = %s 
            AND EXTRACT(YEAR FROM period_end_date) IN (%s, %s)
            ORDER BY period_end_date DESC
        """, (company_number, reporting_year, prior_year))
        
        rows = cur.fetchall()
        periods = {}
        for row in rows:
            date_str = str(row['period_end_date'])
            tag = row['pure_tag']
            val = row['numeric_value']
            
            if date_str not in periods:
                periods[date_str] = {"period_type": "current_year" if str(reporting_year) in date_str else "prior_year", "period_end_date": date_str}
                
            if tag in TAXONOMY_MAP:
                periods[date_str][TAXONOMY_MAP[tag]] = float(val)
                
        # Ensure we return them sorted (CY first, PY second)
        return sorted(list(periods.values()), key=lambda x: x["period_end_date"], reverse=True)[:2]
    finally:
        cur.close()
        conn.close()

def extract_tables_only(markdown_text):
    """Token Economy Hack: Strips non-tabular boilerplate text to save VRAM."""
    lines = markdown_text.split('\n')
    table_lines = [line for line in lines if '|' in line or line.startswith('#')]
    return '\n'.join(table_lines)

def strict_intersection_exists(value, target_key, text_chunk, lexicon_map):
    """The hardened intersection rule preventing false positive training data."""
    if value is None or value == 0: # We ignore zeros as they are rarely printed
        return False
        
    text_lower = text_chunk.lower()
    
    # 1. Semantic Check (Does the table actually contain the word "Assets" or "Creditors"?)
    valid_labels = lexicon_map.get(target_key, [])
    if not any(label in text_lower for label in valid_labels):
        return False

    # 2. Strict Numeric Check (Re-using our hardened regex from the Yield Audit)
    abs_val = abs(value)
    str_raw = str(int(abs_val))       
    str_comma = f"{int(abs_val):,}"   
    
    patterns = [
        rf"(?<!\d){str_raw}(?!\d)",             
        rf"(?<!\d){str_comma}(?!\d)",           
        rf"\(\s*{str_raw}\s*\)",                
        rf"\(\s*{str_comma}\s*\)",              
        rf"-\s*{str_raw}(?!\d)",                
        rf"-\s*{str_comma}(?!\d)",              
        rf"(?<!\d)1\s*{str_raw}\s*[\)\}}]",     
        rf"(?<!\d)1\s*{str_comma}\s*[\)\}}]"    
    ]
    
    combined_pattern = "|".join(patterns)
    sanitized_decimals = re.sub(r'(?<=\d)\.(?=\d{3}(?!\d))', ',', text_chunk)
    
    return bool(re.search(combined_pattern, sanitized_decimals))

def generate_llama3_prompt(compressed_md, target_json_array):
    """Wraps the data in Meta Llama 3's strict instructional template."""
    system_prompt = """You are an expert UK statutory accountant and data extraction engine. 
Your task is to parse optical Markdown tables from FRS 102 financial filings and strictly map them to a predefined JSON schema.

RULES:
1. Output ONLY valid JSON. No conversational text.
2. The output must be a JSON array containing two objects: one for the Current Year (CY) and one for the Prior Year (PY).
3. Extract negative numbers correctly (e.g., if the markdown shows | (5,000) |, output -5000).
4. If a value does not exist in the text, omit the key entirely or output null. Do not calculate missing totals."""

    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
    prompt += f"<|start_header_id|>user<|end_header_id|>\n\nExtract the financial data from this Markdown table into the strict JSON schema:\n\n{compressed_md}<|eot_id|>"
    prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n{json.dumps(target_json_array, indent=2)}<|eot_id|>"
    
    return {"text": prompt}

def process_document(filepath, lexicon_map):
    filename = os.path.basename(filepath)
    match = re.search(r'([A-Z]{2}[0-9]{6}|[0-9]{8})_([0-9]{4})', filename)
    if not match:
        return None
        
    company_number = match.group(1)
    reporting_year = int(match.group(2))
    
    ground_truth_records = get_temporal_ground_truth(company_number, reporting_year)
    if not ground_truth_records:
        return None

    with open(filepath, 'r', encoding='utf-8') as f:
        raw_md = f.read()

    # Apply the Token Economy Hack
    compressed_md = extract_tables_only(raw_md)
    if len(compressed_md.strip()) < 50:
        return None # Skip documents with no tables

    target_array = []
    
    for record in ground_truth_records:
        chunk_target = {
            "period_type": record.get("period_type"),
        }
        
        for db_key in TAXONOMY_MAP.values():
            db_value = record.get(db_key)
            # The intersection rule: If the text doesn't contain the number AND semantic word, set to null
            if strict_intersection_exists(db_value, db_key, compressed_md, lexicon_map):
                chunk_target[db_key] = db_value 
            else:
                chunk_target[db_key] = None
                
        target_array.append(chunk_target)

    # Only generate a prompt if we actually intersected some data
    has_data = any(val is not None for record in target_array for k, val in record.items() if k not in ["period_type", "period_end_date"])
    
    if has_data:
        return generate_llama3_prompt(compressed_md, target_array)
    return None

def main():
    print("Loading global lexicon map...")
    lexicon_map = load_lexicon_map()
    
    if not lexicon_map:
        print("CRITICAL FAILURE: research.slm_lexicon_whitelist is empty.")
        return
        
    md_files = glob.glob(os.path.join(MD_CORPUS_DIR, "*.md"))
    print(f"Generating Llama-3 QLoRA Dataset from {len(md_files)} Markdown files...")
    
    all_jsonl_lines = []
    
    for filepath in md_files:
        prompt_data = process_document(filepath, lexicon_map)
        if prompt_data:
            all_jsonl_lines.append(prompt_data)
            
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for line in all_jsonl_lines:
            f.write(json.dumps(line) + '\n')
            
    print(f"✅ Successfully generated {len(all_jsonl_lines)} mathematically verified training prompts.")
    print(f"Saved to: {OUTPUT_JSONL}")

if __name__ == "__main__":
    main()