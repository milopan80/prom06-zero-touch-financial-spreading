import os
import glob
import json
import logging
import psycopg2
import shutil
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv("/home/milopan/datadeck/.env")

# ==========================================
# ⚙️ CONFIGURATION & ALIGNMENT
# ==========================================
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

SCHEMA = "local_deck"
TABLE_NAME = "ocean_financials_v2"

# 🚨 FOLDER ALIGNMENT (Mapped to the strict sequential taxonomy)
BASE_DIR = "/mnt/nvme/ch_archive/ch-register/Pipeline_targets"
INPUT_JSON_DIR = os.path.join(BASE_DIR, "JSON_Data/01_sanitized_ready")
COMPLETED_JSON_DIR = os.path.join(BASE_DIR, "JSON_Data/02_completed_ingest")
QUARANTINE_DIR = os.path.join(BASE_DIR, "JSON_Data/02_quarantine_json")

os.makedirs(COMPLETED_JSON_DIR, exist_ok=True)
os.makedirs(QUARANTINE_DIR, exist_ok=True)

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "datadeck_db"),
    "user": os.getenv("DB_USER", "milo"),
    "password": os.getenv("DB_PASS"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432")
}

# 🚨 STRICT SCHEMA LOCKDOWN
VALID_DB_COLUMNS = {
    "instance_id", "company_number", "company_name", "period_start_date", "period_end_date",
    "extracted_at", "average_number_employees", "director_loans_advances", 
    "depreciation_amortisation_charge", "capex_additions", "turnover_revenue", 
    "cost_of_sales", "gross_profit", "administrative_expenses", "operating_profit", 
    "interest_payable", "tax_on_profit", "profit_for_financial_year", "dividends_paid", 
    "intangible_assets", "tangible_assets", "investments_fixed_assets", "total_fixed_assets", 
    "inventories", "trade_debtors", "total_debtors", "cash_at_bank_in_hand", 
    "total_current_assets", "trade_creditors", "bank_borrowings", "total_creditors_within_one_year", 
    "net_current_assets_liabilities", "total_assets_less_current_liabilities", 
    "total_creditors_after_one_year", "provisions_for_liabilities", "net_assets_liabilities", 
    "called_up_share_capital", "retained_earnings", "total_shareholders_funds", 
    "loans_from_directors", "other_borrowings", "intangible_capex", "research_and_development", 
    "profit_before_tax", "called_up_share_capital_not_paid", "number_of_shares", 
    "finance_leases", "intercompany_debtors", "intercompany_creditors", "staff_costs", 
    "director_remuneration", "related_party_debtors", "related_party_creditors", 
    "distribution_costs", "other_operating_income", "origin_source"
}

# ==========================================
# 🧠 THE TRANSLATOR & ENGINE
# ==========================================
KEY_MAPPING = {
    "operating_profit_loss": "operating_profit",
    "shareholders_funds": "total_shareholders_funds",
    "creditors_due_within_one_year": "total_creditors_within_one_year",
    "creditors_after_one_year": "total_creditors_after_one_year",
    "debtors": "total_debtors"
}

def translate_keys(record):
    translated = {}
    for k, v in record.items():
        new_key = KEY_MAPPING.get(k, k)
        translated[new_key] = v
    return translated

def enforce_numeric_types(record):
    """🛡️ POISON PILL PROTECTION: Prevents SLM string hallucinations from crashing Postgres."""
    string_columns = {'instance_id', 'company_number', 'company_name', 'period_start_date', 'period_end_date', 'extracted_at', 'origin_source'}
    
    for key, value in list(record.items()):
        if value is not None and key not in string_columns:
            try:
                record[key] = float(value)
            except (ValueError, TypeError):
                # If the SLM hallucinated text like "N/A", nullify it to protect the DB batch
                record[key] = None
    return record

def apply_ixbrl_engine_logic(quant_data):
    """Replicates the exact mathematical patching and standardization logic."""
    # 1. Strict Positives
    strict_positive_keys = [
        'cost_of_sales', 'administrative_expenses', 'distribution_costs', 
        'interest_payable', 'dividends_paid', 'tangible_assets', 
        'intangible_assets', 'total_fixed_assets'
    ]
    for key in strict_positive_keys:
        if quant_data.get(key) is not None:
            quant_data[key] = abs(quant_data[key])

    # 2. Employee cleanup
    if quant_data.get('average_number_employees') is not None and quant_data['average_number_employees'] < 0:
        quant_data['average_number_employees'] = None

    # 3. Overdraft Shifting
    if quant_data.get('cash_at_bank_in_hand') is not None and quant_data['cash_at_bank_in_hand'] < 0:
        overdraft = abs(quant_data['cash_at_bank_in_hand'])
        quant_data['bank_borrowings'] = (quant_data.get('bank_borrowings') or 0.0) + overdraft
        quant_data['cash_at_bank_in_hand'] = 0.0

    # 4. P&L Rescues
    if quant_data.get('gross_profit') is None and quant_data.get('turnover_revenue') is not None and quant_data.get('cost_of_sales') is not None:
        quant_data['gross_profit'] = quant_data['turnover_revenue'] - quant_data['cost_of_sales']

    if quant_data.get('operating_profit') is None:
        gp = quant_data.get('gross_profit')
        admin = quant_data.get('administrative_expenses') or 0.0
        dist = quant_data.get('distribution_costs') or 0.0
        other_inc = quant_data.get('other_operating_income') or 0.0
        if gp is not None: 
            quant_data['operating_profit'] = gp - admin - dist + other_inc

    # 5. Balance Sheet Rescues
    if quant_data.get('total_current_assets') is None:
        nca = quant_data.get('net_current_assets_liabilities')
        creditors_1yr = quant_data.get('total_creditors_within_one_year')
        if nca is not None and creditors_1yr is not None:
            quant_data['total_current_assets'] = nca + creditors_1yr
        else:
            inv = quant_data.get('inventories') or 0.0
            debt = quant_data.get('total_debtors') or quant_data.get('trade_debtors') or 0.0
            cash = quant_data.get('cash_at_bank_in_hand') or 0.0
            if any(v is not None for v in [quant_data.get('inventories'), quant_data.get('total_debtors'), quant_data.get('cash_at_bank_in_hand')]):
                quant_data['total_current_assets'] = inv + debt + cash
    
    net_assets = quant_data.get('net_assets_liabilities')
    equity = quant_data.get('total_shareholders_funds')
    if net_assets is not None and (equity is None or abs(net_assets - equity) > 10):
        quant_data['total_shareholders_funds'] = net_assets

    if quant_data.get('retained_earnings') is None:
        sc = quant_data.get('called_up_share_capital') or 0.0
        if net_assets is not None:
            quant_data['retained_earnings'] = net_assets - sc

    if quant_data.get('total_creditors_after_one_year') is None:
        talcl = quant_data.get('total_assets_less_current_liabilities')
        equity = quant_data.get('total_shareholders_funds') or quant_data.get('net_assets_liabilities')
        prov = quant_data.get('provisions_for_liabilities') or 0.0
        if talcl is not None and equity is not None:
            calc_lt_debt = talcl - equity - prov
            if calc_lt_debt > 10: 
                quant_data['total_creditors_after_one_year'] = calc_lt_debt

    return quant_data

# ==========================================
# 💾 DATABASE UPSERT & CLEANUP LOGIC
# ==========================================
def ingest_slm_batch():
    json_files = glob.glob(os.path.join(INPUT_JSON_DIR, "*.json"))
    if not json_files:
        logging.info(f"📂 Found 0 JSON files in {INPUT_JSON_DIR}. Batch complete.")
        return

    logging.info(f"Locked in {len(json_files)} SLM JSON files for Database Ingestion...")
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    # ==========================================
    # 🚨 BULK METADATA LOOKUP (Name + Exact Date)
    # ==========================================
    unique_company_numbers = tuple(set([os.path.basename(f).split('_')[0] for f in json_files]))
    company_metadata = {}
    
    if unique_company_numbers:
        try:
            # Swap 'period_end_date' for 'target_filing_date'
            query = f"""
                SELECT 
                    r.company_number, 
                    r.company_name, 
                    t.target_filing_date 
                FROM {SCHEMA}.ch_register r
                JOIN {SCHEMA}.pipeline_targets_v2 t 
                  ON r.company_number = t.company_number
                WHERE r.company_number IN %s
            """
            cur.execute(query, (unique_company_numbers,))
            
            for row in cur.fetchall():
                comp_num = row[0]
                comp_name = row[1]
                db_date = str(row[2]) if row[2] else None
                
                # Extract just the "-MM-DD" portion (e.g., "-03-31")
                month_day = db_date[4:10] if db_date and len(db_date) >= 10 else "-12-31"
                
                company_metadata[comp_num] = {
                    "name": comp_name,
                    "month_day": month_day
                }
        except Exception as e:
            logging.warning(f"Could not fetch company metadata: {e}")
            conn.rollback()

    batch_data = []
    successfully_parsed_files = []
    successfully_parsed_companies = set()
    
    for file_path in json_files:
        try:
            filename = os.path.basename(file_path).replace('.json', '')
            parts = filename.split('_')
            company_number = parts[0]
            base_year = int(parts[1]) if len(parts) > 1 else 2024
            
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                
            if not raw_data:
                # Empty JSON, quarantine it
                shutil.move(file_path, os.path.join(QUARANTINE_DIR, os.path.basename(file_path)))
                continue

            if isinstance(raw_data, list):
                for item in raw_data:
                    clean_record = translate_keys(item)
                    clean_record = enforce_numeric_types(clean_record) # 🛡️ Apply Type Enforcer
                    
                    period_type = clean_record.pop('period_type', 'current_year')
                    target_year = base_year - 1 if period_type == 'prior_year' else base_year
                    
                    # 🛠️ THE FIX: Inject the exact Month/Day from the database
                    meta = company_metadata.get(company_number, {})
                    comp_name = meta.get("name")
                    month_day = meta.get("month_day", "-12-31") # Fallback to Dec 31 if DB is missing data
                    
                    exact_period_end = f"{target_year}{month_day}"
                    
                    clean_record['period_end_date'] = exact_period_end
                    clean_record['company_number'] = company_number
                    clean_record['company_name'] = comp_name
                    clean_record['instance_id'] = f"{company_number}_{exact_period_end}"
                    clean_record['origin_source'] = 'SLM'
                    
                    clean_record = apply_ixbrl_engine_logic(clean_record)
                    final_record = {k: v for k, v in clean_record.items() if k in VALID_DB_COLUMNS}
                    
                    batch_data.append(final_record)
                
                successfully_parsed_files.append(file_path)
                successfully_parsed_companies.add(company_number)
                    
        except json.JSONDecodeError:
            logging.error(f"❌ Corrupt JSON syntax in {file_path}, moving to quarantine.")
            shutil.move(file_path, os.path.join(QUARANTINE_DIR, os.path.basename(file_path)))
        except Exception as e:
            logging.error(f"Failed to process {file_path}: {e}")

    if not batch_data:
        logging.info("No valid records to ingest after processing.")
        cur.close()
        conn.close()
        return

    # 🚨 DEDUPLICATION FIX: Filter out overlapping prior years
    unique_batch = {}
    for row in batch_data:
        unique_batch[row['instance_id']] = row
        
    deduplicated_data = list(unique_batch.values())

    columns = list(VALID_DB_COLUMNS)
    columns_str = ', '.join(columns)
    
    # ⚡ COALESCE LOCKDOWN LOGIC
    update_fragments = []
    for k in columns:
        if k in ['instance_id', 'company_number', 'origin_source', 'period_end_date', 'extracted_at']:
            continue
        update_fragments.append(f"{k} = COALESCE(EXCLUDED.{k}, {TABLE_NAME}.{k})")
            
    update_clause = ', '.join(update_fragments)
    
    upsert_query = f"""
    INSERT INTO {SCHEMA}.{TABLE_NAME} ({columns_str})
    VALUES %s
    ON CONFLICT (instance_id) DO UPDATE SET 
        {update_clause},
        origin_source = EXCLUDED.origin_source,
        extracted_at = CURRENT_TIMESTAMP
    """
    
    values = [[row.get(k) for k in columns] for row in deduplicated_data]
    
    try:
        # 1. Execute the main data ingestion
        execute_values(cur, upsert_query, values, page_size=5000)
        
        # 2. Update the State Machine (pipeline_targets_v2) to COMPLETE
        if successfully_parsed_companies:
            status_query = f"""
                UPDATE {SCHEMA}.pipeline_targets_v2 
                SET pipeline_status = 'COMPLETE', updated_at = CURRENT_TIMESTAMP
                WHERE company_number IN %s AND pipeline_status != 'COMPLETE'
            """
            cur.execute(status_query, (tuple(successfully_parsed_companies),))
            logging.info(f"✅ State Machine: Flagged {len(successfully_parsed_companies)} companies as 'COMPLETE'.")

        # Commit ALL database changes together (Data + Status Update)
        conn.commit()
        logging.info(f"✅ SUCCESS: Upserted {len(deduplicated_data)} unique records (CY & PY) into {TABLE_NAME}.")
        
        # 3. Clean up the folder - Only move files that actually committed successfully
        moved_count = 0
        for fpath in successfully_parsed_files:
            filename = os.path.basename(fpath)
            dest = os.path.join(COMPLETED_JSON_DIR, filename)
            
            # Remove from dest if it already exists to avoid shutil.move overwrite errors
            if os.path.exists(dest):
                os.remove(dest)
                
            shutil.move(fpath, dest)
            moved_count += 1
            
        logging.info(f"📁 Cleanup: Moved {moved_count} JSON files to '{os.path.basename(COMPLETED_JSON_DIR)}'.")

    except Exception as e:
        logging.error(f"❌ DB Error during ingest: {e}")
        conn.rollback()  # Rolls back the upsert AND the status update if anything fails
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    ingest_slm_batch()