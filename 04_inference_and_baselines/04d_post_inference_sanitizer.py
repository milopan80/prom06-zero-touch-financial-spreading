import os
import json
import glob
from pathlib import Path

# ================= ⚙️ CONFIGURATION =================
BASE_DIR = "/mnt/nvme/ch_archive/ch-register/Pipeline_targets"
INPUT_JSON_DIR  = os.path.join(BASE_DIR, "JSON_Data/00_pending_db")
OUTPUT_JSON_DIR = os.path.join(BASE_DIR, "JSON_Data/01_sanitized_ready")

os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)

# The exact columns from your ocean_financials_v2 table
VALID_COLUMNS = {
    "average_number_employees", "director_loans_advances", "depreciation_amortisation_charge", 
    "capex_additions", "turnover_revenue", "cost_of_sales", "gross_profit", "administrative_expenses", 
    "operating_profit", "interest_payable", "tax_on_profit", "profit_for_financial_year", 
    "dividends_paid", "intangible_assets", "tangible_assets", "investments_fixed_assets", 
    "total_fixed_assets", "inventories", "trade_debtors", "total_debtors", "cash_at_bank_in_hand", 
    "total_current_assets", "trade_creditors", "bank_borrowings", "total_creditors_within_one_year", 
    "net_current_assets_liabilities", "total_assets_less_current_liabilities", 
    "total_creditors_after_one_year", "provisions_for_liabilities", "net_assets_liabilities", 
    "called_up_share_capital", "retained_earnings", "total_shareholders_funds", "loans_from_directors", 
    "other_borrowings", "intangible_capex", "research_and_development", "profit_before_tax", 
    "called_up_share_capital_not_paid", "number_of_shares", "finance_leases", "intercompany_debtors", 
    "intercompany_creditors", "staff_costs", "director_remuneration", "related_party_debtors", 
    "related_party_creditors", "distribution_costs", "other_operating_income", "period_type"
}

# 1. Map LLM stubbornness to the correct DB columns
KEY_MAPPINGS = {
    "total_creditors": "total_creditors_within_one_year",
    "creditors_due_after_one_year": "total_creditors_after_one_year",
    "debtors": "total_debtors"
}

# 2. Force these fields to be negative floats (expenses/outflows)
ALWAYS_NEGATIVE_FIELDS = {
    "cost_of_sales", "administrative_expenses", "interest_payable", 
    "tax_on_profit", "dividends_paid", "distribution_costs", 
    "depreciation_amortisation_charge", "staff_costs",
    "total_creditors_within_one_year", "total_creditors_after_one_year", 
    "trade_creditors", "intercompany_creditors"
}

def sanitize_record(record: dict) -> dict:
    clean_record = {}
    
    for key, value in record.items():
        # Skip nulls completely
        if value is None:
            continue
            
        # Fix mapped keys (e.g., 'total_creditors' -> 'total_creditors_within_one_year')
        mapped_key = KEY_MAPPINGS.get(key, key)
        
        # Drop keys that aren't in the database schema
        if mapped_key not in VALID_COLUMNS:
            continue

        # 1. 🟢 Handle period_type specially (it must stay a string)
        if mapped_key == "period_type":
            if isinstance(value, list) and len(value) > 0:
                clean_record[mapped_key] = str(value[0])
            else:
                clean_record[mapped_key] = str(value)
            continue

        # 2. 🟢 UNPACK LEGACY LISTS (e.g., [123.0] -> 123.0)
        if isinstance(value, list):
            if len(value) > 0:
                value = value[0]
            else:
                continue # Skip empty lists
                
        # 3. Clean the numeric value
        if isinstance(value, (int, float)):
            clean_val = float(value)
        elif isinstance(value, str):
            try:
                # Strip commas and handle bracketed negatives if the LLM output a string
                val_str = value.replace(',', '').strip()
                if val_str.startswith('(') and val_str.endswith(')'):
                    clean_val = -float(val_str[1:-1])
                else:
                    clean_val = float(val_str)
            except ValueError:
                continue # Skip if it's unparseable text like "N/A"
        else:
            continue # Skip any other weird dicts/objects the AI invented
            
        # 4. Force expenses/liabilities to be negative if the LLM forgot
        if mapped_key in ALWAYS_NEGATIVE_FIELDS and isinstance(clean_val, float):
            if clean_val > 0:
                clean_val = -clean_val
                
        clean_record[mapped_key] = clean_val
        
    return clean_record

def run_sanitizer():
    json_files = glob.glob(os.path.join(INPUT_JSON_DIR, "*.json"))
    print(f"🧹 Found {len(json_files)} raw JSON files to sanitize...")
    
    processed = 0
    for filepath in json_files:
        filename = os.path.basename(filepath)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"⚠️ Skipping {filename}: Invalid JSON")
                continue
                
        if not isinstance(data, list):
            data = [data]
            
        sanitized_data = []
        for idx, rec in enumerate(data):
            clean_rec = sanitize_record(rec)
            
            # 1. HARDCODE PERIOD TYPE (Don't trust the AI)
            clean_rec["period_type"] = "current_year" if idx == 0 else "prior_year"
            
            # 2. ANTI-HALLUCINATION MATH AUDIT (P&L)
            if "cost_of_sales" in clean_rec and "gross_profit" in clean_rec:
                turnover = clean_rec.get("turnover_revenue", 0.0)
                cos = clean_rec.get("cost_of_sales", 0.0)
                gp = clean_rec.get("gross_profit", 0.0)
                if abs((turnover + cos) - gp) > 5.0:
                    del clean_rec["cost_of_sales"]
                    del clean_rec["gross_profit"]
                    print(f"   [Audit] Dropped hallucinated P&L numbers in {filename}")

            # 3. ANTI-HALLUCINATION: BALANCE SHEET CEILINGS 
            # Net Assets MUST equal Total Shareholders' Funds. 
            net_assets = clean_rec.get("net_assets_liabilities")
            share_funds = clean_rec.get("total_shareholders_funds")
            if net_assets is not None and share_funds is not None:
                if abs(net_assets - share_funds) > 5.0:
                    del clean_rec["total_shareholders_funds"]
                    if "retained_earnings" in clean_rec:
                        del clean_rec["retained_earnings"]
                    print(f"   [Audit] Dropped hallucinated Equity/Reserves in {filename}")
                    
            # CEILING: Net Current Assets cannot be > Total Current Assets
            tca = clean_rec.get("total_current_assets")
            nca = clean_rec.get("net_current_assets_liabilities")
            if tca is not None and nca is not None and nca > tca:
                del clean_rec["net_current_assets_liabilities"]
                print(f"   [Audit] Dropped impossible Net Current Assets in {filename}")

            # CEILING: Net Assets cannot be > Total Assets Less Current Liabs
            talcl = clean_rec.get("total_assets_less_current_liabilities")
            if talcl is not None and net_assets is not None and net_assets > talcl:
                del clean_rec["net_assets_liabilities"]
                print(f"   [Audit] Dropped impossible Net Assets in {filename}")
                    
            # 4. ANTI-HALLUCINATION: MAGNITUDE AUDIT (The "x1000" bug)
            if net_assets is not None and net_assets > 0:
                for key in ["total_assets_less_current_liabilities", "total_fixed_assets", "total_current_assets"]:
                    val = clean_rec.get(key)
                    if val is not None and val > (net_assets * 10):
                        del clean_rec[key]
                        print(f"   [Audit] Dropped magnitude hallucination for {key} in {filename}")

            # 5. ANTI-HALLUCINATION: THE SMEAR AUDIT
            # If the exact same value appears in 3+ unrelated top-level categories, wipe those keys
            val_counts = {}
            for k, v in clean_rec.items():
                if isinstance(v, float) and abs(v) > 100:
                    val_counts[abs(v)] = val_counts.get(abs(v), 0) + 1
            
            smeared_wipes = 0
            for k, v in list(clean_rec.items()):
                if isinstance(v, float) and abs(v) > 100 and val_counts.get(abs(v), 0) >= 3:
                    del clean_rec[k]
                    smeared_wipes += 1
            if smeared_wipes > 0:
                print(f"   [Audit] Dropped {smeared_wipes} smeared keys in {filename}")

            sanitized_data.append(clean_rec)
        
        # Save to the ready folder
        out_path = os.path.join(OUTPUT_JSON_DIR, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(sanitized_data, f, indent=2)
            
        processed += 1
        
    print(f"✅ Sanitization complete. {processed} files ready for DB in: {OUTPUT_JSON_DIR}")

if __name__ == "__main__":
    run_sanitizer()