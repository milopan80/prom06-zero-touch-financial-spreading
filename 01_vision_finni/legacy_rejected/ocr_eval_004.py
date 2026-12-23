import os
# Suppress internal OpenMP multi-threading within individual Tesseract instances
os.environ['OMP_THREAD_LIMIT'] = '1'

import fitz
from PIL import Image
import pytesseract
from pytesseract import Output
import io
import time
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed

# Strict NVMe Paths
BASE_DIR = "/mnt/nvme/ch_archive/Research_Project/experimental_set"
SCANNED_DIR = os.path.join(BASE_DIR, "holdout_pdfs")       # The newly downloaded 500 evaluation PDFs
EVAL_DIR = os.path.join(BASE_DIR, "holdout_ocr_chunks")    # The destination for the isolated evaluation text
os.makedirs(EVAL_DIR, exist_ok=True)

# Test Parameters
MAX_WORKERS = 35
CHUNK_SIZE = 5

# Expanded Phase 0 iXBRL Semantic Targeting Matrix
TARGET_KEYWORDS = [
    'balance sheet', 'statement of financial position', 
    'income statement', 'profit and loss', 'statement of comprehensive income',
    'cash flow', 'statement of cash flows', 'changes in equity',
    'fixed assets', 'property, plant', 'intangible assets', 'investment property',
    'current assets', 'inventories', 'stocks', 'debtors', 'cash at bank', 'cash and cash equivalents',
    'creditors: amounts falling due within one year', 'creditors due within one year',
    'net current assets', 'net current liabilities', 'total assets less current liabilities',
    'creditors: amounts falling due after more than one year', 'creditors due after',
    'provisions for liabilities', 'net assets', 'capital and reserves', 'shareholders funds', 
    'called up share capital', 'retained earnings', 'turnover', 'revenue', 'gross profit', 
    'administrative expenses', 'operating profit', 'profit before tax', 'tax on profit', 
    'profit for the financial year'
]

def process_single_pdf(filename):
    """Worker process with dynamic RAM flushing and unbounded page traversal."""
    pdf_path = os.path.join(SCANNED_DIR, filename)
    txt_path = os.path.join(EVAL_DIR, filename.replace('.pdf', '.txt'))
    
    try:
        full_text = f"--- EVALUATION: {filename} ---\n\n"
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        gold_pages = 0
        current_page = 0
        
        # Process the entire document in dynamic chunks to prevent RAM saturation
        while current_page < total_pages:
            chunk_end = min(current_page + CHUNK_SIZE, total_pages)
            
            for page_num in range(current_page, chunk_end):
                page = doc.load_page(page_num)
                # Render to 200 DPI memory pixmap
                pix = page.get_pixmap(matrix=fitz.Matrix(200/72, 200/72))
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                
                try:
                    # Enforce a 60-second timeout to prevent deadlocks on corrupted image streams
                    ocr_data = pytesseract.image_to_data(img, config='--oem 3 --psm 11', output_type=Output.DICT, timeout=60)
                except RuntimeError as e:
                    if 'timeout' in str(e).lower():
                        img.close()
                        continue
                    raise e
                
                page_text = " ".join([text for text, conf in zip(ocr_data['text'], ocr_data['conf']) if text.strip() and int(conf) > 30])
                
                # Explicitly close and destroy the memory objects
                img.close()
                del img
                del pix
                del page
                
                # Evaluate against the expanded keyword matrix
                if any(kw in page_text.lower() for kw in TARGET_KEYWORDS):
                    full_text += f"--- PAGE {page_num + 1} ---\n{page_text}\n\n"
                    gold_pages += 1
            
            # Force garbage collection at the chunk boundary
            gc.collect()
            current_page += CHUNK_SIZE
                
        doc.close()
        
        if gold_pages > 0:
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            return f"SUCCESS: {filename} ({gold_pages} financial pages extracted)"
        else:
            return f"SKIPPED (No Keywords): {filename}"
            
    except Exception as e:
        return f"ERROR {filename}: {str(e)}"

def main():
    pdf_files = [f for f in os.listdir(SCANNED_DIR) if f.endswith('.pdf')]
    
    if not pdf_files:
        print(f"Error: No PDF files found in {SCANNED_DIR}")
        return

    print(f"Starting Iteration 004: Dynamic Chunking Evaluation of {len(pdf_files)} files...")
    start_time = time.time()
    
    success_count = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_single_pdf, filename): filename for filename in pdf_files}
        
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if "SUCCESS" in result:
                success_count += 1
            if i % 10 == 0 or i == len(pdf_files):
                print(f"Progress: {i}/{len(pdf_files)} files processed...")

    duration = time.time() - start_time
    print(f"\nExecution Complete in {duration:.2f}s.")
    print(f"Extracted targeted financial data from {success_count} matching files.")

if __name__ == "__main__":
    main()