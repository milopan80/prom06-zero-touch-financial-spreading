import os
import fitz
from PIL import Image
import pytesseract
from pytesseract import Output
import io
import time

# Strict NVMe Paths
BASE_DIR = "/mnt/nvme/ch_archive/Research_Project/experimental_set"
SCANNED_DIR = os.path.join(BASE_DIR, "scanned")
EVAL_DIR = os.path.join(BASE_DIR, "eval_psm11")
os.makedirs(EVAL_DIR, exist_ok=True)

# Test Parameters
SAMPLE_SIZE = 100
TARGET_KEYWORDS = ['balance sheet', 'fixed assets', 'current assets']

def evaluate_psm11():
    pdf_files = [f for f in os.listdir(SCANNED_DIR) if f.endswith('.pdf')][:SAMPLE_SIZE]
    processed_count = 0
    
    print(f"Starting isolated evaluation of {len(pdf_files)} files using --psm 11...")
    start_time = time.time()

    for filename in pdf_files:
        pdf_path = os.path.join(SCANNED_DIR, filename)
        txt_path = os.path.join(EVAL_DIR, filename.replace('.pdf', '.txt'))
        
        full_text = f"--- EVALUATION: {filename} ---\n\n"
        doc = fitz.open(pdf_path)
        gold_pages = 0
        
        # Scan up to the first 10 pages for financial data
        for page_num in range(min(10, len(doc))):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(matrix=fitz.Matrix(200/72, 200/72))
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            
            # Execute with the new sparse segmentation mode
            ocr_data = pytesseract.image_to_data(img, config='--oem 3 --psm 11', output_type=Output.DICT)
            
            # Simplified reconstruction bypassing the old Y_TOLERANCE logic for raw extraction
            page_text = " ".join([text for text, conf in zip(ocr_data['text'], ocr_data['conf']) if text.strip() and int(conf) > 30])
            
            img.close()
            
            if any(kw in page_text.lower() for kw in TARGET_KEYWORDS):
                full_text += f"--- PAGE {page_num + 1} ---\n{page_text}\n\n"
                gold_pages += 1
                
        doc.close()
        
        if gold_pages > 0:
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            processed_count += 1

    print(f"Evaluation Complete in {time.time() - start_time:.2f}s. Extracted financial data from {processed_count}/{SAMPLE_SIZE} files.")

if __name__ == "__main__":
    evaluate_psm11()