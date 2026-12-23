import os
import glob
import torch
import traceback
import logging
import threading
import fitz  # PyMuPDF
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

# ==========================================
# ⚙️ LOGGING SETUP
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging.getLogger("transformers").setLevel(logging.WARNING)

# ==========================================
# ⚙️ HARDWARE OPTIMIZATION & FOLDERS
# ==========================================
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    logging.info(f"🚀 CUDA Active: {torch.cuda.get_device_name(0)} | Verification Mode Engaged")

MAX_CONCURRENT_WORKERS = 8

# 🚨 FOLDER ALIGNMENT
BASE_DIR = "/mnt/nvme/ch_archive/ch-register/Pipeline_targets/PDF_Vault"
INPUT_PDF_DIR = os.path.join(BASE_DIR, "canary_test")
OUTPUT_DROPPED_DIR = os.path.join(BASE_DIR, "dropped_pages_verification")

os.makedirs(OUTPUT_DROPPED_DIR, exist_ok=True)

# ==========================================
# 🦅 THE GPU SCOUT: Table Detection Model
# ==========================================
logging.info("🦅 Booting up the GPU Scout (Table Transformer) for Reverse Verification...")
scout_processor = AutoImageProcessor.from_pretrained("microsoft/table-transformer-detection")
scout_model = TableTransformerForObjectDetection.from_pretrained("microsoft/table-transformer-detection").to("cuda")
scout_model.eval()
scout_lock = threading.Lock()

# ==========================================
# 🗑️ REVERSE SLICING LOGIC (Keep only the trash)
# ==========================================
def extract_dropped_pages(pdf_path, worker_id):
    """
    Scans the PDF and SAVES the pages that the Scout believes DO NOT have tables.
    """
    filename_stem = Path(pdf_path).stem
    dropped_pdf_path = os.path.join(OUTPUT_DROPPED_DIR, f"{filename_stem}_dropped.pdf")

    # 🛡️ THE POISON PILL DETECTOR: Check if file is empty before opening
    if os.path.getsize(pdf_path) == 0:
        return "FAILED", f"{filename_stem} (0-byte empty file)"

    try:
        # Attempt to open the PDF safely
        try:
            doc = fitz.open(pdf_path)
        except fitz.FileDataError:
            return "FAILED", f"{filename_stem} (Corrupt or Invalid PDF Format)"
        except Exception as e:
            return "FAILED", f"{filename_stem} (PyMuPDF failed to open: {str(e)})"

        original_page_count = len(doc)
        pages_without_tables = []
        
        for page_num in range(original_page_count):
            page = doc[page_num]
            pix = page.get_pixmap(dpi=72)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            inputs = scout_processor(images=img, return_tensors="pt").to("cuda")
            
            with scout_lock:
                with torch.no_grad():
                    outputs = scout_model(**inputs)
                    
            target_sizes = torch.tensor([img.size[::-1]])
            results = scout_processor.post_process_object_detection(outputs, threshold=0.25, target_sizes=target_sizes)[0]
            
            # REVERSE LOGIC: If confidence is basically zero, flag it to KEEP for the human review
            if len(results["scores"]) == 0:
                pages_without_tables.append(page_num)

        if not pages_without_tables:
            doc.close()
            return "SKIPPED - 100% TABLES (Nothing Dropped)", f"{filename_stem}"
            
        # SLICE THE PDF: Keep only the "trash" pages
        doc.select(pages_without_tables)
        doc.save(dropped_pdf_path)
        doc.close()
        
        return "SUCCESS", f"{filename_stem} (Extracted {len(pages_without_tables)} dropped pages)"

    except Exception as e:
        error_msg = traceback.format_exc()
        return "FAILED", f"{filename_stem}\n{error_msg}"

# ==========================================
# 🚀 BATCH EXECUTION
# ==========================================
def run_verification_batch():
    all_pdf_files = [f for f in glob.glob(os.path.join(INPUT_PDF_DIR, "*.pdf")) if os.path.isfile(f)]
    total_files = len(all_pdf_files)

    if total_files == 0:
        logging.info(f"📂 Found 0 PDFs in {INPUT_PDF_DIR}. Aborting.")
        return

    logging.info(f"Locked in {total_files} PDFs for REVERSE VERIFICATION...")
    logging.info("============================================================")

    success_count = 0
    failure_count = 0
    skip_all_tables = 0

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_WORKERS) as executor:
        future_to_pdf = {executor.submit(extract_dropped_pages, pdf, i): pdf for i, pdf in enumerate(all_pdf_files)}

        for completed_tasks, future in enumerate(as_completed(future_to_pdf), 1):
            status, message = future.result()

            if status == "SUCCESS":
                success_count += 1
                logging.info(f"[{completed_tasks}/{total_files}] 🗑️ EXPORTED TRASH: {message}")
            elif status == "SKIPPED - 100% TABLES (Nothing Dropped)":
                skip_all_tables += 1
                logging.info(f"[{completed_tasks}/{total_files}] ⏩ SKIPPED (Entire PDF was kept in Phase 1): {message}")
            else:
                failure_count += 1
                logging.error(f"[{completed_tasks}/{total_files}] ❌ FAILED/SKIPPED: {message}")

    logging.info("============================================================")
    logging.info("🚀 REVERSE VERIFICATION COMPLETE")
    logging.info(f"Successfully Exported Dropped Pages: {success_count}")
    logging.info(f"Skipped (No Pages Dropped in Phase 1): {skip_all_tables}")
    logging.info(f"Failed/Other: {failure_count}")
    logging.info("============================================================")

if __name__ == "__main__":
    run_verification_batch()