import os
import glob
import torch
import traceback
import logging
import threading
import gc
import shutil
import fitz  # PyMuPDF
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==========================================
# ⚙️ LOGGING SETUP
# ==========================================
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logging.getLogger("docling").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

# ==========================================
# ⚙️ HARDWARE OPTIMIZATION
# ==========================================
os.environ["HF_DATASETS_OFFLINE"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    logging.info(f"🚀 CUDA Active: {torch.cuda.get_device_name(0)} | MULTI-CORE ENGAGED")

# Push to 3 workers for the RTX 3060
MAX_CONCURRENT_WORKERS = 3 

BASE_DIR = "/mnt/nvme/ch_archive/ch-register/Pipeline_targets"
INPUT_PDF_DIR = os.path.join(BASE_DIR, "PDF_Vault/01_inbound_raw")
OUTPUT_MD_DIR = os.path.join(BASE_DIR, "MD_Ocr/00_active_processing")
QUARANTINE_DIR = os.path.join(BASE_DIR, "PDF_Vault/05_quarantine_corrupt")
COMPLETED_PDF_DIR = os.path.join(BASE_DIR, "PDF_Vault/06_ocr_completed")
os.makedirs(COMPLETED_PDF_DIR, exist_ok=True)

os.makedirs(OUTPUT_MD_DIR, exist_ok=True)
os.makedirs(QUARANTINE_DIR, exist_ok=True)

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
from docling.datamodel.base_models import InputFormat

thread_local = threading.local()
model_load_lock = threading.Lock()

def initialize_converter():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_table_structure = True  
    pipeline_options.do_ocr = True              
    pipeline_options.ocr_options = EasyOcrOptions() 
    pipeline_options.images_scale = 2.0  
    
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

def process_single_pdf(pdf_path, worker_id):
    filename_stem = Path(pdf_path).stem.replace("_sliced", "")
    md_path = os.path.join(OUTPUT_MD_DIR, f"{filename_stem}.md")
    
    if os.path.exists(md_path):
        shutil.move(pdf_path, os.path.join(COMPLETED_PDF_DIR, os.path.basename(pdf_path)))
        return "SKIPPED", filename_stem

    try:
        # Thread-safe model instantiation
        if not hasattr(thread_local, "converter"):
            with model_load_lock:
                thread_local.converter = initialize_converter()
                
        temp_doc = fitz.open(pdf_path)
        page_count = len(temp_doc)
        temp_doc.close()
        
        logging.info(f"⚙️ Thread {threading.get_ident()} processing {page_count}-page PDF: {filename_stem}")

        result = thread_local.converter.convert(pdf_path)
        markdown_content = result.document.export_to_markdown()
        
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
            
        del result
        del markdown_content
        shutil.move(pdf_path, os.path.join(COMPLETED_PDF_DIR, os.path.basename(pdf_path)))
            
        return "SUCCESS", filename_stem
        
    except Exception as e:
        try:
            shutil.move(pdf_path, os.path.join(QUARANTINE_DIR, os.path.basename(pdf_path)))
        except Exception:
            pass
        return "FAILED", filename_stem
        
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def run_multicore_batch():
    all_pdf_files = [f for f in glob.glob(os.path.join(INPUT_PDF_DIR, "*.pdf")) if os.path.isfile(f)]
    total_files = len(all_pdf_files)
    
    if total_files == 0:
        return

    # 🚀 SMALLEST TO LARGEST: Process thousands of standard files before hitting the heavy outliers
    all_pdf_files.sort(key=lambda x: os.path.getsize(x), reverse=False)

    logging.info(f"Locked in {total_files} Sliced PDFs for MULTICORE processing...")
    logging.info(f"Igniting {MAX_CONCURRENT_WORKERS} simultaneous GPU streams...")

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_WORKERS) as executor:
        future_to_pdf = {executor.submit(process_single_pdf, pdf, i): pdf for i, pdf in enumerate(all_pdf_files)}
        
        for completed_tasks, future in enumerate(as_completed(future_to_pdf), 1):
            status, message = future.result()
            if status == "SUCCESS":
                logging.info(f"[{completed_tasks}/{total_files}] ✅ EXTRACTED: {message}")
            elif status == "SKIPPED":
                logging.info(f"[{completed_tasks}/{total_files}] ⏩ SKIPPED: {message}")
            else:
                logging.error(f"[{completed_tasks}/{total_files}] ❌ FAILED: {message} (Quarantined)")

if __name__ == "__main__":
    run_multicore_batch()