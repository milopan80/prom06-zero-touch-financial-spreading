import os
import glob
import torch
import logging
import fitz  # PyMuPDF
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat

# ==========================================
# ⚙️ LOGGING & HARDWARE SETUP
# ==========================================
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logging.getLogger("docling").setLevel(logging.WARNING)

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# ==========================================
# ⚙️ DIRECTORY CONFIGURATION
# ==========================================
BASE_DIR = "/mnt/nvme/ch_archive/ch-register/Pipeline_targets"
TEST_DIR = os.path.join(BASE_DIR, "PDF_Vault/99_test")
SLIM_OUTPUT_DIR = os.path.join(BASE_DIR, "PDF_Vault/99_test_slim")

os.makedirs(SLIM_OUTPUT_DIR, exist_ok=True)

# ==========================================
# ⚙️ PIPELINE INITIALISATION
# ==========================================
def initialize_fast_layout_converter():
    pipeline_options = PdfPipelineOptions()
    # Disable heavy OCR and Table structure parsing for maximum speed
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = False 
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

# ==========================================
# ⚙️️ EXECUTION LOGIC
# ==========================================
def run_physical_trimming():
    all_pdfs = [f for f in glob.glob(os.path.join(TEST_DIR, "*.pdf")) if os.path.isfile(f)]
    
    if not all_pdfs:
        logging.error(f"No PDFs found in {TEST_DIR}.")
        return

    converter = initialize_fast_layout_converter()
    logging.info(f"Initiating Fast Layout Analysis & Trimming on {len(all_pdfs)} documents...")

    for pdf_path in all_pdfs:
        filename = os.path.basename(pdf_path)
        slim_pdf_path = os.path.join(SLIM_OUTPUT_DIR, f"slim_{filename}")
        
        try:
            # 1. DOCLING PASS: Identify 1-indexed pages containing tables
            result = converter.convert(pdf_path)
            doc = result.document
            
            pages_with_tables = set()
            for table in doc.tables:
                if table.prov and len(table.prov) > 0:
                    pages_with_tables.add(table.prov[0].page_no)
            
            # Safety Gate: If no tables exist, drop the document entirely
            if not pages_with_tables:
                logging.warning(f"📄 {filename} | No tables detected. Document completely dropped.")
                continue
                
            # 2. PYMUPDF PASS: Physically slice the document
            # Convert 1-indexed Docling pages to 0-indexed PyMuPDF pages
            pages_to_keep_0_indexed = sorted([p - 1 for p in pages_with_tables])
            
            pdf_doc = fitz.open(pdf_path)
            
            # The .select() method keeps ONLY the specified pages, dropping the rest
            pdf_doc.select(pages_to_keep_0_indexed) 
            
            # Save the new stripped-down PDF
            pdf_doc.save(slim_pdf_path)
            pdf_doc.close()
            
            logging.info(f"✅ {filename} | Original Pages: {len(doc.pages)} | Slim Pages: {len(pages_to_keep_0_indexed)} | Saved to: 99_test_slim")
            
        except Exception as e:
            logging.error(f"❌ Failed to process {filename}: {str(e)}")

if __name__ == "__main__":
    run_physical_trimming()