import os
import glob
import json
import torch
import traceback
import re
from collections import defaultdict
from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
from docling.datamodel.base_models import InputFormat

# Environment and path configuration
PROJECT_ROOT = "/mnt/nvme/ch_archive/Research_Project/experimental_set"
os.environ["DOCLING_SERVE_ARTIFACTS_PATH"] = os.path.join(PROJECT_ROOT, "docling_models")
os.environ["HF_DATASETS_OFFLINE"] = "1" 

# Input and output directories
INPUT_PDF_DIR = os.path.join(PROJECT_ROOT, "pdf_corpus", "holdout_4")
OUTPUT_MD_DIR = os.path.join(PROJECT_ROOT, "ocr_corpus", "holdout_4")
OUTPUT_JSON_DIR = os.path.join(PROJECT_ROOT, "json_outputs", "holdout_4_raw")

# Create output directories if missing
os.makedirs(OUTPUT_MD_DIR, exist_ok=True)
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)

def initialize_converter():
    print("Initializing Vision Pipeline...")
    if not torch.cuda.is_available():
        print("WARNING: CUDA not detected! Falling back to CPU. This will be slow.")
    else:
        print(f"CUDA Active: {torch.cuda.get_device_name(0)}")

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_table_structure = True  
    pipeline_options.do_ocr = True              
    pipeline_options.ocr_options = EasyOcrOptions() # Force local EasyOCR
    
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    return converter

def process_batch():
    converter = initialize_converter()
    
    # Gather all PDFs
    all_pdf_files = glob.glob(os.path.join(INPUT_PDF_DIR, "*.pdf"))
    
    # Group filings by company to keep comparative periods together

    TARGET_FILE_COUNT = 200
    company_groups = defaultdict(list)
    
    # Group files by company number using regex
    for pdf_path in all_pdf_files:
        filename = os.path.basename(pdf_path)
        match = re.search(r'([A-Z]{2}[0-9]{6}|[0-9]{8})_([0-9]{4})', filename)
        if match:
            c_num = match.group(1)
            company_groups[c_num].append(pdf_path)
        else:
            # Fallback for unexpected filenames
            c_num = filename.split('_')[0]
            company_groups[c_num].append(pdf_path)

    # Build the final list keeping companies intact
    pdf_files = []
    for c_num, files in company_groups.items():
        pdf_files.extend(files)
        if len(pdf_files) >= TARGET_FILE_COUNT:
            break
            
    total_files = len(pdf_files)
    print(f"\nFound {len(company_groups)} companies. Grouping complete.")
    print(f"Locked in {total_files} PDFs for global batch processing to ensure temporal integrity...")
    print("=" * 60)
    
    success_count = 0
    failure_count = 0
    skip_count = 0

    for idx, pdf_path in enumerate(pdf_files, 1):
        filename_stem = Path(pdf_path).stem
        
        # Output file paths
        md_path = os.path.join(OUTPUT_MD_DIR, f"{filename_stem}.md")
        json_path = os.path.join(OUTPUT_JSON_DIR, f"{filename_stem}.json")
        
        # Skip files already processed
        if os.path.exists(md_path) and os.path.exists(json_path):
            print(f"[{idx}/{total_files}] SKIP: {filename_stem} already processed.")
            skip_count += 1
            continue
            
        print(f"[{idx}/{total_files}] PROCESSING: {filename_stem} ...")
        
        try:
            # Run Docling conversion
            result = converter.convert(pdf_path)
            
            # Export Markdown
            markdown_content = result.document.export_to_markdown()

            # Post-OCR regex clean-up (Iteration 4 test)
            
            # Strip periods misread between digits (e.g. 1272.62 -> 127262)
            markdown_content = re.sub(r'(\d)\.(\d)', r'\1\2', markdown_content)

            # Clear isolated '1' artefacts inside empty table cells
            markdown_content = re.sub(r'\|\s*1\s*\|', '| |', markdown_content)
            # ==========================================

            # Save Markdown output
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(markdown_content)
                
            # Save document structure JSON for diagnostics
            json_content = result.document.export_to_dict()
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(json_content, f, indent=4)
                
            success_count += 1
            
        except Exception as e:
            failure_count += 1
            print(f"\n[ERROR] Failed to process {filename_stem}")
            print(traceback.format_exc())
            print("-" * 60)

    # Batch summary
    print("=" * 60)
    print("GLOBAL BATCH PROCESSING COMPLETE")
    print(f"Total PDFs Attempted: {total_files}")
    print(f"Successfully Extracted: {success_count}")
    print(f"Skipped (Already Done): {skip_count}")
    print(f"Failed: {failure_count}")
    print("=" * 60)

if __name__ == "__main__":
    process_batch()