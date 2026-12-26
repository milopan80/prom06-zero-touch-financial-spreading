import fcntl
import csv
import gc
import logging
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import fitz
import pynvml
import torch
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import DELIVERABLE_ROOT, MANIFEST_DIR, TELEMETRY_DIR

HOLDOUT_ROOT = Path("/mnt/nvme/ch_archive/Research_Project/final_holdout_100")
SLIM_PDF_DIR = HOLDOUT_ROOT / "slim_pdfs"
MARKDOWN_DIR = HOLDOUT_ROOT / "markdown"
LOG_FILE = DELIVERABLE_ROOT / "logs" / "01e_run_holdout_vision.log"
TELEMETRY_CSV = TELEMETRY_DIR / "telemetry_stage1_vision_holdout100.csv"

SLIM_PDF_DIR.mkdir(parents=True, exist_ok=True)
MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)
TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logging.getLogger("docling").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


class NVMLMonitor:
    """Polls physical RTX 3060 VRAM usage at 10 Hz via NVML."""

    def __init__(self, gpu_index: int = 0, interval: float = 0.1):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.interval = interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._peak_bytes = 0
        self._thread = None

    def current_vram_gb(self) -> float:
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / (1024 ** 3)

    def start_window(self):
        with self._lock:
            self._peak_bytes = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self):
        while not self._stop.is_set():
            used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
            with self._lock:
                if used > self._peak_bytes:
                    self._peak_bytes = used
            time.sleep(self.interval)

    def stop_window(self) -> float:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            return round(self._peak_bytes / (1024 ** 3), 3)

    def close(self):
        pynvml.nvmlShutdown()


def build_gating_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = False
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)},
    )


def build_ocr_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_table_structure = True
    opts.do_ocr = True
    opts.ocr_options = EasyOcrOptions()
    opts.images_scale = 2.0
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)},
    )


def extract_table_md_chars(md_text: str) -> int:
    kept = [line for line in md_text.splitlines() if "|" in line or line.startswith("#")]
    return len("\n".join(kept))


def main():
    lock_fp = open("/tmp/prom06_stage1_vision.lock", "w")
    try:
        fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ABORT: Another instance of 01e_run_holdout_vision.py is already running.")
        sys.exit(1)
    t_total = time.perf_counter()
    manifest_path = MANIFEST_DIR / "holdout_manifest.csv"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    log.info("Loaded %d frozen hold-out filings from %s", len(manifest), manifest_path)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        log.info("CUDA Active: %s", torch.cuda.get_device_name(0))

    nvml = NVMLMonitor()
    records = {}

    # ================= PHASE 1A: PRE-OCR TABLE-PRESENCE GATING =================
    log.info("=== PHASE 1A: Pre-OCR DocLayNet + PyMuPDF Table-Presence Gating ===")
    t_load_a = time.perf_counter()
    gating_converter = build_gating_converter()
    log.info("Gating model ready in %.2fs | VRAM=%.2f GB", time.perf_counter() - t_load_a, nvml.current_vram_gb())

    for idx, row in enumerate(manifest, 1):
        doc_id = row["doc_id"]
        src_pdf = Path(row["pdf_path"])
        slim_pdf = SLIM_PDF_DIR / f"{doc_id}.pdf"
        orig_pages = int(row["page_count"])

        nvml.start_window()
        t0 = time.perf_counter()
        gating_fallback = False
        gating_status = "OK"

        try:
            result = gating_converter.convert(str(src_pdf))
            doc = result.document
            pages_with_tables = set()
            for table in doc.tables:
                if table.prov:
                    pages_with_tables.add(table.prov[0].page_no)

            if not pages_with_tables:
                gating_fallback = True
                kept_pages = orig_pages
                shutil.copy2(src_pdf, slim_pdf)
            else:
                keep_0 = sorted(p - 1 for p in pages_with_tables if 1 <= p <= orig_pages)
                if not keep_0:
                    gating_fallback = True
                    kept_pages = orig_pages
                    shutil.copy2(src_pdf, slim_pdf)
                else:
                    with fitz.open(src_pdf) as pdf_doc:
                        pdf_doc.select(keep_0)
                        pdf_doc.save(str(slim_pdf))
                    kept_pages = len(keep_0)
            del result
        except Exception as exc:
            gating_status = f"GATING_ERR: {type(exc).__name__}"
            gating_fallback = True
            kept_pages = orig_pages
            shutil.copy2(src_pdf, slim_pdf)

        gating_sec = round(time.perf_counter() - t0, 3)
        gating_vram = nvml.stop_window()
        reduction_pct = round(((orig_pages - kept_pages) / orig_pages) * 100.0, 2) if orig_pages else 0.0

        records[doc_id] = {
            "doc_id": doc_id,
            "original_pages": orig_pages,
            "kept_pages": kept_pages,
            "dropped_pages": orig_pages - kept_pages,
            "page_reduction_pct": reduction_pct,
            "gating_fallback": gating_fallback,
            "gating_status": gating_status,
            "gating_sec": gating_sec,
            "gating_peak_vram_gb": gating_vram,
        }
        log.info(
            "  [1A %3d/%d] %s | %2dp -> %2dp (-%5.1f%%) | fallback=%-5s | %.2fs | peakVRAM=%.2fGB",
            idx, len(manifest), doc_id, orig_pages, kept_pages, reduction_pct, gating_fallback, gating_sec, gating_vram,
        )

        if idx % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del gating_converter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log.info("Phase 1A complete. VRAM flushed -> %.2f GB", nvml.current_vram_gb())

    # ================= PHASE 1B: 2.0x UPSCALED DOCLING + EASYOCR =================
    log.info("=== PHASE 1B: High-Fidelity 2.0x Docling + TableFormer + EasyOCR ===")
    t_load_b = time.perf_counter()
    ocr_converter = build_ocr_converter()
    log.info("OCR model ready in %.2fs | VRAM=%.2f GB", time.perf_counter() - t_load_b, nvml.current_vram_gb())

    for idx, row in enumerate(manifest, 1):
        doc_id = row["doc_id"]
        slim_pdf = SLIM_PDF_DIR / f"{doc_id}.pdf"
        md_path = MARKDOWN_DIR / f"{doc_id}.md"

        nvml.start_window()
        t0 = time.perf_counter()
        ocr_status = "OK"
        raw_chars = 0
        table_chars = 0

        try:
            result = ocr_converter.convert(str(slim_pdf))
            md_text = result.document.export_to_markdown()
            md_path.write_text(md_text, encoding="utf-8")
            raw_chars = len(md_text)
            table_chars = extract_table_md_chars(md_text)
            del result
        except Exception as exc:
            ocr_status = f"OCR_ERR: {type(exc).__name__}: {exc}"
            log.error("  [1B %3d/%d] FAILED %s -> %s", idx, len(manifest), doc_id, ocr_status)

        ocr_sec = round(time.perf_counter() - t0, 3)
        ocr_vram = nvml.stop_window()

        rec = records[doc_id]
        rec["ocr_status"] = ocr_status
        rec["ocr_sec"] = ocr_sec
        rec["ocr_peak_vram_gb"] = ocr_vram
        rec["total_vision_sec"] = round(rec["gating_sec"] + ocr_sec, 3)
        rec["stage1_peak_vram_gb"] = max(rec["gating_peak_vram_gb"], ocr_vram)
        rec["raw_md_chars"] = raw_chars
        rec["table_md_chars"] = table_chars

        log.info(
            "  [1B %3d/%d] %s | %2dp | %s | ocr=%.2fs | total=%.2fs | peakVRAM=%.2fGB | md_chars=%d",
            idx, len(manifest), doc_id, rec["kept_pages"], ocr_status, ocr_sec, rec["total_vision_sec"], ocr_vram, table_chars,
        )

        if idx % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ordered_rows = [records[row["doc_id"]] for row in manifest]
    with open(TELEMETRY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ordered_rows[0].keys()))
        w.writeheader()
        w.writerows(ordered_rows)

    nvml.close()

    ok_rows = [r for r in ordered_rows if r["ocr_status"] == "OK"]
    orig_sum = sum(r["original_pages"] for r in ordered_rows)
    kept_sum = sum(r["kept_pages"] for r in ordered_rows)
    mean_sec = sum(r["total_vision_sec"] for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
    max_vram = max(r["stage1_peak_vram_gb"] for r in ordered_rows)
    fallbacks = sum(1 for r in ordered_rows if r["gating_fallback"])

    log.info("=" * 65)
    log.info("STAGE 1 VISION COMPLETE: %d/%d OK | Elapsed: %.1f min", len(ok_rows), len(ordered_rows), (time.perf_counter() - t_total) / 60.0)
    log.info("Page Trimming: %d -> %d total pages (-%.2f%%) | Gating fallbacks: %d", orig_sum, kept_sum, (orig_sum - kept_sum) / orig_sum * 100.0, fallbacks)
    log.info("Mean Stage 1 Latency: %.2fs/doc | Peak Stage 1 VRAM: %.2f GB", mean_sec, max_vram)
    log.info("Telemetry saved -> %s", TELEMETRY_CSV)
    log.info("=" * 65)


if __name__ == "__main__":
    main()
