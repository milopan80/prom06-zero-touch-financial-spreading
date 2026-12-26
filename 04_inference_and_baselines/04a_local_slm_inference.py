import argparse
import csv
import json
import logging
import sys
import threading
import time
from pathlib import Path

import jsonschema
import pynvml
from llama_cpp import Llama, LlamaGrammar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import (
    DELIVERABLE_ROOT,
    GBNF_PATH,
    GGUF_BASE_PATH,
    GGUF_V2_PATH,
    GGUF_V3_PATH,
    RAW_PRED_DIR,
    SCHEMA_PATH,
    SLM_TO_DB_KEY_MAP,
    TELEMETRY_DIR,
)

MAX_SEQ_LENGTH = 8192
MAX_NEW_TOKENS = 768
PROMPT_SAFETY_MARGIN = 128
OVERLAP_LINES = 12
KEYS_21 = list(SLM_TO_DB_KEY_MAP.keys())

SFT_SYSTEM_PROMPT = """You are an expert UK statutory accountant and data extraction engine. 
Your task is to parse optical Markdown tables from FRS 102 financial filings and strictly map them to a predefined JSON schema.

RULES:
1. Output ONLY valid JSON. No conversational text.
2. The output must be a JSON array containing two objects: one for the Current Year (CY) and one for the Prior Year (PY).
3. Extract negative numbers correctly (e.g., if the markdown shows | (5,000) |, output -5000).
4. If a value does not exist in the text, omit the key entirely or output null. Do not calculate missing totals."""

ZEROSHOT_SYSTEM_PROMPT = (
    SFT_SYSTEM_PROMPT
    + '\n5. Each object must contain "period_type" ("current_year" or "prior_year") and strictly these 21 numeric keys (or null if absent): '
    + ", ".join(KEYS_21)
    + "."
)

ARM_CONFIGS = {
    "base_zeroshot": {
        "model_path": GGUF_BASE_PATH,
        "use_gbnf": True,
        "system_prompt": ZEROSHOT_SYSTEM_PROMPT,
    },
    "qlora_v2": {
        "model_path": GGUF_V2_PATH,
        "use_gbnf": True,
        "system_prompt": SFT_SYSTEM_PROMPT,
    },
    "qlora_v3": {
        "model_path": GGUF_V3_PATH,
        "use_gbnf": True,
        "system_prompt": SFT_SYSTEM_PROMPT,
    },
    "qlora_v2_unconstrained": {
        "model_path": GGUF_V2_PATH,
        "use_gbnf": False,
        "system_prompt": SFT_SYSTEM_PROMPT,
    },
}


class NVMLMonitor:
    """Polls physical RTX 3060 VRAM usage at 10 Hz via NVML (accurate for llama.cpp)."""

    def __init__(self, gpu_index: int = 0, interval: float = 0.1):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.interval = interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._peak_bytes = 0
        self._samples = []
        self._thread = None

    def current_vram_gb(self) -> float:
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / (1024 ** 3)

    def start_window(self):
        with self._lock:
            self._peak_bytes = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
            self._samples = [self._peak_bytes]
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self):
        while not self._stop.is_set():
            used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
            with self._lock:
                if used > self._peak_bytes:
                    self._peak_bytes = used
                self._samples.append(used)
            time.sleep(self.interval)

    def stop_window(self) -> tuple[float, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            peak_gb = self._peak_bytes / (1024 ** 3)
            mean_gb = (sum(self._samples) / len(self._samples)) / (1024 ** 3) if self._samples else peak_gb
        return round(peak_gb, 3), round(mean_gb, 3)

    def close(self):
        pynvml.nvmlShutdown()


def extract_tables_only(markdown_text: str) -> str:
    """Post-OCR token-economy filter matching SFT training preprocessing."""
    lines = markdown_text.splitlines()
    return "\n".join(line for line in lines if "|" in line or line.startswith("#"))


def build_llama3_prompt(system_text: str, user_text: str) -> str:
    return (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_text}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def count_tokens(llm: Llama, text: str) -> int:
    return len(llm.tokenize(text.encode("utf-8")))


def split_markdown_chunks(llm: Llama, filtered_md: str, max_md_tokens: int) -> list[str]:
    """Splits Markdown strictly on line boundaries so every chunk fits inside Llama-3's 8,192 RoPE window."""
    if count_tokens(llm, filtered_md) <= max_md_tokens:
        return [filtered_md]

    lines = filtered_md.splitlines()
    line_toks = [max(1, count_tokens(llm, line + "\n") - 1) for line in lines]

    chunks = []
    start = 0
    n_lines = len(lines)
    while start < n_lines:
        cur_toks = 0
        end = start
        while end < n_lines and (cur_toks + line_toks[end] <= max_md_tokens or end == start):
            cur_toks += line_toks[end]
            end += 1

        chunk_lines = lines[start:end]
        # Hard guard against an anomalously wide single line exceeding max_md_tokens
        while len(chunk_lines) > 1 and count_tokens(llm, "\n".join(chunk_lines)) > max_md_tokens:
            chunk_lines.pop()
            end -= 1
        chunk_str = "\n".join(chunk_lines)
        if count_tokens(llm, chunk_str) > max_md_tokens:
            chunk_str = chunk_str[: int(max_md_tokens * 2.5)]
        chunks.append(chunk_str)

        if end >= n_lines:
            break
        next_start = max(start + 1, end - OVERLAP_LINES)
        # Keep overlap compact (< 400 tokens)
        while next_start < end and sum(line_toks[next_start:end]) > 400:
            next_start += 1
        start = next_start

    return chunks


def validate_strict_json(raw_text: str, schema: dict) -> tuple[bool, bool, object]:
    """Returns (json_parseable, schema_valid, parsed_obj_or_none) WITHOUT regex repair."""
    try:
        parsed = json.loads(raw_text.strip())
    except Exception:
        return False, False, None

    try:
        jsonschema.validate(instance=parsed, schema=schema)
        return True, True, parsed
    except jsonschema.ValidationError:
        return True, False, parsed


def merge_chunk_predictions(chunk_objs: list[list[dict]]) -> list[dict]:
    """First-seen precedence merge: preserves Primary Statements at the front while filling note-level keys."""
    merged = [
        {"period_type": "current_year", **{k: None for k in KEYS_21}},
        {"period_type": "prior_year", **{k: None for k in KEYS_21}},
    ]
    by_period = {"current_year": merged[0], "prior_year": merged[1]}
    for obj_pair in chunk_objs:
        if not isinstance(obj_pair, list):
            continue
        for rec in obj_pair:
            if not isinstance(rec, dict):
                continue
            ptype = rec.get("period_type")
            if ptype not in by_period:
                continue
            target = by_period[ptype]
            for k in KEYS_21:
                val = rec.get(k)
                if (target[k] is None or target[k] == 0.0) and val not in (None, 0, 0.0):
                    target[k] = val
    return merged


def main():
    parser = argparse.ArgumentParser(description="PROM06 Local GBNF FSA Inference & NVML Telemetry")
    parser.add_argument("--arm", required=True, choices=list(ARM_CONFIGS.keys()))
    parser.add_argument("--md-dir", required=True, help="Directory containing Stage 1 Markdown (.md) files")
    parser.add_argument("--tag", default="holdout100", help="Output filename cohort tag")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of files")
    parser.add_argument("--doc-id", default="", help="Optional single doc_id filter for targeted testing")
    parser.add_argument("--chunk-tokens", type=int, default=3500, help="Max Markdown tokens per chunk (Fix F7)")
    args = parser.parse_args()

    log_file = DELIVERABLE_ROOT / "logs" / f"04a_{args.arm}_{args.tag}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger(__name__)

    cfg = ARM_CONFIGS[args.arm]
    model_path = Path(cfg["model_path"])
    assert model_path.exists(), f"GGUF model not found: {model_path}"

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    gbnf_text = GBNF_PATH.read_text(encoding="utf-8") if cfg["use_gbnf"] else None

    md_dir = Path(args.md_dir)
    if args.doc_id:
        target_md = md_dir / f"{args.doc_id}.md"
        assert target_md.exists(), f"Requested doc_id not found: {target_md}"
        md_files = [target_md]
    else:
        md_files = sorted(md_dir.glob("*.md"))
        if args.limit > 0:
            md_files = md_files[: args.limit]
    assert md_files, f"No .md files found in {md_dir}"

    RAW_PRED_DIR.mkdir(parents=True, exist_ok=True)
    TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)

    pred_out = RAW_PRED_DIR / f"preds_{args.arm}_{args.tag}.jsonl"
    tel_out = TELEMETRY_DIR / f"telemetry_{args.arm}_{args.tag}.csv"

    nvml = NVMLMonitor()
    vram_before_load = nvml.current_vram_gb()
    load_t0 = time.perf_counter()

    log.info("[%s] Loading %s (GBNF FSA=%s)...", args.arm, model_path.name, "ON" if gbnf_text else "OFF")
    llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=-1,
        n_ctx=MAX_SEQ_LENGTH,
        verbose=False,
    )
    load_sec = round(time.perf_counter() - load_t0, 3)
    vram_after_load = nvml.current_vram_gb()
    log.info("[%s] Model loaded in %.3fs | VRAM: %.2f -> %.2f GB", args.arm, load_sec, vram_before_load, vram_after_load)

    # Calculate exact token budget available for Markdown per chunk
    empty_prompt = build_llama3_prompt(
        cfg["system_prompt"],
        "Extract the financial data from this Markdown table into the strict JSON schema:\n\n",
    )
    overhead_tokens = count_tokens(llm, empty_prompt)
    max_md_tokens = min(args.chunk_tokens, MAX_SEQ_LENGTH - MAX_NEW_TOKENS - overhead_tokens - PROMPT_SAFETY_MARGIN)
    log.info("[%s] Prompt overhead=%d tok | Max Markdown budget per chunk=%d tok", args.arm, overhead_tokens, max_md_tokens)

    telemetry_rows = []
    t_batch = time.perf_counter()

    with open(pred_out, "w", encoding="utf-8") as pf:
        for idx, md_path in enumerate(md_files, 1):
            doc_id = md_path.stem
            raw_md = md_path.read_text(encoding="utf-8")
            filtered_md = extract_tables_only(raw_md)
            chunks = split_markdown_chunks(llm, filtered_md, max_md_tokens)
            num_chunks = len(chunks)

            status = "OK" if num_chunks == 1 else f"OK_CHUNKED_{num_chunks}"
            total_prompt_tokens = 0
            total_comp_tokens = 0
            raw_outputs = []
            valid_chunk_objs = []
            all_chunks_json_ok = True
            all_chunks_schema_ok = True

            nvml.start_window()
            t0 = time.perf_counter()
            for c_idx, chunk_md in enumerate(chunks, 1):
                user_content = f"Extract the financial data from this Markdown table into the strict JSON schema:\n\n{chunk_md}"
                prompt = build_llama3_prompt(cfg["system_prompt"], user_content)
                p_toks = count_tokens(llm, prompt)
                total_prompt_tokens += p_toks

                try:
                    doc_grammar = LlamaGrammar.from_string(gbnf_text, verbose=False) if gbnf_text else None
                    res = llm(
                        prompt,
                        max_tokens=MAX_NEW_TOKENS,
                        temperature=0.0,
                        repeat_penalty=1.0,
                        stop=["<|eot_id|>"],
                        grammar=doc_grammar,
                        echo=False,
                    )
                    chunk_raw = res["choices"][0]["text"]
                    total_comp_tokens += res["usage"]["completion_tokens"]
                except Exception as exc:
                    status = f"ERROR_CHUNK_{c_idx}: {exc}"
                    chunk_raw = ""
                    all_chunks_json_ok = False
                    all_chunks_schema_ok = False
                    raw_outputs.append(chunk_raw)
                    continue

                raw_outputs.append(chunk_raw)
                c_json_ok, c_schema_ok, c_parsed = validate_strict_json(chunk_raw, schema)
                all_chunks_json_ok = all_chunks_json_ok and c_json_ok
                all_chunks_schema_ok = all_chunks_schema_ok and c_schema_ok
                if c_schema_ok and c_parsed is not None:
                    valid_chunk_objs.append(c_parsed)

            infer_sec = round(time.perf_counter() - t0, 3)
            peak_vram, mean_vram = nvml.stop_window()

            if num_chunks == 1:
                raw_output = raw_outputs[0] if raw_outputs else ""
                json_ok, schema_ok, parsed_obj = validate_strict_json(raw_output, schema)
            else:
                raw_output = "\n---CHUNK_SPLIT---\n".join(raw_outputs)
                if valid_chunk_objs:
                    parsed_obj = merge_chunk_predictions(valid_chunk_objs)
                    json_ok = all_chunks_json_ok
                    try:
                        jsonschema.validate(instance=parsed_obj, schema=schema)
                        schema_ok = all_chunks_schema_ok
                    except jsonschema.ValidationError:
                        schema_ok = False
                else:
                    parsed_obj = None
                    json_ok = False
                    schema_ok = False

            pf.write(json.dumps({
                "doc_id": doc_id,
                "arm": args.arm,
                "status": status,
                "num_chunks": num_chunks,
                "json_parseable": json_ok,
                "schema_valid": schema_ok,
                "parsed_output": parsed_obj,
                "raw_output": raw_output,
            }) + "\n")
            pf.flush()

            telemetry_rows.append({
                "doc_id": doc_id,
                "arm": args.arm,
                "use_gbnf": cfg["use_gbnf"],
                "status": status,
                "num_chunks": num_chunks,
                "raw_md_chars": len(raw_md),
                "filtered_md_chars": len(filtered_md),
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_comp_tokens,
                "json_parseable": json_ok,
                "schema_valid": schema_ok,
                "inference_sec": infer_sec,
                "tokens_per_sec": round(total_comp_tokens / infer_sec, 2) if infer_sec > 0 else 0.0,
                "peak_vram_gb": peak_vram,
                "mean_vram_gb": mean_vram,
                "model_load_sec": load_sec,
            })
            log.info(
                "  [%3d/%d] %s | %-12s | chunks=%d | tok=%d->%d | %.2fs | peakVRAM=%.2fGB | schema=%s",
                idx, len(md_files), doc_id, status, num_chunks, total_prompt_tokens, total_comp_tokens, infer_sec, peak_vram, schema_ok,
            )

    with open(tel_out, "w", newline="", encoding="utf-8") as tf:
        w = csv.DictWriter(tf, fieldnames=list(telemetry_rows[0].keys()))
        w.writeheader()
        w.writerows(telemetry_rows)

    nvml.close()
    log.info("=" * 65)
    log.info("[%s] COMPLETE: %d docs in %.1f min | Preds -> %s", args.arm, len(md_files), (time.perf_counter() - t_batch) / 60.0, pred_out)
    log.info("=" * 65)


if __name__ == "__main__":
    main()