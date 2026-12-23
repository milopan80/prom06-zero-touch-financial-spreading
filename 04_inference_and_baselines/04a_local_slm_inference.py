import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import jsonschema
import pynvml
from llama_cpp import Llama, LlamaGrammar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths_and_constants import (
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
MAX_NEW_TOKENS = 1024

# Exact prompt used during QLoRA SFT (preserves zero prompt-distribution shift for v2 & v3)
SFT_SYSTEM_PROMPT = """You are an expert UK statutory accountant and data extraction engine. 
Your task is to parse optical Markdown tables from FRS 102 financial filings and strictly map them to a predefined JSON schema.

RULES:
1. Output ONLY valid JSON. No conversational text.
2. The output must be a JSON array containing two objects: one for the Current Year (CY) and one for the Prior Year (PY).
3. Extract negative numbers correctly (e.g., if the markdown shows | (5,000) |, output -5000).
4. If a value does not exist in the text, omit the key entirely or output null. Do not calculate missing totals."""

# Fair zero-shot prompt for un-tuned Base Llama-3 (provides explicit 21-key schema list)
ZEROSHOT_SYSTEM_PROMPT = (
    SFT_SYSTEM_PROMPT
    + "\n5. Each object must contain \"period_type\" (\"current_year\" or \"prior_year\") and strictly these 21 numeric keys (or null if absent): "
    + ", ".join(SLM_TO_DB_KEY_MAP.keys())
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
        info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        return info.used / (1024 ** 3)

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
    kept = [line for line in lines if "|" in line or line.startswith("#")]
    return "\n".join(kept)


def build_llama3_prompt(system_text: str, user_text: str) -> str:
    # Omit <|begin_of_text|> because llama.cpp prepends BOS automatically
    return (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_text}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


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


def main():
    parser = argparse.ArgumentParser(description="PROM06 Local GBNF FSA Inference & NVML Telemetry")
    parser.add_argument("--arm", required=True, choices=list(ARM_CONFIGS.keys()))
    parser.add_argument("--md-dir", required=True, help="Directory containing Stage 1 Markdown (.md) files")
    parser.add_argument("--tag", default="holdout", help="Output filename cohort tag (e.g. smoke2, holdout100)")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of files for smoke tests")
    args = parser.parse_args()

    cfg = ARM_CONFIGS[args.arm]
    model_path = Path(cfg["model_path"])
    assert model_path.exists(), f"GGUF model not found: {model_path}"

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    grammar = LlamaGrammar.from_string(GBNF_PATH.read_text(encoding="utf-8"), verbose=False) if cfg["use_gbnf"] else None

    md_dir = Path(args.md_dir)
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

    print(f"[{args.arm}] Loading {model_path.name} (GBNF FSA={'ON' if grammar else 'OFF'})...")
    llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=-1,
        n_ctx=MAX_SEQ_LENGTH,
        verbose=False,
    )
    load_sec = round(time.perf_counter() - load_t0, 3)
    vram_after_load = nvml.current_vram_gb()
    print(f"[{args.arm}] Model loaded in {load_sec}s | VRAM: {vram_before_load:.2f} -> {vram_after_load:.2f} GB")

    telemetry_rows = []
    with open(pred_out, "w", encoding="utf-8") as pf:
        for idx, md_path in enumerate(md_files, 1):
            doc_id = md_path.stem
            raw_md = md_path.read_text(encoding="utf-8")
            filtered_md = extract_tables_only(raw_md)

            user_content = f"Extract the financial data from this Markdown table into the strict JSON schema:\n\n{filtered_md}"
            prompt = build_llama3_prompt(cfg["system_prompt"], user_content)
            prompt_tokens = len(llm.tokenize(prompt.encode("utf-8")))

            status = "OK"
            truncated = False
            if prompt_tokens + MAX_NEW_TOKENS > MAX_SEQ_LENGTH:
                status = "SKIPPED_CONTEXT_EXCEEDED"
                truncated = True
                raw_output = ""
                parsed_obj = None
                json_ok = False
                schema_ok = False
                completion_tokens = 0
                infer_sec = 0.0
                peak_vram = nvml.current_vram_gb()
                mean_vram = peak_vram
            else:
                nvml.start_window()
                t0 = time.perf_counter()
                try:
                    # Reset grammar state per document so FSA starts cleanly at root
                    doc_grammar = (
                        LlamaGrammar.from_string(GBNF_PATH.read_text(encoding="utf-8"), verbose=False)
                        if cfg["use_gbnf"]
                        else None
                    )
                    res = llm(
                        prompt,
                        max_tokens=MAX_NEW_TOKENS,
                        temperature=0.0,
                        repeat_penalty=1.0,
                        stop=["<|eot_id|>"],
                        grammar=doc_grammar,
                        echo=False,
                    )
                    raw_output = res["choices"][0]["text"]
                    completion_tokens = res["usage"]["completion_tokens"]
                except Exception as e:
                    status = f"ERROR: {e}"
                    raw_output = ""
                    completion_tokens = 0
                infer_sec = round(time.perf_counter() - t0, 3)
                peak_vram, mean_vram = nvml.stop_window()
                json_ok, schema_ok, parsed_obj = validate_strict_json(raw_output, schema)

            pf.write(json.dumps({
                "doc_id": doc_id,
                "arm": args.arm,
                "status": status,
                "json_parseable": json_ok,
                "schema_valid": schema_ok,
                "parsed_output": parsed_obj,
                "raw_output": raw_output,
            }) + "\n")
            pf.flush()

            row = {
                "doc_id": doc_id,
                "arm": args.arm,
                "use_gbnf": cfg["use_gbnf"],
                "status": status,
                "raw_md_chars": len(raw_md),
                "filtered_md_chars": len(filtered_md),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "context_exceeded": truncated,
                "json_parseable": json_ok,
                "schema_valid": schema_ok,
                "inference_sec": infer_sec,
                "tokens_per_sec": round(completion_tokens / infer_sec, 2) if infer_sec > 0 else 0.0,
                "peak_vram_gb": peak_vram,
                "mean_vram_gb": mean_vram,
                "model_load_sec": load_sec,
            }
            telemetry_rows.append(row)
            print(
                f"  [{idx}/{len(md_files)}] {doc_id} | {status} | tok={prompt_tokens}->{completion_tokens} "
                f"| {infer_sec:.2f}s | peakVRAM={peak_vram:.2f}GB | json={json_ok} schema={schema_ok}"
            )

    with open(tel_out, "w", newline="", encoding="utf-8") as tf:
        w = csv.DictWriter(tf, fieldnames=list(telemetry_rows[0].keys()))
        w.writeheader()
        w.writerows(telemetry_rows)

    nvml.close()
    print(f"\nSaved predictions -> {pred_out}")
    print(f"Saved telemetry   -> {tel_out}")


if __name__ == "__main__":
    main()
