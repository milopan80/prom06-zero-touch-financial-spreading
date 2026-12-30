from unsloth import FastLanguageModel

# Adapter directory
MODEL_PATH = "/mnt/nvme/ch_archive/Research_Project/experimental_set/models/datadeck_ixbrl_adapter_v3"

print(f"Loading model and adapter from {MODEL_PATH}...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=8192,
    dtype=None,
    load_in_4bit=True,
)

print("Exporting to 4-bit GGUF (q4_k_m)...")
# Saves the quantised GGUF artefact in MODEL_PATH
model.save_pretrained_gguf(MODEL_PATH, tokenizer, quantization_method="q4_k_m")
print("✅ Export complete!")