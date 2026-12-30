import os
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# Configuration
# Noise-augmented training dataset (Iteration 5)
DATASET_PATH = "/mnt/nvme/ch_archive/Research_Project/experimental_set/dataset/iteration_5/train_v3_noise.jsonl"
# Save as v3 to preserve the previous adapter
OUTPUT_DIR = "/mnt/nvme/ch_archive/Research_Project/experimental_set/datadeck_ixbrl_adapter_v3"

# 12 GB VRAM settings
MAX_SEQ_LENGTH = 8192 # Expanded context window to fit the densest Markdown tables
LOAD_IN_4BIT = True 

print("Initialising Unsloth QLoRA environment (Iteration 5)...")

# 1. Load base model and tokeniser
print("Loading Meta Llama 3 8B (4-bit quantised)...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-Instruct-bnb-4bit",
    max_seq_length = MAX_SEQ_LENGTH,
    dtype = None,
    load_in_4bit = LOAD_IN_4BIT,
)

# 2. Attach LoRA adapters
print("Attaching LoRA adapter matrices...")
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # LoRA rank
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none",
    use_gradient_checkpointing = "unsloth", # Required to stay within 12 GB VRAM on the RTX 3060
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)

# 3. Load training dataset
print(f"Loading 1,746 noise-augmented training prompts from {DATASET_PATH}...")
dataset = load_dataset("json", data_files={"train": DATASET_PATH}, split="train")

# 4. Configure trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = MAX_SEQ_LENGTH,
    dataset_num_proc = 2,
    packing = False, # Disabled to avoid breaking sequence limits on long tables
    args = TrainingArguments(
        per_device_train_batch_size = 1, # Micro-batch size 1 to avoid OOM
        gradient_accumulation_steps = 8, # Effective batch size of 8
        warmup_steps = 10,
        num_train_epochs = 1, # Single epoch over structured training data
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 5,
        optim = "adamw_8bit", # Paged 8-bit optimizer to save VRAM
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
    ),
)

# 5. Run training
print("Starting QLoRA fine-tuning...")
trainer_stats = trainer.train()

# 6. Save adapter weights
print(f"Training complete. Saving adapter to {OUTPUT_DIR}...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Adapter v3 saved.")   