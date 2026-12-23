import json
import random
import re
import os

# ================= ⚙️ CONFIGURATION =================
# Reading the pristine baseline from its new home in Iteration 3
INPUT_TRAIN_JSONL = "/mnt/nvme/ch_archive/Research_Project/experimental_set/dataset/iteration_3/train_v2.jsonl"

# Saving the new augmented dataset strictly into Iteration 5
OUTPUT_AUGMENTED_JSONL = "/mnt/nvme/ch_archive/Research_Project/experimental_set/dataset/iteration_5/train_v3_noise.jsonl"

def inject_synthetic_noise(text):
    lines = text.split('\n')
    corrupted_lines = []
    
    for line in lines:
        # Only inject noise if it looks like a markdown table row to preserve system prompts
        if '|' in line:
            # 1. Decimal Confusion: Misread ',' as '.' (10% chance per match)
            if ',' in line and random.random() < 0.10:
                line = line.replace(',', '.', 1)
                
            # 2. Phantom Table Boundaries: Turn empty slots '|   |' into dirty slots '| 1 |' or '| l |'
            if '|   |' in line and random.random() < 0.05:
                artifact = random.choice(['1', 'l', '.'])
                line = line.replace('|   |', f'| {artifact} |', 1)
                
            # 3. Digit Drop: Simulate faint ink by removing a digit from a number longer than 4 characters
            numbers = re.findall(r'\d{4,}', line)
            if numbers and random.random() < 0.05:
                target_num = random.choice(numbers)
                if len(target_num) > 4:
                    # Drop a random internal digit
                    drop_idx = random.randint(1, len(target_num) - 2)
                    clean_num = target_num[:drop_idx] + target_num[drop_idx+1:]
                    line = line.replace(target_num, clean_num, 1)
                    
        corrupted_lines.append(line)
        
    return '\n'.join(corrupted_lines)

def augment_dataset():
    print("🚀 Initiating Synthetic Noise Augmentation Engine...")
    
    # Ensure the target directory exists
    os.makedirs(os.path.dirname(OUTPUT_AUGMENTED_JSONL), exist_ok=True)
    
    original_count = 0
    augmented_count = 0
    
    with open(INPUT_TRAIN_JSONL, 'r', encoding='utf-8') as infile, \
         open(OUTPUT_AUGMENTED_JSONL, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            if not line.strip():
                continue
                
            item = json.loads(line)
            original_count += 1
            
            # Write the original clean pair to the new file
            outfile.write(json.dumps(item) + '\n')
            augmented_count += 1
            
            # Create a cloned twin pair with noisy input but perfectly clean target JSON
            noisy_item = item.copy()
            
            # Safety check: Apply noise to either 'instruction' or 'text', depending on your schema
            if 'instruction' in noisy_item:
                noisy_item['instruction'] = inject_synthetic_noise(noisy_item['instruction'])
            elif 'text' in noisy_item:
                noisy_item['text'] = inject_synthetic_noise(noisy_item['text'])
                
            # Write the noisy twin right after it
            outfile.write(json.dumps(noisy_item) + '\n')
            augmented_count += 1
            
    print(f"📊 Dataset expanded from {original_count} to {augmented_count} samples.")
    print(f"✅ Success! Augmented training set exported to: {OUTPUT_AUGMENTED_JSONL}")

if __name__ == "__main__":
    augment_dataset()