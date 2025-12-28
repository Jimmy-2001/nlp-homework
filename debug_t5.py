import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import json
import os

# --- CONFIG ---
# Update this to your saved checkpoint path
MODEL_PATH = "/mnt/afs/250010052/nlp/data/checkpoints/t5_finetuned_ep5"
DATA_PATH = "/mnt/afs/250010052/nlp/data/valid.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def debug():
    print(f"Loading model from {MODEL_PATH}...")
    try:
        tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
        model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()
    
    print("\n--- DEBUGGING GENERATION (First 5 Samples) ---")
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()[:5]  # Only take first 5
        
    for i, line in enumerate(lines):
        item = json.loads(line)
        src = "translate Chinese to English: " + item['zh']
        tgt = item['en']
        
        inputs = tokenizer(src, return_tensors="pt").to(DEVICE)
        
        # Generate with specific parameters to force output
        outputs = model.generate(
            inputs.input_ids, 
            max_length=50, 
            num_beams=4, 
            early_stopping=True
        )
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\nSample {i+1}:")
        print(f"Source: {src}")
        print(f"Target: {tgt}")
        print(f"Model Output: '{pred}'") # Quotes help see if it's empty

if __name__ == "__main__":
    debug()