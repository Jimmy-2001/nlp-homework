import torch
from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from nltk.translate.bleu_score import corpus_bleu
import json
import os
from tqdm import tqdm

# Update this path to where train_t5.py saved the model (e.g., ep5)
MODEL_PATH = "/mnt/afs/250010052/nlp/data/checkpoints/mt5_finetuned_ep5"
DATA_PATH = "/mnt/afs/250010052/nlp/data/valid.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate():
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    refs = []
    hyps = []

    print("Generating translations...")
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in tqdm(lines):
        item = json.loads(line)
        src = "translate Chinese to English: " + item['zh']
        tgt = item['en']
        
        inputs = tokenizer(src, return_tensors="pt").to(DEVICE)
        outputs = model.generate(inputs.input_ids, max_length=50)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        refs.append([tgt.split()])
        hyps.append(pred.split())

    score = corpus_bleu(refs, hyps) * 100
    print(f"T5 BLEU Score: {score:.2f}")

if __name__ == "__main__":
    evaluate()