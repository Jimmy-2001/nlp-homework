import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AdamW
from tqdm import tqdm
import json
import os

# --- CONFIG ---
BASE_DATA_PATH = "/mnt/afs/250010052/nlp/data"
TRAIN_FILE = "train_10k.jsonl" 
CHECKPOINT_DIR = os.path.join(BASE_DATA_PATH, "checkpoints")

# CHANGE: Use Multilingual T5
MODEL_NAME = "google/mt5-small" 

# CHANGE: Reduce batch size because mT5 is larger (1.2GB vs 60MB params)
BATCH_SIZE = 8  
EPOCHS = 5
LR = 1e-4 # Stable learning rate
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class T5Dataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len=128):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                pair = json.loads(line)
                if 'zh' in pair and 'en' in pair:
                    self.data.append(pair)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # mT5 is raw pre-trained, so we don't strictly need a prefix, 
        # but adding one helps define the task.
        input_text = "translate Chinese to English: " + item['zh']
        target_text = item['en']

        # Tokenize Input
        source = self.tokenizer(
            input_text, 
            max_length=self.max_len, 
            padding='max_length', 
            truncation=True, 
            return_tensors="pt"
        )
        
        # Tokenize Target
        target = self.tokenizer(
            target_text, 
            max_length=self.max_len, 
            padding='max_length', 
            truncation=True, 
            return_tensors="pt"
        )

        input_ids = source['input_ids'].squeeze()
        attention_mask = source['attention_mask'].squeeze()
        labels = target['input_ids'].squeeze()

        # Mask padding in labels so model doesn't learn to predict padding
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

if __name__ == "__main__":
    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)

    print(f"Loading {MODEL_NAME}...")
    # Use Auto Classes for better compatibility
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
    
    dataset = T5Dataset(os.path.join(BASE_DATA_PATH, TRAIN_FILE), tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=LR)
    
    model.train()
    print("Starting mT5 Fine-tuning...")
    
    for epoch in range(EPOCHS):
        total_loss = 0
        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for batch in progress:
            input_ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())
            
        print(f"Epoch {epoch+1} Avg Loss: {total_loss / len(dataloader):.4f}")
        
        # Save Checkpoint
        save_path = os.path.join(CHECKPOINT_DIR, f"mt5_finetuned_ep{epoch+1}")
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"Saved to {save_path}")