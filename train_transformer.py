import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sentencepiece as spm
import os
import time
import argparse

# Import your modules
from preprocess import NMTDataset, collate_fn, BASE_DATA_PATH, ZH_VOCAB_FILE, SPM_MODEL_PREFIX, TRAIN_FILE
from transformer_model import FullTransformer

# --- 1. CONFIGURATION VIA ARGUMENTS ---
parser = argparse.ArgumentParser()
# Hyperparameters we need to vary for Requirement B3
parser.add_argument('--lr', type=float, default=0.0005, help='Learning Rate')
parser.add_argument('--bs', type=int, default=64, help='Batch Size')
# Ablation settings (keep these for backward compatibility)
parser.add_argument('--rms', action='store_true', help='Use RMSNorm')
parser.add_argument('--rel', action='store_true', help='Use Relative PE')
args = parser.parse_args()

# --- 2. SET CONSTANTS FROM ARGS ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = args.bs          # <--- Now dynamic
LEARNING_RATE = args.lr       # <--- Now dynamic
USE_RMS_NORM = args.rms
USE_RELATIVE_PE = args.rel

# Fixed Hyperparameters
N_EPOCHS = 10
HID_DIM = 256
N_LAYERS = 3
N_HEADS = 8
PF_DIM = 512
DROPOUT = 0.1

# Checkpoint Directory
CHECKPOINT_DIR = os.path.join(BASE_DATA_PATH, "checkpoints")
if not os.path.exists(CHECKPOINT_DIR):
    os.makedirs(CHECKPOINT_DIR)

# --- 3. LOAD DATA ---
print(f"--- Training Config: LR={LEARNING_RATE}, BS={BATCH_SIZE}, RMS={USE_RMS_NORM}, RelPE={USE_RELATIVE_PE} ---")
print("Loading Resources...")
zh_vocab = torch.load(ZH_VOCAB_FILE)
sp_en = spm.SentencePieceProcessor()
sp_en.Load(f"{SPM_MODEL_PREFIX}.model")

INPUT_DIM = len(zh_vocab)
OUTPUT_DIM = sp_en.GetPieceSize()
SRC_PAD_IDX = zh_vocab['<pad>']
TRG_PAD_IDX = sp_en.PieceToId('<pad>')

train_path = os.path.join(BASE_DATA_PATH, TRAIN_FILE)
dataset = NMTDataset(train_path, zh_vocab, sp_en)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# --- 4. INITIALIZE MODEL ---
model = FullTransformer(
    INPUT_DIM, OUTPUT_DIM, 
    hid_dim=HID_DIM, n_layers=N_LAYERS, n_heads=N_HEADS, pf_dim=PF_DIM, 
    dropout=DROPOUT, use_rms_norm=USE_RMS_NORM, use_relative_pe=USE_RELATIVE_PE,
    device=DEVICE
).to(DEVICE)

def init_weights(m):
    if hasattr(m, 'weight') and m.weight.dim() > 1:
        nn.init.xavier_uniform_(m.weight.data)

model.apply(init_weights)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss(ignore_index=TRG_PAD_IDX)

# --- 5. TRAINING LOOP ---
print("Starting Training...")
for epoch in range(N_EPOCHS):
    model.train()
    epoch_loss = 0
    start_time = time.time()
    
    for i, (src, tgt) in enumerate(dataloader):
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        
        tgt_input = tgt[:, :-1]
        tgt_label = tgt[:, 1:]
        
        optimizer.zero_grad()
        output = model(src, tgt_input, SRC_PAD_IDX, TRG_PAD_IDX)
        
        output_dim = output.shape[-1]
        output = output.reshape(-1, output_dim)
        tgt_label = tgt_label.reshape(-1)
        
        loss = criterion(output, tgt_label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        
        epoch_loss += loss.item()
        
        if i % 50 == 0:
            print(f"Epoch {epoch+1} | Step {i} | Loss: {loss.item():.4f}")

    print(f"Epoch {epoch+1} Done | Loss: {epoch_loss / len(dataloader):.4f} | Time: {time.time() - start_time:.1f}s")
    
    # --- 6. SAVE CHECKPOINT (UPDATED) ---
    # We include LR and BS in the filename so we can identify this experiment later
    tag = f"Full_RMS{USE_RMS_NORM}_Rel{USE_RELATIVE_PE}_LR{LEARNING_RATE}_BS{BATCH_SIZE}"
    save_path = os.path.join(CHECKPOINT_DIR, f'transformer_{tag}_ep{epoch+1}.pt')
    
    torch.save(model.state_dict(), save_path)
    print(f"Checkpoint saved: {save_path}")

print("Training Complete.")