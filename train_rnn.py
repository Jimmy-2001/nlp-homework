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
from rnn_model import Encoder, Decoder, Attention, Seq2Seq

# --- Config ---
parser = argparse.ArgumentParser()
parser.add_argument('--tf_ratio', type=float, default=0.5, help='Teacher Forcing Ratio (1.0=Force, 0.0=Free)')
parser.add_argument('--attn', type=str, default='dot', help='Attention method')
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
N_EPOCHS = 10
LEARNING_RATE = 0.001
HID_DIM = 512 # Hidden size
ENC_LAYERS = 2
DEC_LAYERS = 2
ENC_DROPOUT = 0.5
DEC_DROPOUT = 0.5
ATTN_METHOD = args.attn # 'dot', 'general', or 'additive'
TEACHER_FORCING_RATIO = args.tf_ratio



# Load Vocabs
print("Loading Vocabularies...")
zh_vocab = torch.load(ZH_VOCAB_FILE)
sp_en = spm.SentencePieceProcessor()
sp_en.Load(f"{SPM_MODEL_PREFIX}.model")

INPUT_DIM = len(zh_vocab)
OUTPUT_DIM = sp_en.GetPieceSize()
PAD_IDX = sp_en.PieceToId('<pad>') # Assume 0

# Load Data
train_path = os.path.join(BASE_DATA_PATH, TRAIN_FILE)
dataset = NMTDataset(train_path, zh_vocab, sp_en)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# Initialize Model
print(f"Initializing Seq2Seq Model with {ATTN_METHOD} attention...")
attn = Attention(HID_DIM, method=ATTN_METHOD)
enc = Encoder(INPUT_DIM, HID_DIM, HID_DIM, ENC_LAYERS, ENC_DROPOUT)
dec = Decoder(OUTPUT_DIM, HID_DIM, HID_DIM, DEC_LAYERS, DEC_DROPOUT, attn)
model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

def init_weights(m):
    for name, param in m.named_parameters():
        nn.init.uniform_(param.data, -0.08, 0.08)
        
model.apply(init_weights)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

# Training Loop
print("Starting Training...")

for epoch in range(N_EPOCHS):
    model.train()
    epoch_loss = 0
    start_time = time.time()
    
    for i, (src, tgt) in enumerate(dataloader):
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        
        optimizer.zero_grad()
        
        # 1. Forward pass using the variable TEACHER_FORCING_RATIO
        output = model(src, tgt, teacher_forcing_ratio=TEACHER_FORCING_RATIO)
        
        # output shape: [batch_size, tgt_len, output_dim]
        # tgt shape:    [batch_size, tgt_len]
        
        # 2. Reshape for Loss Calculation
        # We discard the 0th token because:
        # - In output: The 0th index is just initialization (all zeros)
        # - In tgt: The 0th index is <sos>, which we don't predict
        output_dim = output.shape[-1]
        
        output = output[:, 1:].reshape(-1, output_dim) # [batch * (seq_len-1), vocab_size]
        tgt = tgt[:, 1:].reshape(-1)                   # [batch * (seq_len-1)]
        
        # 3. Calculate Loss
        loss = criterion(output, tgt)
        loss.backward()
        
        # Clip gradients to prevent explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        
        optimizer.step()
        epoch_loss += loss.item()
        
        if i % 100 == 0:
            print(f"Epoch {epoch+1} | Step {i} | Loss: {loss.item():.4f}")

    print(f"Epoch {epoch+1} Complete | Avg Loss: {epoch_loss / len(dataloader):.4f} | Time: {time.time() - start_time:.1f}s")
    
    # Save Checkpoint to Persistent Storage
    # save_path = os.path.join(BASE_DATA_PATH, f'rnn_checkpoint_{ATTN_METHOD}_ep{epoch+1}.pt')
    save_path = os.path.join(BASE_DATA_PATH, f'rnn_{ATTN_METHOD}_tf{int(TEACHER_FORCING_RATIO*100)}_ep{epoch+1}.pt')
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

print("Training Complete.")