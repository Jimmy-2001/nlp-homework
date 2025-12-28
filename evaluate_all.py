import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sentencepiece as spm
import os
import argparse
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu

# --- IMPORT YOUR MODEL DEFINITIONS ---
# Ensure these files (preprocess.py, transformer_model.py, rnn_model.py) 
# are in the same directory as this script.
from preprocess import NMTDataset, collate_fn, ZH_VOCAB_FILE, SPM_MODEL_PREFIX, VALID_FILE
from transformer_model import FullTransformer
from rnn_model import Encoder, Decoder, Attention, Seq2Seq

# --- PATH CONFIGURATION ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Base Data Path (where vocab and valid.jsonl are)
BASE_DATA_PATH = "/mnt/afs/250010052/nlp/data"

# 2. Checkpoint Path (where your .pt files are)
CHECKPOINT_DIR = "/mnt/afs/250010052/nlp/data/checkpoints"

# 3. Output File
RESULTS_FILE = 'final_bleu_scores.txt'

# --- MODEL CONFIGURATIONS ---
# This list matches the filenames you provided exactly.
MODELS_TO_TEST = [
    # === RNN VARIANTS (15% Grade) ===
    {
        'name': 'RNN_Dot_Attention',
        'type': 'rnn',
        'path': os.path.join(CHECKPOINT_DIR, 'rnn_checkpoint_dot_ep10.pt'),
        'attn_method': 'dot'
    },
    {
        'name': 'RNN_General_Attention',
        'type': 'rnn',
        'path': os.path.join(CHECKPOINT_DIR, 'rnn_checkpoint_general_ep10.pt'),
        'attn_method': 'general'
    },
    {
        'name': 'RNN_Additive_Attention',
        'type': 'rnn',
        'path': os.path.join(CHECKPOINT_DIR, 'rnn_checkpoint_additive_ep10.pt'),
        'attn_method': 'additive'
    },

    # === TRANSFORMER VARIANTS (25% Grade) ===
    {
        'name': 'Transformer_Baseline',
        'type': 'transformer',
        'path': os.path.join(CHECKPOINT_DIR, 'transformer_Full_RMSFalse_RelFalse_ep10.pt'),
        'rms': False,
        'rel': False
    },
    {
        'name': 'Transformer_RMSNorm',
        'type': 'transformer',
        'path': os.path.join(CHECKPOINT_DIR, 'transformer_Full_RMSTrue_RelFalse_ep10.pt'),
        'rms': True,
        'rel': False
    },
    {
        'name': 'Transformer_RelativePE',
        'type': 'transformer',
        'path': os.path.join(CHECKPOINT_DIR, 'transformer_Full_RMSFalse_RelTrue_ep10.pt'),
        'rms': False,
        'rel': True
    }
]

def load_resources():
    print(f"Loading vocab from {BASE_DATA_PATH}...")
    zh_vocab_path = os.path.join(BASE_DATA_PATH, 'zh_vocab.pt')
    spm_model_path = os.path.join(BASE_DATA_PATH, 'eng_bpe.model')
    
    zh_vocab = torch.load(zh_vocab_path)
    sp_en = spm.SentencePieceProcessor()
    sp_en.Load(spm_model_path)
    return zh_vocab, sp_en

def get_bleu(model, dataloader, sp_en, device, model_type='transformer'):
    model.eval()
    refs = []
    hyps = []
    
    with torch.no_grad():
        # Using tqdm for progress bar
        for src, tgt in tqdm(dataloader, desc="Decoding", leave=False):
            src = src.to(device)
            
            # Helper for greedy decoding
            def greedy_decode_step(input_tensor):
                if model_type == 'transformer':
                    trg_indexes = [1] # <sos>
                    for _ in range(50):
                        trg_tensor = torch.LongTensor(trg_indexes).unsqueeze(0).to(device)
                        output = model(input_tensor, trg_tensor, 0, 0)
                        pred_token = output.argmax(2)[:,-1].item()
                        trg_indexes.append(pred_token)
                        if pred_token == 2: break
                    return trg_indexes
                
                elif model_type == 'rnn':
                    encoder_outputs, hidden = model.encoder(input_tensor)
                    trg_indexes = [1]
                    input_token = torch.tensor([1]).to(device)
                    for _ in range(50):
                        output, hidden = model.decoder(input_token, hidden, encoder_outputs)
                        pred_token = output.argmax(1).item()
                        trg_indexes.append(pred_token)
                        input_token = torch.tensor([pred_token]).to(device)
                        if pred_token == 2: break
                    return trg_indexes

            # Iterate through batch (assuming batch_size=1 for safety/simplicity in eval)
            for i in range(src.shape[0]):
                src_tensor = src[i].unsqueeze(0)
                pred_ids = greedy_decode_step(src_tensor)
                
                # Cleanup IDs
                pred_clean = [idx for idx in pred_ids if idx not in [1, 2, 0]]
                hyp_str = sp_en.DecodeIds(pred_clean)
                hyps.append(hyp_str.split())
                
                # Reference
                ref_clean = [idx.item() for idx in tgt[i] if idx.item() not in [1, 2, 0]]
                ref_str = sp_en.DecodeIds(ref_clean)
                refs.append([ref_str.split()])

    # Calculate BLEU-4
    return corpus_bleu(refs, hyps) * 100

def main():
    zh_vocab, sp_en = load_resources()
    input_dim = len(zh_vocab)
    output_dim = sp_en.GetPieceSize()
    
    # Load Validation Data
    valid_file_path = os.path.join(BASE_DATA_PATH, 'valid.jsonl')
    dataset = NMTDataset(valid_file_path, zh_vocab, sp_en)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    
    results = []
    print(f"\n=== Starting Evaluation of {len(MODELS_TO_TEST)} Models ===")
    print(f"Checkpoints Directory: {CHECKPOINT_DIR}\n")
    
    for config in MODELS_TO_TEST:
        name = config['name']
        path = config['path']
        
        print(f"Loading {name}...")
        if not os.path.exists(path):
            print(f"!! ERROR: File not found: {path}")
            results.append((name, "Missing"))
            continue
            
        try:
            # Initialize Model Architecture
            if config['type'] == 'transformer':
                model = FullTransformer(
                    input_dim, output_dim, 
                    hid_dim=256, n_layers=3, n_heads=8, pf_dim=512, dropout=0.1,
                    use_rms_norm=config['rms'], use_relative_pe=config['rel'], 
                    device=DEVICE
                ).to(DEVICE)
                
            elif config['type'] == 'rnn':
                # RNN Config must match train_rnn.py (hid_dim=512)
                attn = Attention(512, method=config['attn_method'])
                enc = Encoder(input_dim, 512, 512, 2, 0.5)
                dec = Decoder(output_dim, 512, 512, 2, 0.5, attn)
                model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
            
            # Load Weights
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            
            # Evaluate
            score = get_bleu(model, dataloader, sp_en, DEVICE, model_type=config['type'])
            print(f"--> BLEU Score: {score:.2f}")
            results.append((name, f"{score:.2f}"))
            
        except Exception as e:
            print(f"!! ERROR evaluating {name}: {e}")
            results.append((name, "Error"))

    # Save Results
    print(f"\n\nSaving results to {RESULTS_FILE}...")
    with open(RESULTS_FILE, 'w') as f:
        f.write(f"{'Model Name':<30} | {'BLEU-4':<10}\n")
        f.write("-" * 45 + "\n")
        for name, score in results:
            f.write(f"{name:<30} | {score:<10}\n")
            print(f"{name:<30} | {score}")

if __name__ == "__main__":
    main()