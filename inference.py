import torch
import sentencepiece as spm
import jieba
import os
import argparse

# Import your models
from transformer_model import FullTransformer
from rnn_model import Encoder, Decoder, Attention, Seq2Seq # Ensure rnn_model.py exists

# --- Config ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE_DATA_PATH = "/mnt/afs/250010052/nlp/data" # Update if needed
SPM_MODEL_PREFIX = os.path.join(BASE_DATA_PATH, 'eng_bpe')
ZH_VOCAB_FILE = os.path.join(BASE_DATA_PATH, 'zh_vocab.pt')

def load_vocabs():
    zh_vocab = torch.load(ZH_VOCAB_FILE)
    sp_en = spm.SentencePieceProcessor()
    sp_en.Load(f"{SPM_MODEL_PREFIX}.model")
    
    # Mappings
    zh_stoi = zh_vocab
    en_itos = {i: sp_en.IdToPiece(i) for i in range(sp_en.GetPieceSize())}
    return zh_stoi, sp_en, en_itos

def translate_sentence(sentence, model, zh_stoi, sp_en, device, max_len=50):
    model.eval()
    
    # 1. Tokenize Source (Chinese)
    tokens = list(jieba.cut(sentence))
    # Add <sos> and <eos> (Assuming sos=1, eos=2, unk=3 in zh_vocab)
    src_indexes = [zh_stoi.get(token, zh_stoi.get('<unk>')) for token in tokens]
    src_indexes = [1] + src_indexes + [2]
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(0).to(device) # [1, src_len]
    
    # 2. Prepare Source Mask
    src_mask = model.make_src_mask(src_tensor, 0) # 0 is pad_idx
    
    # 3. Greedy Decoding Loop (Transformer)
    # Start with <sos> (id=1 for sentencepiece usually, verify your bpe)
    trg_indexes = [1] 
    
    for i in range(max_len):
        trg_tensor = torch.LongTensor(trg_indexes).unsqueeze(0).to(device) # [1, curr_len]
        trg_mask = model.make_trg_mask(trg_tensor, 0)
        
        with torch.no_grad():
            output = model(src_tensor, trg_tensor, 0, 0) # pad_idx = 0
        
        # Get last token prediction
        pred_token = output.argmax(2)[:,-1].item()
        
        trg_indexes.append(pred_token)
        
        if pred_token == 2: # <eos>
            break
            
    # 4. Convert IDs to Words
    trg_tokens = [sp_en.IdToPiece(i) for i in trg_indexes]
    
    # Post-processing to remove special tokens and join
    result = "".join(trg_tokens).replace(' ', ' ').replace('<sos>', '').replace('<eos>', '').strip()
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to .pt file')
    parser.add_argument('--sentence', type=str, default="我爱自然语言处理", help='Chinese sentence to translate')
    args = parser.parse_args()

    # Load Vocabs
    zh_stoi, sp_en, _ = load_vocabs()
    input_dim = len(zh_stoi)
    output_dim = sp_en.GetPieceSize()

    # Initialize Model (Must match training config!)
    # Note: You might need to add flags to this script to toggle RMSNorm/RelativePE
    # For now, assuming Baseline (False, False)
    model = FullTransformer(
        input_dim, output_dim, 
        hid_dim=256, n_layers=3, n_heads=8, pf_dim=512, dropout=0.1,
        use_rms_norm=False, use_relative_pe=False, 
        device=DEVICE
    ).to(DEVICE)
    
    # Load Weights
    print(f"Loading checkpoint: {args.checkpoint}")
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE))
    
    # Translate
    print(f"Source: {args.sentence}")
    translation = translate_sentence(args.sentence, model, zh_stoi, sp_en, DEVICE)
    print(f"Translation: {translation}")