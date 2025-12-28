import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sentencepiece as spm
import os
import math
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu

# Import your existing modules
from preprocess import NMTDataset, collate_fn, BASE_DATA_PATH, ZH_VOCAB_FILE, SPM_MODEL_PREFIX, VALID_FILE
from rnn_model import Encoder, Decoder, Attention, Seq2Seq

# --- CONFIG ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BEAM_WIDTH = 5  # The 'k' in Beam Search
MAX_LEN = 50

# Path to your BEST RNN model
CHECKPOINT_PATH = os.path.join(BASE_DATA_PATH, "checkpoints", "rnn_checkpoint_additive_ep10.pt")

def load_resources():
    zh_vocab = torch.load(ZH_VOCAB_FILE)
    sp_en = spm.SentencePieceProcessor()
    sp_en.Load(f"{SPM_MODEL_PREFIX}.model")
    return zh_vocab, sp_en

class BeamNode:
    def __init__(self, hidden, previous_node, word_id, log_prob, length):
        self.hidden = hidden
        self.prev_node = previous_node
        self.word_id = word_id
        self.log_prob = log_prob
        self.length = length

    def eval(self):
        # Normalize score by length to prevent penalizing long sentences
        return self.log_prob / (self.length ** 0.7)

def beam_search_decode(model, src_tensor, beam_width, max_len, device):
    # 1. Encode Source
    encoder_outputs, hidden = model.encoder(src_tensor)
    
    # 2. Initialize Beam with <sos>
    # hidden: [n_layers, 1, hid_dim]
    start_node = BeamNode(hidden, None, 1, 0, 1) # 1 is <sos>
    nodes = [start_node]
    
    # 3. Beam Search Loop
    for _ in range(max_len):
        candidates = []
        
        for node in nodes:
            # If node ended with <eos> (2), it's a finished hypothesis
            if node.word_id == 2:
                candidates.append(node)
                continue
            
            # Prepare Input
            input_token = torch.tensor([node.word_id]).to(device)
            
            # Decode Step
            # output: [1, vocab_size]
            output, new_hidden = model.decoder(input_token, node.hidden, encoder_outputs)
            
            # Get Top k candidates from this node
            log_probs = torch.log_softmax(output, dim=1)
            topk_log_probs, topk_ids = log_probs.topk(beam_width)
            
            for i in range(beam_width):
                word_id = topk_ids[0][i].item()
                score = topk_log_probs[0][i].item()
                
                new_node = BeamNode(
                    hidden=new_hidden,
                    previous_node=node,
                    word_id=word_id,
                    log_prob=node.log_prob + score,
                    length=node.length + 1
                )
                candidates.append(new_node)
        
        # Sort candidates by score and keep top k
        ordered = sorted(candidates, key=lambda x: x.eval(), reverse=True)
        nodes = ordered[:beam_width]
        
        # If all top k nodes end with <eos>, stop early
        if all(node.word_id == 2 for node in nodes):
            break
            
    # 4. Backtrack to find the sentence
    best_node = nodes[0]
    tokens = []
    while best_node.prev_node is not None:
        tokens.append(best_node.word_id)
        best_node = best_node.prev_node
    
    return tokens[::-1] # Reverse to get correct order

def evaluate_beam(model, dataloader, sp_en, device):
    model.eval()
    refs = []
    hyps = []
    
    print(f"Running Beam Search (Width={BEAM_WIDTH})... this is slower than Greedy!")
    with torch.no_grad():
        for src, tgt in tqdm(dataloader):
            src = src.to(device)
            
            # Assuming batch_size=1
            src_tensor = src[0].unsqueeze(0)
            
            # Decode
            pred_ids = beam_search_decode(model, src_tensor, BEAM_WIDTH, MAX_LEN, device)
            
            # Cleanup
            pred_clean = [idx for idx in pred_ids if idx not in [1, 2, 0]]
            hyp_str = sp_en.DecodeIds(pred_clean)
            hyps.append(hyp_str.split())
            
            ref_clean = [idx.item() for idx in tgt[0] if idx.item() not in [1, 2, 0]]
            ref_str = sp_en.DecodeIds(ref_clean)
            refs.append([ref_str.split()])
            
    return corpus_bleu(refs, hyps) * 100

if __name__ == "__main__":
    zh_vocab, sp_en = load_resources()
    
    # Initialize Model (RNN Additive)
    attn = Attention(512, method='additive')
    enc = Encoder(len(zh_vocab), 512, 512, 2, 0.5)
    dec = Decoder(sp_en.GetPieceSize(), 512, 512, 2, 0.5, attn)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
    
    print(f"Loading {CHECKPOINT_PATH}...")
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    
    bleu_score = evaluate_beam(model, DataLoader(NMTDataset(os.path.join(BASE_DATA_PATH, VALID_FILE), zh_vocab, sp_en), batch_size=1, collate_fn=collate_fn), sp_en, DEVICE)
    
    print(f"\nFINAL RESULT:")
    print(f"RNN Additive + Beam Search (k={BEAM_WIDTH}): BLEU = {bleu_score:.2f}")