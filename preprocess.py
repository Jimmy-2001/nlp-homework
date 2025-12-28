import json
import jieba
import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from tqdm import tqdm
import os

# --- Configuration for Your Cluster ---
# Absolute path to your persistent storage
BASE_DATA_PATH = "/mnt/afs/250010052/nlp/data"

# Files
TRAIN_FILE = 'train_10k.jsonl'  # Start with 10k for debugging. Switch to 'train_100k.jsonl' later.
VALID_FILE = 'valid.jsonl'

# Output Paths (Saved to persistent storage)
SPM_MODEL_PREFIX = os.path.join(BASE_DATA_PATH, 'eng_bpe')  # Will create eng_bpe.model
ZH_VOCAB_FILE = os.path.join(BASE_DATA_PATH, 'zh_vocab.pt') # Will create zh_vocab.pt

# Parameters
VOCAB_SIZE_EN = 32000
VOCAB_SIZE_ZH = 50000
BATCH_SIZE = 32

# Special Tokens
PAD_TOKEN = '<pad>'
SOS_TOKEN = '<sos>'
EOS_TOKEN = '<eos>'
UNK_TOKEN = '<unk>'

class NMTDataset(Dataset):
    def __init__(self, data_path, src_vocab, tgt_tokenizer, is_train=True):
        self.data = []
        self.src_vocab = src_vocab
        self.tgt_tokenizer = tgt_tokenizer
        
        print(f"Loading data from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                pair = json.loads(line)
                # Check for empty lines or missing keys
                if 'zh' in pair and 'en' in pair:
                    self.data.append((pair['zh'], pair['en']))
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src_text, tgt_text = self.data[idx]
        
        # 1. Chinese Processing (Jieba)
        # We use the dictionary to map words to IDs
        src_tokens = list(jieba.cut(src_text.strip())) 
        src_indices = [self.src_vocab.get(t, self.src_vocab[UNK_TOKEN]) for t in src_tokens]
        
        # 2. English Processing (SentencePiece)
        # SentencePiece directly gives us IDs
        tgt_indices = self.tgt_tokenizer.EncodeAsIds(tgt_text.strip())
        
        # 3. Add <SOS> and <EOS>
        # Note: We must ensure we know the IDs for SOS/EOS in both vocabs
        src_indices = [self.src_vocab[SOS_TOKEN]] + src_indices + [self.src_vocab[EOS_TOKEN]]
        
        # For SentencePiece, we need to look up the ID of the special tokens
        tgt_sos_id = self.tgt_tokenizer.PieceToId(SOS_TOKEN)
        tgt_eos_id = self.tgt_tokenizer.PieceToId(EOS_TOKEN)
        tgt_indices = [tgt_sos_id] + tgt_indices + [tgt_eos_id]
        
        return torch.tensor(src_indices), torch.tensor(tgt_indices)

def train_sentencepiece(input_file, model_prefix, vocab_size):
    """
    Trains a SentencePiece BPE model for English and saves it to MNT/AFS.
    """
    print("Training SentencePiece BPE model for English...")
    
    # 1. Extract English text to a temp file
    temp_en_file = os.path.join(BASE_DATA_PATH, 'temp_en_for_training.txt')
    with open(input_file, 'r', encoding='utf-8') as f_in, open(temp_en_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            pair = json.loads(line)
            if 'en' in pair:
                f_out.write(pair['en'] + '\n')
    
    # 2. Train BPE
    # FIX: Do not put special tokens in user_defined_symbols. 
    # Instead, map them to the internal control IDs.
    spm.SentencePieceTrainer.train(
        input=temp_en_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type='bpe',
        character_coverage=1.0,
        # Map IDs
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        # Map String Representations (Rename default <s> to <sos>)
        pad_piece=PAD_TOKEN,
        bos_piece=SOS_TOKEN,
        eos_piece=EOS_TOKEN,
        unk_piece=UNK_TOKEN
    )
    print(f"SentencePiece model saved to {model_prefix}.model")
    
    # Cleanup temp file
    if os.path.exists(temp_en_file):
        os.remove(temp_en_file)

def build_and_save_chinese_vocab(data_path, save_path, max_size=50000, min_freq=2):
    """
    Builds Chinese vocabulary and saves it as a Torch object.
    """
    print("Building Chinese Vocabulary...")
    counter = Counter()
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            pair = json.loads(line)
            if 'zh' in pair:
                tokens = jieba.cut(pair['zh'].strip())
                counter.update(tokens)
    
    # Define Special Tokens mapping manually
    vocab = {PAD_TOKEN: 0, SOS_TOKEN: 1, EOS_TOKEN: 2, UNK_TOKEN: 3}
    
    # Add most common words
    for word, freq in counter.most_common(max_size):
        if word not in vocab and freq >= min_freq:
            vocab[word] = len(vocab)
            
    print(f"Saving Chinese vocab (size: {len(vocab)}) to {save_path}...")
    torch.save(vocab, save_path)
    return vocab

def collate_fn(batch):
    """
    Pads batches to the longest sequence length.
    """
    src_batch, tgt_batch = zip(*batch)
    src_padded = torch.nn.utils.rnn.pad_sequence(src_batch, padding_value=0, batch_first=True)
    tgt_padded = torch.nn.utils.rnn.pad_sequence(tgt_batch, padding_value=0, batch_first=True)
    return src_padded, tgt_padded

# --- Main Execution Block ---
if __name__ == "__main__":
    # 1. Define Paths
    full_train_path = os.path.join(BASE_DATA_PATH, TRAIN_FILE)
    
    print(f"--- Starting Preprocessing on {TRAIN_FILE} ---")
    
    # 2. Check if English BPE exists, if not, train it
    if not os.path.exists(f"{SPM_MODEL_PREFIX}.model"):
        train_sentencepiece(full_train_path, SPM_MODEL_PREFIX, VOCAB_SIZE_EN)
    else:
        print("SentencePiece model already exists. Skipping training.")

    # 3. Check if Chinese Vocab exists, if not, build it
    if not os.path.exists(ZH_VOCAB_FILE):
        zh_vocab = build_and_save_chinese_vocab(full_train_path, ZH_VOCAB_FILE, VOCAB_SIZE_ZH)
    else:
        print("Chinese vocabulary already exists. Loading...")
        zh_vocab = torch.load(ZH_VOCAB_FILE)

    # 4. Test Loading (Sanity Check)
    sp_en = spm.SentencePieceProcessor()
    sp_en.Load(f"{SPM_MODEL_PREFIX}.model")
    
    dataset = NMTDataset(full_train_path, zh_vocab, sp_en)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    
    batch_src, batch_tgt = next(iter(dataloader))
    print("\n--- Data Pipeline Verification ---")
    print(f"Source (ZH) Batch Shape: {batch_src.shape}")
    print(f"Target (EN) Batch Shape: {batch_tgt.shape}")
    print("Preprocessing successfully completed!")