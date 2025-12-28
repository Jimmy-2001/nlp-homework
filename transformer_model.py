import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RMSNorm(nn.Module):
    """Ablation: Root Mean Square Layer Normalization"""
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.scale = dim ** -0.5
        self.eps = eps
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.norm(x, dim=-1, keepdim=True) * self.scale
        return x / (norm + self.eps) * self.g

class MultiHeadAttention(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super().__init__()
        assert hid_dim % n_heads == 0
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        
        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)
        self.fc_o = nn.Linear(hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None, rel_pos_bias=None):
        batch_size = query.shape[0]
        
        # [batch, seq_len, hid_dim]
        Q = self.fc_q(query)
        K = self.fc_k(key)
        V = self.fc_v(value)
        
        # Split heads
        Q = Q.view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention Scores [batch, n_heads, query_len, key_len]
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        
        # Ablation: Add Relative Position Bias
        if rel_pos_bias is not None:
            energy += rel_pos_bias
            
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
            
        attention = torch.softmax(energy, dim=-1)
        x = torch.matmul(self.dropout(attention), V)
        
        x = x.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.hid_dim)
        return self.fc_o(x), attention

class PositionwiseFeedforward(nn.Module):
    def __init__(self, hid_dim, pf_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(hid_dim, pf_dim)
        self.fc2 = nn.Linear(pf_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.fc2(self.dropout(F.relu(self.fc1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, dropout, use_rms_norm):
        super().__init__()
        self.self_attn = MultiHeadAttention(hid_dim, n_heads, dropout)
        self.norm1 = RMSNorm(hid_dim) if use_rms_norm else nn.LayerNorm(hid_dim)
        self.ff = PositionwiseFeedforward(hid_dim, pf_dim, dropout)
        self.norm2 = RMSNorm(hid_dim) if use_rms_norm else nn.LayerNorm(hid_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src, src_mask, rel_pos_bias=None):
        _src, _ = self.self_attn(src, src, src, src_mask, rel_pos_bias)
        src = self.norm1(src + self.dropout(_src))
        _src = self.ff(src)
        src = self.norm2(src + self.dropout(_src))
        return src

class DecoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, dropout, use_rms_norm):
        super().__init__()
        self.self_attn = MultiHeadAttention(hid_dim, n_heads, dropout)
        self.norm1 = RMSNorm(hid_dim) if use_rms_norm else nn.LayerNorm(hid_dim)
        
        self.enc_attn = MultiHeadAttention(hid_dim, n_heads, dropout)
        self.norm2 = RMSNorm(hid_dim) if use_rms_norm else nn.LayerNorm(hid_dim)
        
        self.ff = PositionwiseFeedforward(hid_dim, pf_dim, dropout)
        self.norm3 = RMSNorm(hid_dim) if use_rms_norm else nn.LayerNorm(hid_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, trg, enc_src, trg_mask, src_mask, rel_pos_bias=None):
        # 1. Self Attention (Masked for causality)
        _trg, _ = self.self_attn(trg, trg, trg, trg_mask, rel_pos_bias)
        trg = self.norm1(trg + self.dropout(_trg))
        
        # 2. Cross Attention (Query=Decoder, Key/Val=Encoder)
        # Note: We usually don't use Relative PE for Cross Attention, or it's complex.
        # We skip rel_pos_bias for cross attn in this simplified implementation.
        _trg, _ = self.enc_attn(trg, enc_src, enc_src, src_mask)
        trg = self.norm2(trg + self.dropout(_trg))
        
        # 3. Feed Forward
        _trg = self.ff(trg)
        trg = self.norm3(trg + self.dropout(_trg))
        return trg

class FullTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, hid_dim=256, n_layers=3, n_heads=8, pf_dim=512, 
                 dropout=0.1, use_rms_norm=False, use_relative_pe=False, max_len=1000, device='cuda'):
        super().__init__()
        self.device = device
        self.use_relative_pe = use_relative_pe
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)
        
        self.tok_embedding_enc = nn.Embedding(input_dim, hid_dim)
        self.tok_embedding_dec = nn.Embedding(output_dim, hid_dim)
        self.pos_embedding = nn.Embedding(max_len, hid_dim)
        
        self.enc_layers = nn.ModuleList([EncoderLayer(hid_dim, n_heads, pf_dim, dropout, use_rms_norm) for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(hid_dim, n_heads, pf_dim, dropout, use_rms_norm) for _ in range(n_layers)])
        
        self.fc_out = nn.Linear(hid_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def get_relative_bias(self, seq_len):
        """Generates a bias matrix for relative position."""
        if not self.use_relative_pe: return None
        range_vec = torch.arange(seq_len, device=self.device)
        distance = range_vec[None, :] - range_vec[:, None]
        # Simple decay bias based on distance
        bias = -torch.log(1 + torch.abs(distance).float()) 
        return bias.unsqueeze(0).unsqueeze(0) # [1, 1, len, len]

    def make_src_mask(self, src, pad_idx):
        # [batch, 1, 1, src_len]
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_trg_mask(self, trg, pad_idx):
        # [batch, 1, 1, trg_len]
        trg_pad_mask = (trg != pad_idx).unsqueeze(1).unsqueeze(2)
        trg_len = trg.shape[1]
        # [trg_len, trg_len]
        trg_sub_mask = torch.tril(torch.ones((trg_len, trg_len), device=self.device)).bool()
        return trg_pad_mask & trg_sub_mask

    def forward(self, src, trg, src_pad_idx, trg_pad_idx):
        # src: [batch, src_len], trg: [batch, trg_len]
        batch_size = src.shape[0]
        src_len = src.shape[1]
        trg_len = trg.shape[1]
        
        # Create Masks
        src_mask = self.make_src_mask(src, src_pad_idx)
        trg_mask = self.make_trg_mask(trg, trg_pad_idx)
        
        # Embeddings
        # Ablation: Position Embeddings
        pos_enc = torch.arange(0, src_len).unsqueeze(0).repeat(batch_size, 1).to(self.device)
        pos_dec = torch.arange(0, trg_len).unsqueeze(0).repeat(batch_size, 1).to(self.device)
        
        if self.use_relative_pe:
            src_emb = self.dropout(self.tok_embedding_enc(src) * self.scale)
            trg_emb = self.dropout(self.tok_embedding_dec(trg) * self.scale)
            src_rel_bias = self.get_relative_bias(src_len)
            trg_rel_bias = self.get_relative_bias(trg_len)
        else:
            src_emb = self.dropout((self.tok_embedding_enc(src) * self.scale) + self.pos_embedding(pos_enc))
            trg_emb = self.dropout((self.tok_embedding_dec(trg) * self.scale) + self.pos_embedding(pos_dec))
            src_rel_bias = None
            trg_rel_bias = None
            
        # Encoder Pass
        for layer in self.enc_layers:
            src_emb = layer(src_emb, src_mask, rel_pos_bias=src_rel_bias)
            
        # Decoder Pass
        for layer in self.dec_layers:
            trg_emb = layer(trg_emb, src_emb, trg_mask, src_mask, rel_pos_bias=trg_rel_bias)
            
        return self.fc_out(trg_emb)