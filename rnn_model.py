import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        
        self.embedding = nn.Embedding(input_dim, emb_dim)
        # Assignment Requirement: 2 unidirectional layers 
        self.rnn = nn.GRU(emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))
        
        # outputs: [batch, src_len, hid_dim]
        # hidden: [n_layers, batch, hid_dim]
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, hid_dim, method="dot"):
        super().__init__()
        self.method = method # "dot", "general", "additive"
        self.hid_dim = hid_dim
        
        if method == "general":
            self.W = nn.Linear(hid_dim, hid_dim)
        elif method == "additive":
            self.W = nn.Linear(hid_dim * 2, hid_dim)
            self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, mask=None):
        # hidden: [batch, hid_dim] (current decoder state)
        # encoder_outputs: [batch, src_len, hid_dim]
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        # Expand hidden to match src_len for broadcasting
        # hidden_expanded: [batch, src_len, hid_dim]
        hidden_expanded = hidden.unsqueeze(1).repeat(1, src_len, 1)
        
        # Calculate Energy Scores
        if self.method == "dot":
            # score = hidden * encoder_output
            energy = torch.sum(hidden_expanded * encoder_outputs, dim=2) # [batch, src_len]
            
        elif self.method == "general":
            # score = hidden * W * encoder_output
            energy = self.W(encoder_outputs) # [batch, src_len, hid_dim]
            energy = torch.sum(hidden_expanded * energy, dim=2)
            
        elif self.method == "additive":
            # score = v * tanh(W * [hidden; encoder_output])
            combined = torch.cat((hidden_expanded, encoder_outputs), dim=2)
            energy = torch.tanh(self.W(combined)) # [batch, src_len, hid_dim]
            energy = self.v(energy).squeeze(2) # [batch, src_len]
            
        # Apply Mask (optional but recommended for padding)
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
            
        return F.softmax(energy, dim=1)

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.attention = attention
        
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(emb_dim + hid_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input, hidden, encoder_outputs, mask=None):
        # input: [batch_size] (one token at a time)
        input = input.unsqueeze(1) # [batch, 1]
        embedded = self.dropout(self.embedding(input)) # [batch, 1, emb_dim]
        
        # Calculate Attention Weights
        # Use top layer of hidden state for attention
        attn_weights = self.attention(hidden[-1], encoder_outputs, mask) # [batch, src_len]
        attn_weights = attn_weights.unsqueeze(1) # [batch, 1, src_len]
        
        # Weighted sum of encoder outputs
        weighted = torch.bmm(attn_weights, encoder_outputs) # [batch, 1, hid_dim]
        
        # RNN Input: Embedding + Context Vector
        rnn_input = torch.cat((embedded, weighted), dim=2)
        
        # RNN Step
        output, hidden = self.rnn(rnn_input, hidden)
        
        # Final Prediction
        prediction_input = torch.cat((output, weighted, embedded), dim=2)
        prediction = self.fc_out(prediction_input.squeeze(1))
        
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        # src: [batch, src_len]
        # tgt: [batch, tgt_len]
        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
        vocab_size = self.decoder.output_dim
        
        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(self.device)
        
        # Encoder
        encoder_outputs, hidden = self.encoder(src)
        
        # First input is <sos> token
        input = tgt[:, 0]
        
        # Loop through target sequence
        for t in range(1, tgt_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs)
            outputs[:, t] = output
            
            # Decide Teacher Forcing or Free Running 
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            
            # If teacher forcing, use actual next token. Else use predicted token.
            input = tgt[:, t] if teacher_force else top1
            
        return outputs