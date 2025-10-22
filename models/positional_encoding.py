import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 1000):
        super(PositionalEncoding, self).__init__()
        # Create a matrix of shape (max_seq_len, d_model) filled with zeros
        pe = torch.zeros(max_seq_len, d_model)
        # Each row of 'position' is a position index (0, 1, ..., max_seq_len-1)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        # Compute different frequencies for sine and cosine
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-(math.log(10000.0) / d_model)))
        # Apply sine to even indices in the embedding dimension, cosine to odd
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Add a batch dimension for easy addition to input
        pe = pe.unsqueeze(0)  # shape: (1, max_seq_len, d_model)
        # Register as buffer so it follows model/device, but isn't a parameter
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        # Add positional encoding to input and return
        x = x + self.pe[:, :x.size(1)]
        return x

# Test block (optional: run this to check correctness)
if __name__ == "__main__":
    d_model = 8   # Example, embedding size
    seq_len = 10  # Example, sequence (patch/tokens) length
    pe = PositionalEncoding(d_model, seq_len)
    dummy_input = torch.zeros(1, seq_len, d_model)
    out = pe(dummy_input)
    print(out.shape)  # Should print: torch.Size([1, 10, 8])
