import torch
import torch.nn as nn
from models.attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self, d_model, dim_ff):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(dim_ff, d_model)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))

class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff, dropout=0.1):
        super(TransformerEncoderBlock, self).__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, dim_ff)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Multi-head attention with residual & normalization
        attn_output, attn = self.mha(x, x, x, mask)
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)

        # Feed-forward network with residual & normalization
        ffn_output = self.ffn(x)
        x = x + self.dropout2(ffn_output)
        x = self.norm2(x)

        return x, attn

if __name__ == "__main__":
    # Quick test run
    temp_block = TransformerEncoderBlock(d_model=128, num_heads=8, dim_ff=512)
    test_input = torch.rand(2, 10, 128)  # batch, seq_len, d_model
    out, attn = temp_block(test_input)
    print("Output shape:", out.shape)  # [2, 10, 128]
    print("Attention shape:", attn.shape)  # [2, 8, 10, 10]
