import torch
import torch.nn as nn
from models.patch_embedding import PatchEmbedding
from models.positional_encoding import PositionalEncoding
from models.encoder_block import TransformerEncoderBlock

class TransformerAutoencoder(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=256, num_layers=6, num_heads=8, dim_ff=512, dropout=0.1):
        super(TransformerAutoencoder, self).__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim, max_seq_len=(img_size // patch_size) ** 2)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, dim_ff, dropout) for _ in range(num_layers)
        ])

        # Decoder projects back to patch embeddings
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, patch_size * patch_size * in_chans),
            nn.Unflatten(2, (in_chans, patch_size, patch_size))
        )

        # Final layer to reconstruct full images by folding patches
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x):
        # x shape: (batch_size, in_chans, img_size, img_size)
        x = self.patch_embed(x)  # shape: (batch_size, num_patches, embed_dim)
        x = self.pos_encoding(x)  # add positional encoding

        attn_list = []
        for layer in self.encoder_layers:
            x, attn = layer(x)
            attn_list.append(attn)

        # Decode patches back to images
        decoded_patches = self.decoder(x)  # (batch_size, num_patches, in_chans, patch_size, patch_size)

        # Rearrange decoded patches to images
        batch_size, num_patches, C, ph, pw = decoded_patches.shape
        num_patches_per_row = self.img_size // self.patch_size

        # Rebuild image by folding patches back
        x = decoded_patches.permute(0, 2, 3, 4, 1)  # shape: [batch_size, C, patch_size, patch_size, num_patches]
        x = x.reshape(batch_size, C, ph, pw, num_patches_per_row, num_patches_per_row)
        x = x.permute(0, 1, 4, 2, 5, 3)
        x = x.reshape(batch_size, C, self.img_size, self.img_size)
        return x, attn_list

if __name__ == "__main__":
    model = TransformerAutoencoder()
    dummy_img = torch.rand(2, 1, 128, 128)
    recon_img, attn = model(dummy_img)
    print("Reconstructed image shape:", recon_img.shape)  # Expected: (2,1,128,128)
    print("Attention heads count:", len(attn))           # Expected: number of encoder layers
