import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=256):
        super(PatchEmbedding, self).__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size."

        self.num_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size

        # Conv layer projects each patch to embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x shape: (batch_size, in_chans, height, width)
        x = self.proj(x)  # (batch_size, embed_dim, num_patches_sqrt, num_patches_sqrt)

        x = x.flatten(2)  # flatten height/width dims → (batch_size, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (batch_size, num_patches, embed_dim)
        return x

if __name__ == "__main__":
    # Test the patch embedding
    patch_embed = PatchEmbedding(img_size=128, patch_size=16, in_chans=1, embed_dim=256)
    dummy_img = torch.randn(2, 1, 128, 128)  # batch, channels, height, width
    patches = patch_embed(dummy_img)
    print("Patch embeddings shape:", patches.shape)  # Expected: [2, 64, 256]
