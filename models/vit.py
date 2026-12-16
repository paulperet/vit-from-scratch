import math
import torch
import torch.nn as nn

from models.modules.transformer import TransformerBlock

class ViT(nn.Module):
    def __init__(self, patch_size, d_model, n_heads, n_layers, mlp_size):
        super().__init__()

        # Embedding dim: original single image patch flatten size -> embedding size we want
        self.linear_projection = nn.Linear(patch_size, d_model)

        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, mlp_size) for layer in range(n_layers)
        )

    def forward(self, inputs):
        x = self.linear_projection(inputs)
        for layer in range(len(self.transformer_blocks)):
            x = self.transformer_blocks[layer](x)
        return x

if __name__ == "__main__":

    vit = ViT(patch_size=768, d_model=768, n_heads=12, n_layers=12, mlp_size=3072)

    # Image conversion: H x W x C -> N x (P^2 x C)
    # Reshape 256x256x3 to 256 x (16^2 x 3) where 256 is the seq length and 768 the embedding dim
    # Add batch dim 1: 1 x 256 x 768
    inputs = torch.randn(1, 256, 768)

    print(f"ViT: {sum(p.numel() for p in vit.parameters() if p.requires_grad) / 1000000}M")
    print(vit(inputs).shape)