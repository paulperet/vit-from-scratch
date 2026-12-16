import math
import torch
import torch.nn as nn

from attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self, d_model, d_k, d_q, d_v, n_heads):
        super().__init__()

        # Apply normalization along the embedding dim
        self.layer_norm = nn.LayerNorm(normalized_shape=(d_model))
        self.attention = MultiHeadAttention(d_model, d_k, d_q, d_v, n_heads)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

    def forward(self, inputs):

        x = self.layer_norm(inputs)
        x = self.attention(x)

        # Residual connection
        x += inputs

        y = self.layer_norm(x)
        y = self.mlp(y)

        # Residual connection 2

        y += x

        return y

if __name__ == "__main__":

    transformer = TransformerBlock(768, 96, 96, 96, 8)

    # Image conversion: H x W x C -> N x (P^2 x C)
    # Reshape 256x256x3 to 256 x (16^2 x 3) where 256 is the seq length and 768 the embedding dim
    # Add batch dim 1: 1 x 256 x 768
    inputs = torch.randn(1, 256, 768)

    print(f"Attention: {sum(p.numel() for p in transformer.parameters() if p.requires_grad) / 1000000}M")
    print(transformer(inputs).shape)