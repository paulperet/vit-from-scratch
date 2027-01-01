import math
import torch
import torch.nn as nn

from models.modules.transformer import TransformerBlock

class ViT(nn.Module):
    def __init__(self, patch_size, d_model, n_heads, n_layers, mlp_size, n_classes):
        super().__init__()

        # Embedding dim: original single image patch flatten size -> embedding size we want
        self.linear_projection = nn.Linear(patch_size, d_model)

        # Learnable positional embeddings (fixed number of tokens for 256x256 images)
        self.positional_embeddings = nn.Parameter(data=torch.nn.init.kaiming_uniform_(torch.empty(256, d_model), a=math.sqrt(5)))
        # Class embedding
        self.class_embedding = nn.Parameter(data=torch.randn(d_model) * 0.01)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, mlp_size) for layer in range(n_layers)
        )

        # Prediction Head
        self.prediction_head = nn.Linear(d_model, n_classes)

    def forward(self, inputs):
        # Linear projection from patch to desired embedding dim
        x = self.linear_projection(inputs)

        # Adding learnable positional embeddings
        x += self.positional_embeddings.unsqueeze(0)

        # Prepend the class embedding to the sequence of patches
        y = torch.cat((self.class_embedding.repeat(x.shape[0], 1, 1), x), dim=1)

        # print(torch.equal(y[0,0], self.class_embedding), torch.equal(y[0,1:], x[0,0:]))

        for layer in range(len(self.transformer_blocks)):
            y = self.transformer_blocks[layer](y)
        return self.prediction_head(y[:, 0])

    @classmethod
    def base(cls):
        return cls(patch_size=768, d_model=768, n_heads=12, n_layers=12, mlp_size=3072, n_classes=1000)

    @classmethod
    def large(cls):
        return cls(patch_size=768, d_model=1024, n_heads=16, n_layers=24, mlp_size=4096, n_classes=1000)
    
    @classmethod
    def huge(cls):
        return cls(patch_size=768, d_model=1280, n_heads=16, n_layers=32, mlp_size=5120, n_classes=1000)

if __name__ == "__main__":

    # Image conversion: H x W x C -> N x (P^2 x C)
    # Reshape 256x256x3 to 256 x (16^2 x 3) where 256 is the seq length and 768 the embedding dim
    # Add batch dim 1: 1 x 256 x 768
    inputs = torch.randn(4, 256, 768)

    # ViT Base
    vit_base = ViT.base()

    print(f"ViT Base: {sum(p.numel() for p in vit_base.parameters() if p.requires_grad) / 1000000}M")
    print(vit_base(inputs).shape)

    # ViT Large
    vit_large = ViT.large()

    print(f"ViT Large: {sum(p.numel() for p in vit_large.parameters() if p.requires_grad) / 1000000}M")
    print(vit_large(inputs).shape)

    # ViT Base
    vit_huge = ViT.huge()

    print(f"ViT Huge: {sum(p.numel() for p in vit_huge.parameters() if p.requires_grad) / 1000000}M")
    print(vit_huge(inputs).shape)