import math
import torch
import torch.nn as nn

# Vanilla / Single Head (Bidirectional) Attention
class Attention(nn.Module):
    def __init__(self, d_model, d_q, d_k, d_v):
        super().__init__()

        self.d_model = d_model # Embedding size (single token)
        self.d_q = d_q
        self.d_k = d_k
        self.d_v = d_v

        self.w_queries = nn.Linear(self.d_model, self.d_model)
        self.w_keys = nn.Linear(self.d_model, self.d_model)
        self.w_values = nn.Linear(self.d_model, self.d_model)

    def forward(self, inputs):
        queries = self.w_queries(inputs)
        keys = self.w_keys(inputs)
        values = self.w_values(inputs)

        return nn.functional.softmax((queries @ keys.transpose(1, -1)) / math.sqrt(self.d_k), dim=-1) @ values


if __name__ == "__main__":

    attention = Attention(768, 1, 1, 1)

    # Image conversion: H x W x C -> N x (P^2 x C)
    # Reshape 256x256x3 to 256 x (16^2 x 3) where 256 is the seq length and 768 the embedding dim
    # Add batch dim 1: 1 x 256 x 768
    inputs = torch.randn(1, 256, 768)

    print(attention(inputs).shape)