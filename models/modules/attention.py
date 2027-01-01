import math
import torch
import torch.nn as nn

# Vanilla / Single Head (Bidirectional) Attention
class Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.d_model = d_model # Embedding size (single token)
        self.d_q = d_model
        self.d_k = d_model
        self.d_v = d_model

        self.w_queries = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_keys = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_values = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, inputs):
        queries = self.w_queries(inputs)
        keys = self.w_keys(inputs)
        values = self.w_values(inputs)

        return nn.functional.softmax((queries @ keys.transpose(-2, -1)) / math.sqrt(self.d_k), dim=-1) @ values

# Multi-Head Head (Bidirectional) Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()

        self.d_model = d_model # Embedding size (single token)
        self.d_q = int(d_model / n_heads)
        self.d_k = int(d_model / n_heads)
        self.d_v = int(d_model / n_heads)
        self.n_heads = n_heads

        self.w_queries = nn.Parameter(torch.empty(n_heads, d_model, self.d_q))
        self.w_queries_bias = nn.Parameter(torch.empty(n_heads, self.d_q))
        self._init_weights(self.w_queries, self.w_queries_bias)

        self.w_keys = nn.Parameter(torch.empty(n_heads, d_model, self.d_k))
        self.w_keys_bias = nn.Parameter(torch.empty(n_heads, self.d_k))
        self._init_weights(self.w_keys, self.w_keys_bias)

        self.w_values = nn.Parameter(torch.empty(n_heads, d_model, self.d_v))
        self.w_values_bias = nn.Parameter(torch.empty(n_heads, self.d_v))
        self._init_weights(self.w_values, self.w_values_bias)

        self.w_o = nn.Linear(n_heads*self.d_k, d_model)

    def _init_weights(self, weights, biases):
        torch.nn.init.kaiming_uniform_(weights, a=math.sqrt(5))
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(weights)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        torch.nn.init.uniform_(biases, -bound, bound)

    def forward(self, inputs):

        batch_size = inputs.shape[0]
        sequence_length = inputs.shape[1]

        # (B, T, d_model) -> (B, 1, T, d_model)
        inputs = inputs.unsqueeze(1)

        # (B, 1 (n_heads dim broadcast), T, d_model) x (1 (batch dim broadcast), n_heads, d_model, d_q) - > (B, n_heads, T, d_q)
        queries = torch.matmul(inputs, self.w_queries.unsqueeze(0)) + self.w_queries_bias.unsqueeze(0).unsqueeze(2)
        keys = torch.matmul(inputs, self.w_keys.unsqueeze(0)) + self.w_keys_bias.unsqueeze(0).unsqueeze(2)
        values = torch.matmul(inputs, self.w_values.unsqueeze(0)) + self.w_values_bias.unsqueeze(0).unsqueeze(2)

        attention = nn.functional.softmax((queries @ keys.transpose(-2, -1)) / math.sqrt(self.d_k), dim=-1) @ values

        # (B, n_heads, T, d_q) - concat -> (B, T, d_model)
        concat = torch.func.rearrange(attention, "b n_heads t d_q -> b t (n_heads d_q)")
        return self.w_o(concat)

if __name__ == "__main__":

    attention = Attention(768)

    # Image conversion: H x W x C -> N x (P^2 x C)
    # Reshape 256x256x3 to 256 x (16^2 x 3) where 256 is the seq length and 768 the embedding dim
    # Add batch dim 1: 1 x 256 x 768
    inputs = torch.randn(32, 256, 768)

    print(f"Attention: {sum(p.numel() for p in attention.parameters() if p.requires_grad) / 1000000}M")
    print(attention(inputs).shape)

    multi_head_attention = MultiHeadAttention(768, 8)

    print(f"Multi-Head Attention: {sum(p.numel() for p in multi_head_attention.parameters() if p.requires_grad) / 1000000}M")
    print(multi_head_attention(inputs).shape)