"""
Token Embedding + Sinusoidal Positional Encoding (Section 3.4 & 3.5).
"""

import math
import torch
import torch.nn as nn
from torch import Tensor


class TokenEmbedding(nn.Module):
    """
    Learned token embedding.

    Per Section 3.4 of the paper, the embedding weights are multiplied by
    sqrt(d_model) so that the token embedding magnitudes are comparable to
    the sinusoidal positional encodings.
    """

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len)  →  (batch, seq_len, d_model)
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding (Section 3.5).

        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Pre-computed at construction time and stored as a buffer (not a parameter):
    it moves to the correct device with .to(device) but is never updated by
    the optimizer.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build table of shape (1, max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # Numerically stable version: exp(2i * (-log(10000) / d_model))
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)  # even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, d_model)
        # self.pe[:, :seq_len] broadcasts over batch dimension
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class Embeddings(nn.Module):
    """
    Combines TokenEmbedding and PositionalEncoding into a single module.
    Both the encoder and decoder use their own Embeddings instance.
    """

    def __init__(self, vocab_size: int, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len)  →  (batch, seq_len, d_model)
        return self.positional_encoding(self.token_embedding(x))
