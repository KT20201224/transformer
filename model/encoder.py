"""
Transformer Encoder (Section 3.1).

Stack of N identical EncoderLayer modules. Each layer has:
    1. Multi-Head Self-Attention
    2. Position-wise Feed-Forward Network
Both wrapped with a residual connection and Post-LayerNorm:
    x = LayerNorm(x + Dropout(sublayer(x)))

Note on Post-LN vs Pre-LN:
    The original paper uses Post-LN (normalize AFTER the residual addition).
    Pre-LN (normalize BEFORE) is more stable for deep networks and is common
    in modern implementations, but Post-LN is used here to be faithful to
    the paper.
"""

import copy
from typing import Optional

import torch.nn as nn
from torch import Tensor

from config import TransformerConfig
from model.attention import MultiHeadAttention
from model.feed_forward import PositionWiseFeedForward
from model.embeddings import Embeddings


class EncoderLayer(nn.Module):
    """
    Single encoder layer (one of N=6 in the base model).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout)

        # Two separate LayerNorm instances (one per sub-layer)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x:    (batch, src_len, d_model)
            mask: (batch, 1, 1, src_len) padding mask; True = PAD position

        Returns:
            (batch, src_len, d_model)
        """
        # Sub-layer 1: self-attention + residual + LayerNorm (Post-LN)
        attn_out, _ = self.self_attn(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Sub-layer 2: FFN + residual + LayerNorm (Post-LN)
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))

        return x


class Encoder(nn.Module):
    """
    Full encoder: embedding + N encoder layers.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embeddings = Embeddings(
            vocab_size=config.src_vocab_size,
            d_model=config.d_model,
            max_len=config.max_seq_len,
            dropout=config.dropout,
        )
        self.layers = nn.ModuleList([
            EncoderLayer(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_encoder_layers)
        ])

    def forward(self, src: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            src:  (batch, src_len) token ids
            mask: (batch, 1, 1, src_len) padding mask

        Returns:
            (batch, src_len, d_model)
        """
        x = self.embeddings(src)
        for layer in self.layers:
            x = layer(x, mask)
        return x
