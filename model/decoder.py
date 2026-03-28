"""
Transformer Decoder (Section 3.1).

Stack of N identical DecoderLayer modules. Each layer has:
    1. Masked Multi-Head Self-Attention   (causal + padding mask)
    2. Multi-Head Cross-Attention         (query=decoder, key=value=encoder output)
    3. Position-wise Feed-Forward Network
All wrapped with residual + Post-LayerNorm.
"""

from typing import Optional

import torch.nn as nn
from torch import Tensor

from config import TransformerConfig
from model.attention import MultiHeadAttention
from model.feed_forward import PositionWiseFeedForward
from model.embeddings import Embeddings


class DecoderLayer(nn.Module):
    """
    Single decoder layer (one of N=6 in the base model).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        # Sub-layer 1: masked self-attention
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # Sub-layer 2: cross-attention (encoder-decoder attention)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # Sub-layer 3: position-wise FFN
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: Tensor,
        encoder_output: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x:              (batch, tgt_len, d_model)
            encoder_output: (batch, src_len, d_model)
            src_mask:       (batch, 1, 1, src_len)       — encoder padding mask for cross-attention
            tgt_mask:       (batch, 1, tgt_len, tgt_len) — causal + padding mask for self-attention

        Returns:
            (batch, tgt_len, d_model)
        """
        # Sub-layer 1: masked self-attention
        self_attn_out, _ = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_out))

        # Sub-layer 2: cross-attention
        # IMPORTANT: query comes from decoder, key & value come from encoder output.
        cross_attn_out, _ = self.cross_attn(x, encoder_output, encoder_output, mask=src_mask)
        x = self.norm2(x + self.dropout(cross_attn_out))

        # Sub-layer 3: FFN
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))

        return x


class Decoder(nn.Module):
    """
    Full decoder: embedding + N decoder layers.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embeddings = Embeddings(
            vocab_size=config.tgt_vocab_size,
            d_model=config.d_model,
            max_len=config.max_seq_len,
            dropout=config.dropout,
        )
        self.layers = nn.ModuleList([
            DecoderLayer(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_decoder_layers)
        ])

    def forward(
        self,
        tgt: Tensor,
        encoder_output: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            tgt:            (batch, tgt_len) token ids
            encoder_output: (batch, src_len, d_model)
            src_mask:       (batch, 1, 1, src_len)
            tgt_mask:       (batch, 1, tgt_len, tgt_len)

        Returns:
            (batch, tgt_len, d_model)
        """
        x = self.embeddings(tgt)
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)
        return x
