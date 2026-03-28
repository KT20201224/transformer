"""
Scaled Dot-Product Attention and Multi-Head Attention (Section 3.2).

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
        where head_i = Attention(Q W^Q_i, K W^K_i, V W^V_i)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def scaled_dot_product_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Optional[Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[Tensor, Tensor]:
    """
    Compute scaled dot-product attention.

    This is a pure function (no learned parameters). The MultiHeadAttention
    class owns the projection matrices.

    Args:
        Q:       (batch, heads, q_len, d_k)
        K:       (batch, heads, k_len, d_k)
        V:       (batch, heads, k_len, d_v)
        mask:    broadcastable bool tensor; True = mask this position (set to -inf)
        dropout: optional dropout applied to attention weights

    Returns:
        output:       (batch, heads, q_len, d_v)
        attn_weights: (batch, heads, q_len, k_len)  — useful for visualization
    """
    d_k = Q.size(-1)

    # Step 1: scaled dot-product scores
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # scores: (batch, heads, q_len, k_len)

    # Step 2: apply mask (True positions become -inf → softmax gives 0)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    # Step 3: softmax over key dimension
    attn_weights = F.softmax(scores, dim=-1)

    # Step 4: optional dropout on attention weights (Section 5.4)
    if dropout is not None:
        attn_weights = dropout(attn_weights)

    # Step 5: weighted sum of values
    output = torch.matmul(attn_weights, V)

    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention (Section 3.2.2).

    Projects Q, K, V with separate linear layers, splits into h heads,
    applies scaled dot-product attention in parallel, then concatenates
    and projects back to d_model.

    The same class is used for all three attention roles:
        1. Encoder self-attention      (query = key = value = encoder input)
        2. Decoder masked self-attention (query = key = value = decoder input, + causal mask)
        3. Decoder cross-attention     (query = decoder, key = value = encoder output)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Four projection matrices: W^Q, W^K, W^V  (each d_model → d_model)
        # and W^O (d_model → d_model).
        # Using d_model × d_model matrices is equivalent to h stacked
        # (d_model × d_k) projections and is more efficient.
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        """(batch, seq, d_model) → (batch, heads, seq, d_k)"""
        batch, seq_len, _ = x.size()
        x = x.view(batch, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, heads, seq, d_k)

    def _merge_heads(self, x: Tensor) -> Tensor:
        """(batch, heads, seq, d_k) → (batch, seq, d_model)"""
        batch, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()  # (batch, seq, heads, d_k)
        return x.view(batch, seq_len, self.d_model)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            query: (batch, q_len, d_model)
            key:   (batch, k_len, d_model)
            value: (batch, k_len, d_model)
            mask:  broadcastable bool mask (True = masked)

        Returns:
            output:       (batch, q_len, d_model)
            attn_weights: (batch, heads, q_len, k_len)
        """
        # Project and split into heads
        Q = self._split_heads(self.W_q(query))  # (B, H, q_len, d_k)
        K = self._split_heads(self.W_k(key))    # (B, H, k_len, d_k)
        V = self._split_heads(self.W_v(value))  # (B, H, k_len, d_k)

        # Scaled dot-product attention (in parallel across all heads)
        attn_output, attn_weights = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )
        # attn_output: (B, H, q_len, d_k)

        # Merge heads and apply output projection
        output = self.W_o(self._merge_heads(attn_output))  # (B, q_len, d_model)

        return output, attn_weights
