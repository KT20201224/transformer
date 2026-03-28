"""
Masking utilities for the Transformer.

Convention throughout this codebase:
    True  = this position SHOULD BE MASKED (ignored, set to -inf before softmax)
    False = this position is valid and may be attended to

Attention logits shape: (batch, heads, q_len, k_len)
All masks broadcast to that shape.
"""

import torch
from torch import Tensor


def make_padding_mask(seq: Tensor, pad_idx: int = 0) -> Tensor:
    """
    Create a mask that marks PAD token positions.

    Args:
        seq: (batch, seq_len) integer token ids
        pad_idx: token index used for padding (default 0)

    Returns:
        (batch, 1, 1, seq_len) bool tensor
        True where the token is PAD (should be masked).
    """
    # seq == pad_idx → True for PAD positions
    # Unsqueeze twice so it broadcasts over (heads, q_len) dimensions.
    return (seq == pad_idx).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)


def make_causal_mask(seq_len: int, device: torch.device = None) -> Tensor:
    """
    Create an upper-triangular causal (autoregressive) mask.
    Position i may only attend to positions j <= i.

    Args:
        seq_len: target sequence length
        device:  tensor device

    Returns:
        (1, 1, seq_len, seq_len) bool tensor
        True where attention should be blocked (j > i).
    """
    # torch.triu with diagonal=1 keeps the strict upper triangle (j > i)
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)


def make_decoder_mask(tgt: Tensor, pad_idx: int = 0) -> Tensor:
    """
    Combine causal mask and padding mask for decoder self-attention.
    A position is masked if it is either a PAD token OR it is in the future.

    Args:
        tgt:     (batch, tgt_len) integer token ids
        pad_idx: padding token index

    Returns:
        (batch, 1, tgt_len, tgt_len) bool tensor
    """
    tgt_len = tgt.size(1)
    device = tgt.device

    causal = make_causal_mask(tgt_len, device=device)              # (1, 1, T, T)
    padding = make_padding_mask(tgt, pad_idx=pad_idx)              # (B, 1, 1, T)

    # OR: mask position if causal OR padding condition holds.
    # Broadcasting: (1,1,T,T) | (B,1,1,T) → (B,1,T,T)
    return causal | padding
