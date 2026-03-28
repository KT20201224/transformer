"""
Position-wise Feed-Forward Network (Section 3.3).

    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

Applied identically and independently to each position.
"""

import torch.nn as nn
from torch import Tensor


class PositionWiseFeedForward(nn.Module):
    """
    Two-layer feed-forward network with ReLU activation.

    The paper uses ReLU (not GELU). Inner dimension d_ff = 2048 in the base model.
    Dropout is applied after the ReLU (Section 5.4).
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, d_model)  →  (batch, seq_len, d_model)
        return self.linear2(self.dropout(self.relu(self.linear1(x))))
