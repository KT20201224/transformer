"""
Label-smoothing cross-entropy loss (Section 5.4).

Instead of a hard one-hot target distribution, we use:
    P_smooth(y) = (1 - eps) * one_hot(y) + eps / (V - 2)
where V is the vocabulary size and padding is excluded from the smoothed mass.

Implementation uses KLDivLoss with manual smoothing, which is more transparent
than PyTorch's built-in label_smoothing parameter in F.cross_entropy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LabelSmoothingLoss(nn.Module):
    """
    Label-smoothed cross-entropy loss.

    Args:
        vocab_size:   size of the target vocabulary
        padding_idx:  token index for PAD (excluded from loss)
        smoothing:    epsilon for label smoothing (0.1 in the paper)
    """

    def __init__(self, vocab_size: int, padding_idx: int = 0, smoothing: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

        # KLDivLoss expects log-probabilities as input
        self.criterion = nn.KLDivLoss(reduction="sum")

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            logits: (N, vocab_size) raw logits — N = batch_size * seq_len
            target: (N,) integer target token ids

        Returns:
            scalar loss normalized by the number of non-padding tokens
        """
        # Log-probabilities from logits
        log_probs = F.log_softmax(logits, dim=-1)

        # Build smoothed target distribution: shape (N, vocab_size)
        # Start with uniform smoothing mass spread over all non-PAD tokens
        smooth_val = self.smoothing / (self.vocab_size - 2)  # -2: exclude true class and PAD
        true_dist = torch.full_like(log_probs, smooth_val)

        # Set the PAD column to 0 (PAD never receives probability mass)
        true_dist[:, self.padding_idx] = 0.0

        # Place (1 - eps) confidence on the correct token
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        # Zero out the entire row for positions where the target IS a PAD token
        # (we do not want to train on pad positions at all)
        pad_positions = (target == self.padding_idx)
        true_dist[pad_positions] = 0.0

        # KLDivLoss(reduction='sum') sums over all positions and vocabulary
        loss = self.criterion(log_probs, true_dist)

        # Normalize by the number of real (non-pad) target tokens
        num_tokens = (~pad_positions).sum().float()
        return loss / num_tokens.clamp(min=1.0)
