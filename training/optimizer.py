"""
Noam learning rate schedule (Section 5.3).

    lrate = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

This linearly increases the learning rate for the first `warmup_steps` steps,
then decreases it proportionally to the inverse square root of the step number.
"""

import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR


def make_noam_scheduler(optimizer: optim.Optimizer, d_model: int, warmup_steps: int = 4000) -> LambdaLR:
    """
    Create a LambdaLR scheduler implementing the Noam schedule.

    NOTE: The step counter starts at 1 (not 0) to avoid division by zero on
    the very first call.

    Args:
        optimizer:     the Adam optimizer
        d_model:       model dimension (used to scale the overall LR magnitude)
        warmup_steps:  number of warm-up steps (4000 in the paper)

    Returns:
        LambdaLR scheduler — call scheduler.step() after each training step
        (NOT after each epoch).
    """
    def _noam_lambda(step: int) -> float:
        # step is 0-indexed from LambdaLR; shift to 1-indexed
        step = step + 1
        return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)

    return LambdaLR(optimizer, lr_lambda=_noam_lambda)
