"""
Copy task dataset — the model learns to copy its input unchanged.

This is the canonical sanity-check task for sequence-to-sequence models.
If the Transformer is implemented correctly, it should achieve near-zero loss
on this task within ~30-50 epochs (batch_size=32, seq_len=10).

Token conventions:
    PAD = 0
    BOS = 1
    EOS = 2
    Data tokens = 3 .. vocab_size-1
"""

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader

from config import TransformerConfig


class CopyTaskDataset(Dataset):
    """
    Generates random integer sequences; target = source (copy).

    Each example:
        src:     [tok_1, ..., tok_n]                  — source sequence
        tgt_in:  [BOS, tok_1, ..., tok_n]             — decoder input (teacher forcing)
        tgt_out: [tok_1, ..., tok_n, EOS]             — labels (what the decoder should predict)
    """

    PAD = 0
    BOS = 1
    EOS = 2

    def __init__(self, num_examples: int, seq_len: int = 10, vocab_size: int = 11):
        """
        Args:
            num_examples: number of samples in the dataset
            seq_len:      length of each random sequence (excluding BOS/EOS)
            vocab_size:   total vocabulary size including PAD/BOS/EOS
                          data tokens are drawn from [3, vocab_size)
        """
        assert vocab_size > 3, "vocab_size must be > 3 (PAD=0, BOS=1, EOS=2)"
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Pre-generate all sequences at construction time
        # Data tokens: uniform from [3, vocab_size)
        self.data = torch.randint(3, vocab_size, (num_examples, seq_len))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        seq = self.data[idx]  # (seq_len,)

        src = seq.clone()

        # Decoder input: BOS prepended
        tgt_in = torch.cat([torch.tensor([self.BOS]), seq])

        # Labels: EOS appended
        tgt_out = torch.cat([seq, torch.tensor([self.EOS])])

        return src, tgt_in, tgt_out


def make_copy_task_loaders(config: TransformerConfig, num_train: int = 10000, num_val: int = 1000):
    """
    Convenience function: build train and validation DataLoaders for the copy task.
    """
    train_ds = CopyTaskDataset(
        num_examples=num_train,
        seq_len=10,
        vocab_size=config.src_vocab_size,
    )
    val_ds = CopyTaskDataset(
        num_examples=num_val,
        seq_len=10,
        vocab_size=config.src_vocab_size,
    )
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    return train_loader, val_loader
