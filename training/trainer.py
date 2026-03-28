"""
Training loop with checkpointing and optional validation.
"""

import os
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import TransformerConfig
from training.loss import LabelSmoothingLoss
from training.optimizer import make_noam_scheduler


class Trainer:
    """
    Handles the training loop for the Transformer.

    Key training details from the paper (Section 5):
        - Adam optimizer with beta1=0.9, beta2=0.98, eps=1e-9
        - Noam LR schedule with warmup_steps=4000
        - Gradient clipping at max_norm=1.0 (for stability)
        - Label smoothing eps=0.1

    The scheduler is stepped per training batch (not per epoch).
    """

    def __init__(
        self,
        model: nn.Module,
        config: TransformerConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.criterion = LabelSmoothingLoss(
            vocab_size=config.tgt_vocab_size,
            padding_idx=config.pad_idx,
            smoothing=config.label_smoothing,
        )

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=1.0,  # actual LR is set entirely by the scheduler
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_eps,
        )

        self.scheduler = make_noam_scheduler(
            self.optimizer,
            d_model=config.d_model,
            warmup_steps=config.warmup_steps,
        )

        self.global_step = 0

    def _move_batch(self, batch):
        return tuple(t.to(self.device) for t in batch)

    def train_epoch(self) -> float:
        """Run one epoch and return the average training loss."""
        self.model.train()
        total_loss = 0.0
        total_tokens = 0

        for batch in tqdm(self.train_loader, desc="  train", leave=False):
            src, tgt_in, tgt_out = self._move_batch(batch)
            # src:     (B, src_len)
            # tgt_in:  (B, tgt_len)  — [BOS, tok1, ..., tokN]   (decoder input)
            # tgt_out: (B, tgt_len)  — [tok1, ..., tokN, EOS]   (labels)

            logits = self.model(src, tgt_in)
            # logits: (B, tgt_len, vocab_size)

            # Flatten for loss computation
            B, T, V = logits.shape
            loss = self.criterion(
                logits.view(B * T, V),
                tgt_out.reshape(B * T),
            )

            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping — essential for transformer training stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1

            n_tokens = (tgt_out != self.config.pad_idx).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

        return total_loss / max(total_tokens, 1)

    @torch.no_grad()
    def validate(self) -> float:
        """Run validation and return the average loss."""
        if self.val_loader is None:
            return float("nan")

        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        for batch in tqdm(self.val_loader, desc="  valid", leave=False):
            src, tgt_in, tgt_out = self._move_batch(batch)
            logits = self.model(src, tgt_in)
            B, T, V = logits.shape
            loss = self.criterion(
                logits.view(B * T, V),
                tgt_out.reshape(B * T),
            )
            n_tokens = (tgt_out != self.config.pad_idx).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

        return total_loss / max(total_tokens, 1)

    def train(self, num_epochs: int, checkpoint_dir: Optional[str] = None):
        """
        Full training loop.

        Args:
            num_epochs:      number of epochs to train
            checkpoint_dir:  directory to save checkpoints (None = no saving)
        """
        print(f"Training on {self.device} for {num_epochs} epochs")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch()
            val_loss = self.validate()
            elapsed = time.time() - t0
            lr = self.scheduler.get_last_lr()[0]

            print(
                f"Epoch {epoch:3d}/{num_epochs}  "
                f"train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  "
                f"lr={lr:.6f}  "
                f"step={self.global_step}  "
                f"time={elapsed:.1f}s"
            )

            if checkpoint_dir is not None:
                self.save_checkpoint(os.path.join(checkpoint_dir, f"ckpt_epoch{epoch:03d}.pt"))

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "global_step": self.global_step,
                "config": self.config,
            },
            path,
        )

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.global_step = ckpt["global_step"]
        print(f"Loaded checkpoint from {path} (step {self.global_step})")
