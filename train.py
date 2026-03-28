"""
Training entry point.

Usage:
    # Copy task (fast sanity check, ~30-50 epochs to converge)
    python train.py --task copy --epochs 50 --device cpu

    # With GPU
    python train.py --task copy --epochs 50 --device cuda
"""

import argparse
import sys
import os

# Allow imports from the project root
sys.path.insert(0, os.path.dirname(__file__))

import torch

from config import TransformerConfig
from model.transformer import Transformer
from training.trainer import Trainer
from data.copy_task import make_copy_task_loaders


def train_copy_task(epochs: int = 50, device: str = "cpu", checkpoint_dir: str = None):
    """
    Train on the copy task and verify that the model learns to copy sequences.

    Expected outcome:
        - Loss drops from ~2.3 (random) to < 0.1 within 30-50 epochs
        - model.generate(src) reproduces src exactly
    """
    config = TransformerConfig(
        # Use a smaller model for the copy task to train quickly on CPU
        d_model=128,
        num_heads=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=512,
        dropout=0.1,
        src_vocab_size=11,  # tokens 0-10
        tgt_vocab_size=11,
        batch_size=64,
        warmup_steps=400,
    )

    print("=== Copy Task ===")
    print(f"Config: d_model={config.d_model}, layers={config.num_encoder_layers}, "
          f"heads={config.num_heads}, vocab={config.src_vocab_size}")

    train_loader, val_loader = make_copy_task_loaders(config, num_train=10000, num_val=1000)

    model = Transformer(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )
    trainer.train(num_epochs=epochs, checkpoint_dir=checkpoint_dir)

    # Quick inference test
    print("\n=== Inference Check ===")
    model.eval()
    from data.copy_task import CopyTaskDataset
    test_ds = CopyTaskDataset(num_examples=5, seq_len=10, vocab_size=config.src_vocab_size)
    src_batch = test_ds.data[:5].to(device)

    generated = model.generate(src_batch, max_len=15)
    for i in range(len(src_batch)):
        src = src_batch[i].tolist()
        gen = generated[i].tolist()
        # Strip EOS/PAD
        gen = [t for t in gen if t not in (config.eos_idx, config.pad_idx)]
        match = "✓" if src == gen else "✗"
        print(f"  {match}  src={src}  gen={gen}")

    return model, config


def train_base_model(epochs: int = 100, device: str = "cpu", checkpoint_dir: str = None):
    """
    Train the full base model from the paper (d_model=512, 6 layers).
    Requires significant compute — use GPU and a real dataset for best results.
    """
    config = TransformerConfig()  # paper defaults: d_model=512, 6 layers, etc.

    print("=== Base Model (Paper Defaults) ===")
    print(f"Config: d_model={config.d_model}, layers={config.num_encoder_layers}, "
          f"heads={config.num_heads}, d_ff={config.d_ff}")
    n_params = sum(p.numel() for p in Transformer(config).parameters())
    print(f"Parameters: {n_params:,}  (paper base model ≈ 65M)")

    train_loader, val_loader = make_copy_task_loaders(config, num_train=50000, num_val=2000)

    model = Transformer(config)
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )
    trainer.train(num_epochs=epochs, checkpoint_dir=checkpoint_dir)
    return model, config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Transformer")
    parser.add_argument(
        "--task",
        choices=["copy", "base"],
        default="copy",
        help="copy = small model, fast convergence; base = paper defaults (needs GPU)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint_dir", default=None)
    args = parser.parse_args()

    if args.task == "copy":
        train_copy_task(epochs=args.epochs, device=args.device, checkpoint_dir=args.checkpoint_dir)
    else:
        train_base_model(epochs=args.epochs, device=args.device, checkpoint_dir=args.checkpoint_dir)
