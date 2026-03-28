"""
Evaluation utilities:
    - BLEU score computation
    - Attention weight visualization
    - LR schedule visualization
    - Shape / mask sanity tests
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import math
import torch
import torch.nn.functional as F
from torch import Tensor
from typing import List, Optional


# ---------------------------------------------------------------------------
# Attention visualization
# ---------------------------------------------------------------------------

def get_attention_weights(model, src: Tensor, tgt: Tensor):
    """
    Run a forward pass and collect attention weights from all layers.

    Returns a dict:
        {
          "encoder_self": list of (B, H, src_len, src_len) tensors [layer 0..N-1],
          "decoder_self": list of (B, H, tgt_len, tgt_len) tensors,
          "decoder_cross": list of (B, H, tgt_len, src_len) tensors,
        }

    To enable this, we monkey-patch the forward hooks temporarily.
    """
    from utils.masking import make_padding_mask, make_decoder_mask

    enc_self_weights = []
    dec_self_weights = []
    dec_cross_weights = []

    hooks = []

    for layer in model.encoder.layers:
        def _enc_hook(module, inp, out, store=enc_self_weights):
            # MultiHeadAttention returns (output, attn_weights)
            # But EncoderLayer calls self_attn and discards the weights.
            # We capture via a forward hook on the attention module itself.
            pass
        # Instead, patch to return weights directly
        original_forward = layer.self_attn.forward
        def _patched_enc_attn(q, k, v, mask=None, _orig=original_forward, _store=enc_self_weights):
            out, w = _orig(q, k, v, mask=mask)
            _store.append(w.detach().cpu())
            return out, w
        layer.self_attn.forward = _patched_enc_attn

    for layer in model.decoder.layers:
        orig_self = layer.self_attn.forward
        def _patched_dec_self(q, k, v, mask=None, _orig=orig_self, _store=dec_self_weights):
            out, w = _orig(q, k, v, mask=mask)
            _store.append(w.detach().cpu())
            return out, w
        layer.self_attn.forward = _patched_dec_self

        orig_cross = layer.cross_attn.forward
        def _patched_dec_cross(q, k, v, mask=None, _orig=orig_cross, _store=dec_cross_weights):
            out, w = _orig(q, k, v, mask=mask)
            _store.append(w.detach().cpu())
            return out, w
        layer.cross_attn.forward = _patched_dec_cross

    model.eval()
    with torch.no_grad():
        model(src, tgt)

    # Restore original forwards
    for layer in model.encoder.layers:
        del layer.self_attn.forward
    for layer in model.decoder.layers:
        del layer.self_attn.forward
        del layer.cross_attn.forward

    return {
        "encoder_self": enc_self_weights,
        "decoder_self": dec_self_weights,
        "decoder_cross": dec_cross_weights,
    }


def visualize_attention(
    attn_weights: Tensor,
    src_tokens: List[str],
    tgt_tokens: List[str],
    title: str = "Attention",
):
    """
    Plot a single attention head as a heatmap.

    Args:
        attn_weights: (tgt_len, src_len) tensor
        src_tokens:   labels for columns (keys)
        tgt_tokens:   labels for rows (queries)
        title:        plot title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(max(6, len(src_tokens)), max(5, len(tgt_tokens))))
    im = ax.imshow(attn_weights.numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right")
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens)

    ax.set_xlabel("Keys (source)")
    ax.set_ylabel("Queries (target)")
    ax.set_title(title)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# LR schedule visualization
# ---------------------------------------------------------------------------

def plot_lr_schedule(d_model: int = 512, warmup_steps: int = 4000, total_steps: int = 100000):
    """Plot the Noam LR schedule to verify it matches the paper's Figure 4."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed.")
        return

    steps = list(range(1, total_steps + 1))
    lrs = [
        (d_model ** -0.5) * min(s ** -0.5, s * warmup_steps ** -1.5)
        for s in steps
    ]

    plt.figure(figsize=(10, 4))
    plt.plot(steps, lrs)
    plt.axvline(x=warmup_steps, color="red", linestyle="--", label=f"warmup={warmup_steps}")
    plt.xlabel("Training step")
    plt.ylabel("Learning rate")
    plt.title(f"Noam LR Schedule (d_model={d_model}, warmup={warmup_steps})")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# BLEU score
# ---------------------------------------------------------------------------

def compute_bleu(hypotheses: List[List[int]], references: List[List[int]]) -> float:
    """
    Compute corpus BLEU score.

    Args:
        hypotheses: list of generated token id sequences
        references: list of reference token id sequences

    Returns:
        BLEU score in [0, 1]
    """
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    except ImportError:
        print("nltk not installed. Run: pip install nltk")
        return 0.0

    refs = [[ref] for ref in references]  # nltk expects list of list of references
    smoother = SmoothingFunction().method1
    return corpus_bleu(refs, hypotheses, smoothing_function=smoother)


# ---------------------------------------------------------------------------
# Sanity tests
# ---------------------------------------------------------------------------

def run_shape_tests(config=None):
    """
    Verify tensor shapes at every stage of the forward pass.
    Run this after any structural change to catch bugs early.
    """
    from config import TransformerConfig
    from model.transformer import Transformer
    from utils.masking import make_padding_mask, make_causal_mask, make_decoder_mask

    if config is None:
        config = TransformerConfig(
            d_model=64, num_heads=4, num_encoder_layers=2, num_decoder_layers=2,
            d_ff=128, src_vocab_size=11, tgt_vocab_size=11
        )

    model = Transformer(config)
    model.eval()

    B, S, T = 2, 6, 5  # batch, src_len, tgt_len

    src = torch.randint(1, config.src_vocab_size, (B, S))
    tgt = torch.randint(1, config.tgt_vocab_size, (B, T))

    # Masking shapes
    src_mask = make_padding_mask(src)
    assert src_mask.shape == (B, 1, 1, S), f"src_mask shape: {src_mask.shape}"

    causal = make_causal_mask(T)
    assert causal.shape == (1, 1, T, T), f"causal_mask shape: {causal.shape}"

    tgt_mask = make_decoder_mask(tgt)
    assert tgt_mask.shape == (B, 1, T, T), f"tgt_mask shape: {tgt_mask.shape}"

    # Causal mask correctness: position 0 can only see position 0
    assert causal[0, 0, 0, 0] == False   # pos 0 → pos 0: allowed
    assert causal[0, 0, 0, 1] == True    # pos 0 → pos 1: blocked (future)
    assert causal[0, 0, T-1, 0] == False # last pos → pos 0: allowed

    # Forward pass shapes
    with torch.no_grad():
        enc_out = model.encode(src)
        assert enc_out.shape == (B, S, config.d_model), f"encoder output: {enc_out.shape}"

        dec_out = model.decode(tgt, enc_out)
        assert dec_out.shape == (B, T, config.d_model), f"decoder output: {dec_out.shape}"

        logits = model(src, tgt)
        assert logits.shape == (B, T, config.tgt_vocab_size), f"logits: {logits.shape}"

    # Parameter count check
    # The paper's "65M" figure is for vocab_size=37000 (WMT BPE) with encoder &
    # decoder embeddings shared (3-way tie). With vocab_size=11 (default/copy task),
    # architecture-only params are ~44M; with vocab=37000 + shared embeddings ~65M.
    base_model = Transformer(config)
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"Model parameters (vocab={config.src_vocab_size}): {n_params:,}")

    # With WMT vocab size (37000) and shared embeddings, expect ~65M
    wmt_config = TransformerConfig(src_vocab_size=37000, tgt_vocab_size=37000)
    wmt_model = Transformer(wmt_config)
    n_wmt = sum(p.numel() for p in wmt_model.parameters())
    # Note: paper gets 65M by sharing encoder emb = decoder emb = output proj (3-way).
    # Our impl only ties decoder emb ↔ output proj (2-way). To reach 65M, set
    # encoder_embedding = decoder_embedding in Transformer.__init__.
    print(f"Model parameters (vocab=37000): {n_wmt:,}  (paper: 65M with 3-way emb sharing)")

    print("All shape tests passed!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", choices=["shapes", "lr"], default="shapes")
    args = parser.parse_args()

    if args.test == "shapes":
        run_shape_tests()
    elif args.test == "lr":
        plot_lr_schedule()
