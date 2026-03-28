from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """
    Hyperparameters for the Transformer model.
    Defaults match the "base model" from Table 3 of the paper.
    """
    # Architecture (Section 3, Table 3 base model)
    d_model: int = 512
    num_heads: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 5000

    # Derived: d_k = d_v = d_model / num_heads = 64
    # (not stored separately; computed on-the-fly as d_model // num_heads)

    # Vocabulary
    src_vocab_size: int = 11   # override for real tasks (e.g. WMT: ~37000)
    tgt_vocab_size: int = 11
    pad_idx: int = 0
    bos_idx: int = 1
    eos_idx: int = 2

    # Training (Section 5.3)
    label_smoothing: float = 0.1
    warmup_steps: int = 4000
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-9

    # Data / training loop
    batch_size: int = 32
    max_epochs: int = 100

    def __post_init__(self):
        assert self.d_model % self.num_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
        )

    @property
    def d_k(self) -> int:
        return self.d_model // self.num_heads

    @property
    def d_v(self) -> int:
        return self.d_model // self.num_heads
