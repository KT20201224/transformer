"""
Full Transformer model (Section 3).

Assembles Encoder + Decoder with a final linear projection to vocabulary logits.
Also provides encode/decode split for efficient inference and greedy generation.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from config import TransformerConfig
from model.encoder import Encoder
from model.decoder import Decoder
from utils.masking import make_padding_mask, make_decoder_mask


class Transformer(nn.Module):
    """
    Encoder-Decoder Transformer from "Attention Is All You Need".

    Architecture (base model):
        - d_model = 512
        - 8 attention heads
        - 6 encoder + 6 decoder layers
        - d_ff = 2048
        - Sinusoidal positional encoding
        - Label smoothing = 0.1 (handled in loss, not here)

    Weight sharing (Section 3.4):
        The output projection matrix is tied to the decoder token embedding
        weights. This reduces parameters and often improves performance.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        # Final linear: d_model → tgt_vocab_size (no softmax — raw logits)
        self.output_projection = nn.Linear(config.d_model, config.tgt_vocab_size, bias=False)

        # Weight tying: share decoder token embedding weights with output projection
        # (Section 3.4). The embedding is scaled by sqrt(d_model) in TokenEmbedding,
        # but the output projection uses the raw weight matrix — this is standard practice.
        self.output_projection.weight = self.decoder.embeddings.token_embedding.embedding.weight

        # Xavier uniform initialization for all weight matrices (common practice)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: Tensor, src_mask: Optional[Tensor] = None) -> Tensor:
        """
        Run the encoder.

        Args:
            src:      (batch, src_len) token ids
            src_mask: (batch, 1, 1, src_len) padding mask; auto-computed if None

        Returns:
            encoder_output: (batch, src_len, d_model)
        """
        if src_mask is None:
            src_mask = make_padding_mask(src, pad_idx=self.config.pad_idx)
        return self.encoder(src, src_mask)

    def decode(
        self,
        tgt: Tensor,
        encoder_output: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Run the decoder.

        Args:
            tgt:            (batch, tgt_len) token ids
            encoder_output: (batch, src_len, d_model)
            src_mask:       (batch, 1, 1, src_len) — if None, no src masking
            tgt_mask:       (batch, 1, tgt_len, tgt_len) — auto-computed if None

        Returns:
            (batch, tgt_len, d_model)
        """
        if tgt_mask is None:
            tgt_mask = make_decoder_mask(tgt, pad_idx=self.config.pad_idx)
        return self.decoder(tgt, encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Full forward pass (used during training with teacher forcing).

        Args:
            src:      (batch, src_len) source token ids
            tgt:      (batch, tgt_len) target token ids (decoder input, starts with BOS)
            src_mask: (batch, 1, 1, src_len) — auto-computed if None
            tgt_mask: (batch, 1, tgt_len, tgt_len) — auto-computed if None

        Returns:
            logits: (batch, tgt_len, tgt_vocab_size)  — raw, un-softmaxed
        """
        if src_mask is None:
            src_mask = make_padding_mask(src, pad_idx=self.config.pad_idx)
        if tgt_mask is None:
            tgt_mask = make_decoder_mask(tgt, pad_idx=self.config.pad_idx)

        encoder_output = self.encoder(src, src_mask)
        decoder_output = self.decoder(tgt, encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)
        logits = self.output_projection(decoder_output)

        return logits

    @torch.no_grad()
    def generate(
        self,
        src: Tensor,
        max_len: int = 50,
        start_token: Optional[int] = None,
        end_token: Optional[int] = None,
    ) -> Tensor:
        """
        Greedy autoregressive decoding (for inference).

        Encodes the source once, then decodes one token at a time by taking
        the argmax at each step.

        Args:
            src:         (batch, src_len) token ids
            max_len:     maximum number of tokens to generate
            start_token: BOS token id (defaults to config.bos_idx)
            end_token:   EOS token id (defaults to config.eos_idx)

        Returns:
            generated: (batch, generated_len) — does NOT include the BOS token
        """
        if start_token is None:
            start_token = self.config.bos_idx
        if end_token is None:
            end_token = self.config.eos_idx

        self.eval()
        device = src.device
        batch_size = src.size(0)

        # Encode source once
        src_mask = make_padding_mask(src, pad_idx=self.config.pad_idx)
        encoder_output = self.encode(src, src_mask)

        # Start decoder input with BOS
        tgt = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tgt_mask = make_decoder_mask(tgt, pad_idx=self.config.pad_idx)
            decoder_output = self.decode(tgt, encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)
            logits = self.output_projection(decoder_output)

            # Take the last token's prediction
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (batch, 1)

            # Replace finished sequences with PAD
            next_token = next_token.masked_fill(finished.unsqueeze(1), self.config.pad_idx)
            tgt = torch.cat([tgt, next_token], dim=1)

            # Mark sequences that produced EOS as finished
            finished = finished | (next_token.squeeze(1) == end_token)
            if finished.all():
                break

        # Return without the leading BOS token
        return tgt[:, 1:]
