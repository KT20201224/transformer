"""
Simple word-level tokenizer for text datasets (e.g. WMT translation).

Special tokens:
    PAD = 0  — padding
    BOS = 1  — beginning of sequence
    EOS = 2  — end of sequence
    UNK = 3  — unknown word
"""

import json
from collections import Counter
from typing import Dict, List, Optional


class SimpleTokenizer:
    """
    Builds a vocabulary from a corpus and encodes/decodes text.

    For research-quality results on WMT, replace this with a sentencepiece
    BPE tokenizer. This implementation is intentionally simple.
    """

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"

    PAD_IDX = 0
    BOS_IDX = 1
    EOS_IDX = 2
    UNK_IDX = 3

    SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        if vocab is not None:
            self.token2idx = vocab
        else:
            # Default vocabulary with only special tokens
            self.token2idx = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        self.idx2token = {v: k for k, v in self.token2idx.items()}

    def build_vocab(self, texts: List[str], max_vocab: int = 32000):
        """
        Build vocabulary from a list of strings.

        Args:
            texts:     list of raw text strings
            max_vocab: maximum vocabulary size (including special tokens)
        """
        counter: Counter = Counter()
        for text in texts:
            counter.update(text.lower().split())

        # Start with special tokens, then add the most common words
        vocab = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        for word, _ in counter.most_common(max_vocab - len(self.SPECIAL_TOKENS)):
            vocab[word] = len(vocab)

        self.token2idx = vocab
        self.idx2token = {v: k for k, v in self.token2idx.items()}

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert text to token ids."""
        tokens = text.lower().split()
        ids = [self.token2idx.get(t, self.UNK_IDX) for t in tokens]
        if add_bos:
            ids = [self.BOS_IDX] + ids
        if add_eos:
            ids = ids + [self.EOS_IDX]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Convert token ids back to text."""
        special = {self.PAD_IDX, self.BOS_IDX, self.EOS_IDX, self.UNK_IDX}
        tokens = []
        for idx in ids:
            if skip_special and idx in special:
                continue
            tokens.append(self.idx2token.get(idx, self.UNK_TOKEN))
        return " ".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.token2idx)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "SimpleTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return cls(vocab={k: int(v) for k, v in vocab.items()})
