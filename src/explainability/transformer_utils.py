"""
Shared helpers for explaining the fine-tuned transformer (TiRoBERTa).

* load_model()         frozen checkpoint from models/transformer/<run>/
* predict_proba()      P(positive) for a list of texts (used by SHAP and checks)
* word_alignment()     map each sub-word token to the whitespace-separated Tigrinya
                       word it came from, so attributions can be reported per word
* aggregate_to_words() sum token attributions into word attributions

TiRoBERTa uses byte-level BPE: one Ge'ez character is 3 bytes, so a word may be split
into several tokens, and token strings look garbled ("áī¥áĮ£..."). We therefore align
tokens to words through character offsets, never through token strings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = "tiroberta_E_seed13"  # best single seed on gold_dev
MAX_LENGTH = 256                    # same as training config E


def load_model(run: str = DEFAULT_RUN, device: str | None = None):
    model_dir = ROOT / "models/transformer" / run
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for character offsets.")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer, device


@torch.no_grad()
def predict_proba(texts, model, tokenizer, device, batch_size: int = 32, max_length: int = MAX_LENGTH) -> np.ndarray:
    """Return P(positive) for each text."""
    out = []
    texts = [str(t) for t in texts]
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i:i + batch_size], truncation=True, max_length=max_length,
            padding=True, return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.float()
        out.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


@dataclass
class Alignment:
    text: str
    words: list[str]              # whitespace-separated words of the text
    word_spans: list[tuple]       # (start, end) char span of each word
    input_ids: torch.Tensor       # shape (1, n_tokens), includes <s> and </s>
    token_word: list[int | None]  # word index for each token; None for special tokens
    truncated_words: int          # words that fell beyond max_length


def word_alignment(text: str, tokenizer, max_length: int = MAX_LENGTH) -> Alignment:
    text = str(text)
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    words = [text[s:e] for s, e in spans]

    enc = tokenizer(
        text, truncation=True, max_length=max_length,
        return_offsets_mapping=True, return_tensors="pt",
    )
    offsets = enc["offset_mapping"][0].tolist()
    special = enc["special_tokens_mask"][0].tolist() if "special_tokens_mask" in enc else None

    token_word: list[int | None] = []
    w = 0
    for k, (s, e) in enumerate(offsets):
        is_special = (s == e) or (special is not None and special[k])
        if is_special:
            token_word.append(None)
            continue
        # Skip a leading space that some byte-level tokenizers include in the offset.
        while s < e and text[s].isspace():
            s += 1
        while w < len(spans) and spans[w][1] <= s:
            w += 1
        token_word.append(w if w < len(spans) and spans[w][0] <= s < spans[w][1] else None)

    covered = {i for i in token_word if i is not None}
    truncated = len(words) - (max(covered) + 1 if covered else 0)
    return Alignment(text, words, spans, enc["input_ids"], token_word, max(truncated, 0))


def aggregate_to_words(token_attr: np.ndarray, alignment: Alignment) -> np.ndarray:
    """Sum token attributions per word. Words cut off by truncation get NaN.

    The last word before the max_length cut-off can be only partially covered (its first
    sub-word tokens); its attribution then reflects only those tokens.
    """
    word_attr = np.full(len(alignment.words), np.nan)
    for attr, w in zip(token_attr, alignment.token_word):
        if w is None:
            continue
        word_attr[w] = attr if np.isnan(word_attr[w]) else word_attr[w] + attr
    return word_attr
