"""Load a Transformer, extract attention weights, plot heatmaps.

Default model: answerdotai/ModernBERT-base (22 layers, 12 heads, ~149M params).
Pick something else by passing model_name to load_model().

Note: ModernBERT uses alternating global / local sliding-window attention.
We force attn_implementation="eager" so attention weights are materialized.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from typing import Optional


def _clean_subword(token: str) -> str:
    """Normalize common tokenizer markers for display-token lookup.

    Handles WordPiece (##), SentencePiece (▁), GPT-2/RoBERTa (Ġ),
    and ModernBERT / BPE tokenizers that may prefix spaces or special chars.
    """
    return (
        token.replace("##", "")
        .replace("</w>", "")
        .lstrip("Ġ▁ ")
        .lower()
    )


def find_token_span(tokens, word: str):
    """Return token indices matching a word, including split sub-word tokens.

    This keeps notebook exercises stable across WordPiece / BPE / Unigram
    tokenizers, where a word can appear as ``it``, ``Ġit``, ``▁it``,
    or as sub-tokens like [``i``, ``##t``].

    Parameters
    ----------
    tokens : list[str]
        Output of ``tokenizer.convert_ids_to_tokens(...)``.
    word : str
        The surface-form word to locate (e.g. ``"it"``).

    Returns
    -------
    list[int]
        Token indices (may be length > 1 if the word was split).

    Raises
    ------
    ValueError
        If the word cannot be found.
    """
    needle = word.lower()
    cleaned = [_clean_subword(token) for token in tokens]

    # 1. Exact single-token match
    for index, token in enumerate(cleaned):
        if token == needle:
            return [index]

    # 2. Multi-token (sub-word) match
    for start in range(len(cleaned)):
        pieces = []
        for end in range(start, len(cleaned)):
            pieces.append(cleaned[end])
            joined = "".join(pieces)
            if joined == needle:
                return list(range(start, end + 1))
            if not needle.startswith(joined):
                break

    raise ValueError(f"{word!r} not found in tokens: {tokens}")


def load_model(
    model_name: str = "answerdotai/ModernBERT-base",
    device: Optional[str] = None,
):
    """Return (tokenizer, model) configured to return attention weights.

    For models that default to Flash Attention (like ModernBERT), we force
    ``attn_implementation="eager"`` so the full attention weight matrices
    are materialized and returned.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Try loading with eager attention first (needed for ModernBERT and
    # any model that defaults to Flash/SDPA which cannot return weights).
    try:
        model = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
            attn_implementation="eager",
        )
    except (TypeError, ValueError):
        # Older models / configs that don't accept attn_implementation
        model = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
        )

    model.to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def get_attentions(text: str, tokenizer, model):
    """Run text through the model and return (tokens, attentions).

    tokens:     list of strings (sub-words) including special tokens.
    attentions: tuple of length n_layers, each shape (1, n_heads, T, T).
    """
    device = next(model.parameters()).device
    enc = tokenizer(text, return_tensors="pt")
    enc = {key: value.to(device) for key, value in enc.items()}
    out = model(**enc)
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])

    # Some models (with Flash/SDPA) may return None attentions even when
    # output_attentions=True was set in config.  Detect and warn.
    if out.attentions is None or all(a is None for a in out.attentions):
        raise RuntimeError(
            "The model returned None for attention weights. "
            "Make sure the model was loaded with "
            "attn_implementation='eager' (see load_model)."
        )

    return tokens, out.attentions


def plot_head(
    attentions,
    tokens,
    layer: int,
    head: int,
    title: str = None,
    cmap: str = "viridis",
    figsize=(7, 6),
):
    """Plot a heatmap of a specific (layer, head) attention pattern."""
    weights = attentions[layer][0, head].cpu().numpy()  # (T, T)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(weights, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=60, ha="right")
    ax.set_yticklabels(tokens)
    ax.set_xlabel("attended-to (key) position")
    ax.set_ylabel("attending (query) position")
    if title is None:
        title = f"layer {layer}, head {head}"
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig, ax


def head_importance(attentions):
    """For each (layer, head), return the mean entropy of attention.

    Lower entropy = sharper / more specialized head.
    Useful to spot "interesting" heads quickly.
    """
    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]
    out = np.zeros((n_layers, n_heads))
    for L in range(n_layers):
        w = attentions[L][0]  # (n_heads, T, T)
        eps = 1e-12
        ent = -(w * (w + eps).log()).sum(dim=-1).mean(dim=-1)  # (n_heads,)
        out[L] = ent.cpu().numpy()
    return out
