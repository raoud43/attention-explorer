#!/usr/bin/env python3
"""
Core logic for the interactive attention explorer.

Extracts *real* self-attention weights from the pretrained BERT-family
Transformer ``sentence-transformers/all-MiniLM-L6-v2`` using a small
pure-NumPy forward pass (no PyTorch). The implementation was verified
against the model's official ONNX export: maximum absolute difference in
the final hidden states was 1.3e-6 (cosine similarity ~ 1.0).

This module is shared by:
  * ``attention_heatmap.py`` -- renders the original LinkedIn carousel figure
  * ``app.py``               -- the interactive Gradio explorer
  * ``tests/``               -- automated tests for the logic below

Attention weights show where information *can* flow inside the network.
They are not, by themselves, proof of why the model produced an output
(Jain & Wallace, 2019, "Attention is not Explanation").
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "all-MiniLM-L6-v2"

# Practical readability limit for the heatmap (includes [CLS] and [SEP]).
MAX_TOKENS = 40
SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]"}

# Brand palette
ROYAL = "#1512D3"
CREAM = "#F5F4F0"
DEEP = "#0A0A5C"
MINT = "#40E0C4"
SOFT_BLUE = "#9CA7DB"
INK = "#2A2A6E"


class InputError(ValueError):
    """Raised for user input the explorer cannot visualise."""


# --------------------------------------------------------------------------
# Model download + weight loading (safetensors parsed directly, no torch)
# --------------------------------------------------------------------------

def ensure_model(cache: Path = CACHE) -> Path:
    """Download model files on first use (~87 MB) and return the cache dir."""
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "vocab.txt", "model.safetensors"):
        dest = cache / name
        if not dest.exists():
            url = f"https://huggingface.co/{MODEL_ID}/resolve/main/{name}"
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, dest)
    return cache


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    base = 8 + header_len
    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    weights = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        arr = np.frombuffer(
            raw[base + start : base + end], dtype=dtypes[meta["dtype"]]
        ).reshape(meta["shape"])
        weights[name] = arr.astype(np.float32).copy()
    return weights


# --------------------------------------------------------------------------
# WordPiece tokenization (BERT uncased vocabulary)
# --------------------------------------------------------------------------

def tokenize(text: str, vocab: dict[str, int]) -> list[str]:
    tokens: list[str] = []
    for word in re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text.lower()):
        pieces, start = [], 0
        while start < len(word):
            end, piece = len(word), None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in vocab:
                    piece = sub
                    break
                end -= 1
            if piece is None:
                pieces = ["[UNK]"]
                break
            pieces.append(piece)
            start = end
        tokens.extend(pieces)
    return ["[CLS]"] + tokens + ["[SEP]"]


def validate_sentence(sentence: str) -> str:
    """Return the cleaned sentence or raise InputError with a clear message."""
    cleaned = " ".join((sentence or "").split())
    if not cleaned:
        raise InputError("Please enter an English sentence first.")
    if len(cleaned) > 500:
        raise InputError(
            "That sentence is too long. Please keep it under 500 characters "
            f"so the heatmap stays readable (max {MAX_TOKENS} tokens)."
        )
    return cleaned


def check_token_count(tokens: list[str]) -> None:
    if len(tokens) > MAX_TOKENS:
        raise InputError(
            f"That sentence becomes {len(tokens)} tokens, above the "
            f"{MAX_TOKENS}-token limit for a readable heatmap. "
            "Try a shorter sentence."
        )
    if len(tokens) <= 2:
        raise InputError("Please enter at least one word.")


# --------------------------------------------------------------------------
# Pure-NumPy BERT forward pass, returning every layer's attention weights
# --------------------------------------------------------------------------

def _layer_norm(x, weight, bias, eps=1e-12):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _gelu(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    exp = np.exp(x)
    return exp / exp.sum(-1, keepdims=True)


@dataclass
class AttentionResult:
    sentence: str
    tokens: list[str]
    # attentions[layer, head, query, key]
    attentions: np.ndarray

    @property
    def num_layers(self) -> int:
        return int(self.attentions.shape[0])

    @property
    def num_heads(self) -> int:
        return int(self.attentions.shape[1])


class BertAttentionModel:
    """Loads the weights once and serves attention weights per sentence."""

    def __init__(self, model_dir: Path | None = None):
        model_dir = ensure_model(model_dir or CACHE)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.vocab = {
            tok.strip(): i
            for i, tok in enumerate(
                (model_dir / "vocab.txt").read_text().splitlines()
            )
        }
        self.weights = load_safetensors(model_dir / "model.safetensors")

    def tokenize(self, sentence: str) -> list[str]:
        return tokenize(sentence, self.vocab)

    def analyse(self, sentence: str) -> AttentionResult:
        cleaned = validate_sentence(sentence)
        tokens = self.tokenize(cleaned)
        check_token_count(tokens)
        return AttentionResult(cleaned, tokens, self._forward(tokens))

    def _forward(self, tokens: list[str]) -> np.ndarray:
        """Return attentions shaped (layers, heads, seq, seq)."""
        w = self.weights
        config = self.config
        ids = np.array([self.vocab[t] for t in tokens])
        seq = len(ids)
        hidden = config["hidden_size"]
        heads = config["num_attention_heads"]
        head_dim = hidden // heads

        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.position_embeddings.weight"][:seq]
            + w["embeddings.token_type_embeddings.weight"][0]
        )
        x = _layer_norm(
            x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"]
        )

        attentions = []
        for layer in range(config["num_hidden_layers"]):
            p = f"encoder.layer.{layer}."

            def dense(inp, name, _p=p):
                return inp @ w[_p + name + ".weight"].T + w[_p + name + ".bias"]

            q = dense(x, "attention.self.query").reshape(seq, heads, head_dim)
            k = dense(x, "attention.self.key").reshape(seq, heads, head_dim)
            v = dense(x, "attention.self.value").reshape(seq, heads, head_dim)
            q, k, v = (t.transpose(1, 0, 2) for t in (q, k, v))

            attn = _softmax(q @ k.transpose(0, 2, 1) / math.sqrt(head_dim))
            attentions.append(attn)

            context = (attn @ v).transpose(1, 0, 2).reshape(seq, hidden)
            x = _layer_norm(
                x + dense(context, "attention.output.dense"),
                w[p + "attention.output.LayerNorm.weight"],
                w[p + "attention.output.LayerNorm.bias"],
            )
            feed_forward = dense(
                _gelu(dense(x, "intermediate.dense")), "output.dense"
            )
            x = _layer_norm(
                x + feed_forward,
                w[p + "output.LayerNorm.weight"],
                w[p + "output.LayerNorm.bias"],
            )

        return np.array(attentions)


# --------------------------------------------------------------------------
# Selecting / averaging heads
# --------------------------------------------------------------------------

VIEW_SINGLE = "single"
VIEW_LAYER_AVERAGE = "layer_average"
VIEW_ALL_AVERAGE = "all_average"


def select_matrix(
    attentions: np.ndarray,
    view: str = VIEW_SINGLE,
    layer: int = 0,
    head: int = 0,
) -> tuple[np.ndarray, str]:
    """Return (matrix, human-readable description) for the requested view.

    ``layer`` and ``head`` are 0-based. Averaged matrices still have rows
    summing to 1, because each head's rows do.
    """
    layers, heads = attentions.shape[0], attentions.shape[1]
    if view == VIEW_ALL_AVERAGE:
        return (
            attentions.mean(axis=(0, 1)),
            f"average of all {layers * heads} heads "
            f"({layers} layers × {heads} heads)",
        )
    if not 0 <= layer < layers:
        raise InputError(f"Layer must be between 1 and {layers}.")
    if view == VIEW_LAYER_AVERAGE:
        return (
            attentions[layer].mean(axis=0),
            f"layer {layer + 1}, average of its {heads} heads",
        )
    if not 0 <= head < heads:
        raise InputError(f"Head must be between 1 and {heads}.")
    return attentions[layer, head], f"layer {layer + 1}, head {head + 1}"


def strongest_head(
    attentions: np.ndarray, query_index: int, key_index: int
) -> tuple[int, int, float]:
    """(layer, head, weight) maximising attention query -> key (0-based)."""
    scores = attentions[:, :, query_index, key_index]
    layer, head = np.unravel_index(np.argmax(scores), scores.shape)
    return int(layer), int(head), float(scores[layer, head])


# --------------------------------------------------------------------------
# Top attention links
# --------------------------------------------------------------------------

def top_links(
    tokens: list[str],
    matrix: np.ndarray,
    focus_index: int | None = None,
    limit: int = 10,
    hide_special: bool = True,
) -> list[dict]:
    """Strongest query -> key links, optionally restricted to one query row."""
    rows = [focus_index] if focus_index is not None else range(len(tokens))
    links = []
    for i in rows:
        for j, weight in enumerate(matrix[i]):
            if hide_special and (
                tokens[i] in SPECIAL_TOKENS or tokens[j] in SPECIAL_TOKENS
            ):
                continue
            links.append(
                {
                    "from_index": int(i),
                    "from_token": tokens[i],
                    "to_index": int(j),
                    "to_token": tokens[j],
                    "weight": float(weight),
                }
            )
    links.sort(key=lambda link: link["weight"], reverse=True)
    return links[:limit]


# --------------------------------------------------------------------------
# Exports (CSV / JSON payloads for download)
# --------------------------------------------------------------------------

def matrix_to_csv(tokens: list[str], matrix: np.ndarray) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["query \\ key", *tokens])
    for token, row in zip(tokens, matrix):
        writer.writerow([token, *[f"{value:.6f}" for value in row]])
    return buffer.getvalue()


def result_to_json(
    result: AttentionResult,
    matrix: np.ndarray,
    view_description: str,
    links: list[dict],
) -> str:
    payload = {
        "sentence": result.sentence,
        "model": MODEL_ID,
        "tokens": result.tokens,
        "view": view_description,
        "attention_matrix": [
            [round(float(value), 6) for value in row] for row in matrix
        ],
        "top_links": links,
        "note": (
            "Rows are query tokens, columns are key tokens; each row sums "
            "to 1. Attention is not explanation: a high weight shows where "
            "information can flow, not proof of why the model decided."
        ),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------
# Branded heatmap rendering (Matplotlib)
# --------------------------------------------------------------------------

def render_heatmap(
    tokens: list[str],
    matrix: np.ndarray,
    *,
    sentence: str,
    view_description: str,
    focus_index: int | None = None,
    figsize: tuple[float, float] = (10.5, 8.6),
    dpi: int = 200,
):
    """Return a Matplotlib figure of the attention matrix in Raoud's brand."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    n = len(tokens)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)

    cmap = LinearSegmentedColormap.from_list(
        "brand", [CREAM, SOFT_BLUE, ROYAL, DEEP]
    )
    image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0)

    label_size = 12 if n <= 16 else (10 if n <= 26 else 8.5)
    ax.set_xticks(range(n), tokens, fontsize=label_size,
                  rotation=45, ha="left", color=DEEP)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(n), tokens, fontsize=label_size, color=DEEP)
    ax.set_xlabel("attends to →", fontsize=13, color=DEEP, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("token (query)", fontsize=13, color=DEEP)
    for spine in ax.spines.values():
        spine.set_color(ROYAL)
        spine.set_linewidth(1.6)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=CREAM, linewidth=1.0)
    ax.tick_params(which="minor", length=0)

    # Annotate meaningful cells only, so the figure stays readable.
    threshold = 0.08 if n <= 20 else 0.12
    for i in range(n):
        for j in range(n):
            value = matrix[i, j]
            if value >= threshold:
                ax.text(
                    j, i, f"{value:.2f}", ha="center", va="center",
                    fontsize=label_size - 1.5, fontweight="bold",
                    color=CREAM if value > 0.42 else DEEP,
                )

    # Highlight the focused query row and its strongest link.
    if focus_index is not None and 0 <= focus_index < n:
        strongest = int(np.argmax(matrix[focus_index]))
        ax.add_patch(Rectangle((-0.5, focus_index - 0.5), n, 1, fill=False,
                               edgecolor=MINT, linewidth=3.0))
        ax.add_patch(Rectangle((strongest - 0.5, focus_index - 0.5), 1, 1,
                               fill=False, edgecolor=MINT, linewidth=4.2))
        for label in ax.get_yticklabels():
            if label.get_text() == tokens[focus_index]:
                label.set_fontweight("bold")
                label.set_color(ROYAL)
        for label in ax.get_xticklabels():
            if label.get_text() == tokens[strongest]:
                label.set_fontweight("bold")
                label.set_color(ROYAL)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("attention weight", fontsize=12, color=DEEP)
    colorbar.ax.tick_params(labelsize=11, colors=DEEP)
    colorbar.outline.set_edgecolor(ROYAL)

    ax.set_title(
        f"“{sentence}”\n{MODEL_ID} · {view_description}",
        fontsize=13.5, color=INK, loc="left", pad=64, linespacing=1.5,
    )
    fig.text(
        0.01, 0.005,
        "RAOUD · DECODING DATA | DESIGNING INTELLIGENCE   ·   "
        "Attention is not explanation.",
        fontsize=10.5, fontweight="bold", color=ROYAL,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
