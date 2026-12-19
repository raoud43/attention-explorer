#!/usr/bin/env python3
"""
Render the original LinkedIn carousel figure: "Where Does 'It' Look?"

Uses the shared pure-NumPy inference in ``attention_core.py`` to extract
real self-attention weights from ``sentence-transformers/all-MiniLM-L6-v2``
and renders the branded 4:5 heatmap (slide 6/6 of the Transformer
carousel). For the interactive explorer, run ``app.py`` instead.

The displayed head is selected transparently: among all layers and heads,
the one where the token "it" attends most strongly to "animal". The exact
layer/head and the underlying numbers are written to attention_stats.json.
Selection is disclosed because attention patterns vary a lot across heads,
and attention weights alone are not an explanation of model behaviour
(Jain & Wallace, 2019, "Attention is not Explanation").

Usage:
    python attention_heatmap.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from attention_core import (
    CREAM,
    DEEP,
    MINT,
    MODEL_ID,
    ROYAL,
    SOFT_BLUE,
    BertAttentionModel,
    strongest_head,
)

SENTENCE = "The animal didn't cross the street because it was tired"
QUERY_TOKEN = "it"
TARGET_TOKEN = "animal"

HERE = Path(__file__).resolve().parent
OUTPUT_PNG = HERE / "attention-heatmap.png"
OUTPUT_JSON = HERE / "attention_stats.json"


def render(tokens, matrix, layer, head, stats):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(10.8, 13.5), dpi=200)  # 2160 x 2700 px, 4:5
    fig.patch.set_facecolor(CREAM)

    # Header
    fig.text(0.065, 0.955, "RAOUD  ·  DECODING DATA | DESIGNING INTELLIGENCE",
             fontsize=15.5, fontweight="bold", color=ROYAL)
    fig.text(0.935, 0.955, "6 / 6", fontsize=15.5, fontweight="bold",
             color=ROYAL, ha="right")
    fig.add_artist(plt.Line2D([0.065, 0.935], [0.942, 0.942],
                              color=MINT, lw=3, transform=fig.transFigure))

    fig.text(0.065, 0.898, "WHERE DOES “IT” LOOK?", fontsize=40,
             fontweight="bold", color=DEEP)
    fig.text(0.065, 0.862,
             "Real attention weights from a pretrained Transformer,\n"
             "extracted head by head — not drawn by hand.",
             fontsize=18, color="#2A2A6E", va="top", linespacing=1.45)
    fig.text(0.065, 0.782,
             "“The animal didn't cross the street because it was tired.”",
             fontsize=17.5, style="italic", color=ROYAL)

    # Heatmap
    ax = fig.add_axes([0.145, 0.205, 0.715, 0.485])
    cmap = LinearSegmentedColormap.from_list(
        "brand", [CREAM, SOFT_BLUE, ROYAL, DEEP]
    )
    image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(tokens)), tokens, fontsize=13.5,
                  rotation=45, ha="left", color=DEEP)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(len(tokens)), tokens, fontsize=13.5, color=DEEP)
    ax.set_xlabel("attends to →", fontsize=15, color=DEEP, labelpad=10)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("token (query)", fontsize=15, color=DEEP)
    for spine in ax.spines.values():
        spine.set_color(ROYAL)
        spine.set_linewidth(1.6)
    ax.set_xticks(np.arange(-0.5, len(tokens), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tokens), 1), minor=True)
    ax.grid(which="minor", color=CREAM, linewidth=1.1)
    ax.tick_params(which="minor", length=0)

    # Annotate meaningful cells
    for i in range(len(tokens)):
        for j in range(len(tokens)):
            value = matrix[i, j]
            if value >= 0.08:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=11.5, fontweight="bold",
                        color=CREAM if value > 0.42 else DEEP)

    # Highlight the "it" row and the it -> animal cell
    it_row = tokens.index(QUERY_TOKEN)
    animal_col = tokens.index(TARGET_TOKEN)
    ax.add_patch(Rectangle((-0.5, it_row - 0.5), len(tokens), 1,
                           fill=False, edgecolor=MINT, linewidth=3.2))
    ax.add_patch(Rectangle((animal_col - 0.5, it_row - 0.5), 1, 1,
                           fill=False, edgecolor=MINT, linewidth=4.5))
    for label in ax.get_yticklabels():
        if label.get_text() == QUERY_TOKEN:
            label.set_fontweight("bold")
            label.set_color(ROYAL)
    for label in ax.get_xticklabels():
        if label.get_text() == TARGET_TOKEN:
            label.set_fontweight("bold")
            label.set_color(ROYAL)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("attention weight", fontsize=14, color=DEEP)
    colorbar.ax.tick_params(labelsize=12, colors=DEEP)
    colorbar.outline.set_edgecolor(ROYAL)

    # Footer: result + honest caveat
    fig.text(
        0.065, 0.145,
        f"“it” → “animal” = {stats['it_to_animal']:.2f}   ·   "
        f"“it” → “street” = {stats['it_to_street']:.2f}",
        fontsize=21, fontweight="bold", color=ROYAL,
    )
    fig.text(
        0.065, 0.112,
        f"Model: {MODEL_ID}\nlayer {layer + 1}, head {head + 1} — the head where “it” → “animal” is strongest,\nselected from all {stats['total_heads']} heads and disclosed here.",
        fontsize=13.5, color="#2A2A6E", va="top", linespacing=1.5,
    )
    fig.text(
        0.065, 0.052,
        "Attention is not explanation: a high weight shows where information\n"
        "can flow, not proof of why the model decided.  —  Raoud",
        fontsize=13.5, style="italic", color=DEEP, va="top", linespacing=1.5,
    )

    fig.savefig(OUTPUT_PNG, facecolor=CREAM)
    plt.close(fig)


def main():
    model = BertAttentionModel()
    result = model.analyse(SENTENCE)
    tokens, attentions = result.tokens, result.attentions

    it_row = tokens.index(QUERY_TOKEN)
    animal_col = tokens.index(TARGET_TOKEN)
    street_col = tokens.index("street")

    # Transparent head selection: strongest it -> animal across all heads.
    layer, head, _ = strongest_head(attentions, it_row, animal_col)
    matrix = attentions[layer, head]

    averaged = attentions.mean(axis=(0, 1))[it_row]
    stats = {
        "sentence": SENTENCE,
        "model": MODEL_ID,
        "tokens": tokens,
        "selected_layer_1based": int(layer) + 1,
        "selected_head_1based": int(head) + 1,
        "total_heads": int(attentions.shape[0] * attentions.shape[1]),
        "selection_rule": "head maximising attention from 'it' to 'animal'",
        "it_to_animal": float(matrix[it_row, animal_col]),
        "it_to_street": float(matrix[it_row, street_col]),
        "it_row_top5": [
            [tokens[i], float(matrix[it_row, i])]
            for i in np.argsort(-matrix[it_row])[:5]
        ],
        "it_to_animal_averaged_all_heads": float(averaged[animal_col]),
        "row_sums_check": float(matrix[it_row].sum()),
    }

    render(tokens, matrix, int(layer), int(head), stats)
    OUTPUT_JSON.write_text(json.dumps(stats, indent=2) + "\n")

    print(f"Tokens: {tokens}")
    print(f"Selected layer {layer + 1}, head {head + 1} "
          f"of {stats['total_heads']} heads")
    print(f"it -> animal = {stats['it_to_animal']:.3f} | "
          f"it -> street = {stats['it_to_street']:.3f}")
    print(f"Saved {OUTPUT_PNG} and {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
