#!/usr/bin/env python3
"""
Interactive attention explorer (Gradio).

Type any English sentence, choose a layer/head (or an average across
heads), focus on a token, and see the *real* self-attention weights of
``sentence-transformers/all-MiniLM-L6-v2`` as a branded heatmap, with the
strongest attention links and PNG / CSV / JSON downloads.

Inference is the verified pure-NumPy BERT forward pass in
``attention_core.py`` -- no PyTorch, no hand-drawn numbers.

Run locally:
    pip install -r requirements.txt
    python app.py

The same file is the entry point for an optional Hugging Face Space
(see README.md); nothing here publishes anything by itself.
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import gradio as gr

from attention_core import (
    MAX_TOKENS,
    MODEL_ID,
    VIEW_ALL_AVERAGE,
    VIEW_LAYER_AVERAGE,
    VIEW_SINGLE,
    BertAttentionModel,
    InputError,
    matrix_to_csv,
    render_heatmap,
    result_to_json,
    select_matrix,
    top_links,
)

EXAMPLES = [
    "The animal didn't cross the street because it was tired",
    "The trophy doesn't fit in the suitcase because it is too big.",
    "Sarah told Emma that she had won the award.",
    "The cat sat on the mat because it was warm.",
    "The bank approved the loan after reviewing the company's accounts.",
    "The chicken is ready to eat because it has been cooked slowly.",
]

VIEW_CHOICES = [
    ("Single head", VIEW_SINGLE),
    ("Average of heads in one layer", VIEW_LAYER_AVERAGE),
    ("Average of all layers and heads", VIEW_ALL_AVERAGE),
]

ALL_TOKENS = "All tokens (strongest links overall)"

_model: BertAttentionModel | None = None
_model_lock = threading.Lock()


def get_model() -> BertAttentionModel:
    """Load weights once per process (downloads ~87 MB on first run)."""
    global _model
    with _model_lock:
        if _model is None:
            _model = BertAttentionModel()
    return _model


def _focus_choices(tokens: list[str]) -> list[str]:
    return [ALL_TOKENS] + [f"{i} · {token}" for i, token in enumerate(tokens)]


def _parse_focus(focus: str | None, tokens: list[str]) -> int | None:
    if not focus or focus == ALL_TOKENS:
        return None
    try:
        index = int(str(focus).split("·")[0].strip())
    except (ValueError, IndexError):
        return None
    if 0 <= index < len(tokens) and focus == f"{index} · {tokens[index]}":
        return index
    return None


def _default_focus(tokens: list[str]) -> int | None:
    """Focus the first pronoun if present, else no single-row focus."""
    for pronoun in ("it", "she", "he", "they"):
        if pronoun in tokens:
            return tokens.index(pronoun)
    return None


def run_analysis(sentence, view, layer, head, focus, hide_special):
    """Gradio handler: returns plot, table, summary, downloads, focus update."""
    import matplotlib.pyplot as plt

    try:
        result = get_model().analyse(sentence or "")
        matrix, view_description = select_matrix(
            result.attentions, view, int(layer) - 1, int(head) - 1
        )
    except InputError as error:
        raise gr.Error(str(error)) from error

    tokens = result.tokens
    focus_index = _parse_focus(focus, tokens)
    if focus_index is None and focus not in (None, ALL_TOKENS):
        # Sentence changed under the old focus choice: pick a sensible row.
        focus_index = _default_focus(tokens)
    focus_value = (
        ALL_TOKENS if focus_index is None
        else f"{focus_index} · {tokens[focus_index]}"
    )

    links = top_links(
        tokens, matrix, focus_index=focus_index, limit=10,
        hide_special=bool(hide_special),
    )
    table = [
        [rank, link["from_token"], link["to_token"], round(link["weight"], 4)]
        for rank, link in enumerate(links, start=1)
    ]

    plt.close("all")
    figure = render_heatmap(
        tokens, matrix,
        sentence=result.sentence,
        view_description=view_description,
        focus_index=focus_index,
    )

    # Downloads: PNG of the figure, CSV of the matrix, JSON of everything.
    out_dir = Path(tempfile.mkdtemp(prefix="attention-explorer-"))
    png_path = out_dir / "attention-heatmap.png"
    figure.savefig(png_path, facecolor=figure.get_facecolor())
    csv_path = out_dir / "attention-matrix.csv"
    csv_path.write_text(matrix_to_csv(tokens, matrix))
    json_path = out_dir / "attention-result.json"
    json_path.write_text(
        result_to_json(result, matrix, view_description, links)
    )

    summary_lines = [
        f"**{len(tokens)} tokens** · view: **{view_description}** · "
        f"model: `{MODEL_ID}`",
        "",
        "Tokens: " + " · ".join(f"`{token}`" for token in tokens),
    ]
    if focus_index is not None:
        row = matrix[focus_index]
        strongest = int(row.argmax())
        summary_lines += [
            "",
            f"Focused row **`{tokens[focus_index]}`** attends most to "
            f"**`{tokens[strongest]}`** (weight **{row[strongest]:.2f}**). "
            "Each row sums to 1, so read a weight as that token's share of "
            "attention in this view.",
        ]
    if "[UNK]" in tokens:
        summary_lines += [
            "",
            "⚠️ Some words became `[UNK]` (unknown to this model's English "
            "vocabulary), so their rows are less meaningful. Try simpler "
            "English wording.",
        ]

    return (
        figure,
        table,
        "\n".join(summary_lines),
        [str(png_path), str(csv_path), str(json_path)],
        gr.update(choices=_focus_choices(tokens), value=focus_value),
    )


CSS = """
.gradio-container { background: #F5F4F0 !important; }
#brand-header { text-align: left; padding: 6px 2px 0 2px; }
#brand-header .kicker {
  color: #1512D3; font-weight: 800; letter-spacing: .04em; font-size: 13px;
}
#brand-header h1 {
  color: #0A0A5C; font-size: 40px; line-height: 1.05; margin: 6px 0 8px 0;
  font-weight: 900;
}
#brand-header p { color: #2A2A6E; font-size: 16px; max-width: 880px; }
#brand-rule { border: none; border-top: 4px solid #40E0C4; margin: 10px 0 4px 0; }
button.primary { background: #1512D3 !important; border-color: #1512D3 !important; }
.gradio-container .info, .gradio-container [data-testid="block-info"] {
  color: #4A4A8A !important;
}
footer { display: none !important; }
"""

HEADER = """
<div id="brand-header">
  <div class="kicker">RAOUD · DECODING DATA | DESIGNING INTELLIGENCE</div>
  <h1>Where Does “It” Look?</h1>
  <p>An interactive explorer for <b>real Transformer attention</b>. Type a
  sentence, pick a layer and head — or average across heads — focus on a
  token, and see exactly where its representation looks. Every number comes
  from the model itself, extracted with a verified pure-NumPy forward pass.</p>
  <hr id="brand-rule">
</div>
"""

HOW_TO_READ = """
### How to read this heatmap

- Each **row** is a token asking a question (the *query*); each **column**
  is a token it can look at (the *key*). Darker blue = more attention.
- Every row sums to **1**, so a cell is that token's *share* of attention
  in the selected view — for example, `it → animal = 0.66` means 66% of
  `it`'s attention in that head lands on `animal`.
- Different heads learn different jobs: some track syntax, some track
  position, some resolve pronouns. Compare a single head with the
  **average of all heads** to see how much one dramatic head can mislead.
- `[CLS]` and `[SEP]` are special start/end tokens; many heads park
  attention on them, which is why the top-links table can hide them.

### Attention is not explanation

A high weight shows where information *can* flow, not proof of *why* the
model decided. Jain & Wallace (2019), *Attention is not Explanation*,
showed very different attention patterns can give near-identical
predictions. Use this tool to inspect and teach — not as a causal account.
Selecting the single most interpretable head is itself a form of
cherry-picking, so this explorer always tells you which view you are in.
"""


ROYAL_HUE = gr.themes.Color(
    name="royal",
    c50="#EEF0FF", c100="#DCE0FF", c200="#B9C0FF", c300="#8F9BFF",
    c400="#5B6BFF", c500="#1512D3", c600="#1210B8", c700="#0E0D96",
    c800="#0A0A5C", c900="#070742", c950="#04032A",
)


def build_app() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue=ROYAL_HUE, neutral_hue="stone")
    with gr.Blocks(title="Where Does “It” Look? — Attention Explorer",
                   theme=theme, css=CSS) as demo:
        gr.HTML(HEADER)

        with gr.Row():
            with gr.Column(scale=2):
                sentence = gr.Textbox(
                    label="English sentence",
                    value=EXAMPLES[0],
                    placeholder="Type a sentence, e.g. The animal didn't "
                                "cross the street because it was tired.",
                    info=f"Up to {MAX_TOKENS} tokens (including [CLS]/[SEP]) "
                         "so the heatmap stays readable.",
                    lines=2,
                )
                gr.Examples(
                    examples=[[example] for example in EXAMPLES],
                    inputs=[sentence],
                    label="Try an ambiguity",
                )
                view = gr.Radio(
                    choices=VIEW_CHOICES,
                    value=VIEW_SINGLE,
                    label="View",
                    info="A single head can look dramatic; averages show the "
                         "model's overall behaviour.",
                )
                with gr.Row():
                    layer = gr.Slider(
                        minimum=1, maximum=6, step=1, value=4,
                        label="Layer",
                        info="Used by single-head and layer-average views.",
                    )
                    head = gr.Slider(
                        minimum=1, maximum=12, step=1, value=2,
                        label="Head",
                        info="Used by the single-head view. Default layer 4, "
                             "head 2 is where it → animal is strongest — "
                             "disclosed, not hidden.",
                    )
                focus = gr.Dropdown(
                    # Matches the default sentence; refreshed on analysis.
                    choices=[ALL_TOKENS, "10 · it"],
                    value="10 · it",
                    label="Focus token (highlighted row)",
                    info="Populated from your sentence after analysis. "
                         "Defaults to the first pronoun when possible.",
                )
                hide_special = gr.Checkbox(
                    value=True,
                    label="Hide [CLS]/[SEP] in top links",
                )
                analyse_button = gr.Button("Analyse attention",
                                           variant="primary")
                downloads = gr.File(
                    label="Download result (PNG · CSV · JSON)",
                    file_count="multiple",
                    interactive=False,
                )

            with gr.Column(scale=3):
                plot = gr.Plot(label="Attention heatmap")
                summary = gr.Markdown()
                table = gr.Dataframe(
                    headers=["Rank", "From (query)", "To (key)", "Weight"],
                    datatype=["number", "str", "str", "number"],
                    label="Top attention links",
                    interactive=False,
                    wrap=True,
                )

        with gr.Accordion("How to read this — and its limits", open=False):
            gr.Markdown(HOW_TO_READ)

        gr.Markdown(
            "**Raoud** · Decoding Data | Designing Intelligence · "
            f"Model: `{MODEL_ID}` · Pure-NumPy inference, verified against "
            "the official ONNX export."
        )

        inputs = [sentence, view, layer, head, focus, hide_special]
        outputs = [plot, table, summary, downloads, focus]
        analyse_button.click(run_analysis, inputs=inputs, outputs=outputs)
        sentence.submit(run_analysis, inputs=inputs, outputs=outputs)
        # Sentence changes (including example clicks) re-analyse; the
        # handler never writes back to the sentence box, so no loop.
        sentence.change(run_analysis, inputs=inputs, outputs=outputs)
        # .input fires only on user interaction, so updating the focus
        # dropdown from inside the handler cannot retrigger it.
        for control in (view, layer, head, focus, hide_special):
            control.input(run_analysis, inputs=inputs, outputs=outputs)
        demo.load(run_analysis, inputs=inputs, outputs=outputs)

    return demo


if __name__ == "__main__":
    build_app().launch()
