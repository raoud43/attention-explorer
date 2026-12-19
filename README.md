---
title: Where Does "It" Look? — Attention Explorer
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
short_description: Explore Transformer attention in English and Arabic
---

# Where Does "It" Look? — Interactive Attention Explorer

![Attention explorer interface](app-screenshot.png)

> *"The animal didn't cross the street because it was tired."*
> What does **it** refer to — the animal, or the street?

This project answers that question visually, then lets you ask your own.
It extracts **real self-attention weights** from a pretrained Transformer
and renders them as an interactive heatmap. Nothing is drawn by hand:
every cell is a number the model actually computed.

**Headline result (English):** in layer 4, head 2, the token `it` assigns
**0.66** of its attention to `animal` and only **0.05** to `street`. The
pronoun's representation is built mostly from the animal — exactly the
reading a human makes. That head is the strongest `it → animal` head among
all 72, and the project says so openly: averaged over every head the same
link is 0.076. Comparing the two views inside the app is the real lesson.

**Arabic mode:** switching the language to Arabic turns the *entire*
interface Arabic (RTL, Arabic-Indic digits, localized errors) and swaps the
model to AraBERT v0.2. For «لم يعبر الحيوان الشارع لأنه كان متعبًا»
("The animal didn't cross the street because it was tired"), in layer 10,
head 11 the token `لأنه` ("because it") assigns **0.36** of its attention
to `الحيوان` ("the animal") and only **0.04** to `الشارع` ("the street") —
again the strongest such head, disclosed in the UI, with an all-head
average of just 0.043.

## What the app does

- **Fully bilingual**: English mode is entirely English (labels, errors,
  Western digits) with `all-MiniLM-L6-v2`; Arabic mode is entirely Arabic
  (RTL layout, Arabic-Indic digits ٠١٢٣…, localized errors and downloads)
  with AraBERT v0.2. Typing a sentence in the other script and pressing
  Enter switches the interface automatically.
- **Any English or Arabic sentence** (up to 40 tokens), with ready-made
  ambiguity examples in both languages: pronoun resolution, the
  trophy/suitcase Winograd pair, `bank` polysemy, and more.
- **Layer / head controls** that adapt to each model (6×12 English,
  12×12 Arabic), plus
  **average-of-layer** and **average-of-all-heads** views so a single
  dramatic head can't mislead you.
- **Focus token** highlighting: pick a token and its row — and its
  strongest link — are outlined in mint.
- **Top attention links** table with exact weights, optionally hiding the
  special `[CLS]`/`[SEP]` tokens that many heads park attention on.
- **Downloads**: the heatmap as PNG, the full matrix as CSV, and the
  complete result (tokens, view, matrix, top links) as JSON.
- **Beginner-friendly layout**: the sentence box and Analyse button sit
  at the top (no scrolling to run it), advanced controls are collapsible,
  and a visible three-step "how to read the heatmap" card with a worked
  example sits beside the results in both languages.
- **Honest limits built in**: the *attention is not explanation* caveat,
  in the interface itself.
- Clear errors for empty or over-long input, and a warning when words
  fall outside the model's vocabulary (`[UNK]`).

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open the local URL Gradio prints (default
<http://127.0.0.1:7860>). On first run the English model weights (~87 MB)
are downloaded from Hugging Face into `.cache/`; the Arabic model
(~543 MB) downloads lazily the first time Arabic is selected. After that
it works offline.

To regenerate the original LinkedIn carousel figure instead:

```bash
python attention_heatmap.py
```

![Original carousel figure](attention-heatmap.png)

## How it works

1. **Models** — English:
   [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
   a 6-layer, 12-head BERT-family Transformer (384 hidden size). Arabic:
   [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02)
   (AraBERT v0.2-base), a 12-layer, 12-head BERT (768 hidden size, 64k
   WordPiece vocabulary) trained on raw Arabic text — this variant needs
   **no Farasa segmentation**; the app only strips diacritics (tashkeel)
   and tatweel before tokenizing, matching the model's recommended light
   preprocessing. Note: the AraBERT model card does not state a license;
   it is used here for a non-commercial educational demo with attribution
   to the AUB MIND Lab.
2. **Inference without PyTorch** — `attention_core.py` parses the
   safetensors weights directly and runs the full BERT forward pass in
   pure NumPy: WordPiece tokenization, embeddings, multi-head
   self-attention (`softmax(QKᵀ / √dₖ) V`), residual connections, layer
   norm, and feed-forward blocks. Weights are loaded once per process,
   so each new sentence analyses in well under a second.
3. **Verification** — the NumPy forward pass was checked against the
   model's official ONNX export: maximum absolute difference in the final
   hidden states was **1.3 × 10⁻⁶** (cosine similarity ≈ 1.0), so the
   attention weights match the real model.
4. **Head selection, disclosed** — attention patterns differ dramatically
   across the model's 72 heads. The default view (layer 4, head 2) is
   where `it → animal` is strongest, and the interface labels it as such.
   The averaged views are one click away, with both numbers visible.
5. **Rendering** — Matplotlib heatmaps in a royal-blue `#1512D3` /
   warm-cream `#F5F4F0` identity; the carousel figure is 2160 × 2700 px
   (4:5, LinkedIn format).

## Attention is not explanation

A high attention weight shows where information *can* flow inside the
network. It is not, by itself, proof of *why* the model produced an
output: Jain & Wallace (2019), ["Attention is not
Explanation"](https://arxiv.org/abs/1902.10186), showed that very
different attention distributions can yield near-identical predictions,
and Wiegreffe & Pinter (2019) later qualified when attention can still be
informative. Treat this explorer as an inspection tool and a teaching
visual — not as a causal account of the model's decision. Selecting the
single most interpretable head, as the default view does transparently,
is itself a form of cherry-picking that honest reporting should name.

## Tests

```bash
python -m unittest discover -s tests -v
```

37 tests cover WordPiece tokenization (English and Arabic), diacritic
stripping, language detection, Arabic-Indic digit rendering, localized
error messages, input validation and the token limit, single-head /
layer-average / all-average selection, top-link ranking and special-token
filtering, CSV/JSON exports, and — against the real cached weights of
both models — attention shapes `(6, 12, n, n)` and `(12, 12, n, n)`, rows
summing to 1, weights within `[0, 1]`, and exact reproduction of both
headline results (English layer 4, head 2, `it → animal = 0.66`;
Arabic layer 10, head 11, `لأنه → الحيوان = 0.36`).

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Interactive Gradio explorer (also the Hugging Face Space entry point) |
| `attention_core.py` | Tokenizer, NumPy BERT forward pass, head selection/averaging, top links, exports, branded rendering |
| `attention_heatmap.py` | Regenerates the original LinkedIn carousel figure |
| `attention-heatmap.png` | Carousel figure, slide 6/6 (2160 × 2700) |
| `attention_stats.json` | Machine-readable numbers behind the figure |
| `app-screenshot.png` | Screenshot of the interactive interface |
| `tests/test_attention.py` | Automated tests (stdlib `unittest`, no extra deps) |
| `fonts/` | Bundled 29LT Riwaya (Arabic UI + heatmap typeface, same font as the author's Tawalla project) with Noto Naskh Arabic (OFL) as fallback |
| `assets/language-icon.svg` | Globe icon for the ع / A language toggle button |
| `requirements.txt` | `numpy`, `matplotlib`, `gradio`, `arabic-reshaper`, `python-bidi` |

## Optional: publish as a Hugging Face Space

This repository is already Space-ready (the YAML header above declares
the Gradio SDK and `app.py` entry point). To publish later:

1. Create a new Space at <https://huggingface.co/new-space> with the
   **Gradio** SDK.
2. Push these files to the Space repository (`.cache/` and `.venv/` are
   git-ignored; the model downloads itself on first run).
3. The Space builds from `requirements.txt` and serves `app.py` — no code
   changes needed.

Nothing is published automatically; those steps are manual and optional.

---

**Raoud** · Decoding Data | Designing Intelligence
