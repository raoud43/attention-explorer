#!/usr/bin/env python3
"""
Interactive attention explorer (Gradio), fully bilingual.

English mode (default): every label, button, error message and number
is English, using ``sentence-transformers/all-MiniLM-L6-v2``.
Arabic mode: the entire interface switches to Arabic (RTL, Arabic-Indic
digits), using ``aubmindlab/bert-base-arabertv02`` (AraBERT v0.2).

Inference is the verified pure-NumPy BERT forward pass in
``attention_core.py`` -- no PyTorch, no hand-drawn numbers. Each model
loads lazily on first use in its language.

Run locally:
    pip install -r requirements.txt
    python app.py
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import gradio as gr

from attention_core import (
    MAX_TOKENS,
    MODELS,
    VIEW_ALL_AVERAGE,
    VIEW_LAYER_AVERAGE,
    VIEW_SINGLE,
    BertAttentionModel,
    InputError,
    detect_language,
    format_number,
    localize_digits,
    matrix_to_csv,
    render_heatmap,
    result_to_json,
    select_matrix,
    top_links,
)

EXAMPLES = {
    "en": [
        "The animal didn't cross the street because it was tired",
        "The trophy doesn't fit in the suitcase because it is too big.",
        "Sarah told Emma that she had won the award.",
        "The cat sat on the mat because it was warm.",
        "The bank approved the loan after reviewing the company's accounts.",
        "The chicken is ready to eat because it has been cooked slowly.",
    ],
    "ar": [
        "لم يعبر الحيوان الشارع لأنه كان متعبًا",
        "الكأس لا تتسع لها الحقيبة لأنها كبيرة جدًا",
        "قالت سارة لمنى إنها فازت بالجائزة",
        "جلست القطة على السجادة لأنها كانت دافئة",
        "وافق البنك على القرض بعد مراجعة حسابات الشركة",
        "الدجاجة جاهزة للأكل لأنها طُبخت ببطء",
    ],
}

# Default view per language. English: layer 4, head 2 is the strongest
# it -> animal head (disclosed in the UI). Arabic default is set from
# the strongest لأنه -> الحيوان head found in testing, also disclosed.
DEFAULTS = {
    "en": {"layers": 6, "heads": 12, "layer": 4, "head": 2},
    "ar": {"layers": 12, "heads": 12, "layer": 10, "head": 11},
}

PRONOUNS = {
    "en": ("it", "she", "he", "they"),
    "ar": ("لأنه", "لأنها", "إنها", "إنه", "هي", "هو", "هم"),
}

STRINGS = {
    "en": {
        "language_label": "Language",
        "language_choices": [("English", "en"), ("Arabic", "ar")],
        "kicker": "RAOUD · DECODING DATA | DESIGNING INTELLIGENCE",
        "title": "Where Does “It” Look?",
        "subtitle": (
            "An interactive explorer for <b>real Transformer attention</b>. "
            "Type a sentence, pick a layer and head — or average across "
            "heads — focus on a token, and see exactly where its "
            "representation looks. Every number comes from the model "
            "itself, extracted with a verified pure-NumPy forward pass."
        ),
        "sentence_label": "English sentence",
        "placeholder": "Type a sentence, e.g. The animal didn't cross "
                       "the street because it was tired.",
        "sentence_info": f"Up to {MAX_TOKENS} tokens (including "
                         "[CLS]/[SEP]) so the heatmap stays readable.",
        "examples_label": "Try an ambiguity",
        "view_label": "View",
        "view_info": "A single head can look dramatic; averages show the "
                     "model's overall behaviour.",
        "view_choices": [
            ("Single head", VIEW_SINGLE),
            ("Average of heads in one layer", VIEW_LAYER_AVERAGE),
            ("Average of all layers and heads", VIEW_ALL_AVERAGE),
        ],
        "layer_label": "Layer",
        "layer_info": "Used by single-head and layer-average views.",
        "head_label": "Head",
        "head_info": "Used by the single-head view. Default layer 4, "
                     "head 2 is where it → animal is strongest — "
                     "disclosed, not hidden.",
        "focus_label": "Focus token (highlighted row)",
        "focus_info": "Populated from your sentence after analysis. "
                      "Defaults to the first pronoun when possible.",
        "all_tokens": "All tokens (strongest links overall)",
        "hide_special": "Hide [CLS]/[SEP] in top links",
        "analyse": "Analyse attention",
        "downloads": "Download result (PNG · CSV · JSON)",
        "plot_label": "Attention heatmap",
        "error_label": "Error",
        "table_label": "Top attention links",
        "table_headers": ["Rank", "From (query)", "To (key)", "Weight"],
        "accordion": "How to read this — and its limits",
        "filenames": ("attention-heatmap.png", "attention-matrix.csv",
                      "attention-result.json"),
        "summary_tokens": "**{n} tokens** · view: **{view}** · model: `{model}`",
        "summary_token_list": "Tokens: ",
        "summary_focus": (
            "Focused row **`{token}`** attends most to **`{strongest}`** "
            "(weight **{weight}**). Each row sums to 1, so read a weight "
            "as that token's share of attention in this view."
        ),
        "unk_warning": (
            "⚠️ Some words became `[UNK]` (unknown to this model's "
            "vocabulary), so their rows are less meaningful. "
            "Try simpler wording."
        ),
        "footer": "**Raoud** · Decoding Data | Designing Intelligence · "
                  "Model: `{model}` · Pure-NumPy inference, verified "
                  "against the official ONNX export.",
        "how_to": """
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
predictions. Use this tool to inspect and teach — not as a causal account
of the model's decision. Selecting the single most interpretable head is
itself a form of cherry-picking, so this explorer always tells you which
view you are in.
""",
    },
    "ar": {
        "language_label": "اللغة",
        "language_choices": [("الإنجليزية", "en"), ("العربية", "ar")],
        "kicker": "Raoud · فكّ شفرة البيانات | تصميم الذكاء",
        "title": "أين ينظر الضمير؟",
        "subtitle": (
            "أداة تفاعلية لاستكشاف <b>انتباه المحوّلات الحقيقي</b>. "
            "اكتب جملة، واختر طبقة ورأسًا — أو متوسط الرؤوس — وركّز على "
            "رمز، وشاهد بالضبط أين ينظر تمثيله. كل رقم يأتي من النموذج "
            "نفسه، مستخرجًا بمرور أمامي موثّق بمكتبة NumPy فقط."
        ),
        "sentence_label": "الجملة العربية",
        "placeholder": "اكتب جملة، مثل: لم يعبر الحيوان الشارع لأنه كان متعبًا",
        "sentence_info": "حتى " + localize_digits(str(MAX_TOKENS), "ar")
                         + " رمزًا (بما فيها [CLS] و[SEP]) حتى تبقى "
                           "الخريطة الحرارية مقروءة.",
        "examples_label": "جرّب جملة غامضة",
        "view_label": "العرض",
        "view_info": "الرأس الواحد قد يبدو دراميًا؛ المتوسطات تُظهر سلوك "
                     "النموذج العام.",
        "view_choices": [
            ("رأس واحد", VIEW_SINGLE),
            ("متوسط رؤوس طبقة واحدة", VIEW_LAYER_AVERAGE),
            ("متوسط كل الطبقات والرؤوس", VIEW_ALL_AVERAGE),
        ],
        "layer_label": "الطبقة",
        "layer_info": "تُستخدم في عرضي الرأس الواحد ومتوسط الطبقة.",
        "head_label": "الرأس",
        "head_info": "يُستخدم في عرض الرأس الواحد. الافتراضي: الطبقة "
                     "١٠، الرأس ١١، حيث «لأنه ← الحيوان» أقوى ما تكون "
                     "(٠٫٣٦ مقابل ٠٫٠٤ لـ«الشارع») — مُعلن عنه صراحة، "
                     "لا مخفي.",
        "focus_label": "الرمز المركّز عليه (الصف المظلَّل)",
        "focus_info": "يُملأ من جملتك بعد التحليل. يختار أول ضمير "
                      "تلقائيًا عندما يكون ذلك ممكنًا.",
        "all_tokens": "كل الرموز (أقوى الروابط عمومًا)",
        "hide_special": "إخفاء [CLS] و[SEP] من أقوى الروابط",
        "analyse": "حلّل الانتباه",
        "downloads": "تنزيل النتيجة (PNG · CSV · JSON)",
        "plot_label": "خريطة الانتباه الحرارية",
        "error_label": "خطأ",
        "table_label": "أقوى روابط الانتباه",
        "table_headers": ["الترتيب", "من (الاستعلام)", "إلى (المفتاح)", "الوزن"],
        "accordion": "كيف تقرأ هذا — وحدوده",
        "filenames": ("خريطة-الانتباه.png", "مصفوفة-الانتباه.csv",
                      "نتيجة-الانتباه.json"),
        "summary_tokens": "**{n} رمزًا** · العرض: **{view}** · النموذج: `{model}`",
        "summary_token_list": "الرموز: ",
        "summary_focus": (
            "الصف المركّز عليه **`{token}`** ينتبه أكثر ما ينتبه إلى "
            "**`{strongest}`** (الوزن **{weight}**). مجموع كل صف يساوي "
            "١، فاقرأ الوزن بوصفه حصة ذلك الرمز من الانتباه في هذا العرض."
        ),
        "unk_warning": (
            "⚠️ بعض الكلمات أصبحت `[UNK]` (غير معروفة في قاموس هذا "
            "النموذج)، لذا صفوفها أقل معنى. جرّب صياغة أبسط."
        ),
        "footer": "**Raoud** · فكّ شفرة البيانات | تصميم الذكاء · "
                  "النموذج: `{model}` · استدلال بمكتبة NumPy فقط، "
                  "موثّق مقابل التصدير الرسمي.",
        "how_to": """
### كيف تقرأ هذه الخريطة الحرارية

- كل **صف** رمز يطرح سؤالًا (الاستعلام)، وكل **عمود** رمز يمكنه النظر
  إليه (المفتاح). الأزرق الأغمق يعني انتباهًا أكبر.
- مجموع كل صف يساوي **١**، فالخلية هي *حصة* ذلك الرمز من الانتباه في
  العرض المختار؛ فمثلًا وزن ٠٫٥٠ يعني أن نصف انتباه الرمز في ذلك الرأس
  يقع على الرمز الآخر.
- الرؤوس المختلفة تتعلّم وظائف مختلفة: بعضها يتتبّع النحو، وبعضها
  الموضع، وبعضها يحلّ الضمائر. قارن رأسًا واحدًا بـ**متوسط كل الرؤوس**
  لترى كم يمكن لرأس درامي واحد أن يضلّل.
- الرمزان `[CLS]` و`[SEP]` خاصان بالبداية والنهاية؛ رؤوس كثيرة تركن
  انتباهها عليهما، ولذلك يمكن لجدول أقوى الروابط إخفاؤهما.
- قبل التحليل تُحذف علامات التشكيل والتطويل من الجملة العربية، لأن
  النموذج تدرّب على نص بلا تشكيل.

### الانتباه ليس تفسيرًا

الوزن العالي يُظهر أين *يمكن* أن تتدفق المعلومات، لا برهانًا على *لماذا*
قرّر النموذج. فقد أظهر جاين ووالاس (٢٠١٩) في بحث «الانتباه ليس تفسيرًا»
أن أنماط انتباه مختلفة جدًا قد تعطي تنبؤات شبه متماثلة. استخدم هذه
الأداة للفحص والتعليم، لا بوصفها تفسيرًا سببيًا لقرار النموذج. واختيار
الرأس الأكثر قابلية للتفسير وحده صورة من انتقاء النتائج، ولذلك تخبرك
هذه الأداة دائمًا بالعرض الذي أنت فيه.
""",
    },
}

_models: dict[str, BertAttentionModel] = {}
_model_lock = threading.Lock()


def get_model(language: str) -> BertAttentionModel:
    """Load each language's weights once, lazily (Arabic is ~543 MB)."""
    with _model_lock:
        if language not in _models:
            _models[language] = BertAttentionModel(language)
    return _models[language]


def _focus_choices(tokens: list[str], language: str) -> list[str]:
    return [STRINGS[language]["all_tokens"]] + [
        f"{localize_digits(str(i), language)} · {token}"
        for i, token in enumerate(tokens)
    ]


def _parse_focus(focus: str | None, tokens: list[str],
                 language: str) -> int | None:
    if not focus or focus == STRINGS[language]["all_tokens"]:
        return None
    head = str(focus).split("·")[0].strip()
    head = "".join(
        str("٠١٢٣٤٥٦٧٨٩".index(ch)) if ch in "٠١٢٣٤٥٦٧٨٩" else ch
        for ch in head
    )
    try:
        index = int(head)
    except ValueError:
        return None
    expected = f"{localize_digits(str(index), language)} · {tokens[index]}" \
        if 0 <= index < len(tokens) else None
    return index if focus == expected else None


def _default_focus(tokens: list[str], language: str) -> int | None:
    for pronoun in PRONOUNS[language]:
        if pronoun in tokens:
            return tokens.index(pronoun)
    return None


def run_analysis(language, sentence, view, layer, head, focus, hide_special):
    """Gradio handler: plot, table, summary, downloads, focus update."""
    import matplotlib.pyplot as plt

    strings = STRINGS[language]
    try:
        result = get_model(language).analyse(sentence or "")
        matrix, view_description = select_matrix(
            result.attentions, view, int(layer) - 1, int(head) - 1,
            language=language,
        )
    except InputError as error:
        # Inline localized message instead of gr.Error, whose toast title
        # stays in the browser locale and would mix languages.
        return (
            None,
            "",
            f"**{strings['error_label']}:** {error}",
            [],
            gr.update(),
        )

    tokens = result.tokens
    focus_index = _parse_focus(focus, tokens, language)
    if focus_index is None and focus not in (None, strings["all_tokens"]):
        focus_index = _default_focus(tokens, language)
    focus_value = (
        strings["all_tokens"] if focus_index is None
        else f"{localize_digits(str(focus_index), language)} · "
             f"{tokens[focus_index]}"
    )

    links = top_links(
        tokens, matrix, focus_index=focus_index, limit=10,
        hide_special=bool(hide_special),
    )
    headers = strings["table_headers"]
    rows = [
        "| " + " | ".join(headers) + " |",
        "| --- | --- | --- | --- |",
    ]
    for rank, link in enumerate(links, start=1):
        rows.append(
            "| {} | {} | {} | {} |".format(
                localize_digits(str(rank), language),
                link["from_token"].replace("|", "\\|"),
                link["to_token"].replace("|", "\\|"),
                format_number(link["weight"], language, places=4),
            )
        )
    table = "\n".join(rows)

    plt.close("all")
    figure = render_heatmap(
        tokens, matrix,
        sentence=result.sentence,
        view_description=view_description,
        focus_index=focus_index,
        language=language,
        model_id=result.model_id,
    )

    out_dir = Path(tempfile.mkdtemp(prefix="attention-explorer-"))
    png_name, csv_name, json_name = strings["filenames"]
    png_path = out_dir / png_name
    figure.savefig(png_path, facecolor=figure.get_facecolor())
    csv_path = out_dir / csv_name
    csv_path.write_text(matrix_to_csv(tokens, matrix), encoding="utf-8")
    json_path = out_dir / json_name
    json_path.write_text(
        result_to_json(result, matrix, view_description, links),
        encoding="utf-8",
    )

    summary_lines = [
        strings["summary_tokens"].format(
            n=localize_digits(str(len(tokens)), language),
            view=view_description,
            model=result.model_id,
        ),
        "",
        strings["summary_token_list"]
        + " · ".join(f"`{token}`" for token in tokens),
    ]
    if focus_index is not None:
        row = matrix[focus_index]
        strongest = int(row.argmax())
        summary_lines += [
            "",
            strings["summary_focus"].format(
                token=tokens[focus_index],
                strongest=tokens[strongest],
                weight=format_number(float(row[strongest]), language),
            ),
        ]
    if "[UNK]" in tokens:
        summary_lines += ["", strings["unk_warning"]]

    return (
        str(png_path),
        table,
        "\n".join(summary_lines),
        [str(png_path), str(csv_path), str(json_path)],
        gr.update(choices=_focus_choices(tokens, language), value=focus_value),
    )


CSS = """
.gradio-container { background: #F5F4F0 !important; }
.gradio-container:has(#dir-marker[data-dir="rtl"]) { direction: rtl; }
.gradio-container:has(#dir-marker[data-dir="rtl"]) #brand-header {
  text-align: right;
}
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


def _header_html(language: str) -> str:
    strings = STRINGS[language]
    direction = "rtl" if language == "ar" else "ltr"
    return f"""
<div id="dir-marker" data-dir="{direction}"></div>
<div id="brand-header">
  <div class="kicker">{strings["kicker"]}</div>
  <h1>{strings["title"]}</h1>
  <p>{strings["subtitle"]}</p>
  <hr id="brand-rule">
</div>
"""


def _number_choices(count: int, language: str):
    return [
        (localize_digits(str(i), language), i) for i in range(1, count + 1)
    ]


ROYAL_HUE = gr.themes.Color(
    name="royal",
    c50="#EEF0FF", c100="#DCE0FF", c200="#B9C0FF", c300="#8F9BFF",
    c400="#5B6BFF", c500="#1512D3", c600="#1210B8", c700="#0E0D96",
    c800="#0A0A5C", c900="#070742", c950="#04032A",
)


def build_app() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue=ROYAL_HUE, neutral_hue="stone")
    en = STRINGS["en"]
    with gr.Blocks(title="Where Does “It” Look? — Attention Explorer",
                   theme=theme, css=CSS) as demo:
        header = gr.HTML(_header_html("en"))
        language = gr.Radio(
            choices=en["language_choices"], value="en",
            label=en["language_label"],
        )

        with gr.Row():
            with gr.Column(scale=2):
                sentence = gr.Textbox(
                    label=en["sentence_label"],
                    value=EXAMPLES["en"][0],
                    placeholder=en["placeholder"],
                    info=en["sentence_info"],
                    lines=2,
                )
                examples_label = gr.Markdown(f"**{en['examples_label']}**")
                example_buttons = [
                    gr.Button(example, size="sm")
                    for example in EXAMPLES["en"]
                ]
                view = gr.Radio(
                    choices=en["view_choices"], value=VIEW_SINGLE,
                    label=en["view_label"], info=en["view_info"],
                )
                with gr.Row():
                    layer = gr.Dropdown(
                        choices=_number_choices(DEFAULTS["en"]["layers"], "en"),
                        value=DEFAULTS["en"]["layer"],
                        label=en["layer_label"], info=en["layer_info"],
                    )
                    head = gr.Dropdown(
                        choices=_number_choices(DEFAULTS["en"]["heads"], "en"),
                        value=DEFAULTS["en"]["head"],
                        label=en["head_label"], info=en["head_info"],
                    )
                focus = gr.Dropdown(
                    choices=[en["all_tokens"], "10 · it"], value="10 · it",
                    label=en["focus_label"], info=en["focus_info"],
                )
                hide_special = gr.Checkbox(
                    value=True, label=en["hide_special"],
                )
                analyse_button = gr.Button(en["analyse"], variant="primary")
                downloads = gr.File(
                    label=en["downloads"], file_count="multiple",
                    interactive=False,
                )

            with gr.Column(scale=3):
                plot = gr.Image(label=en["plot_label"], type="filepath",
                                interactive=False, show_download_button=False,
                                show_share_button=False)
                summary = gr.Markdown()
                table_label = gr.Markdown(f"**{en['table_label']}**")
                table = gr.Markdown()

        with gr.Accordion(en["accordion"], open=False) as accordion:
            how_to = gr.Markdown(en["how_to"])

        footer = gr.Markdown(
            en["footer"].format(model=MODELS["en"]["model_id"])
        )

        inputs = [language, sentence, view, layer, head, focus, hide_special]
        outputs = [plot, table, summary, downloads, focus]

        def switch_language(new_language, current_sentence=None,
                            keep_sentence=False):
            """Rewrite every visible string in the chosen language."""
            strings = STRINGS[new_language]
            defaults = DEFAULTS[new_language]
            sentence_value = (
                current_sentence if keep_sentence and current_sentence
                else EXAMPLES[new_language][0]
            )
            return (
                gr.update(value=_header_html(new_language)),
                gr.update(choices=strings["language_choices"],
                          value=new_language,
                          label=strings["language_label"]),
                gr.update(value=sentence_value,
                          label=strings["sentence_label"],
                          placeholder=strings["placeholder"],
                          info=strings["sentence_info"]),
                gr.update(value=f"**{strings['examples_label']}**"),
                *[
                    gr.update(value=example)
                    for example in EXAMPLES[new_language]
                ],
                gr.update(choices=strings["view_choices"],
                          label=strings["view_label"],
                          info=strings["view_info"]),
                gr.update(
                    choices=_number_choices(defaults["layers"], new_language),
                    value=defaults["layer"],
                    label=strings["layer_label"], info=strings["layer_info"],
                ),
                gr.update(
                    choices=_number_choices(defaults["heads"], new_language),
                    value=defaults["head"],
                    label=strings["head_label"], info=strings["head_info"],
                ),
                gr.update(choices=[strings["all_tokens"]],
                          value=strings["all_tokens"],
                          label=strings["focus_label"],
                          info=strings["focus_info"]),
                gr.update(label=strings["hide_special"]),
                gr.update(value=strings["analyse"]),
                gr.update(label=strings["downloads"]),
                gr.update(value=None, label=strings["plot_label"]),
                gr.update(value=f"**{strings['table_label']}**"),
                gr.update(value=""),
                gr.update(value=""),
                gr.update(value=[]),
                gr.update(label=strings["accordion"]),
                gr.update(value=strings["how_to"]),
                gr.update(value=strings["footer"].format(
                    model=MODELS[new_language]["model_id"])),
            )

        switch_outputs = [
            header, language, sentence, examples_label, *example_buttons,
            view, layer, head, focus, hide_special, analyse_button,
            downloads, plot, table_label, table, summary, downloads,
            accordion, how_to, footer,
        ]

        language.change(
            lambda lang: switch_language(lang),
            inputs=[language], outputs=switch_outputs,
        ).then(run_analysis, inputs=inputs, outputs=outputs)

        def maybe_switch_for_sentence(lang, text):
            detected = detect_language(text or "")
            if detected != lang:
                return switch_language(detected, text, keep_sentence=True)
            return switch_language(lang, text, keep_sentence=True)

        sentence.submit(
            maybe_switch_for_sentence, inputs=[language, sentence],
            outputs=switch_outputs,
        ).then(run_analysis, inputs=inputs, outputs=outputs)

        for button in example_buttons:
            button.click(
                lambda example: example, inputs=[button],
                outputs=[sentence],
            ).then(run_analysis, inputs=inputs, outputs=outputs)

        analyse_button.click(run_analysis, inputs=inputs, outputs=outputs)
        # .input fires only on user interaction, so updating the focus
        # dropdown from inside the handler cannot retrigger it.
        for control in (view, layer, head, focus, hide_special):
            control.input(run_analysis, inputs=inputs, outputs=outputs)
        demo.load(run_analysis, inputs=inputs, outputs=outputs)

    return demo


if __name__ == "__main__":
    build_app().launch()
