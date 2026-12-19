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

import base64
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
    "en": {"layers": 6, "heads": 12, "layer": 4, "head": 2,
           "focus_choice": "10 · it"},
    "ar": {"layers": 12, "heads": 12, "layer": 10, "head": 11,
           "focus_choice": "٥ · لأنه"},
}

PRONOUNS = {
    "en": ("it", "she", "he", "they"),
    "ar": ("لأنه", "لأنها", "إنها", "إنه", "هي", "هو", "هم"),
}

STRINGS = {
    "en": {
        "language_label": "Language",
        "language_choices": [("English", "en"), ("Arabic", "ar")],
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
        "downloads": "Download result",
        "download_labels": ("Download image (PNG)", "Download table (CSV)",
                            "Download data (JSON)"),
        "plot_label": "Attention heatmap",
        "error_label": "Error",
        "table_label": "Top attention links",
        "table_headers": ["Rank", "From (query)", "To (key)", "Weight"],
        "accordion": "Deeper dive: reading the heatmap and its limits",
        "advanced": "Advanced options (for the curious)",
        "guide_html": """
<div class="guide-card" dir="ltr">
  <div class="guide-title">How to read the heatmap — 3 steps</div>
  <ol class="guide-steps">
    <li><b>Pick a row.</b> Each row is a word asking: what should I
    focus on to understand myself?</li>
    <li><b>Follow the columns.</b> Each column is a word it can look at.</li>
    <li><b>Check colour and number.</b> Darker cell + bigger number =
    stronger attention.</li>
  </ol>
  <p class="guide-example">In our sentence, the <b>it</b> row focuses on
  <b>animal</b> with strength <b>0.66</b>, and on <b>street</b> with only
  <b>0.05</b> — the model understood that “it” means the animal, not the
  street.</p>
  <p class="guide-benefit"><b>Why try it?</b> See for yourself how the
  model resolves pronouns and ambiguous words, compare one head against
  the average of all heads, and test your own sentences. One warning:
  attention is a clue, not proof of why the model decided.</p>
</div>
""",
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
        "title": "لمن يعود الضمير؟",
        "subtitle": (
            "جرّب بنفسك كيف «ينتبه» نموذج ذكاء اصطناعي لكلمات الجملة. "
            "اكتب أي جملة واضغط «حلّل الانتباه»، وستظهر لك خريطة توضّح: "
            "كل كلمة على أيّ كلمات ركّزت، وبأي قوة. كل الأرقام حقيقية "
            "ومأخوذة من النموذج نفسه."
        ),
        "sentence_label": "اكتب جملتك هنا",
        "placeholder": "مثال: لم يعبر الحيوان الشارع لأنه كان متعبًا",
        "sentence_info": "جملة قصيرة تكفي؛ الحد الأقصى "
                         + localize_digits(str(MAX_TOKENS), "ar")
                         + " رمزًا حتى تبقى الخريطة واضحة وسهلة القراءة.",
        "examples_label": "أو جرّب واحدة من هذه الجمل",
        "view_label": "طريقة العرض",
        "view_info": "رأس واحد قد يعطيك صورة لافتة، أما المتوسط فيعطيك "
                     "الصورة العامة للنموذج.",
        "view_choices": [
            ("رأس انتباه واحد", VIEW_SINGLE),
            ("متوسط رؤوس طبقة واحدة", VIEW_LAYER_AVERAGE),
            ("متوسط كل الطبقات والرؤوس", VIEW_ALL_AVERAGE),
        ],
        "layer_label": "الطبقة",
        "layer_info": "تعمل مع عرض «رأس انتباه واحد» وعرض «متوسط رؤوس "
                      "طبقة واحدة».",
        "head_label": "رأس الانتباه",
        "head_info": "يعمل مع عرض «رأس انتباه واحد». اخترنا لك مبدئيًا "
                     "الطبقة ١٠ والرأس ١١ لأن علاقة «لأنه ← الحيوان» "
                     "تظهر فيهما بأوضح صورة (٠٫٣٦ مقابل ٠٫٠٤ للشارع)، "
                     "ونقول ذلك بصراحة بدل إخفائه.",
        "focus_label": "الكلمة التي نركّز عليها (صفّها مظلَّل)",
        "focus_info": "بعد التحليل تستطيع اختيار أي كلمة من الجملة، "
                      "ونختار لك الضمير تلقائيًا إن وُجد.",
        "all_tokens": "كل الكلمات (أقوى العلاقات في الجملة كلها)",
        "hide_special": "إخفاء رمزي البداية والنهاية [CLS] و[SEP] من "
                        "أقوى العلاقات",
        "analyse": "حلّل الانتباه",
        "downloads": "حمّل النتيجة",
        "download_labels": ("حمّل الصورة (PNG)", "حمّل الجدول (CSV)",
                            "حمّل البيانات (JSON)"),
        "plot_label": "خريطة الانتباه: كل كلمة على أيّ كلمات ركّزت؟",
        "error_label": "خطأ",
        "table_label": "أقوى العلاقات بين الكلمات",
        "table_headers": ["الترتيب", "الكلمة التي تنتبه",
                          "الكلمة التي تنتبه إليها", "قوة الانتباه"],
        "accordion": "شرح أعمق: كيف تقرأ الخريطة؟ وما حدودها؟",
        "advanced": "خيارات متقدمة (لمن يحب التعمّق)",
        "guide_html": """
<div class="guide-card" dir="rtl">
  <div class="guide-title">كيف تقرأ الخريطة؟ ثلاث خطوات فقط</div>
  <div class="guide-steps">
    <p><b>١- اختر صفًّا.</b> كل صف هو كلمة «تسأل»: على ماذا أركّز حتى
    أفهم معناي؟</p>
    <p><b>٢- تتبّع الأعمدة.</b> كل عمود هو كلمة يمكن أن تنتبه إليها
    الكلمة الأولى.</p>
    <p><b>٣- انظر إلى اللون والرقم.</b> كلما غمق اللون وكبر الرقم، كان
    الانتباه أقوى.</p>
  </div>
  <p class="guide-example">في جملتنا: صف «لأنه» يركّز على «الحيوان»
  بقوة <b>٠٫٣٦</b>، وعلى «الشارع» بقوة <b>٠٫٠٤</b> فقط. أي إن النموذج
  فهم أن «لأنه» تعود على الحيوان، لا على الشارع.</p>
  <p class="guide-benefit"><b>وما الفائدة من التجربة؟</b> ترى بنفسك كيف
  يحسم النموذج معنى الضمائر والكلمات الغامضة، وتقارن بين رأس واحد
  ومتوسط الرؤوس كلها، وتختبر جملك أنت. تنبيه مهم: الانتباه دليل
  يرشدك، وليس برهانًا قاطعًا على سبب قرار النموذج.</p>
</div>
""",
        "filenames": ("خريطة-الانتباه.png", "مصفوفة-الانتباه.csv",
                      "نتيجة-الانتباه.json"),
        "summary_tokens": "**{n} رمزًا** · طريقة العرض: **{view}** · "
                          "النموذج: `{model}`",
        "summary_token_list": "الكلمات والرموز كما رآها النموذج: ",
        "summary_focus": (
            "كلمة **`{token}`** ركّزت أكثر ما ركّزت على **`{strongest}`** "
            "بقوة **{weight}**. مجموع كل صف يساوي ١، فهذا الرقم يعني حصة "
            "هذه الكلمة من انتباه «{token}» في هذا العرض."
        ),
        "unk_warning": (
            "⚠️ بعض الكلمات غير موجودة في قاموس النموذج فظهرت `[UNK]`، "
            "ونتائجها أقل دقة. جرّب كلمات أبسط أو صياغة أخرى."
        ),
        "footer": "**رؤود** · أقرأ البيانات… وأصمّم الذكاء · النموذج: "
                  "`{model}` · الأرقام مستخرجة من النموذج نفسه بحساب موثّق.",
        "how_to": """
### كيف تقرأ الخريطة؟

- تخيّل أن كل كلمة في الجملة تسأل: «ما الكلمات التي أحتاجها حتى أفهم
  معناي؟» صفّ الكلمة في الخريطة هو إجابة النموذج عن هذا السؤال، وكل
  عمود كلمة يمكن أن تنتبه إليها.
- مجموع كل صف يساوي **١**، فالرقم في أي خلية هو حصة تلك الكلمة من
  انتباه كلمة الصف. فإذا رأيت ٠٫٥٠ فمعناه أن نصف انتباهها ذهب إلى تلك
  الكلمة وحدها.
- للنموذج رؤوس انتباه كثيرة، ولكل رأس «اهتمام» مختلف: بعضها يتابع
  ترتيب الكلمات، وبعضها العلاقات النحوية، وبعضها يربط الضمير بصاحبه.
  جرّب أن تقارن رأسًا واحدًا بمتوسط الرؤوس كلها؛ سترى أن الرأس الواحد
  قد يرسم صورة درامية لا تمثّل النموذج كله.
- الرمزان `[CLS]` و`[SEP]` علامتا بداية الجملة ونهايتها، وكثير من
  الرؤوس «تركن» انتباهها عندهما، لذلك تستطيع إخفاءهما من جدول أقوى
  العلاقات.
- ملحوظة صغيرة: نحذف علامات التشكيل والتطويل من جملتك قبل التحليل،
  لأن النموذج تدرّب على نص عربي بلا تشكيل.

### الانتباه دليل… وليس برهانًا

حين ترى انتباهًا قويًا بين كلمتين، فهذا يعني أن المعلومات تستطيع
المرور بينهما، لا أن هذا هو سبب قرار النموذج حتمًا. فقد بيّن بحث
مشهور سنة ٢٠١٩ بعنوان «الانتباه ليس تفسيرًا» أن أنماط انتباه مختلفة
جدًا قد تؤدي إلى نتائج متشابهة. فاستخدم هذه الأداة لتفهم وتجرّب
وتعلّم، لا لتجزم بسبب قرار النموذج. وانتبه أيضًا: نحن اخترنا لك
مبدئيًا الرأس الذي تظهر فيه العلاقة بأوضح صورة، وهذا اختيار مقصود
نعلنه لك، ولهذا تستطيع دائمًا التبديل إلى المتوسط لترى الصورة كاملة.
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

    # Defensive: a stale event (e.g. a control firing while the UI is
    # mid-switch) can arrive with the previous language but the new
    # sentence/layer defaults, which used to flash an English
    # "Layer must be between 1 and 6" error in Arabic mode. When the
    # sentence script clearly belongs to the other language, trust it
    # and fall back to that language's defaults if out of range.
    if sentence and sentence.strip():
        detected = detect_language(sentence)
        if detected != language:
            language = detected
            defaults = DEFAULTS[language]
            if not 1 <= int(layer) <= defaults["layers"]:
                layer, head, focus = (defaults["layer"],
                                      defaults["head"], None)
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
            None,
            None,
            None,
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
        str(png_path),
        str(csv_path),
        str(json_path),
        gr.update(choices=_focus_choices(tokens, language), value=focus_value),
    )


CSS = """
.gradio-container { background: #F5F4F0 !important; }
#brand-header { text-align: left; padding: 2px 2px 0 2px; }
#brand-header h1 {
  color: #0A0A5C; font-size: 34px; line-height: 1.1; margin: 4px 0 6px 0;
  font-weight: 900;
}
#brand-header p { color: #2A2A6E; font-size: 15px; max-width: 920px; margin: 0; }
#brand-rule { border: none; border-top: 4px solid #40E0C4; margin: 8px 0 2px 0; }
button.primary { background: #1512D3 !important; border-color: #1512D3 !important;
  font-size: 17px !important; font-weight: 800 !important; padding: 12px !important; }
.gradio-container .info, .gradio-container [data-testid="block-info"] {
  color: #4A4A8A !important;
}
footer { display: none !important; }
.guide-card {
  background: #FFFFFF; border: 2px solid #1512D3; border-radius: 14px;
  padding: 14px 18px 10px 18px; color: #0A0A5C;
}
.guide-title { font-size: 19px; font-weight: 900; color: #1512D3; margin-bottom: 8px; }
.guide-steps { margin: 0 0 10px 0; padding-inline-start: 22px; font-size: 15px; line-height: 1.65; }
.guide-steps li { margin-bottom: 4px; }
.guide-example {
  background: #EEF0FF; border-radius: 10px; padding: 10px 12px;
  font-size: 15px; line-height: 1.65; margin: 0 0 10px 0;
}
.guide-benefit { font-size: 15px; line-height: 1.65; margin: 0 0 6px 0; }
.prose table { width: 100%; }
.prose th, .prose td { text-align: left; }

/* True RTL: Gradio stamps dir="ltr" on every block, overriding the
   container direction, so force RTL on the whole Arabic subtree. */
.gradio-container:has(#dir-marker[data-dir="rtl"]),
.gradio-container:has(#dir-marker[data-dir="rtl"]) * {
  direction: rtl !important;
}
.gradio-container:has(#dir-marker[data-dir="rtl"]) #brand-header,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose p,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose li,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose h1,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose h2,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose h3,
.gradio-container:has(#dir-marker[data-dir="rtl"]) label,
.gradio-container:has(#dir-marker[data-dir="rtl"]) [data-testid="block-info"],
.gradio-container:has(#dir-marker[data-dir="rtl"]) textarea,
.gradio-container:has(#dir-marker[data-dir="rtl"]) input,
.gradio-container:has(#dir-marker[data-dir="rtl"]) button {
  text-align: right !important;
}
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose th,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose td {
  text-align: right !important;
}
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose ul,
.gradio-container:has(#dir-marker[data-dir="rtl"]) .prose ol {
  padding-right: 22px !important; padding-left: 0 !important;
}
.gradio-container:has(#dir-marker[data-dir="rtl"]) code {
  direction: ltr !important; unicode-bidi: embed;
}
.guide-card[dir="rtl"] .guide-steps { list-style-type: arabic-indic; }
.gradio-container:has(#dir-marker[data-dir="rtl"]) [data-testid="block-label"] {
  left: auto !important; right: 8px !important;
}
@media (max-width: 640px) {
  #brand-header h1 { font-size: 27px; }
  #brand-header p { font-size: 14px; }
}
/* Arabic mode typeface: 29LT Riwaya (same font as Raoud's Tawalla). */
.gradio-container:has(#dir-marker[data-dir="rtl"]),
.gradio-container:has(#dir-marker[data-dir="rtl"]) * {
  font-family: "29LT Riwaya", "Noto Naskh Arabic", sans-serif !important;
  font-synthesis: weight style;
}
.gradio-container:has(#dir-marker[data-dir="rtl"]) code {
  font-family: ui-monospace, monospace !important;
}
/* Language toggle: globe icon pill in the top corner. */
#lang-toggle { min-width: 0 !important; width: auto !important;
  flex: 0 0 auto !important; }
#lang-toggle button {
  border: 2px solid #1512D3 !important; border-radius: 999px !important;
  background: #FFFFFF !important; color: #1512D3 !important;
  font-weight: 800 !important; font-size: 15px !important;
  padding: 6px 14px !important; box-shadow: none !important;
  display: inline-flex !important; align-items: center; gap: 7px;
}
#lang-toggle button:hover { background: #EEF0FF !important; }
#lang-toggle button img { width: 22px !important; height: 22px !important; }
#lang-toggle-wrap { display: flex; justify-content: flex-end;
  align-items: flex-start; padding-top: 4px; }
.gradio-container:has(#dir-marker[data-dir="rtl"]) #lang-toggle-wrap {
  justify-content: flex-start;
}
#lang-toggle { position: relative; }
#lang-toggle::after {
  content: "Switch to Arabic"; position: absolute; top: calc(100% + 6px);
  inset-inline-end: 0; background: #0A0A5C; color: #F5F4F0;
  font-size: 12px; font-weight: 700; padding: 4px 10px;
  border-radius: 8px; white-space: nowrap; opacity: 0;
  pointer-events: none; transition: opacity .15s; z-index: 50;
}
.gradio-container:has(#dir-marker[data-dir="rtl"]) #lang-toggle::after {
  content: "التبديل إلى الإنجليزية";
}
#lang-toggle:hover::after { opacity: 1; }
"""
# The @font-face rule is built at runtime from the bundled font file so
# it works identically locally and on Hugging Face Spaces.
def _font_face_css() -> str:
    font_path = Path(__file__).parent / "fonts" / "29LT-Riwaya.ttf"
    try:
        encoded = base64.b64encode(font_path.read_bytes()).decode("ascii")
    except OSError:
        return ""
    return (
        "@font-face { font-family: '29LT Riwaya'; "
        f"src: url(data:font/ttf;base64,{encoded}) format('truetype'); "
        "font-weight: 400 900; font-style: normal; font-display: swap; }"
    )


CSS = _font_face_css() + CSS


def _header_html(language: str) -> str:
    strings = STRINGS[language]
    direction = "rtl" if language == "ar" else "ltr"
    return f"""
<div id="dir-marker" data-dir="{direction}"></div>
<div id="brand-header">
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
        language = gr.State("en")
        with gr.Row():
            with gr.Column(scale=10):
                header = gr.HTML(_header_html("en"))
            with gr.Column(scale=1, min_width=120,
                           elem_id="lang-toggle-wrap"):
                lang_toggle = gr.Button(
                    "ع / A", size="sm",
                    icon=str(Path(__file__).parent / "assets"
                             / "language-icon.svg"),
                    elem_id="lang-toggle",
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
                analyse_button = gr.Button(en["analyse"], variant="primary")
                examples_label = gr.Markdown(f"**{en['examples_label']}**")
                example_buttons = [
                    gr.Button(example, size="sm")
                    for example in EXAMPLES["en"]
                ]
                with gr.Accordion(en["advanced"], open=False) as advanced:
                    view = gr.Radio(
                        choices=en["view_choices"], value=VIEW_SINGLE,
                        label=en["view_label"], info=en["view_info"],
                    )
                    with gr.Row():
                        layer = gr.Dropdown(
                            choices=_number_choices(
                                DEFAULTS["en"]["layers"], "en"),
                            value=DEFAULTS["en"]["layer"],
                            label=en["layer_label"], info=en["layer_info"],
                        )
                        head = gr.Dropdown(
                            choices=_number_choices(
                                DEFAULTS["en"]["heads"], "en"),
                            value=DEFAULTS["en"]["head"],
                            label=en["head_label"], info=en["head_info"],
                        )
                    focus = gr.Dropdown(
                        choices=[en["all_tokens"], "10 · it"],
                        value="10 · it",
                        label=en["focus_label"], info=en["focus_info"],
                        allow_custom_value=True,
                    )
                    hide_special = gr.Checkbox(
                        value=True, label=en["hide_special"],
                    )

            with gr.Column(scale=3):
                guide = gr.HTML(en["guide_html"])
                plot_label = gr.Markdown(f"**{en['plot_label']}**")
                plot = gr.Image(label=en["plot_label"], show_label=False,
                                type="filepath", height=600,
                                interactive=False, show_download_button=False,
                                show_share_button=False)
                summary = gr.Markdown()
                table_label = gr.Markdown(f"**{en['table_label']}**")
                table = gr.Markdown()
                downloads_label = gr.Markdown(f"**{en['downloads']}**")
                with gr.Row():
                    download_png = gr.DownloadButton(
                        en["download_labels"][0], size="sm")
                    download_csv = gr.DownloadButton(
                        en["download_labels"][1], size="sm")
                    download_json = gr.DownloadButton(
                        en["download_labels"][2], size="sm")

        with gr.Accordion(en["accordion"], open=False) as accordion:
            how_to = gr.Markdown(en["how_to"])

        footer = gr.Markdown(
            en["footer"].format(model=MODELS["en"]["model_id"])
        )

        inputs = [language, sentence, view, layer, head, focus, hide_special]
        outputs = [plot, table, summary, download_png, download_csv,
                   download_json, focus]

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
                # gr.State outputs must be plain values: returning
                # gr.update(value=...) here silently left the state at
                # "en", so toggling back to English did nothing and
                # later runs validated Arabic layer 10 / localized
                # errors against the English model and strings.
                new_language,
                gr.update(value="ع / A"),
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
                          value=VIEW_SINGLE,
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
                gr.update(
                    choices=[strings["all_tokens"],
                             defaults["focus_choice"]],
                    value=defaults["focus_choice"],
                    label=strings["focus_label"],
                    info=strings["focus_info"]),
                gr.update(value=True, label=strings["hide_special"]),
                gr.update(value=strings["analyse"]),
                gr.update(label=strings["advanced"]),
                gr.update(value=strings["guide_html"]),
                gr.update(value=f"**{strings['plot_label']}**"),
                gr.update(value=None),
                gr.update(value=f"**{strings['table_label']}**"),
                gr.update(value=""),
                gr.update(value=""),
                gr.update(value=f"**{strings['downloads']}**"),
                gr.update(value=None, label=strings["download_labels"][0]),
                gr.update(value=None, label=strings["download_labels"][1]),
                gr.update(value=None, label=strings["download_labels"][2]),
                gr.update(label=strings["accordion"]),
                gr.update(value=strings["how_to"]),
                gr.update(value=strings["footer"].format(
                    model=MODELS[new_language]["model_id"])),
            )

        switch_outputs = [
            header, language, lang_toggle, sentence, examples_label,
            *example_buttons,
            view, layer, head, focus, hide_special, analyse_button,
            advanced, guide, plot_label, plot, table_label, table, summary,
            downloads_label, download_png, download_csv, download_json,
            accordion, how_to, footer,
        ]

        def switch_and_analyse(new_language, current_sentence=None,
                               keep_sentence=False):
            """Yield the UI switch first, then the analysis result.

            A .then() chain raced (old language, new layer defaults),
            and gr.State.change does not fire, so one generator handler
            does both steps in order.
            """
            updates = list(switch_language(
                new_language, current_sentence, keep_sentence))
            yield tuple(updates)
            sentence_value = (
                current_sentence if keep_sentence and current_sentence
                else EXAMPLES[new_language][0]
            )
            defaults = DEFAULTS[new_language]
            analysis = run_analysis(
                new_language, sentence_value, VIEW_SINGLE,
                defaults["layer"], defaults["head"],
                defaults["focus_choice"], True,
            )
            for component, value in zip(outputs, analysis):
                updates[switch_outputs.index(component)] = value
            yield tuple(updates)

        def toggle_language(lang):
            yield from switch_and_analyse(
                "ar" if lang == "en" else "en")

        lang_toggle.click(
            toggle_language,
            inputs=[language], outputs=switch_outputs,
        )

        def maybe_switch_for_sentence(lang, text):
            detected = detect_language(text or "")
            yield from switch_and_analyse(
                detected, text, keep_sentence=True)

        sentence.submit(
            maybe_switch_for_sentence, inputs=[language, sentence],
            outputs=switch_outputs,
        )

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
