#!/usr/bin/env python3
"""Automated tests for the attention explorer core logic.

Run from the project root:
    python -m unittest discover -s tests -v

The integration tests use the real cached model weights; they are skipped
if the model has not been downloaded yet (run the app or
attention_heatmap.py once first).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attention_core import (  # noqa: E402
    CACHE,
    MODELS,
    MAX_TOKENS,
    VIEW_ALL_AVERAGE,
    VIEW_LAYER_AVERAGE,
    VIEW_SINGLE,
    BertAttentionModel,
    InputError,
    check_token_count,
    detect_language,
    format_number,
    localize_digits,
    matrix_to_csv,
    preprocess_arabic,
    result_to_json,
    select_matrix,
    strongest_head,
    tokenize,
    top_links,
    validate_sentence,
)

SENTENCE = "The animal didn't cross the street because it was tired"


class TokenizeTest(unittest.TestCase):
    VOCAB = {
        "[CLS]": 0, "[SEP]": 1, "[UNK]": 2, "the": 3, "animal": 4,
        "didn": 5, "'": 6, "t": 7, "it": 8, "was": 9, "tired": 10,
        "un": 11, "##believ": 12, "##able": 13,
    }

    def test_special_tokens_wrap_the_sentence(self):
        tokens = tokenize("The animal", self.VOCAB)
        self.assertEqual(tokens, ["[CLS]", "the", "animal", "[SEP]"])

    def test_wordpiece_subwords(self):
        tokens = tokenize("unbelievable", self.VOCAB)
        self.assertEqual(tokens, ["[CLS]", "un", "##believ", "##able", "[SEP]"])

    def test_unknown_word_becomes_unk(self):
        tokens = tokenize("xylophone", self.VOCAB)
        self.assertEqual(tokens, ["[CLS]", "[UNK]", "[SEP]"])

    def test_punctuation_is_its_own_token(self):
        tokens = tokenize("didn't", self.VOCAB)
        self.assertEqual(tokens, ["[CLS]", "didn", "'", "t", "[SEP]"])


class ValidationTest(unittest.TestCase):
    def test_empty_sentence_rejected(self):
        for bad in ("", "   ", None):
            with self.assertRaises(InputError):
                validate_sentence(bad)

    def test_whitespace_is_normalised(self):
        self.assertEqual(validate_sentence("  hello   world "), "hello world")

    def test_very_long_sentence_rejected(self):
        with self.assertRaises(InputError):
            validate_sentence("word " * 200)

    def test_token_limit_enforced(self):
        with self.assertRaises(InputError):
            check_token_count(["x"] * (MAX_TOKENS + 1))
        check_token_count(["x"] * MAX_TOKENS)  # at the limit: fine


class SelectMatrixTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        raw = rng.random((6, 12, 5, 5))
        self.attentions = raw / raw.sum(axis=-1, keepdims=True)

    def test_single_head(self):
        matrix, description = select_matrix(
            self.attentions, VIEW_SINGLE, layer=3, head=1
        )
        np.testing.assert_allclose(matrix, self.attentions[3, 1])
        self.assertIn("layer 4, head 2", description)

    def test_layer_average(self):
        matrix, _ = select_matrix(
            self.attentions, VIEW_LAYER_AVERAGE, layer=2
        )
        np.testing.assert_allclose(matrix, self.attentions[2].mean(axis=0))
        np.testing.assert_allclose(matrix.sum(axis=-1), 1.0, atol=1e-9)

    def test_all_average(self):
        matrix, description = select_matrix(self.attentions, VIEW_ALL_AVERAGE)
        np.testing.assert_allclose(
            matrix, self.attentions.mean(axis=(0, 1))
        )
        np.testing.assert_allclose(matrix.sum(axis=-1), 1.0, atol=1e-9)
        self.assertIn("72 heads", description)

    def test_out_of_range_rejected(self):
        with self.assertRaises(InputError):
            select_matrix(self.attentions, VIEW_SINGLE, layer=6, head=0)
        with self.assertRaises(InputError):
            select_matrix(self.attentions, VIEW_SINGLE, layer=0, head=12)


class TopLinksTest(unittest.TestCase):
    TOKENS = ["[CLS]", "it", "animal", "street", "[SEP]"]
    MATRIX = np.array([
        [0.90, 0.02, 0.03, 0.03, 0.02],
        [0.13, 0.07, 0.66, 0.05, 0.09],
        [0.40, 0.10, 0.20, 0.20, 0.10],
        [0.40, 0.10, 0.20, 0.20, 0.10],
        [0.20, 0.20, 0.20, 0.20, 0.20],
    ])

    def test_focus_row_top_link(self):
        links = top_links(self.TOKENS, self.MATRIX, focus_index=1, limit=3)
        self.assertEqual(links[0]["from_token"], "it")
        self.assertEqual(links[0]["to_token"], "animal")
        self.assertAlmostEqual(links[0]["weight"], 0.66)

    def test_special_tokens_hidden_by_default(self):
        links = top_links(self.TOKENS, self.MATRIX, limit=20)
        for link in links:
            self.assertNotIn(link["from_token"], ("[CLS]", "[SEP]"))
            self.assertNotIn(link["to_token"], ("[CLS]", "[SEP]"))

    def test_special_tokens_can_be_shown(self):
        links = top_links(
            self.TOKENS, self.MATRIX, limit=1, hide_special=False
        )
        self.assertEqual(links[0]["from_token"], "[CLS]")

    def test_links_sorted_descending(self):
        links = top_links(self.TOKENS, self.MATRIX, limit=10)
        weights = [link["weight"] for link in links]
        self.assertEqual(weights, sorted(weights, reverse=True))


class ExportTest(unittest.TestCase):
    def test_csv_shape(self):
        tokens = ["[CLS]", "it", "[SEP]"]
        matrix = np.eye(3)
        lines = matrix_to_csv(tokens, matrix).strip().splitlines()
        self.assertEqual(len(lines), 4)  # header + one row per token
        self.assertTrue(lines[0].startswith("query"))


@unittest.skipUnless(
    (CACHE / "model.safetensors").exists(),
    "model weights not cached yet",
)
class RealModelTest(unittest.TestCase):
    """Integration tests against the real pretrained model."""

    @classmethod
    def setUpClass(cls):
        cls.model = BertAttentionModel()
        cls.result = cls.model.analyse(SENTENCE)

    def test_attention_shape(self):
        n = len(self.result.tokens)
        self.assertEqual(self.result.attentions.shape, (6, 12, n, n))

    def test_every_row_sums_to_one(self):
        row_sums = self.result.attentions.sum(axis=-1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_weights_are_probabilities(self):
        self.assertGreaterEqual(float(self.result.attentions.min()), 0.0)
        self.assertLessEqual(float(self.result.attentions.max()), 1.0)

    def test_carousel_result_is_reproduced(self):
        """The published figure: layer 4, head 2, it->animal 0.66 vs 0.05."""
        tokens = self.result.tokens
        it, animal, street = (
            tokens.index("it"), tokens.index("animal"), tokens.index("street")
        )
        layer, head, weight = strongest_head(
            self.result.attentions, it, animal
        )
        self.assertEqual((layer + 1, head + 1), (4, 2))
        self.assertAlmostEqual(weight, 0.66, places=2)
        matrix = self.result.attentions[layer, head]
        self.assertAlmostEqual(float(matrix[it, street]), 0.05, places=2)

    def test_all_head_average_is_far_less_dramatic(self):
        tokens = self.result.tokens
        it, animal = tokens.index("it"), tokens.index("animal")
        matrix, _ = select_matrix(self.result.attentions, VIEW_ALL_AVERAGE)
        self.assertAlmostEqual(float(matrix[it, animal]), 0.076, places=2)

    def test_json_export_is_valid(self):
        matrix, description = select_matrix(
            self.result.attentions, VIEW_SINGLE, layer=3, head=1
        )
        links = top_links(self.result.tokens, matrix, focus_index=10)
        payload = json.loads(
            result_to_json(self.result, matrix, description, links)
        )
        self.assertEqual(payload["tokens"], self.result.tokens)
        self.assertEqual(len(payload["attention_matrix"]),
                         len(self.result.tokens))

    def test_long_sentence_rejected_by_model(self):
        with self.assertRaises(InputError):
            self.model.analyse("the cat sat on the mat " * 12)


class ArabicTest(unittest.TestCase):
    VOCAB = {
        "[CLS]": 0, "[SEP]": 1, "[UNK]": 2, "لم": 3, "يعبر": 4,
        "الحيوان": 5, "الشارع": 6, "لأنه": 7, "كان": 8, "متعب": 9,
        "##ا": 10,
    }

    def test_arabic_tokenization(self):
        tokens = tokenize(
            preprocess_arabic("لم يعبر الحيوان الشارع لأنه كان متعبًا"),
            self.VOCAB,
        )
        self.assertEqual(
            tokens,
            ["[CLS]", "لم", "يعبر", "الحيوان", "الشارع", "لأنه", "كان",
             "متعب", "##ا", "[SEP]"],
        )
        self.assertNotIn("[UNK]", tokens)

    def test_diacritics_and_tatweel_stripped(self):
        self.assertEqual(preprocess_arabic("مُتْعَبًــا"), "متعبا")

    def test_detect_language(self):
        self.assertEqual(detect_language("لم يعبر الحيوان"), "ar")
        self.assertEqual(detect_language("The animal crossed"), "en")

    def test_arabic_indic_digits(self):
        self.assertEqual(localize_digits("layer 10, head 11", "ar"),
                         "layer ١٠, head ١١")
        self.assertEqual(format_number(0.3603, "ar"), "٠٫٣٦")
        self.assertEqual(format_number(0.3603, "en"), "0.36")

    def test_arabic_error_messages(self):
        with self.assertRaises(InputError) as ctx:
            validate_sentence("", "ar")
        self.assertIn("من فضلك", str(ctx.exception))
        with self.assertRaises(InputError) as ctx:
            check_token_count(["x"] * (MAX_TOKENS + 1), "ar")
        self.assertIn("٤٠", str(ctx.exception))
        self.assertNotIn("40", str(ctx.exception))


@unittest.skipUnless(
    (MODELS["ar"]["cache"] / "model.safetensors").exists(),
    "Arabic model weights not cached yet",
)
class RealArabicModelTest(unittest.TestCase):
    """Integration tests against the real AraBERT v0.2 weights."""

    @classmethod
    def setUpClass(cls):
        cls.model = BertAttentionModel("ar")
        cls.result = cls.model.analyse(
            "لم يعبر الحيوان الشارع لأنه كان متعبًا"
        )

    def test_attention_shape(self):
        n = len(self.result.tokens)
        self.assertEqual(self.result.attentions.shape, (12, 12, n, n))

    def test_no_unknown_tokens(self):
        self.assertNotIn("[UNK]", self.result.tokens)
        self.assertIn("لأنه", self.result.tokens)
        self.assertIn("الحيوان", self.result.tokens)

    def test_every_row_sums_to_one(self):
        row_sums = self.result.attentions.sum(axis=-1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_pronoun_result_is_reproduced(self):
        """Layer 10, head 11: لأنه -> الحيوان 0.36 vs الشارع 0.04."""
        tokens = self.result.tokens
        pronoun = tokens.index("لأنه")
        animal, street = tokens.index("الحيوان"), tokens.index("الشارع")
        layer, head, weight = strongest_head(
            self.result.attentions, pronoun, animal
        )
        self.assertEqual((layer + 1, head + 1), (10, 11))
        self.assertAlmostEqual(weight, 0.36, places=2)
        matrix = self.result.attentions[layer, head]
        self.assertAlmostEqual(float(matrix[pronoun, street]), 0.04,
                               places=2)

    def test_all_head_average_is_far_less_dramatic(self):
        tokens = self.result.tokens
        pronoun, animal = tokens.index("لأنه"), tokens.index("الحيوان")
        matrix, description = select_matrix(
            self.result.attentions, VIEW_ALL_AVERAGE, language="ar"
        )
        self.assertAlmostEqual(float(matrix[pronoun, animal]), 0.043,
                               places=2)
        self.assertIn("١٤٤", description)


if __name__ == "__main__":
    unittest.main()
