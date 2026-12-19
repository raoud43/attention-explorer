"""UI copy checks: guide present, Arabic numerals, no mixed digits."""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import STRINGS  # noqa: E402


class UiStringsTest(unittest.TestCase):
    def test_guide_present_both_languages(self):
        self.assertIn("3 steps", STRINGS["en"]["guide_html"])
        self.assertIn("٠٫٣٦", STRINGS["ar"]["guide_html"])
        self.assertIn("٠٫٠٤", STRINGS["ar"]["guide_html"])
        self.assertIn("0.66", STRINGS["en"]["guide_html"])

    def test_arabic_guide_has_no_western_digits(self):
        self.assertIsNone(re.search(r"[0-9]", STRINGS["ar"]["guide_html"]))

    def test_riwaya_font_and_language_icon_bundled(self):
        root = Path(__file__).resolve().parent.parent
        self.assertTrue((root / "fonts" / "29LT-Riwaya.ttf").exists())
        self.assertTrue((root / "assets" / "language-icon.svg").exists())
        import app
        self.assertIn("29LT Riwaya", app.CSS)
        self.assertIn("lang-toggle", app.CSS)

    def test_name_and_tagline_only_in_footer(self):
        # Raoud: name + tagline at the bottom only, never in the header.
        import app
        for lang in ("en", "ar"):
            header = app._header_html(lang)
            for banned in ("Raoud", "RAOUD", "رؤود", "Decoding Data",
                           "أقرأ البيانات", "أصمّم الذكاء"):
                self.assertNotIn(banned, header)
        self.assertIn("Raoud", STRINGS["en"]["footer"])
        self.assertIn("Decoding Data | Designing Intelligence",
                      STRINGS["en"]["footer"])
        self.assertIn("رؤود", STRINGS["ar"]["footer"])
        self.assertIn("أقرأ البيانات… وأصمّم الذكاء",
                      STRINGS["ar"]["footer"])

    def test_advanced_and_download_labels_localized(self):
        self.assertIn("متقدمة", STRINGS["ar"]["advanced"])
        self.assertEqual(len(STRINGS["ar"]["download_labels"]), 3)
        self.assertEqual(len(STRINGS["en"]["download_labels"]), 3)


if __name__ == "__main__":
    unittest.main()
