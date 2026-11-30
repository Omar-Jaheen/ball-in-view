"""Stage 12: the final report's numbers match the stored results; wording rules (artificial intelligence only
model first, no abbreviations, no assistant name) hold in the text, figures, HTML and PDF metadata."""

import re
import tempfile
import unittest
from pathlib import Path

from app.reid import final_report as fr
from app.reid.errors import PHASE2_DIR

HAVE_RESULTS = all((PHASE2_DIR / f"{n}.pkl").is_file() for n in ("stage8_cv12", "stage10", "stage10b", "stage11")) \
    and (fr.REPORT_DIR / "scores_true_history.csv").is_file() and (fr.REPORT_DIR / "stage7" / "anchor.pkl").is_file()


class WordingRuleTests(unittest.TestCase):
    def test_banned_words_are_found(self) -> None:
        for bad in ("the AI model", "95% CI", "top-1 accuracy", "after 30 s", "FOV error", "SHAP values",
                    "e.g. this", "A vs B", "off by 2 m", "5 deg", "player ID", "made with Claude"):
            self.assertTrue(fr.wording_problems(bad), bad)

    def test_allowed_words_pass(self) -> None:
        ok = ("The artificial intelligence only model, 30 seconds, 2 metres, 5-minute blocks, 3 matches, "
              "XGBoost, LightGBM, CatBoost, `python -m app.reid final-report`, "
              "![Figure 1](figures/final/1_accuracy_by_stage.png)")
        self.assertEqual(fr.wording_problems(ok), [])

    def test_html_tables_and_figures(self) -> None:
        page = fr.to_html("# T\n\n* **a** b\n\n| x | y |\n| :--- | ---: |\n| 1 | 2 |\n\n![F](f.png)\n")
        self.assertIn('<td class="r">2</td>', page)
        self.assertIn('<img src="f.png"', page)
        self.assertIn("<strong>a</strong>", page)


@unittest.skipUnless(HAVE_RESULTS, "stored Phase 1 / Phase 2 results not available")
class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.c = fr.collect()
        cls.md = fr.markdown(cls.c)

    def test_headline_numbers_match_stored_results(self) -> None:
        acc = self.c["s11"]["acc"].top1
        self.assertAlmostEqual(acc[("ai_only", "XGBoost")], 93.9068, places=3)
        self.assertAlmostEqual(acc[("ai_only", "Stage 7")], 88.4794, places=3)
        self.assertAlmostEqual(acc[("kalman", "Kalman + Hungarian")], 87.7284, places=3)
        self.assertAlmostEqual(acc[("ai_only", "XGBoost noise-trained (noisy test)")], 90.7377, places=3)
        for text in ("**93.9%**", "88.5%", "87.7%", "**+5.43 points**", "+4.76 to +6.14", "**90.7%**", "73.2%",
                     "13,359", "18,775", "12.4%", "32.9%", "92.4% to 94.8%"):
            self.assertIn(text, self.md)

    def test_phase2_steps_follow_the_decisions(self) -> None:
        steps = {s["label"]: s for s in self.c["steps"]}
        kept_ai = [k for k, s in steps.items() if s["ai_only"]["kept"]]
        kept_hy = [k for k, s in steps.items() if s["hybrid"]["kept"]]
        self.assertEqual(kept_ai, ["Ranking objective", "Reachability", "Direction and recency",
                                   "Team shape and holes", "Recent role"])
        self.assertEqual(kept_hy, ["Ranking objective", "Direction and recency", "Team shape and holes", "Recent role"])
        self.assertAlmostEqual(self.c["start"]["ai_only"], 87.59, places=2)
        self.assertAlmostEqual(self.c["steps"][-1]["ai_only"]["level"], 92.81, places=2)   # = Stage 10 XGBoost
        self.assertAlmostEqual(self.c["steps"][-1]["ai_only"]["level"], self.c["s10"]["acc"][("ai_only", "XGBoost")])

    def test_in_short_first_and_artificial_intelligence_only_first(self) -> None:
        heads = re.findall(r"^## (.+)$", self.md, re.M)
        self.assertEqual(heads[0], "In short")
        self.assertIn("7. What to expect on a new match", heads)
        for line in self.md.split("\n"):
            if line.startswith("| ") and "Hybrid" in line and "Artificial intelligence only" in line:
                self.assertLess(line.index("Artificial intelligence only"), line.index("Hybrid"))
        rows = [l for l in self.md.split("\n") if l.startswith("| **")]
        self.assertTrue(rows[0].startswith("| **Artificial intelligence only**"))
        first_hybrid = self.md.index("| **Hybrid**")
        self.assertLess(self.md.index("| **Artificial intelligence only**"), first_hybrid)
        short = self.md.split("## 1.")[0]
        self.assertLess(short.index("artificial intelligence only"), short.index("hybrid"))

    def test_expectations_and_caveats(self) -> None:
        part = self.md.split("## 7. What to expect on a new match")[1].split("## 8.")[0]
        for text in ("93 to 94%", "90 to 91%", "**73%**", "not tested on clean data", "true identities"):
            self.assertIn(text, part)
        lim = self.md.split("## 8. Limitations")[1].split("## 9.")[0]
        for text in ("true history", "Simulated camera", "not split by detection misses", "16 matches only"):
            self.assertIn(text, lim)

    def test_no_abbreviations_or_assistant_name_in_text_or_figures(self) -> None:
        self.assertEqual(fr.wording_problems(self.md), [])
        self.assertEqual(fr.wording_problems("\n".join(fr.figure_texts(self.c))), [])

    def test_figures_and_pdf_carry_no_assistant_name(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for path in fr.write_figures(self.c, Path(d)):
                self.assertNotIn(b"claude", path.read_bytes().lower())
            html_path, pdf_path = Path(d) / "r.html", Path(d) / "r.pdf"
            html_path.write_text(fr.to_html(self.md))
            self.assertNotIn("claude", html_path.read_text().lower())
            if fr.find_chrome() is None:
                self.skipTest("no Chrome for the PDF")
            self.assertTrue(fr.write_pdf(html_path, pdf_path))
            data = pdf_path.read_bytes()
            self.assertNotIn(b"claude", data.lower())
            self.assertIn(b"/Title (" + fr.TITLE.encode() + b")", data)


if __name__ == "__main__":
    unittest.main()
