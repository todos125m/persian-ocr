"""Quick checks that nothing broke after a change:  python -m unittest tests -v"""
import _src  # noqa: F401  (adds ../src to the import path)
import unittest

from config import ALPHABET, ROOT
from imaging import load_pages, split_lines
from metrics import cer_wer, edit_distance, lines_from_boxes, normalize
from model import CHAR_TO_ID, CRNN, NUM_CLASSES, encode
from ocr import PersianOCR
from text import to_logical, to_visual

SAMPLE = str(ROOT / "samples" / "sample_page.png")


class AlphabetAndText(unittest.TestCase):
    def test_alphabet_has_no_duplicates(self):
        self.assertEqual(len(ALPHABET), len(set(ALPHABET)))

    def test_encode_skips_unknown_characters(self):
        # 4 letters and the space are in the alphabet; "A" and the ASCII "1" are not
        self.assertEqual(len(encode("سلام A1")), 5)

    def test_visual_order_round_trip(self):
        for s in ["سلام", "سلام ۱۲۳۴ کتاب", "شماره تلفن ۰۹۱۲", "می‌کنم برنامه‌ریزی"]:
            self.assertEqual(to_logical(to_visual(s)), s)

    def test_half_space_survives_the_bidi_step(self):
        text = "می‌کنم برنامه‌ریزی"
        self.assertEqual(to_visual(text).count("‌"), 2)
        self.assertEqual(sum(i == CHAR_TO_ID["‌"] for i in encode(to_visual(text))), 2)

    def test_model_output_size(self):
        import torch
        out = CRNN()(torch.zeros(2, 1, 32, 160))
        self.assertEqual(tuple(out.shape), (2, 40, NUM_CLASSES))


class Metrics(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("کتاب", "کتاب"), 0)
        self.assertEqual(edit_distance("کتاب", "کتب"), 1)
        self.assertEqual(edit_distance(["a", "b"], ["a", "c"]), 1)

    def test_normalize_arabic_variants(self):
        self.assertEqual(normalize("كتاب ١٢٣ يك"), "کتاب ۱۲۳ یک")

    def test_cer_wer(self):
        cer, wer = cer_wer([("کتب", "کتاب")])
        self.assertAlmostEqual(cer, 0.25)
        self.assertAlmostEqual(wer, 1.0)

    def test_lines_from_boxes_reads_right_to_left(self):
        boxes = [(10, 50, "دوم"), (11, 100, "اول"), (80, 100, "پایین")]
        self.assertEqual(lines_from_boxes(boxes), ["اول دوم", "پایین"])


class SpellingCorrection(unittest.TestCase):
    def setUp(self):
        from lexicon import Corrector
        self.fix = Corrector({"کتاب": 50, "کتابخانه": 20, "مدرسه": 10}, min_count=3)

    def test_fixes_a_word_one_edit_away(self):
        self.assertEqual(self.fix.fix_word("کتات"), "کتاب")        # one letter changed
        self.assertEqual(self.fix.fix_word("مدرس"), "مدرسه")       # one letter missing

    def test_leaves_known_short_and_unknown_words_alone(self):
        self.assertEqual(self.fix.fix_word("کتاب"), "کتاب")
        self.assertEqual(self.fix.fix_word("او"), "او")
        self.assertEqual(self.fix.fix_word("پروژه"), "پروژه")       # nothing close in the list

    def test_keeps_punctuation_and_skips_digits(self):
        self.assertEqual(self.fix.fix_text("(کتات،"), "(کتاب،")
        self.assertEqual(self.fix.fix_text("۱۲۳ کتات"), "۱۲۳ کتاب")


class Dataset(unittest.TestCase):
    def test_splits_never_overlap(self):
        from idpl import split_of
        parts = {n: split_of({"Name of Image": str(n)}) for n in range(1, 101)}
        self.assertEqual({parts[10], parts[20]}, {"test"})
        self.assertEqual({parts[5], parts[15]}, {"val"})
        self.assertEqual(sum(p == "test" for p in parts.values()), 10)
        self.assertEqual(sum(p == "val" for p in parts.values()), 10)

    def test_clean_truth_keeps_zwnj_by_default_and_fixes_arabic_letters(self):
        from idpl import clean_truth
        self.assertEqual(clean_truth("می‌روم  كتاب"), "می‌روم کتاب")
        self.assertEqual(clean_truth("می‌روم  كتاب", keep_zwnj=False), "میروم کتاب")

    def test_old_weights_load_with_the_bigger_alphabet(self):
        import torch
        from model import CRNN, NUM_CLASSES, load_model
        small = CRNN(NUM_CLASSES - 1).state_dict()      # weights saved before the half-space was added
        torch.save(small, "_old_weights_test.pt")
        try:
            model = load_model("_old_weights_test.pt")
        finally:
            import os
            os.remove("_old_weights_test.pt")
        self.assertTrue(torch.equal(model.fc.weight[:NUM_CLASSES - 1], small["fc.weight"]))


class CrookedPages(unittest.TestCase):
    def test_skew_is_estimated_and_the_text_still_reads(self):
        import cv2
        import numpy as np
        from degrade import rotate
        from imaging import estimate_skew
        page = cv2.imdecode(np.fromfile(SAMPLE, np.uint8), cv2.IMREAD_GRAYSCALE)
        for angle in (-3, 2, 4):
            crooked = rotate(page, angle)
            self.assertAlmostEqual(estimate_skew(crooked), -angle, delta=0.4)
        with open(ROOT / "samples" / "sample_page_truth.txt", encoding="utf-8") as f:
            truth = f.read().split("\n")
        predicted = PersianOCR().read_page(rotate(page, 3)).split("\n")
        self.assertEqual(len(predicted), len(truth))
        cer, _ = cer_wer(list(zip(predicted, truth)))
        self.assertLess(cer, 0.10)      # without straightening a 3 degree page gave about 0.27


class HalfSpaceFix(unittest.TestCase):
    def test_half_space_only_kept_in_words_that_take_one(self):
        from halfspace import fix_text
        known = {"برنامه‌ریزی"}
        self.assertEqual(fix_text("شکست‌ترامپ بخاطر", known), "شکست ترامپ بخاطر")     # glued words
        self.assertEqual(fix_text("برنامه‌ریزی و می‌کنم", known), "برنامه‌ریزی و می‌کنم")
        self.assertEqual(fix_text("کتاب‌ها (خانه‌ای،", known), "کتاب‌ها (خانه‌ای،")      # suffixes are fine


class Confidence(unittest.TestCase):
    def test_text_scores_high_and_noise_scores_low(self):
        import numpy as np
        ocr = PersianOCR()
        line = split_lines(next(load_pages(SAMPLE)))[0]
        _, text_score = ocr.read_line_scored(line)
        noise = np.random.RandomState(0).randint(0, 256, (48, 400)).astype(np.uint8)
        _, noise_score = ocr.read_line_scored(noise)
        self.assertGreater(text_score, 0.85)
        self.assertLess(noise_score, 0.6)

    def test_page_drops_a_photo_like_block_but_keeps_the_text(self):
        import cv2
        import numpy as np
        page = cv2.imdecode(np.fromfile(SAMPLE, np.uint8), cv2.IMREAD_GRAYSCALE)
        blocks = np.random.RandomState(1).randint(0, 256, (60, page.shape[1])).astype(np.uint8)
        blocks = cv2.GaussianBlur(blocks, (0, 0), 1.2)
        page_with_photo = np.vstack([page, np.full((20, page.shape[1]), 255, np.uint8), blocks])
        with open(ROOT / "samples" / "sample_page_truth.txt", encoding="utf-8") as f:
            truth = f.read().split("\n")
        predicted = PersianOCR().read_page(page_with_photo).split("\n")
        self.assertEqual(len(predicted), len(truth))


class UnsureEdges(unittest.TestCase):
    def test_a_run_of_guesses_at_the_end_is_dropped_but_a_short_one_kept(self):
        from ocr import _strip_unsure_ends
        chars = list("سلام") + list("xyz")
        confs = [0.95, 0.9, 0.97, 0.93] + [0.2, 0.3, 0.1]
        self.assertEqual("".join(_strip_unsure_ends(chars, confs)[0]), "سلام")
        chars = list("xy") + list("سلام")
        confs = [0.2, 0.3] + [0.95, 0.9, 0.97, 0.93]
        self.assertEqual("".join(_strip_unsure_ends(chars, confs)[0]), "xyسلام")   # 2 < UNSURE_RUN
        chars = list("سلام")
        confs = [0.2, 0.9, 0.9, 0.2]
        self.assertEqual("".join(_strip_unsure_ends(chars, confs)[0]), "سلام")     # ends are single

    def test_an_unsure_letter_in_the_middle_is_never_touched(self):
        from ocr import _strip_unsure_ends
        chars, confs = list("سلامم"), [0.9, 0.1, 0.1, 0.1, 0.9]
        self.assertEqual("".join(_strip_unsure_ends(chars, confs)[0]), "سلامم")


class EngineChoice(unittest.TestCase):
    def test_a_scan_is_not_a_poster_but_a_dark_picture_is(self):
        import numpy as np
        from imaging import looks_like_a_poster
        self.assertFalse(looks_like_a_poster(next(load_pages(SAMPLE))))
        dark = np.full((400, 600), 40, np.uint8)
        dark[150:250, 100:500] = 240
        self.assertTrue(looks_like_a_poster(dark))
        self.assertFalse(looks_like_a_poster(dark[:40]))          # a single line is never a poster

    def test_vlm_check_never_raises_when_nothing_is_listening(self):
        import vlm
        kept = vlm.HOST
        vlm.HOST = "http://127.0.0.1:9"      # a port nothing answers on
        try:
            self.assertFalse(vlm.available(timeout=0.5))
        finally:
            vlm.HOST = kept

    def test_ollama_host_is_read_the_way_ollama_writes_it(self):
        import os
        import vlm
        kept = os.environ.get("OLLAMA_HOST")
        try:
            for given, wanted in (("0.0.0.0:11434", "http://127.0.0.1:11434"),
                                  ("127.0.0.1:11434", "http://127.0.0.1:11434"),
                                  ("http://host.docker.internal:11434/", "http://host.docker.internal:11434"),
                                  ("", "http://127.0.0.1:11434")):
                os.environ["OLLAMA_HOST"] = given
                self.assertEqual(vlm._base_url(), wanted)
        finally:
            if kept is None:
                os.environ.pop("OLLAMA_HOST", None)
            else:
                os.environ["OLLAMA_HOST"] = kept

    def test_own_engine_never_asks_the_network(self):
        import numpy as np
        dark = np.full((400, 600), 40, np.uint8)
        self.assertFalse(PersianOCR(engine="own")._vlm_reads_it_better(dark))


class ModelWidth(unittest.TestCase):
    def test_a_wider_model_round_trips_through_a_file(self):
        import os
        import torch
        from model import load_model, width_of
        wide = CRNN(width=2)
        torch.save(wide.state_dict(), "_wide_test.pt")
        try:
            self.assertEqual(width_of(torch.load("_wide_test.pt", map_location="cpu")), 2)
            loaded = load_model("_wide_test.pt")
        finally:
            os.remove("_wide_test.pt")
        self.assertEqual(tuple(loaded(torch.zeros(1, 1, 32, 160)).shape), (1, 40, NUM_CLASSES))
        self.assertEqual(width_of(CRNN().state_dict()), 1)


class SamplePage(unittest.TestCase):
    def test_finds_all_seven_lines(self):
        page = next(load_pages(SAMPLE))
        self.assertEqual(len(split_lines(page)), 7)

    def test_accuracy_on_sample_page(self):
        with open(ROOT / "samples" / "sample_page_truth.txt", encoding="utf-8") as f:
            truth = f.read().split("\n")
        predicted = PersianOCR().read_file(SAMPLE).split("\n")
        self.assertEqual(len(predicted), len(truth))
        cer, _ = cer_wer(list(zip(predicted, truth)))
        self.assertLess(cer, 0.08)      # currently about 0.039


if __name__ == "__main__":
    unittest.main()
