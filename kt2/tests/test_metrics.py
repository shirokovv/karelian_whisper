import unittest

from kt2.src.common import normalize
from kt2.src.evaluate import aggregate, distances


class MetricsTest(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("«ÄIT’I», š-Ž Č 42, Ё [Nagrau.]"), "äit'i š ž č 42 ё")
        self.assertEqual(normalize("mama [lapšet] (kylä)… [pro ei kaštuis?]"), "mama lapšet kylä")
        self.assertEqual(normalize("'a' '' bʼc"), "a b'c")

    def test_empty_values(self):
        self.assertEqual(distances("a b", "")["D"], 2)
        self.assertEqual(distances("", "a b")["I"], 2)
        self.assertEqual(distances("", "")["char_edits"], 0)
        self.assertIsNone(aggregate([dict(distances("", "hi"), duration=1)])["WER"])

    def test_micro_average(self):
        rows = [dict(distances("a", ""), duration=1), dict(distances("a b c", "a b c"), duration=2)]
        self.assertEqual(aggregate(rows)["WER"], 0.25)
        self.assertEqual(aggregate(rows)["CER"], 0.25)


if __name__ == "__main__":
    unittest.main()
