import unittest
from evaluate import read_patches, summarize


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(read_patches())
        cls.result = summarize(cls.rows)

    def test_sampling(self):
        self.assertEqual(len({p["image"] for p in self.rows}), 18)
        self.assertEqual(len({p["group"] for p in self.rows}), 4)
        self.assertEqual(len({(p["image"], p["row"], p["col"]) for p in self.rows}), 864)
        self.assertEqual(self.result["evaluated"], 831)
        self.assertEqual(self.result["excluded"], 33)

    def test_models(self):
        self.assertEqual(self.result["shared_misses"], 19)
        for model, expected in (("mobile", (284, 34, 38, 475)),
                                ("resnet", (284, 34, 24, 489)),
                                ("cascade", (296, 22, 41, 472))):
            counts = self.result["models"][model]
            self.assertEqual(tuple(counts[k] for k in ("tp", "fn", "fp", "tn")), expected)

    def test_review(self):
        self.assertEqual(self.result["reviewed"], 85)
        gained = [p for p in self.rows if p["label"] == 1 and p["cascade"] > p["mobile"]]
        self.assertEqual(len(gained), 12)
        self.assertEqual(len({p["image"] for p in gained}), 6)
