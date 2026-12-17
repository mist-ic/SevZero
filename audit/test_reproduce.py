"""Checks for the standalone audit download. Run via unittest discovery."""

import unittest
from itertools import product
from statistics import mean

from reproduce import evaluate, headroom, load


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()

    def test_reported_counts(self):
        self.assertEqual(self.data["replay"], {"cases": 9, "ties": 9, "different_actions": 4})
        rows = self.data["tiers"]
        self.assertEqual([(r["name"], r["cases"], r["resolved"]) for r in rows],
                         [("Easy", 300, 228), ("Medium", 300, 229), ("Hard", 300, 47)])
        self.assertEqual([f"{headroom(r):.2%}" for r in rows], ["77.40%", "76.04%", "67.11%"])
        self.assertEqual(f"{mean(map(headroom, rows)):.2%}", "73.52%")

    def test_gap_anchors(self):
        for row in self.data["tiers"]:
            self.assertEqual(headroom(dict(row, blind=row["idle"])), 0)
            self.assertEqual(headroom(dict(row, blind=row["oracle"])), 1)
            with self.assertRaises(ValueError):
                headroom(dict(row, oracle=row["idle"]))

    def test_all_decision_pairs(self):
        example = self.data["example"]
        for moves, minutes in zip(product(("rollback", "wait"), repeat=2), (5, 2, 8, 5), strict=True):
            with self.subTest(moves=moves):
                self.assertEqual(evaluate(example, moves, False), (2, minutes))
                self.assertEqual(evaluate(example, moves, True), (2, minutes + 2))

    def test_version_rule_and_cost_threshold(self):
        example = self.data["example"]
        moves = ["rollback" if w["current"] > w["previous"] else "wait" for w in example["worlds"]]
        self.assertEqual(evaluate(example, moves, True), (2, 4))
        self.assertEqual(evaluate(dict(example, check=1.5), moves, True), (2, 5))
        with self.assertRaises(ValueError):
            evaluate(example, moves[:1], False)


if __name__ == "__main__":
    unittest.main()
