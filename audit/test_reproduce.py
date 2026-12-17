"""Checks for the standalone audit download. Run via unittest discovery."""

import unittest
from itertools import product
from statistics import mean

from reproduce import evaluate, headroom, load
from run_examples import blind, run


class SimulatorTests(unittest.TestCase):
    def test_public_pairs(self):
        expected = {"easy": (0.7640, 0.9850, "resolved", 1),
                    "medium": (0.4291, 0.4989, "timeout", 14),
                    "hard": (0.4640, 0.8477, "timeout", 8)}
        for tier, (idle, blind_grade, outcome, attempts) in expected.items():
            with self.subTest(tier=tier):
                floor, waits = run(tier, "idle")
                grade, trace = run(tier, "blind")
                self.assertTrue(all(a == "noop" for a, _ in waits))
                self.assertEqual((floor.score, grade.score), (idle, blind_grade))
                self.assertEqual(grade.details["termination_reason"], outcome)
                self.assertEqual(grade.details["total_actions"], len(trace))
                self.assertEqual(len(trace), {"easy": 1, "medium": 20, "hard": 50}[tier])
                self.assertEqual(floor.details["termination_reason"], "timeout")
                if tier == "hard":
                    self.assertEqual(grade.details["final_slo_score"], 0.9091)
                self.assertEqual(sum(a != "noop" for a, _ in trace), attempts)
                self.assertFalse(any(a.startswith("inspect") for a, _ in trace))
                self.assertEqual(run(tier, "blind"), (grade, trace))

    def test_rollback_uses_public_menu_once(self):
        menu = [{"action_type": "rollback_service", "valid_targets": ["checkout"]}]
        self.assertEqual(blind([], menu, set()), ("rollback_service", {"service_id": "checkout"}))
        self.assertEqual(blind([], menu, {("rollback_service", "checkout")}), ("noop", {}))

    def test_easy_uses_an_empty_key(self):
        _, trace = run("easy", "blind")
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0][0], "tune_config")
        self.assertEqual(trace[0][1]["key"], "")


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
