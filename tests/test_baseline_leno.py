"""Tests for evaluation/baseline_leno.py.

The mapping tests need no jar. The end-to-end test runs the tool on its RunningExample if LENO_JAR
points to the jar (RunningExample.csv/.txt are expected next to it).
Run: python -m unittest tests/test_baseline_leno.py
"""
import os
import shutil
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation"))
import baseline_leno as bl
import evaluation_measures as em

NAMES = {"Salary": "case:Salary", "Amount": "case:Amount", "Type": "case:Type"}
NUMERIC = {"Salary", "Amount"}


def block(text):
    return list(bl.parse_output(text).values())[0]


class TestMapping(unittest.TestCase):
    def test_default_is_violation(self):
        """Default "-": OR of the fulfilment rules."""
        text = """
alternate precedence(A, B)

(Salary <= 24000) and (Amount >= 51000) => (Type = x)   (sup = 0.31, conf = 1.00, ruleLength = 3.00)
(Type = gold) => (Type = gold)   (sup = 0.10, conf = 0.90, ruleLength = 2.00)
 => -   (sup = 0.59, conf = 0.85, ruleLength = 2.00)

Average support: 0.3
Rules in total: 3
"""
        rules, info = bl.to_conditions(block(text), NAMES, NUMERIC)
        self.assertTrue(info["default_is_violation"])
        self.assertEqual(sorted(rules), sorted(["case:Amount >= 51000 AND case:Salary <= 24000",
                                                "case:Type == 'gold'"]))
        for rule in rules:  # parseable by the evaluation
            em.parse_rule(rule)

    def test_default_is_fulfilment(self):
        """Default fulfilment cluster: negation of the "-" rules, in DNF."""
        text = """
alternate response(A, B)

(Salary <= 24000) and (Type = gold) => -   (sup = 0.20, conf = 0.95, ruleLength = 3.00)
 => (Amount >= 10)   (sup = 0.80, conf = 0.90, ruleLength = 2.00)

Rules in total: 2
"""
        rules, info = bl.to_conditions(block(text), NAMES, NUMERIC)
        self.assertFalse(info["default_is_violation"])
        self.assertEqual(sorted(rules), sorted(["case:Salary > 24000", "case:Type != 'gold'"]))
        for rule in rules:
            em.parse_rule(rule)

    def test_decision_list_order(self):
        """A fulfilment rule after a "-" rule only covers what the "-" rule does not."""
        text = """
response(A, B)

(Type = gold) => -   (sup = 0.2, conf = 1.00, ruleLength = 2.00)
(Salary <= 100) => (Type = x)   (sup = 0.2, conf = 1.00, ruleLength = 2.00)
 => -   (sup = 0.6, conf = 1.00, ruleLength = 2.00)

Rules in total: 3
"""
        rules, _ = bl.to_conditions(block(text), NAMES, NUMERIC)
        self.assertEqual(rules, ["case:Salary <= 100 AND case:Type != 'gold'"])

    def test_unconditional(self):
        text = "response(A, B)\n\n => (Type = x)   (sup = 1.0, conf = 1.0, ruleLength = 2.00)\n\nRules in total: 1\n"
        rules, info = bl.to_conditions(block(text), NAMES, NUMERIC)
        self.assertEqual(rules, [])
        self.assertTrue(info["status"].startswith("no condition"))

    def test_simplify(self):
        self.assertIsNone(bl.simplify(frozenset([("a", ">", 5.0), ("a", "<=", 3.0)])))
        self.assertIsNone(bl.simplify(frozenset([("t", "==", "x"), ("t", "!=", "x")])))
        self.assertEqual(bl.simplify(frozenset([("a", ">", 5.0), ("a", ">=", 7.0)])), frozenset([("a", ">=", 7.0)]))
        self.assertEqual(bl.reduce_dnf([frozenset([("t", "==", "x")]), frozenset([("t", "==", "x"), ("a", ">", 1.0)])]),
                         [frozenset([("t", "==", "x")])])

    def test_operators_supported(self):
        for op in (">=", "<", "!=", ">", "<=", "=="):
            self.assertEqual(em.parse_rule(f"a {op} 3"), (("a", op, 3),))

    def test_unsupported(self):
        self.assertEqual(bl.constraint_string({"type": "Unary", "template": "End"})[1], "unsupported template")
        self.assertEqual(bl.constraint_string({"type": "Binary", "template": "AlternatePrecedence",
                                               "source": ["A", "C"], "target": ["B"]})[1],
                         "activity set (needs relabelling)")
        self.assertEqual(bl.constraint_string({"type": "Binary", "template": "AlternatePrecedence",
                                               "source": ["A"], "target": ["B"]})[0], "alternate precedence(A,B)")


@unittest.skipUnless(os.environ.get("LENO_JAR") and os.path.isfile(os.environ["LENO_JAR"]), "LENO_JAR not set")
class TestRunningExample(unittest.TestCase):
    def test_runs_and_maps(self):
        folder = os.path.dirname(os.environ["LENO_JAR"])
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("RunningExample.csv", "RunningExample.txt"):
                shutil.copy(os.path.join(folder, name), tmp)
            log = pd.read_csv(os.path.join(tmp, "RunningExample.csv"), sep=None, engine="python")
            numeric = {c for c in log.columns[3:] if pd.api.types.is_numeric_dtype(log[c])}
            output = bl.run_tool(bl.find_jar(), os.path.join(tmp, "RunningExample.csv"),
                                 os.path.join(tmp, "RunningExample.txt"), bl.DEFAULT_SETTINGS)
        blocks = bl.parse_output(output)
        self.assertTrue(blocks)
        for parsed in blocks.values():
            self.assertIsNotNone(parsed["default"])
            rules, info = bl.to_conditions(parsed, {}, numeric)
            for rule in rules:
                em.parse_rule(rule)


if __name__ == "__main__":
    unittest.main()
