import unittest
import hw5 as h
from run_experiments import synthetic


class Verification(unittest.TestCase):
    def setUp(self):
        self.rows = [r | dict(correct=False, correct_answer=r["answer"], model_answer=None)
                     for r in synthetic([0]*6, 11, 5) if h.kind(r["question"]) == "change"]
        self.train, self.hold, _ = h.evidence(self.rows)

    def test_source(self):
        r = self.rows[0] | {"report": "TABLE\n | 2023 | 2022\nParts | $(1,200) | 30"}
        self.assertEqual(h.cells(r), dict(a=30, b=-1200, n=1))
        self.assertIsNone(h.cells(r | {"report": r["report"]+"\nParts | 5 | 6"}))
        self.assertIsNone(h.cells(r | {"report": r["report"].replace("30", "-")}))

    def test_disjoint(self):
        self.assertFalse({r["id"] for r in self.train["change"]} &
                         {r["id"] for r in self.hold["change"]})

    def test_conflict(self):
        self.hold["change"][0]["correct_answer"] += 999
        rules, log = h.verify(self.train, self.hold, {"change":["b-a"]}, {})
        self.assertFalse(rules)
        self.assertEqual(log["change"]["candidates"][0]["failed"], [self.hold["change"][0]["id"]])

    def test_replay(self):
        rules, _ = h.verify(self.train, self.hold, {"change":["a-b","b−a"]}, {})
        self.assertEqual(rules, {"change":"b - a"})
        prompt = h.compile_rules(rules, self.train, self.hold)
        for r in self.rows:
            self.assertEqual(h.answer(None, prompt, h.question_only(r)), r["answer"])
        self.assertFalse(h.compile_rules({"change":"a-b"}, self.train, self.hold))

    def test_restrictions(self):
        for expr in ["a/b+2019", "a", "a/(b-b)", "round(a/b)", "a+b+c", "a.__class__+b"]:
            self.assertFalse(h.verify(self.train, self.hold, {"change":[expr]}, {})[0])
        self.assertEqual(h.compute(h.canonical("((b/a)^(1/n)−1)×100", "abn"),
                                   dict(a=1,b=4,n=2)), 100)

    def test_signed_extrapolation(self):
        rows = []
        for i in range(5):
            a, b = 100+i, 80
            rows.append(dict(id=str(i), question="By how much did Parts decrease from 2022 to 2023?",
                             report=f"TABLE\n | 2022 | 2023\nParts | {a} | {b}",
                             correct_answer=abs(b/a-1)*100))
        train, hold, _ = h.evidence(rows)
        rules, log = h.verify(train, hold, {"by how much":["abs(b-a)/a*100"]}, {})
        text = h.compile_rules(rules, train, hold, log)
        negative = dict(report="TABLE\n | 2022 | 2023\nParts | -100 | -80",
                        question="By how much did Parts increase from 2022 to 2023?")
        self.assertIsNone(h.verified_value(negative, h.rules_from(text)))
        from unittest.mock import patch
        with patch.object(h, "ask", return_value='{"formula":"20"}') as ask:
            self.assertEqual(h.answer(None, text, negative), 20)
            ask.assert_called_once()
        for target in [-20, 20]:
            train, hold, _ = h.evidence(rows + [dict(negative, correct_answer=target, id="neg")])
            rules, log = h.verify(train, hold, {"by how much":["abs(b-a)/a*100"]}, {})
            parsed = h.rules_from(h.compile_rules(rules, train, hold, log))
            self.assertEqual(h.verified_value(negative, parsed), target)

    def test_perfect_start(self):
        from unittest.mock import Mock, patch
        model = Mock()
        model.calls.return_value = 0
        for repeat, accept in [(100, False), (90, True)]:
            scores = [(100, []), (100, self.rows), (100, []), (repeat, []), (100, [])]
            with patch.object(h, "score", side_effect=scores), patch.object(
                    h, "discover", return_value={"change":["b-a"]}) as learn:
                best, history = h.improve(model, model, self.rows, self.rows, 1)
                learn.assert_called_once()
                self.assertEqual(history[0]["kept"], accept)
                self.assertEqual(best != h.INITIAL_INSTRUCTIONS, accept)

    def test_reverse(self):
        item = self.rows[0]
        other = h.reordered(item)
        self.assertNotEqual(item["report"], other["report"])
        self.assertEqual(h.cells(item), h.cells(other))
        self.assertEqual(item["correct_answer"], other["correct_answer"])
