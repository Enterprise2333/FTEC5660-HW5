"""Independently rescore saved transfer predictions and stress-test frozen rules."""
import csv
from pathlib import Path

import hw5 as h
from run_experiments import synthetic

ROOT = Path("experiments")


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check_transfer():
    summary = records(ROOT / "guarded_transfer.csv")
    assert [r["desk"] for r in summary] == list("ABCD")
    for row, style in zip(summary, ["000000", "101101", "010001", "111000"]):
        base = ROOT / ("guarded_" + row["desk"])
        rules = h.rules_from(base.with_suffix(".txt").read_text(encoding="utf8"))
        expected = synthetic(list(map(int, style)), 33, 4)
        saved = records(base.with_suffix(".csv"))
        assert len(saved) == len(expected)
        hits = covered = 0
        for item, pred in zip(expected, saved):
            assert item["id"] == pred["id"] and item["question"] == pred["question"]
            value = float(pred["model_answer"])
            exact = h.verified_value(item, rules)
            if exact is not None:
                assert exact == value
                covered += 1
            ok = h.is_correct(value, item["answer"])
            assert ok == int(pred["correct"])
            hits += ok
        assert round(100*hits/len(saved), 2) == float(row["test"])
        print(row["desk"], hits, "correct,", covered, "formula answers")


def stress(live=False):
    public = h.rules_from(Path("best_instructions.txt").read_text(encoding="utf8"))
    sets = [("public", public, True)]
    for desk in "BCD":
        rules = h.rules_from((ROOT/f"guarded_{desk}.txt").read_text(encoding="utf8"))
        sets.append((desk, rules, desk in "CD"))
    rows = []
    for label, rules, annual in sets:
        for n in (1, 2, 3, 4, 5):
            for start, end in [(120, 240), (256, 88), (51.5, 73.25)]:
                report = (f"TABLE\n | 2025 | {2025-n}\nParts total | 100 | 300\n"
                          f"Parts | {end} | {start}\nTotal | 555 | 500\n\nTEXT\nParts total was 100.")
                question = f"What was the growth in Parts from {2025-n} to 2025?"
                target = ((end/start)**(1/n if annual else 1)-1)*100
                result = h.verified_value(dict(report=report, question=question), rules)
                rows.append([label, n, start, end, target, result, h.is_correct(result, target)])
    with (ROOT/"growth_stress.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("desk years start end expected calculated correct".split())
        writer.writerows(rows)
    for label, _, _ in sets:
        print(label, sum(r[-1] for r in rows if r[0] == label), "/ 15 growth")
    pending = []
    for value, expected in [("$(1,250)", -1250), ("-50.25", -50.25), ("—", None), ("", None)]:
        item = dict(report=f"TABLE\n | 2025 | 2021\nParts | 70 | {value}\nParts net | 5 | 4",
                    question="What was the average Parts over 2021 and 2025?")
        got = h.verified_value(item, public)
        if expected is None:
            assert h.cells(item) is None and got is None
        else:
            assert h.cells(item)["a"] == expected
            if got is None:
                pending.append((item, (70+expected)/2))
            else:
                assert got == (70+expected)/2
    print("Signed values and abstentions passed")
    if not live:
        return
    h.load_env_file()
    model, _ = h.make_llms(8 + len(pending))
    for item, target in pending:
        reply = h.answer(model, Path("best_instructions.txt").read_text(encoding="utf8"), item)
        print("Average fallback", reply, "expected", target, "correct", h.is_correct(reply, target))
    instructions = (ROOT/"guarded_B.txt").read_text(encoding="utf8")
    with (ROOT/"direction_live.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow("start end expected calculated correct fallback".split())
        for a in (100,-100):
            for b in (80,120,-80,-120):
                direction = "increase" if b > a else "decrease"
                item = dict(report=f"TABLE\n | 2022 | 2023\nParts | {a} | {b}",
                            question=f"By how much did Parts {direction} from 2022 to 2023?")
                result = h.verified_value(item, sets[1][1])
                fallback = result is None
                if fallback:
                    result = h.answer(model, instructions, item)
                expected = abs(b/a-1)*100
                out.writerow([a,b,expected,result,h.is_correct(result,expected),fallback])


if __name__ == "__main__":
    check_transfer()
    import sys
    stress("--live" in sys.argv)
