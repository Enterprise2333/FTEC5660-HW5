"""Replay saved evidence offline. Only this external audit reads experiment files."""
import csv
import json
from pathlib import Path

import hw5 as h


def audit():
    desk = h.load_desk(Path("public_desk"))
    learn = {q["id"]: q for q in desk["learn"]}
    with open("history.csv", encoding="utf8", newline="") as f:
        rounds = list(csv.DictReader(f))
    best = h.INITIAL_INSTRUCTIONS
    records = []
    for row in rounds:
        seen = set(json.loads(row["skipped"]))
        for k, group in json.loads(row["evidence"]).items():
            for stage in ("discovery", "validation"):
                for uid in group[stage]:
                    item = learn[uid]
                    assert uid not in seen and h.kind(item["question"]) == k
                    seen.add(uid)
                    values = h.cells(item)
                    assert values
                    for option in group["candidates"]:
                        if "formula" not in option:
                            continue
                        expr = option["formula"]
                        assert h.canonical(expr, values) == expr
                        result = h.compute(expr, values)
                        ok = h.is_correct(result, item["answer"])
                        assert bool(ok) == (uid not in option["failed"])
                        selected = expr == group["selected"]
                        assert not selected or ok
                        if selected and row["instructions"]:
                            assert h.verified_value(item, h.rules_from(row["instructions"])) == result
                        records.append([row["round"], stage, uid, k, json.dumps(values),
                                        expr, result, item["answer"], ok, selected])
        assert seen == set(learn)
        if row["kept"] == "True":
            best = row["instructions"]
    assert best == Path("best_instructions.txt").read_text(encoding="utf8")
    with open("results.csv", encoding="utf8", newline="") as f:
        predictions = list(csv.DictReader(f))
    assert len(predictions) == len(desk["test"])
    correct = 0
    for item, pred in zip(desk["test"], predictions):
        assert item["id"] == pred["id"]
        ok = h.is_correct(h.to_float(pred["model_answer"]), item["answer"])
        assert ok == int(pred["correct"])
        correct += ok
    with open("experiments/evidence.csv", "w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow("round stage id kind cells formula calculated reference correct selected".split())
        out.writerows(records)
    print(f"Replayed {len(records)} formula evaluations. Test {correct}/{len(predictions)}.")


if __name__ == "__main__":
    audit()
