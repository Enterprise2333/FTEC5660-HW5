"""Run optional public-check ablations or small synthetic transfer experiments."""
import argparse
import csv
import random
import time
from pathlib import Path

import hw5


def direct(llm, instructions, item):
    reply = hw5.ask(llm, instructions + "\n" + hw5.ANSWER_FORMAT,
                    item["report"] + "\n\nQUESTION: " + item["question"])
    return hw5.to_float(hw5.parse_json(reply).get("answer"))


def ablate():
    desk = hw5.load_desk(Path("public_desk"))
    for name, fn, stratified, preserve in [
        ("V1", direct, False, False), ("V2", direct, True, False),
        ("V3", hw5.answer, True, False), ("V4", hw5.answer, True, True)
    ]:
        llm, creative = hw5.make_llms(hw5.MAX_CALLS)
        start = time.monotonic()
        initial = hw5.INITIAL_INSTRUCTIONS
        baseline, _ = hw5.score(llm, initial, desk["check"], fn)
        _, rows = hw5.score(llm, initial, desk["learn"], fn)
        proposal = hw5.propose(creative, initial, rows, 1,
                               stratified=stratified, preserve=preserve)
        if not proposal:
            raise RuntimeError(f"{name}: no valid proposal")
        trial, _ = hw5.score(llm, proposal, desk["check"], fn)
        yield [name, baseline, trial, max(baseline, trial), llm.calls(),
               round(time.monotonic() - start, 1)]


def synthetic(style, seed, repeats):
    """Generate independent fixtures. Only the experiment driver sees these labels."""
    rng = random.Random(seed)
    items = []
    for i in range(repeats):
        a, b, c = rng.sample(range(45, 240), 3)
        x, y = rng.sample(range(400, 700), 2)
        report = (f"TABLE\n | 2021 | 2022 | 2023\nParts | {a} | {b} | {c}\n"
                  f"Total | 800 | {x} | {y}\n\nTEXT\nAmounts in thousands.")
        direction = "increase" if c > b else "decrease"
        questions = [
            ("What was the change in Parts from 2022 to 2023?", c-b, (c/b-1)*100),
            ("What was the growth in Parts from 2021 to 2023?", (c/a-1)*100, ((c/a)**0.5-1)*100),
            ("How did Parts as a share of Total change from 2022 to 2023?",
             (c/y-b/x)*100, ((c/y)/(b/x)-1)*100),
            (f"By how much did Parts {direction} from 2022 to 2023?", abs(c-b), abs(c/b-1)*100),
            ("What was the average Parts over 2022 and 2023?", (b+c)/2, (b+c)/2),
            ("What was the ratio of Parts to Total in 2023?", c/y, 100*c/y),
        ]
        for j, (question, left, right) in enumerate(questions):
            items.append(dict(id=f"S{seed}-{i}-{j}", report=report, question=question,
                              answer=right if style[j] else left))
    return items


def transfer():
    for label, style in zip("ABCD", ["000000", "101101", "010001", "111000"]):
        llm, creative = hw5.make_llms(hw5.MAX_CALLS)
        start = time.monotonic()
        learn, check, test = [synthetic(list(map(int, style)), seed, repeats)
                              for seed, repeats in [(11, 5), (22, 3), (33, 4)]]
        best, history = hw5.improve(llm, creative, learn, check, 3)
        test_model, _ = hw5.make_llms(5*len(test))
        final, rows = hw5.score(test_model, best, test)
        if any(row["model_answer"] is None for row in rows):
            raise RuntimeError("Missing test output")
        if history:
            baseline, accepted = history[0]["baseline"], history[-1]["best_score"]
        else:
            baseline, _ = hw5.score(llm, best, check)
            accepted = baseline
        yield [label, round(baseline, 2), round(accepted, 2), round(final, 2),
               llm.calls(), round(time.monotonic()-start, 1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["ablation", "transfer"])
    mode = parser.parse_args().mode
    hw5.load_env_file()
    folder = Path("experiments")
    folder.mkdir(exist_ok=True)
    if mode == "ablation":
        header = ["variant", "baseline", "trial", "best", "calls", "seconds"]
        results = ablate()
    else:
        header = ["desk", "baseline", "best", "test", "improve_calls", "seconds"]
        results = transfer()
    with (folder / f"{mode}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in results:
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)
