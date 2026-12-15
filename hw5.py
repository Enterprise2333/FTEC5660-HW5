#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


import math
from collections import defaultdict


def kind(question):
    text = question.casefold()
    if text.startswith("by how much"):
        return "by how much"
    if "as a share of" in text:
        return "share"
    match = re.search(r"\b(change|growth|average|ratio)\b", text)
    return match.group(1) if match else "other"


def analyst(llm: Any, instructions: str, item: dict) -> float | None:
    """Request a numeric expression and delegate arithmetic to the course calculator."""
    system = instructions + """
Read column years and match the entire row label. Account for parentheses denoting
negative amounts. Apply the rule for the exact question wording. Return JSON only:
{"formula":"a numeric expression"} using numbers, parentheses, + - * / ** and abs.
Use plain numbers without currency symbols or thousands separators. Express amounts
in table units and percentages in percent units. Keep full precision throughout."""
    payload = item["report"] + "\n\nQUESTION: " + item["question"]
    data = parse_json(ask(llm, system, payload))
    value = calc(str(data.get("formula", "")).translate(SYMBOLS))
    if value is None:
        value = to_float(data.get("answer"))
    return value if value is not None and math.isfinite(value) else None



# Only the question grammar is fixed. All arithmetic rules come from the optimizer.
GRAMMAR = {
    "change": r"What was the change in (.+) from (\d{4}) to (\d{4})\?",
    "growth": r"What was the growth in (.+) from (\d{4}) to (\d{4})\?",
    "average": r"What was the average (.+) over (\d{4}) and (\d{4})\?",
    "by how much": r"By how much did (.+) (?:increase|decrease) from (\d{4}) to (\d{4})\?",
    "share": r"How did (.+) change from (\d{4}) to (\d{4})\?",
    "ratio": r"What was the ratio of (.+) in (\d{4})\?",
}
SYMBOLS = str.maketrans({"−": "-", "×": "*", "÷": "/", "^": "**", "（": "(", "）": ")"})
DEFS = ("For two dates a,b are X in the first and second requested years, n is elapsed "
        "years. For share c,d are Y in those same years. For ratio a=X and c=Y in "
        "the requested year. Use ** for powers. Apply each formula only to its wording. "
        "By how much covers both increase and decrease.")
MARK = "\nVerified desk formulas (JSON)\n"


def cells(item):
    """Require one exact header, row and year mapping. Ignore narrative numbers."""
    q = item["question"].strip()
    k = kind(q)
    m = re.fullmatch(GRAMMAR.get(k, r"(?!)"), q, re.I)
    if not m:
        return None
    label, *years = m.groups()
    table = [[s.strip() for s in line.split("|")] for line in
             item["report"].split("\nTEXT")[0].splitlines() if "|" in line]
    headers = [i for i, row in enumerate(table)
               if all(row[1:].count(y) == 1 for y in years)
               and all(re.fullmatch(r"\d{4}", s) for s in row[1:])]
    if len(headers) != 1:
        return None
    h = headers[0]
    header = table[h]
    body = table[h+1:]
    names = {row[0].casefold() for row in body}
    sep = {"ratio": " to ", "share": " as a share of "}.get(k)
    labels = [label.casefold()]
    if sep:
        text = labels[0]
        pairs = [(text[:p.start()], text[p.end():]) for p in re.finditer(sep, text)
                 if text[:p.start()] in names and text[p.end():] in names]
        if len(pairs) != 1:
            return None
        labels = pairs[0]
    values = {}
    for name, keys in zip(labels, ("ab", "cd")):
        found = [r for r in body if r[0].casefold() == name]
        if len(found) != 1 or len(found[0]) != len(header):
            return None
        for key, year in zip(keys, years):
            raw = found[0][header.index(year, 1)].translate(SYMBOLS).strip()
            if not re.fullmatch(r"\$?\s*\(?\s*\$?\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*\)?", raw):
                return None
            v = to_float(raw)
            if raw.count("(") != raw.count(")") or v is None or not math.isfinite(v):
                return None
            values[key] = v
    if len(years) == 2:
        values["n"] = int(years[1]) - int(years[0])
    return values


def canonical(expr, names):
    """Restrict model proposals to short, generic arithmetic, never executable code."""
    if not isinstance(expr, str) or len(expr) > 140:
        return None
    try:
        tree = ast.parse(expr.translate(SYMBOLS).strip(), mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id not in names and node.id != "abs":
                    return None
            elif isinstance(node, ast.Constant):
                if type(node.value) not in (float, int) or node.value not in (0, 1, 2, 100):
                    return None
            elif isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id != "abs" or len(node.args) != 1 or node.keywords:
                    return None
            elif not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load,
                                       ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)):
                return None
        used = {v.id for v in ast.walk(tree) if isinstance(v, ast.Name)}
        if not set(names).difference({"n"}).issubset(used):
            return None
        return ast.unparse(tree)
    except (ValueError, SyntaxError, RecursionError):
        return None


def compute(expr, values):
    # Float literals also bound the cost of exponentiation in the supplied calculator.
    numeric = re.sub(r"\b(?:[abcdn]|\d+(?:\.\d+)?)\b",
                     lambda m: "(" + repr(float(values.get(m[0], m[0]))) + ")", expr)
    v = calc(numeric)
    return v if v is not None and math.isfinite(v) else None


def rules_from(text):
    return parse_json(text.split(MARK, 1)[1]) if MARK in text else {}


def verified_value(item, rules):
    values = cells(item)
    if values is None:
        return None
    k = kind(item["question"])
    expr = canonical(rules.get(k), values)
    if not expr:
        return None
    value = compute(expr, values)
    if value is None:
        return None
    for alt in rules.get("_alternatives", {}).get(k, []):
        other = canonical(alt, values)
        if not other or not is_correct(compute(other, values), value):
            return None
    return value


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Use verified arithmetic on unique cells and defer ambiguous reports to the analyst."""
    expected = verified_value(item, rules_from(instructions))
    if expected is not None:
        return expected
    rules = rules_from(instructions)
    k = kind(item["question"])
    alternatives = rules.pop("_alternatives", {}).get(k, [])
    if alternatives and cells(item) is not None:
        options = [rules[k], *alternatives]
        instructions = (INITIAL_INSTRUCTIONS + "\n" + DEFS +
                        "\nThese formulas fit the examples but may disagree here: " +
                        json.dumps(options) + ". Infer the intended meaning from the wording. "
                        "Check whether the question requests a magnitude or a signed result. "
                        "For a magnitude the final result must be nonnegative even with a negative base.")
    elif rules:
        instructions = INITIAL_INSTRUCTIONS + "\n" + DEFS + MARK + json.dumps(rules)
    return analyst(llm, instructions, item)


def evidence(rows):
    groups = defaultdict(list)
    skipped = []
    seen = set()
    for row in rows:
        k = kind(row["question"])
        vals = cells(row)
        key = (k, row["report"])
        if not vals or key in seen:
            skipped.append(row["id"])
            continue
        seen.add(key)
        groups[k].append(row | {"values": vals})
    train, hold = {}, {}
    for k, group in groups.items():
        if len(group) < 4:
            skipped.extend(r["id"] for r in group)
            continue
        count = max(2, len(group)//3)
        train[k], hold[k] = group[:-count], group[-count:]
    return train, hold, skipped


def discover(creative, train, previous, turn):
    prompt = DEFS + """
Infer desk arithmetic from these Learn examples. Compare predictions with targets.
Return JSON only mapping each exact category to a list of 1-4 plausible competing
symbolic formulas, most plausible first. Use only supplied variable names, constants
0,1,2,100, + - * / ** abs() and parentheses. Do not include units or prose.
Account for direction and scaling. Seek formulas explaining all cases per category.
"""
    examples = {k: [[r["question"], r["values"], r["model_answer"], r["correct_answer"]]
                    for r in group] for k, group in train.items()}
    return parse_json(ask(creative, prompt, json.dumps(dict(
        round=turn, prior=previous, question_cells_prediction_target=examples))))


def verify(train, hold, proposals, previous):
    rules, log = {}, {}
    for k, group in train.items():
        options = proposals.get(k, [])
        if not isinstance(options, list):
            options = [options]
        audit = {"discovery": [r["id"] for r in group], "validation": [r["id"] for r in hold[k]],
                 "candidates": []}
        log[k] = audit
        prior = [previous[k]] if k in previous else []
        prior += previous.get("_alternatives", {}).get(k, [])
        queue = prior + options[:4]
        seen = set()
        for raw in queue:
            expr = canonical(raw, group[0]["values"])
            if not expr:
                audit["candidates"].append({"rejected": "invalid syntax or variables"})
                continue
            if expr in seen:
                continue
            seen.add(expr)
            # Probe whether taking the magnitude before division changes the sign.
            # Both readings must pass the same real labels. No synthetic labels enter here.
            if "abs(" in expr and "/" in expr and not isinstance(ast.parse(expr, mode="eval").body, ast.Call):
                queue.append("abs(" + expr + ")")
            failures = [r["id"] for r in group + hold[k]
                        if not is_correct(compute(expr, r["values"]), r["correct_answer"])]
            audit["candidates"].append(dict(formula=expr, failed=failures))
            if not failures:
                rules.setdefault(k, expr)
        audit["selected"] = rules.get(k)
    return rules, log


def compile_rules(rules, train, hold, audit=None):
    if not rules:
        return ""
    packed = dict(rules)
    alternatives = {}
    for k in rules:
        others = [o["formula"] for o in (audit or {}).get(k, {}).get("candidates", [])
                  if o.get("failed") == [] and o["formula"] != rules[k]]
        if others:
            alternatives[k] = others
    if alternatives:
        packed["_alternatives"] = alternatives
    text = INITIAL_INSTRUCTIONS + "\n" + DEFS + MARK + json.dumps(packed, sort_keys=True)
    parsed = rules_from(text)
    if parsed != packed or any(not is_correct(verified_value(r, parsed), r["correct_answer"])
                              for k in rules for r in train[k] + hold[k]):
        return ""
    return text



def reordered(item):
    """Reorder only rectangular tables with one year per data column."""
    table, sep, notes = item["report"].partition("\nTEXT")
    lines = table.splitlines()
    rows = [line.split("|") for line in lines if "|" in line]
    if not rows or not all(len(r) == len(rows[0]) for r in rows):
        return item
    if not all(re.fullmatch(r"\d{4}", y.strip()) for y in rows[0][1:]):
        return item
    def flip(line):
        first, *rest = line.split("|")
        return "|".join([first, *reversed(rest)])
    changed = item | {"report": "\n".join(map(flip, lines)) + sep + notes}
    return changed if cells(item) and cells(item) == cells(changed) else item


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Validate each rewrite on the same held-out check questions."""
    best = INITIAL_INSTRUCTIONS
    history = []
    started = time.monotonic()
    if not learn or not check or max_rounds <= 0 or len(check) > MAX_CALLS - llm.calls():
        return best, history
    baseline, _ = score(llm, best, check)
    best_score = baseline
    stalled = 0
    longest_round = 0
    for turn in range(1, min(max_rounds, MAX_ROUNDS) + 1):
        start = time.monotonic()
        if (turn > 1 and best_score >= 100) or (stalled >= 2 and best_score >= 90):
            break
        confirm = turn == 1 and baseline == 100
        if llm.calls() + len(learn) + 1 + len(check) * (3 if confirm else 1) > MAX_CALLS:
            break
        # Reserve time for final test questions and a full scoring round.
        if start - started + max(180, longest_round * 1.5) > 1200:
            break
        learn_score, rows = score(llm, best, learn)
        train, hold, skipped = evidence(rows)
        prior = rules_from(best)
        proposals = discover(llm_creative, train, prior, turn) if train else {}
        rules, audit = verify(train, hold, proposals, prior)
        candidate = compile_rules(rules, train, hold, audit)
        replay_ok = bool(candidate)
        if candidate == best:
            candidate = ""
        trial = None
        if candidate:
            trial, _ = score(llm, candidate, check)
        repeat_base = repeat_trial = None
        if confirm and trial == 100:
            # Repeat both sides on the same Check data. Never promote on a tie.
            recheck = [reordered(r) for r in check]
            repeat_base, _ = score(llm, best, recheck)
            repeat_trial, _ = score(llm, candidate, recheck)
            best_score = (baseline + repeat_base) / 2
            trial = (trial + repeat_trial) / 2
        kept = trial is not None and (trial >= best_score + 2 or trial == 100 > best_score)
        if kept:
            best, best_score = candidate, trial
            stalled = 0
        else:
            stalled += 1
        elapsed = time.monotonic() - start
        longest_round = max(longest_round, elapsed)
        history.append(dict(round=turn, baseline=baseline, repeat_base=repeat_base, repeat_trial=repeat_trial, learn_score=learn_score,
                            check_score=trial, kept=kept, best_score=best_score,
                            calls=llm.calls(), seconds=round(elapsed, 2), instructions=candidate,
                            skipped=json.dumps(skipped), evidence=json.dumps(audit),
                            replay_ok=replay_ok))
        print(f"Round {turn}: check={trial}, kept={kept}, best={best_score}", flush=True)
    return best, history




# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
