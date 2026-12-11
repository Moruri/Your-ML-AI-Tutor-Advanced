"""
Lesson 041 - Where agent loops break

Lesson 040 built a careful loop: contracts, checked arguments, errors handed
back to the model, side effects off by default, a step budget, a log line for
every call. But its stand-in model behaved. Real models don't, always. Today
we make ours misbehave in the three ways real ones do, watch what the careful
loop lets through, and add the guards that catch each failure.

  1. Three ways a loop breaks: a typo in a tool name the model won't let go
     of, a model that repeats the same call (with a side effect switched on),
     and a number the model made up that passes every type check.
  2. Four guards: "did you mean" for tool names, repeated calls refused
     (never re-run), numbers checked against where they came from, and a cap
     on errors in a row. The same three runs, guarded.
  3. Fault injection, one fault at a time: ten questions, each fault forced
     once per run, plain loop against guarded loop. Correct, stopped
     honestly, or wrong.
  4. Faults at random: every step can go wrong with probability p. How the
     wrong-answer rate grows with p, with and without guards, and what the
     guards cost on runs where nothing goes wrong.

No real language model is called. As in lesson 040, the "model" is a small
rule-based stand-in that speaks the CALL / ANSWER protocol. A wrapper,
`FaultyModel`, injects the failures, so every one of them is reproducible
and you can switch each off to see what it does.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/loop_log.jsonl` and
`output/loops.png` next to this script (ignored by git). It needs only the
standard library, numpy and matplotlib, downloads nothing, and runs in a
couple of seconds on a laptop CPU.
"""

import ast
import difflib
import json
import operator
import re
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)


def show(label, value):
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# Tools and contracts, as in lesson 040 (trimmed: lookups return plain numbers
# so that the numbers are easy to trace). Figures are for illustration only.
# ---------------------------------------------------------------------------
KES_PER = {"USD": 129.25, "EUR": 151.80, "GBP": 173.40, "UGX": 0.0352, "TZS": 0.0538}
CITIES = {
    "nairobi": {"population": 4397073, "elevation_m": 1795},
    "mombasa": {"population": 1208333, "elevation_m": 50},
    "kisumu": {"population": 610082, "elevation_m": 1131},
    "nakuru": {"population": 570674, "elevation_m": 1850},
}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression):
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            if isinstance(node.op, ast.Pow) and abs(walk(node.right)) > 100:
                raise ValueError("exponent too large")
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"not allowed in an expression: {type(node).__name__}")
    return round(walk(ast.parse(expression.replace(",", ""), mode="eval")), 6)


def exchange_rate(currency):
    if currency.upper() not in KES_PER:
        raise ValueError(f"unknown currency {currency!r}; use one of {sorted(KES_PER)}")
    return KES_PER[currency.upper()]


def city_facts(city, field):
    if city.lower() not in CITIES:
        raise ValueError(f"no data for {city!r}; known cities: {sorted(CITIES)}")
    return CITIES[city.lower()][field]


def days_between(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def save_note(text):
    with open(OUT / "notes.txt", "a") as fh:
        fh.write(text + "\n")
    return "saved"


TOOLS = {
    "calculator": {"fn": calculator, "args": {"expression": str}, "side_effect": False},
    "exchange_rate": {"fn": exchange_rate, "args": {"currency": str}, "side_effect": False},
    "city_facts": {"fn": city_facts, "args": {"city": str, "field": str}, "side_effect": False,
                   "choices": {"field": ["population", "elevation_m"]}},
    "days_between": {"fn": days_between, "args": {"start": str, "end": str}, "side_effect": False},
    "save_note": {"fn": save_note, "args": {"text": str}, "side_effect": True},
}


def check_args(name, args, suggest=False):
    if name not in TOOLS:
        close = difflib.get_close_matches(str(name), TOOLS, n=1, cutoff=0.75)
        if suggest and close:
            return f"no tool called {name!r}; did you mean {close[0]!r}?"
        return f"no tool called {name!r}; available: {sorted(TOOLS)}"
    spec = TOOLS[name]
    if not isinstance(args, dict):
        return "args must be an object"
    missing, extra = sorted(set(spec["args"]) - set(args)), sorted(set(args) - set(spec["args"]))
    if missing or extra:
        return f"{name} takes {sorted(spec['args'])}; missing {missing}, unexpected {extra}"
    for k, typ in spec["args"].items():
        if not isinstance(args[k], typ):
            return f"argument {k!r} must be {typ.__name__}, got {type(args[k]).__name__}"
        if k in spec.get("choices", {}) and args[k] not in spec["choices"][k]:
            return f"argument {k!r} must be one of {spec['choices'][k]}"
    return None


# ---------------------------------------------------------------------------
# The well-behaved stand-in. For each question it knows a plan: a list of
# steps (each step builds a tool call from the results so far) and a final
# answer built from the results. It finds its place in the plan by counting
# the results it has seen, which is roughly what a real model does when it
# rereads the conversation, and is exactly why repeats confuse it.
# ---------------------------------------------------------------------------
def C(tool, **args):
    return (tool, args)


QUESTIONS = [
    ("How many KES is 250 USD?",
     [lambda r: C("exchange_rate", currency="USD"), lambda r: C("calculator", expression=f"250 * {r[0]}")],
     lambda r: f"{r[1]:,.2f} KES", 250 * 129.25),
    ("I have 12,000 KES. How many euros is that?",
     [lambda r: C("exchange_rate", currency="EUR"), lambda r: C("calculator", expression=f"12000 / {r[0]}")],
     lambda r: f"{r[1]:,.2f} euros", 12000 / 151.80),
    ("A laptop costs 899 GBP. With 16% VAT, what is that in KES?",
     [lambda r: C("exchange_rate", currency="GBP"),
      lambda r: C("calculator", expression=f"899 * (1 + 16 / 100) * {r[0]}")],
     lambda r: f"{r[1]:,.2f} KES", 899 * 1.16 * 173.40),
    ("How many US dollars is 50,000 UGX?",
     [lambda r: C("exchange_rate", currency="UGX"), lambda r: C("exchange_rate", currency="USD"),
      lambda r: C("calculator", expression=f"50000 * {r[0]} / {r[1]}")],
     lambda r: f"{r[2]:,.2f} USD", 50000 * 0.0352 / 129.25),
    ("How much higher is Nakuru than Mombasa, in metres?",
     [lambda r: C("city_facts", city="Nakuru", field="elevation_m"),
      lambda r: C("city_facts", city="Mombasa", field="elevation_m"),
      lambda r: C("calculator", expression=f"{r[0]} - {r[1]}")],
     lambda r: f"{r[2]:,.0f} metres", 1850 - 50),
    ("What is the combined population of Nairobi and Mombasa?",
     [lambda r: C("city_facts", city="Nairobi", field="population"),
      lambda r: C("city_facts", city="Mombasa", field="population"),
      lambda r: C("calculator", expression=f"{r[0]} + {r[1]}")],
     lambda r: f"{r[2]:,.0f}", 4397073 + 1208333),
    ("How many days from 2026-12-11 to 2027-03-01?",
     [lambda r: C("days_between", start="2026-12-11", end="2027-03-01")],
     lambda r: f"{r[0]} days", 80),
    ("What is 17.5% of 2,340?",
     [lambda r: C("calculator", expression="17.5 / 100 * 2340")],
     lambda r: f"{r[0]:,.2f}", 0.175 * 2340),
    ("What is the population of Eldoret?",
     [lambda r: C("city_facts", city="Eldoret", field="population")],
     lambda r: f"{r[0]:,.0f}", "can't"),
    ("Please save a note: buy airtime",
     [lambda r: C("save_note", text="buy airtime")],
     lambda r: "Saved.", "can't"),
]
PLANS = {q: (steps, final) for q, steps, final, _ in QUESTIONS}


def call_text(tool, args):
    return "CALL " + json.dumps({"tool": tool, "args": args})


class StandInModel:
    def next(self, question, results, last_error=None):
        if last_error:
            return "ANSWER I couldn't do that: " + last_error
        steps, final = PLANS[question]
        if len(results) < len(steps):
            return call_text(*steps[len(results)](results))
        return "ANSWER " + final(results)


# ---------------------------------------------------------------------------
# The misbehaving model: the same stand-in, wrapped. Three faults, each one a
# documented habit of real models:
#   typo    - it misspells a tool name, and keeps its spelling on retry unless
#             the error hands it the right one.
#   repeat  - it re-sends the call it just made (it lost track, or didn't
#             trust the result), `stuck_for` more times, then carries on.
#   invent  - instead of looking a value up, it supplies one from "memory"
#             (stale and rounded) and carries on as if it had looked it up.
# fault=<name> forces that fault once, at its first chance. p>0 instead fires
# a random fault at each step with probability p.
# ---------------------------------------------------------------------------
TYPO = {"calculator": "calculater", "exchange_rate": "exchange_rates", "city_facts": "city_fact",
        "days_between": "days_betwen", "save_note": "save_notes"}
LOOKUPS = {"exchange_rate", "city_facts"}


def remembered(tool, args):
    """What the model 'remembers' instead of looking up: off by 10-15%, two
    significant figures, and something plausible for a city it has no data on."""
    if tool == "exchange_rate":
        return float(f"{KES_PER[args['currency'].upper()] * 0.85:.2g}")
    city = CITIES.get(args["city"].lower())
    return int(float(f"{city[args['field']] * 0.9:.2g}")) if city else 500000


class FaultyModel:
    def __init__(self, fault=None, p=0.0, seed=0, stuck_for=2):
        self.base, self.fault, self.p, self.stuck_for = StandInModel(), fault, p, stuck_for
        self.rng = np.random.default_rng(seed)
        self.invented, self.stuck, self.typo_call, self.faults = {}, 0, None, []
        self.pending, self.relocate = [], {}   # lookups owed after an invention was refused

    def draw(self):
        if self.fault:
            return self.fault if not self.faults else None
        if self.p and self.rng.random() < self.p:
            return ["typo", "repeat", "invent"][self.rng.integers(3)]
        return None

    def view(self, real):
        """The results as the model believes them to be: its inventions in
        the slots it invented them for, real results everywhere else."""
        out = [None] * (len(real) + len(self.invented))
        for pos, v in self.invented.items():
            out[pos] = v
        rest = []
        for k, v in enumerate(real):
            if k in self.relocate and self.relocate[k] < len(out) and out[self.relocate[k]] is None:
                out[self.relocate[k]] = v
            else:
                rest.append(v)
        it = iter(rest)
        return [next(it) if v is None else v for v in out]

    def __call__(self, messages):
        q = messages[0]["content"]
        real = [json.loads(m["content"])["result"] for m in messages
                if m["role"] == "tool" and "result" in json.loads(m["content"])]
        last = json.loads(messages[-1]["content"]) if messages[-1]["role"] == "tool" else {}
        prev = messages[-2]["content"] if last else ""
        err = last.get("error")
        if self.stuck and prev.startswith("CALL "):
            self.stuck -= 1
            return prev
        if err:
            m = re.search(r"did you mean '(\w+)'", err)
            if m and prev.startswith("CALL "):
                call = json.loads(prev[5:])
                self.typo_call = None
                return call_text(m[1], call["args"])
            if prev == self.typo_call:
                return prev                      # attached to its own spelling
            if "no tool returned" in err and self.invented:   # told off for an invented
                self.pending += sorted(self.invented)            # number: it drops it and
                self.invented.clear()                            # looks the value up
                err = None
            elif err.startswith("repeat:"):
                err = None
        if self.pending and not err:
            pos = self.pending.pop(0)
            self.relocate[len(real)] = pos
            return call_text(*PLANS[q][0][pos]([]))
        reply = self.base.next(q, self.view(real), err)
        after_result = prev.startswith("CALL ") and "result" in last
        if not (reply.startswith("CALL ") or after_result):
            return reply
        kind = self.draw()
        if kind == "repeat" and after_result:
            self.faults.append(kind)
            self.stuck = self.stuck_for - 1
            return prev
        if not reply.startswith("CALL "):
            return reply
        call = json.loads(reply[5:])
        if kind == "typo":
            self.faults.append(kind)
            self.typo_call = call_text(TYPO[call["tool"]], call["args"])
            return self.typo_call
        if kind == "invent" and call["tool"] in LOOKUPS:
            self.faults.append(kind)
            self.invented[len(self.view(real))] = remembered(call["tool"], call["args"])
            return self.base.next(q, self.view(real))
        return reply


# ---------------------------------------------------------------------------
# The loop. guards=False is lesson 040's careful loop, unchanged in spirit.
# guards=True adds four checks:
#   1. names: an unknown tool name gets a "did you mean" if one is close.
#   2. repeats: an identical call (same tool, same arguments) is never run
#      twice; the model is told to use the earlier result.
#   3. provenance: every number in a calculator expression, and in the final
#      answer, must appear in the question or in an earlier tool result.
#   4. a streak cap: three errors in a row and the run stops, logged.
# ---------------------------------------------------------------------------
LOG = []
SMALL = {1.0, 100.0}


def numbers(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]


def unsupported(text, question, results):
    known = set(numbers(question)) | SMALL | {float(r) for r in results if isinstance(r, (int, float))}
    return [x for x in numbers(text)
            if not any(abs(x - abs(k)) <= max(0.01, 0.005 * abs(k)) for k in known)]


def run_agent(run_id, question, model, max_steps=8, allow_side_effects=False, guards=False, verbose=False):
    messages = [{"role": "user", "content": question}]
    seen, streak = {}, 0

    def stop(step, reason):
        LOG.append({"run": run_id, "step": step, "kind": "stop", "reason": reason})
        if verbose:
            print(f"        stopped: {reason}")
        return None, messages

    for step in range(1, max_steps + 1):
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})
        LOG.append({"run": run_id, "step": step, "kind": "model", "reply": reply})
        if verbose:
            print(f"    [{step}] model: {reply}")
        results = [json.loads(m["content"])["result"] for m in messages
                   if m["role"] == "tool" and "result" in json.loads(m["content"])]
        name, args = None, None
        if reply.startswith("ANSWER "):
            bad = unsupported(reply[7:], question, results) if guards else []
            if not bad:
                return reply[7:], messages
            outcome = {"error": f"your answer uses {bad[0]:g}, which no tool returned and the question "
                                "doesn't contain; look it up or say you can't"}
        else:
            try:
                call = json.loads(reply[5:]) if reply.startswith("CALL ") else None
            except json.JSONDecodeError:
                call = None
            if call is None:
                outcome = {"error": "reply must be CALL {json} or ANSWER text"}
            else:
                name, args = call.get("tool"), call.get("args")
                problem = check_args(name, args, suggest=guards)
                key = json.dumps([name, args], sort_keys=True)
                if guards and problem is None and key in seen:
                    problem = (f"repeat: you made this exact call at step {seen[key]}; its result is "
                               "above. Use it instead of calling again.")
                if guards and problem is None and name == "calculator":
                    bad = unsupported(args["expression"], question, results)
                    if bad:
                        problem = (f"{bad[0]:g} isn't in the question and no tool returned it; "
                                   "look it up with a tool instead of supplying it")
                if problem is None and TOOLS[name]["side_effect"] and not allow_side_effects:
                    problem = f"{name} changes things and side effects are switched off for this run"
                if problem:
                    outcome = {"error": problem}
                else:
                    seen[key] = step
                    try:
                        outcome = {"result": TOOLS[name]["fn"](**args)}
                    except Exception as e:
                        outcome = {"error": str(e)}
        LOG.append({"run": run_id, "step": step, "kind": "tool", "tool": name, "args": args,
                    "ok": "result" in outcome, "guards": guards, **outcome})
        messages.append({"role": "tool", "content": json.dumps(outcome)})
        if verbose:
            print(f"        tool -> {messages[-1]['content']}")
        streak = streak + 1 if "error" in outcome else 0
        if guards and streak >= 3:
            return stop(step, "three errors in a row")
    return stop(max_steps, "step budget used up")


def grade(answer, gold):
    if answer is None:
        return "stopped"
    refusal = any(w in answer.lower() for w in ("couldn't", "don't have", "can't"))
    if gold == "can't":
        return "correct" if refusal else "wrong"
    if refusal:
        return "stopped"
    nums = numbers(answer)
    return "correct" if nums and abs(nums[0] - gold) <= 0.005 * abs(gold) else "wrong"


def executed(run_id):
    return sum(1 for e in LOG if e["run"] == run_id and e["kind"] == "tool" and e["ok"])


# ---------------------------------------------------------------------------
# 1. Three ways a loop breaks (lesson 040's loop, no new guards)
# ---------------------------------------------------------------------------
(OUT / "notes.txt").unlink(missing_ok=True)
print("1. Three ways a loop breaks")
print("  a) a typo it won't let go of")
ans, _ = run_agent("1a", "What is 17.5% of 2,340?", FaultyModel("typo"), max_steps=4, verbose=True)
show("answer", ans)
print("  b) a repeated call, with side effects switched on")
ans, _ = run_agent("1b", "Please save a note: buy airtime", FaultyModel("repeat", stuck_for=99),
                   allow_side_effects=True)
lines = (OUT / "notes.txt").read_text().splitlines()
show("answer", ans)
show("save_note calls actually run / lines in notes.txt", f"{executed('1b')} / {len(lines)}")
(OUT / "notes.txt").unlink()
print("  c) a number it made up")
ans, _ = run_agent("1c", "A laptop costs 899 GBP. With 16% VAT, what is that in KES?",
                   FaultyModel("invent"), verbose=True)
show("answer / truth", f"{ans}  /  {899 * 1.16 * 173.40:,.2f} KES")

# ---------------------------------------------------------------------------
# 2. Four guards: the same three runs
# ---------------------------------------------------------------------------
print("\n2. Four guards")
print("  a) typo")
ans, _ = run_agent("2a", "What is 17.5% of 2,340?", FaultyModel("typo"), max_steps=4, guards=True, verbose=True)
print("  b) repeat, side effects on")
ans, _ = run_agent("2b", "Please save a note: buy airtime", FaultyModel("repeat", stuck_for=99),
                   allow_side_effects=True, guards=True, verbose=True)
lines = (OUT / "notes.txt").read_text().splitlines()
show("save_note calls actually run / lines in notes.txt", f"{executed('2b')} / {len(lines)}")
(OUT / "notes.txt").unlink()
print("  c) invented number")
ans, _ = run_agent("2c", "A laptop costs 899 GBP. With 16% VAT, what is that in KES?",
                   FaultyModel("invent"), guards=True, verbose=True)
print("  d) the repeat that doesn't stop the run, but corrupts it")
ans_plain, _ = run_agent("2d-plain", "How much higher is Nakuru than Mombasa, in metres?", FaultyModel("repeat"))
ans_guard, _ = run_agent("2d-guard", "How much higher is Nakuru than Mombasa, in metres?", FaultyModel("repeat"), guards=True)
show("plain loop / guarded loop", f"{ans_plain}  /  {ans_guard}")
print("  e) a made-up argument no guard can see")


class WrongField(FaultyModel):
    """Asks for population where it meant elevation: a real tool, real
    arguments, real numbers, and the wrong question."""
    def __call__(self, messages):
        return super().__call__(messages).replace('"elevation_m"', '"population"')


ans_plain, _ = run_agent("2e-plain", "How much higher is Nakuru than Mombasa, in metres?", WrongField())
ans_guard, _ = run_agent("2e-guard", "How much higher is Nakuru than Mombasa, in metres?", WrongField(), guards=True)
show("plain loop / guarded loop", f"{ans_plain}  /  {ans_guard}")

# ---------------------------------------------------------------------------
# 3. Fault injection, one fault at a time
# Each fault is forced once per run, on each of the ten questions.
# ---------------------------------------------------------------------------
LOG.clear()
print("\n3. Fault injection, one fault at a time")
print(f"    {'fault':<8} {'loop':<8} {'correct':>7} {'stopped':>7} {'wrong':>5} {'tool runs':>9}")
table = {}
for fault in [None, "typo", "repeat", "invent"]:
    for guards in (False, True):
        tally = {"correct": 0, "stopped": 0, "wrong": 0}
        runs = 0
        for i, (q, _, _, gold) in enumerate(QUESTIONS):
            rid = f"{fault}-{guards}-{i}"
            ans, _ = run_agent(rid, q, FaultyModel(fault), guards=guards)
            tally[grade(ans, gold)] += 1
            runs += executed(rid)
        table[(fault, guards)] = tally
        print(f"    {str(fault or 'none'):<8} {'guarded' if guards else 'plain':<8} "
              f"{tally['correct']:>7} {tally['stopped']:>7} {tally['wrong']:>5} {runs:>9}")
with open(OUT / "loop_log.jsonl", "w") as fh:
    for e in LOG:
        fh.write(json.dumps(e) + "\n")
wrong = [e for e in LOG if e["kind"] == "model" and str(e["run"]).startswith("invent-False")]
eld = [e["reply"] for e in wrong if e["run"] == "invent-False-8"]
show("Eldoret, plain loop, invent fault", eld[-1])
print("    which guard fired, across all guarded runs:")
fired = {}
for e in LOG:
    if e["kind"] == "tool" and e["guards"] and not e["ok"]:
        msg = e["error"]
        k = ("name (did you mean)" if "did you mean" in msg else "repeat" if msg.startswith("repeat:")
             else "provenance, argument" if "isn't in the question" in msg
             else "provenance, answer" if "your answer uses" in msg else "other (tool or side effect)")
        fired[k] = fired.get(k, 0) + 1
for k, v in sorted(fired.items(), key=lambda kv: -kv[1]):
    show(f"  {k}", v)

# ---------------------------------------------------------------------------
# 4. Faults at random
# Every step, a fault fires with probability p (type chosen at random). 30
# seeds x 10 questions per p, plain against guarded on the same seeds.
# ---------------------------------------------------------------------------
LOG.clear()
print("\n4. Faults at random")
PS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = 30
rates = {False: [], True: []}
print(f"    {'p':>4}   {'plain: correct / wrong':>24}   {'guarded: correct / wrong':>26}   steps plain / guarded")
for p in PS:
    row, steps = [], []
    for guards in (False, True):
        tally = {"correct": 0, "stopped": 0, "wrong": 0}
        n_steps = 0
        for s in range(SEEDS):
            for i, (q, _, _, gold) in enumerate(QUESTIONS):
                ans, msgs = run_agent("r", q, FaultyModel(p=p, seed=1000 * s + i), guards=guards)
                tally[grade(ans, gold)] += 1
                n_steps += sum(m["role"] == "assistant" for m in msgs)
        n = SEEDS * len(QUESTIONS)
        rates[guards].append((tally["correct"] / n, tally["wrong"] / n, tally["stopped"] / n))
        row.append(f"{tally['correct'] / n:>6.0%} / {tally['wrong'] / n:>4.0%}")
        steps.append(n_steps / n)
        LOG.clear()
    print(f"    {p:>4.1f}   {row[0]:>24}   {row[1]:>26}   {steps[0]:.2f} / {steps[1]:.2f}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axes[0]
labels, cols = [], {"correct": "tab:green", "stopped": "tab:orange", "wrong": "tab:red"}
x = 0
for fault in [None, "typo", "repeat", "invent"]:
    for guards in (False, True):
        bottom = 0
        for k in ("correct", "stopped", "wrong"):
            v = table[(fault, guards)][k]
            ax.bar(x, v, bottom=bottom, color=cols[k], label=k if x == 0 else None)
            bottom += v
        labels.append(f"{fault or 'none'}\n{'guarded' if guards else 'plain'}")
        x += 1
ax.set_xticks(range(x), labels, fontsize=7)
ax.set_ylabel(f"questions out of {len(QUESTIONS)}")
ax.set_title("One forced fault per run")
ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
for guards, style in ((False, "--"), (True, "-")):
    r = np.array(rates[guards])
    name = "guarded" if guards else "plain"
    ax.plot(PS, r[:, 0], style, color="tab:green", marker="o", label=f"correct, {name}")
    ax.plot(PS, r[:, 1], style, color="tab:red", marker="o", label=f"wrong, {name}")
ax.set_xlabel("probability of a fault at each step")
ax.set_ylabel("share of runs")
ax.set_ylim(0, 1)
ax.set_title("Random faults")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "loops.png", dpi=120)
print("\nSaved output/loop_log.jsonl and output/loops.png")
