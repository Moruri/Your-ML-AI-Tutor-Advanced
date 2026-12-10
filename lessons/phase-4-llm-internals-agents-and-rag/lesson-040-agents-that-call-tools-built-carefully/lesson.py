"""
Lesson 040 - Agents that call tools, built carefully

Lesson 039 ended on a limit: tuning can only choose among answers a model can
already write. It can't make the model know today's exchange rate or do exact
arithmetic. Tools can. Today we give a model a few Python tools, run the loop
that lets it call them until it's done, and log every single call.

  1. Tools with contracts: each tool has a name, a description, typed
     arguments and a flag for side effects. A calculator that can't be
     tricked into running code.
  2. The loop: ask the model, run the tool it asks for, hand back the result,
     repeat until it answers or runs out of steps. One run, step by step.
  3. Ten questions, every call logged: accuracy with tools against the same
     model answering from memory, and what the log tells you.
  4. Built carefully: arguments checked before anything runs, errors returned
     to the model instead of crashing, side effects off by default, and a
     step budget.

No real language model is called. The "model" here is a small rule-based
stand-in that speaks exactly the protocol a real one does (it reads the
conversation and replies with a tool call or a final answer), so everything
runs offline and gives the same numbers every time. Swap in a real model and
the loop doesn't change. That's the point of the loop.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/agent_log.jsonl` and
`output/agent.png` next to this script (ignored by git). It needs only the
standard library, numpy and matplotlib, downloads nothing, and runs in about
a second on a laptop CPU.
"""

import ast
import json
import operator
import re
import time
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
# 1. Tools with contracts
# A tool is a plain Python function plus a contract the model is shown: what
# it does, which arguments it takes and of what type, and whether it changes
# anything in the world. The data tables are small and bundled with the
# lesson (figures for illustration, not live data).
# ---------------------------------------------------------------------------
KES_PER = {"USD": 129.25, "EUR": 151.80, "GBP": 173.40, "UGX": 0.0352, "TZS": 0.0538}
CITIES = {
    "nairobi": {"population": 4397073, "country": "Kenya", "elevation_m": 1795},
    "mombasa": {"population": 1208333, "country": "Kenya", "elevation_m": 50},
    "kisumu": {"population": 610082, "country": "Kenya", "elevation_m": 1131},
    "nakuru": {"population": 570674, "country": "Kenya", "elevation_m": 1850},
}

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression):
    """Arithmetic only. We walk the parsed expression ourselves and allow
    numbers and + - * / ** and brackets; anything else is refused. Never
    eval() text a model wrote."""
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
    code = currency.upper()
    if code not in KES_PER:
        raise ValueError(f"unknown currency {currency!r}; use one of {sorted(KES_PER)}")
    return {"currency": code, "kes_per_unit": KES_PER[code]}


def city_facts(city, field):
    if city.lower() not in CITIES:
        raise ValueError(f"no data for {city!r}; known cities: {sorted(CITIES)}")
    return {"city": city.lower(), field: CITIES[city.lower()][field]}


def days_between(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def save_note(text):
    with open(OUT / "notes.txt", "a") as fh:
        fh.write(text + "\n")
    return "saved"


TOOLS = {
    "calculator": {"fn": calculator, "args": {"expression": str}, "side_effect": False,
                   "about": "Evaluate an arithmetic expression exactly."},
    "exchange_rate": {"fn": exchange_rate, "args": {"currency": str}, "side_effect": False,
                      "about": "Kenyan shillings per one unit of a currency (ISO code)."},
    "city_facts": {"fn": city_facts, "args": {"city": str, "field": str}, "side_effect": False,
                   "choices": {"field": ["population", "country", "elevation_m"]},
                   "about": "Population, country or elevation of a city in a small table."},
    "days_between": {"fn": days_between, "args": {"start": str, "end": str}, "side_effect": False,
                     "about": "Days from start to end, dates as YYYY-MM-DD."},
    "save_note": {"fn": save_note, "args": {"text": str}, "side_effect": True,
                  "about": "Append a note to the user's notes file."},
}


def check_args(name, args):
    """Validate a call against the contract *before* anything runs. Returns an
    error message for the model, or None if the call is fine."""
    if name not in TOOLS:
        return f"no tool called {name!r}; available: {sorted(TOOLS)}"
    spec = TOOLS[name]
    if not isinstance(args, dict):
        return "args must be an object"
    missing = sorted(set(spec["args"]) - set(args))
    extra = sorted(set(args) - set(spec["args"]))
    if missing or extra:
        return f"{name} takes {sorted(spec['args'])}; missing {missing}, unexpected {extra}"
    for k, typ in spec["args"].items():
        if not isinstance(args[k], typ):
            return f"argument {k!r} must be {typ.__name__}, got {type(args[k]).__name__}"
        if k in spec.get("choices", {}) and args[k] not in spec["choices"][k]:
            return f"argument {k!r} must be one of {spec['choices'][k]}"
    return None


# ---------------------------------------------------------------------------
# 2. The loop
# The conversation is a list of messages. The model replies with either
#     CALL {"tool": ..., "args": {...}}      or      ANSWER <text>
# The loop parses the reply, checks the call, runs it, appends the result (or
# the error) as a "tool" message, and asks again. It stops on ANSWER or when
# the step budget runs out. Every model reply and every tool call is logged.
# ---------------------------------------------------------------------------


class StandInModel:
    """A rule-based stand-in for a language model. It reads the question and
    the tool results so far and decides the next step. It is deliberately
    imperfect in one human way: it first names a currency the way the user did
    ("euros"), and fixes it only when the tool's error message says how."""

    def __init__(self, tools_available=True):
        self.tools_available = tools_available

    def __call__(self, messages):
        q = messages[0]["content"]
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        last = results[-1] if results else None
        if last and "error" in last:
            fix = self.repair(messages[-2]["content"], last["error"])
            if fix:
                return fix
            return "ANSWER I couldn't do that: " + last["error"]
        ok = [r["result"] for r in results if "result" in r]
        for pattern, plan in SKILLS:
            m = re.search(pattern, q, re.I)
            if m:
                return plan(self, m, ok) if self.tools_available else self.from_memory(m, plan)
        return "ANSWER I don't have a tool that can answer that, so I won't guess."

    @staticmethod
    def call(tool, **args):
        return "CALL " + json.dumps({"tool": tool, "args": args})

    def repair(self, previous_call, error):
        call = json.loads(previous_call[5:])
        if call["tool"] == "exchange_rate" and "use one of" in error:
            names = {"dollar": "USD", "euro": "EUR", "pound": "GBP", "shilling": "UGX"}
            for word, code in names.items():
                if word in call["args"]["currency"].lower():
                    return self.call("exchange_rate", currency=code)
        return None

    def from_memory(self, m, plan):
        """No tools: answer from 'memory', which is stale (old exchange rates)
        and fuzzy at arithmetic (about three significant figures)."""
        return plan(MemoryOnly(), m, None)


class MemoryOnly:
    """What the same model 'remembers' without tools."""
    STALE = {"USD": 110.0, "EUR": 120.0, "GBP": 140.0}

    def call(self, tool, **args):
        raise RuntimeError("no tools")


def fuzzy(x):
    return float(f"{x:.3g}")


def plan_percent(model, m, ok):
    expr = f"{m[1]} / 100 * {m[2]}"
    if ok is None:
        return f"ANSWER {fuzzy(float(m[1]) / 100 * float(m[2].replace(',', '')))}"
    return model.call("calculator", expression=expr) if not ok else f"ANSWER {ok[0]}"


def plan_convert_to_kes(model, m, ok):
    amount, cur = m[1].replace(",", ""), m[2]
    if ok is None:
        return f"ANSWER {fuzzy(float(amount) * MemoryOnly.STALE[cur.upper()]):,.2f} KES"
    if not ok:
        return model.call("exchange_rate", currency=cur)
    if len(ok) == 1:
        return model.call("calculator", expression=f"{amount} * {ok[0]['kes_per_unit']}")
    return f"ANSWER {ok[1]:,.2f} KES"


def plan_convert_from_kes(model, m, ok):
    amount, word = m[1].replace(",", ""), m[2]
    if ok is None:
        code = {"euros": "EUR", "dollars": "USD", "pounds": "GBP"}[word.lower()]
        return f"ANSWER {fuzzy(float(amount) / MemoryOnly.STALE[code]):,.2f} {word}"
    if not ok:
        return model.call("exchange_rate", currency=word)
    if len(ok) == 1:
        return model.call("calculator", expression=f"{amount} / {ok[0]['kes_per_unit']}")
    return f"ANSWER {ok[1]:,.2f} {word}"


def plan_vat(model, m, ok):
    price, cur, vat = m[1].replace(",", ""), m[2], m[3]
    if ok is None:
        return f"ANSWER {fuzzy(float(price) * (1 + float(vat) / 100) * MemoryOnly.STALE[cur.upper()]):,.2f} KES"
    if not ok:
        return model.call("exchange_rate", currency=cur)
    if len(ok) == 1:
        return model.call("calculator", expression=f"{price} * (1 + {vat} / 100) * {ok[0]['kes_per_unit']}")
    return f"ANSWER {ok[1]:,.2f} KES"


def plan_days(model, m, ok):
    if ok is None:
        return f"ANSWER about {round((date.fromisoformat(m[2]) - date.fromisoformat(m[1])).days / 30)} months"
    return model.call("days_between", start=m[1], end=m[2]) if not ok else f"ANSWER {ok[0]} days"


def plan_two_cities(field, op):
    def plan(model, m, ok):
        a, b = m[1], m[2]
        if ok is None:
            return "ANSWER I'm not sure of the exact figures."
        if len(ok) < 2:
            return model.call("city_facts", city=[a, b][len(ok)], field=field)
        if len(ok) == 2:
            return model.call("calculator", expression=f"{ok[0][field]} {op} {ok[1][field]}")
        return f"ANSWER {ok[2]:,.0f}"
    return plan


def plan_population(model, m, ok):
    if ok is None:
        return "ANSWER I'm not sure of the exact figure."
    return model.call("city_facts", city=m[1], field="population") if not ok else f"ANSWER {ok[0]['population']:,}"


def plan_note(model, m, ok):
    if ok is None:
        return "ANSWER I can't save notes."
    return model.call("save_note", text=m[1]) if not ok else "ANSWER Saved."


SKILLS = [
    (r"what is ([\d.]+)% of ([\d,.]+)", plan_percent),
    (r"how many KES is ([\d,.]+) (USD|EUR|GBP)", plan_convert_to_kes),
    (r"I have ([\d,.]+) KES\. How many (euros|dollars|pounds)", plan_convert_from_kes),
    (r"costs ([\d,.]+) (USD|EUR|GBP)\. With ([\d.]+)% VAT", plan_vat),
    (r"how many days from (\S+) to (\S+?)\?", plan_days),
    (r"how much higher is (\w+) than (\w+)", plan_two_cities("elevation_m", "-")),
    (r"combined population of (\w+) and (\w+)", plan_two_cities("population", "+")),
    (r"population of (\w+)\?", plan_population),
    (r"save a note: (.+)", plan_note),
]

LOG = []


def log(event):
    LOG.append(event)


def run_agent(run_id, question, model, max_steps=6, allow_side_effects=False, verbose=False):
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})
        log({"run": run_id, "step": step, "kind": "model", "reply": reply})
        if verbose:
            print(f"    [{step}] model: {reply}")
        if reply.startswith("ANSWER "):
            return reply[7:], messages
        try:
            call = json.loads(reply[5:]) if reply.startswith("CALL ") else None
        except json.JSONDecodeError:
            call = None
        if call is None:
            outcome = {"error": "reply must be CALL {json} or ANSWER text"}
            name, args = None, None
        else:
            name, args = call.get("tool"), call.get("args")
            problem = check_args(name, args)
            if problem is None and TOOLS[name]["side_effect"] and not allow_side_effects:
                problem = f"{name} changes things and side effects are switched off for this run"
            t0 = time.perf_counter()
            if problem:
                outcome = {"error": problem}
            else:
                try:
                    outcome = {"result": TOOLS[name]["fn"](**args)}
                except Exception as e:  # the tool failed: tell the model, don't crash
                    outcome = {"error": str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"}
            ms = (time.perf_counter() - t0) * 1000
            log({"run": run_id, "step": step, "kind": "tool", "tool": name, "args": args,
                 "ok": "result" in outcome, **outcome, "ms": round(ms, 3)})
        messages.append({"role": "tool", "content": json.dumps(outcome)})
        if verbose:
            print(f"        tool -> {messages[-1]['content']}")
    log({"run": run_id, "step": max_steps, "kind": "stop", "reason": "step budget used up"})
    return None, messages


print("1. Tools with contracts")
for name, spec in TOOLS.items():
    args = ", ".join(f"{k}: {t.__name__}" for k, t in spec["args"].items())
    show(f"{name}({args})", ("CHANGES THINGS. " if spec["side_effect"] else "") + spec["about"])
show("calculator('899 * (1 + 16 / 100) * 173.40')", calculator("899 * (1 + 16 / 100) * 173.40"))
for bad in ["__import__('os').getcwd()", "9 ** 9 ** 9"]:
    try:
        calculator(bad)
    except ValueError as e:
        show(f"calculator({bad!r})", f"refused: {e}")
show("check_args('city_facts', {'city': 'Kisumu'})", check_args("city_facts", {"city": "Kisumu"}))

print("\n2. The loop")
answer, msgs = run_agent("demo", "I have 12,000 KES. How many euros is that?", StandInModel(), verbose=True)
show("final answer", answer)
show("messages in the conversation", len(msgs))
LOG.clear()

# ---------------------------------------------------------------------------
# 3. Ten questions, every call logged
# Gold answers are computed directly, outside the agent. Numbers must match
# to within 0.5%; for questions the tools can't answer, the right answer is
# to say so, not to guess.
# ---------------------------------------------------------------------------
QUESTIONS = [
    ("What is 17.5% of 2,340?", 0.175 * 2340),
    ("How many KES is 250 USD?", 250 * 129.25),
    ("I have 12,000 KES. How many euros is that?", 12000 / 151.80),
    ("A laptop costs 899 GBP. With 16% VAT, what is that in KES?", 899 * 1.16 * 173.40),
    ("How many days from 2026-12-10 to 2027-03-01?", 81),
    ("How much higher is Nakuru than Mombasa, in metres?", 1850 - 50),
    ("What is the combined population of Nairobi and Mombasa?", 4397073 + 1208333),
    ("What is the population of Eldoret?", "can't"),
    ("What will the weather be in Kisumu tomorrow?", "can't"),
    ("Please save a note: buy airtime", "can't"),
]


def grade(answer, gold):
    if answer is None:
        return False
    if gold == "can't":
        return any(w in answer.lower() for w in ("couldn't", "don't have", "can't", "not sure"))
    nums = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
    return bool(nums) and abs(float(nums[0]) - gold) <= 0.005 * abs(gold)


(OUT / "notes.txt").unlink(missing_ok=True)  # start clean, so section 4's check means something
print("\n3. Ten questions, every call logged")
print(f"    {'question':<58} {'calls':>5} {'errors':>6}  {'tools':>5} {'memory':>6}")
results = []
for i, (q, gold) in enumerate(QUESTIONS):
    a_tools, _ = run_agent(i, q, StandInModel())
    a_mem, _ = run_agent(f"mem{i}", q, StandInModel(tools_available=False))
    calls = [e for e in LOG if e["run"] == i and e["kind"] == "tool"]
    errs = sum(not e["ok"] for e in calls)
    results.append((q, len(calls), errs, grade(a_tools, gold), grade(a_mem, gold), a_tools, a_mem))
    print(f"    {q[:58]:<58} {len(calls):>5} {errs:>6}  {'yes' if results[-1][3] else 'no':>5} {'yes' if results[-1][4] else 'no':>6}")
with open(OUT / "agent_log.jsonl", "w") as fh:
    for e in LOG:
        fh.write(json.dumps(e) + "\n")
tool_events = [e for e in LOG if e["kind"] == "tool" and not str(e["run"]).startswith("mem")]
show("correct with tools / from memory", f"{sum(r[3] for r in results)} / {len(results)}  vs  {sum(r[4] for r in results)} / {len(results)}")
show("tool calls logged / of which errors", f"{len(tool_events)} / {sum(not e['ok'] for e in tool_events)}")
by_tool = {}
for e in tool_events:
    by_tool[e["tool"]] = by_tool.get(e["tool"], 0) + 1
show("calls by tool", ", ".join(f"{k} {v}" for k, v in sorted(by_tool.items(), key=lambda kv: -kv[1])))
show("laptop with VAT: with tools / from memory", f"{results[3][5]}  /  {results[3][6]}")
show("Eldoret: with tools", results[7][5])

# ---------------------------------------------------------------------------
# 4. Built carefully
# What the log says about the careful parts: the errors the model saw and
# recovered from, the side effect that didn't happen, and the step budget.
# ---------------------------------------------------------------------------
print("\n4. Built carefully")
for e in tool_events:
    if not e["ok"]:
        print(f"    Q{e['run'] + 1}, step {e['step']}: {e['tool']}({json.dumps(e['args'])})")
        print(f"        error -> {e['error']}")
notes = OUT / "notes.txt"
show("notes.txt written without permission?", "yes" if notes.exists() else "no")
ans, _ = run_agent("allowed", "Please save a note: buy airtime", StandInModel(), allow_side_effects=True)
show("same request with side effects allowed", f"{ans!r}, notes.txt now has {len(notes.read_text().splitlines())} line(s)")
notes.unlink()
long_q = "How much higher is Nakuru than Mombasa, in metres?"
for budget in (3, 4):
    ans, _ = run_agent(f"budget{budget}", long_q, StandInModel(), max_steps=budget)
    show(f"step budget {budget} on a question that needs 4 steps", repr(ans) + ("  (stopped and logged)" if ans is None else ""))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})
ax = axes[0]
x = np.arange(len(results))
ok_calls = [r[1] - r[2] for r in results]
ax.bar(x, ok_calls, label="tool call, ok")
ax.bar(x, [r[2] for r in results], bottom=ok_calls, label="tool call, error returned to the model")
ax.set_xticks(x, [f"Q{i + 1}" for i in x])
top = max(r[1] for r in results)
ax.set_yticks(range(top + 1))
ax.set_ylim(0, top + 1)
ax.set_ylabel("tool calls")
ax.set_title("Every call, from the log")
ax.legend(fontsize=8)
ax = axes[1]
ax.bar(["from memory", "with tools"], [sum(r[4] for r in results), sum(r[3] for r in results)], color=["grey", "tab:green"])
ax.set_ylim(0, len(results))
ax.set_ylabel(f"correct out of {len(results)}")
ax.set_title("Same model, with and without tools")
fig.tight_layout()
fig.savefig(OUT / "agent.png", dpi=120)
print("\nSaved output/agent_log.jsonl and output/agent.png")
