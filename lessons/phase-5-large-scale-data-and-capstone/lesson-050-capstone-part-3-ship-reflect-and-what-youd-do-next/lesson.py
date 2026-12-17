"""
Lesson 050 - Capstone, part 3: ship, reflect and what you'd do next

Part 2 built the pipeline, opened the test set once, and found a model that
looked better than the baseline but not conclusively so. Part 3 turns that
into something finished: a small package someone else could run, a write-up
that says what happened, a way to keep checking the model after it ships, and
an honest list of what you'd do with more time. This script finishes the
example capstone from lessons 048 and 049, the early warning for Mji Bikes
docks that are about to run out of bikes:

  1. Decide what to ship, given a result that didn't meet the success rule.
  2. Package a minimal version: the model as a JSON file, and one small
     predict script that anyone can run.
  3. Check the package: same predictions as part 2, sensible behaviour on
     bad input, and fast enough.
  4. Write it up: a short report generated from the saved results.
  5. After shipping: watch the model week by week, as new data arrives.
  6. Reflect, and list what you'd do next, in order.
  7. The end of the track: what fifty lessons add up to.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It writes a small package into `output/ship/`
(`model.json`, `predict.py`, `example_input.csv`, `README.md`), plus
`output/report.md`, `output/next_steps.md` and `output/shipping.png`, all
under `output/` (ignored by git). It needs only the standard library, numpy
and matplotlib, downloads nothing, and runs in a few seconds on a laptop CPU.
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SHIP = OUT / "ship"
SHIP.mkdir(parents=True, exist_ok=True)
SEED = 48  # lesson 048's seed: the same data, exactly
T_START = time.perf_counter()


def show(label, value):
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# The data, exactly as lessons 048 and 049 generated it (make_data unchanged).
# ---------------------------------------------------------------------------
DOCKS = ["Kenyatta Ave", "Moi Ave", "Uhuru Park", "Railways", "Westlands", "Kilimani",
         "Ngara", "Upper Hill", "Parklands", "Hurlingham", "Yaya Centre", "Museum Hill"]
DAYS, HOURS, CAP = 70, range(6, 22), 20
OFFICE_DAY = 42


def make_data(seed):
    rng = np.random.default_rng(seed)
    morning = rng.integers(8, 16, len(DOCKS))
    pull = rng.uniform(0.6, 1.6, len(DOCKS))
    commuter = rng.uniform(-1, 1, len(DOCKS))
    west = DOCKS.index("Westlands")
    morning[west], pull[west], commuter[west] = 9, 1.2, 0.8
    rows = []
    for day in range(DAYS):
        weekend = day % 7 >= 5
        rain_day = rng.random() < 0.3
        mood = rng.lognormal(0, 0.2)
        for d, dock in enumerate(DOCKS):
            bikes, empty_prev, change_prev, hour_rows = int(morning[d]), 0, 0, []
            for h in HOURS:
                rain = int(rain_day and rng.random() < 0.6)
                rush = np.exp(-((h - 8) / 1.2) ** 2) - np.exp(-((h - 17.5) / 1.5) ** 2)
                out_rate = mood * pull[d] * (2.5 + 3 * max(0, commuter[d] * rush) * (not weekend)) * (0.6 if rain else 1)
                in_rate = pull[d] * (2.5 + 3 * max(0, -commuter[d] * rush) * (not weekend)) * (0.6 if rain else 1)
                if dock == "Westlands" and day >= OFFICE_DAY and not weekend and 7 <= h <= 9:
                    out_rate *= 2.5
                start, empty = bikes, 0
                for _ in range(4):
                    bikes = min(CAP, max(0, bikes + rng.poisson(in_rate / 4) - rng.poisson(out_rate / 4)))
                    empty |= bikes == 0
                hour_rows.append({"day": day, "week": day // 7 + 1, "weekday": day % 7, "hour": h,
                                  "dock": dock, "rain": rain, "bikes_now": start,
                                  "change_last_hour": change_prev, "empty_last_hour": empty_prev,
                                  "bikes_at_end_of_hour": bikes, "empty": int(empty)})
                change_prev, empty_prev = bikes - start, int(empty)
            for now, nxt in zip(hour_rows, hour_rows[1:]):
                now["empty_next_hour"] = nxt["empty"]
                del now["empty"]
                rows.append(now)
            hour_rows = []
    return rows


ROWS = make_data(SEED)
COLS = list(ROWS[0])
A = {c: np.array([r[c] for r in ROWS]) for c in COLS}
for c in COLS:
    if c != "dock":
        A[c] = A[c].astype(int)
y = A["empty_next_hour"].astype(float)
split = np.where(A["week"] <= 6, "train", np.where(A["week"] <= 8, "val", "test"))
TR, VA, TE = split == "train", split == "val", split == "test"
TV = TR | VA
WEST_AM = (A["dock"] == "Westlands") & (A["hour"] >= 7) & (A["hour"] <= 9) & (A["weekday"] < 5)


def fit_logistic(X, t, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, X.T @ (p - t) + l2 * w)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def brier(p, t):
    return float(np.mean((p - t) ** 2))


def recent_rate(block, k):
    out = np.zeros(len(y))
    for day in range(DAYS):
        past = block & (A["day"] < day) & (A["day"] >= day - k)
        out[block & (A["day"] == day)] = y[past].mean() if past.sum() else 0.0
    return out


REC3 = recent_rate(WEST_AM, 3)


def features(mask, kind):
    cols = [np.ones(mask.sum())] + [A[c][mask].astype(float) for c in
                                    ("bikes_now", "change_last_hour", "empty_last_hour", "rain")]
    if kind == "chosen":
        cols += [(A["dock"][mask] == d).astype(float) for d in DOCKS[1:]] + [REC3[mask]]
    return np.column_stack(cols)


BASE, CHOSEN = "baseline", "chosen"
W = {k: fit_logistic(features(TV, k), y[TV]) for k in (BASE, CHOSEN)}  # refit on weeks 1-8, as in part 2


def predict(kind, mask):
    return sigmoid(features(mask, kind) @ W[kind])


# ---------------------------------------------------------------------------
# 1. Decide what to ship
# ---------------------------------------------------------------------------
print("1. Decide what to ship")
p_b, p_c = predict(BASE, TE), predict(CHOSEN, TE)
show("part 2 test Brier, baseline | chosen", f"{brier(p_b, y[TE]):.4f} | {brier(p_c, y[TE]):.4f}")
show("part 2 verdict", "gain +0.0019, 95% by day [-0.0005, +0.0043]: not conclusive")
wm = WEST_AM[TE]
show("Westlands mornings, test Brier, baseline | chosen", f"{brier(p_b[wm], y[TE][wm]):.4f} | {brier(p_c[wm], y[TE][wm]):.4f}")
SHIPPED = CHOSEN
show("decision", "ship the chosen model, keep the baseline as a fallback")

# ---------------------------------------------------------------------------
# 2. Package a minimal version
# The model is a handful of numbers. Save them, with everything needed to
# rebuild the features, as JSON: readable, portable, and impossible to execute.
# ---------------------------------------------------------------------------
print("\n2. Package a minimal version")
feature_names = ["intercept", "bikes_now", "change_last_hour", "empty_last_hour", "rain"] + \
    [f"dock={d}" for d in DOCKS[1:]] + ["west_am_recent_3"]
model_doc = {
    "name": "mji-bikes-dock-empty-early-warning",
    "version": "0.1.0",
    "trained_on": "weeks 1-8 of the lesson 048 simulated data (seed 48)",
    "predicts": "probability that the dock runs out of bikes during the hour after this one",
    "docks": DOCKS,
    "features": feature_names,
    "weights": [round(float(v), 10) for v in W[CHOSEN]],
    "recent_rate": {"dock": "Westlands", "hours": [7, 8, 9], "weekdays_only": True, "days": 3},
    "fallback": {"features": feature_names[:5], "weights": [round(float(v), 10) for v in W[BASE]]},
    "input_columns": ["day", "weekday", "hour", "dock", "rain", "bikes_now", "change_last_hour", "empty_last_hour"],
}
(SHIP / "model.json").write_text(json.dumps(model_doc, indent=2) + "\n")

PREDICT_PY = '''"""Score dock-hours with the shipped early-warning model.

    python predict.py model.json input.csv history.csv > predictions.csv

input.csv has one row per dock-hour to score, with the columns listed in
model.json's "input_columns". history.csv holds earlier dock-hours WITH their
outcomes (empty_next_hour), which the recent-rate feature needs.
Uses only the Python standard library.
"""
import csv
import json
import math
import sys


def recent_rate(row, history, rule):
    in_block = (row["dock"] == rule["dock"] and int(row["hour"]) in rule["hours"]
                and (int(row["weekday"]) < 5 or not rule["weekdays_only"]))
    if not in_block:
        return 0.0
    day = int(row["day"])
    past = [int(h["empty_next_hour"]) for h in history
            if h["dock"] == rule["dock"] and int(h["hour"]) in rule["hours"]
            and (int(h["weekday"]) < 5 or not rule["weekdays_only"])
            and day - rule["days"] <= int(h["day"]) < day]
    return sum(past) / len(past) if past else 0.0


def featurise(row, model, history):
    dock = row["dock"]
    if dock not in model["docks"]:
        raise ValueError(f"unknown dock: {dock!r}")
    bikes = float(row["bikes_now"])
    if not 0 <= bikes <= 20:
        raise ValueError(f"bikes_now out of range: {bikes}")
    x = [1.0, bikes, float(row["change_last_hour"]), float(row["empty_last_hour"]), float(row["rain"])]
    x += [1.0 if dock == d else 0.0 for d in model["docks"][1:]]
    x.append(recent_rate(row, history, model["recent_rate"]))
    return x


def predict_one(row, model, history):
    x = featurise(row, model, history)
    z = sum(w * v for w, v in zip(model["weights"], x))
    return 1 / (1 + math.exp(-z))


def main(argv):
    if len(argv) != 4:
        # Refuse to guess: without history the recent-rate feature would be 0,
        # and the predictions would be quietly worse.
        print(__doc__)
        return 2
    model = json.load(open(argv[1]))
    rows = list(csv.DictReader(open(argv[2], newline="")))
    history = list(csv.DictReader(open(argv[3], newline="")))
    missing = [c for c in model["input_columns"] if rows and c not in rows[0]]
    if missing:
        print(f"input is missing columns: {missing}", file=sys.stderr)
        return 1
    out = csv.writer(sys.stdout)
    out.writerow(["day", "hour", "dock", "probability"])
    for i, row in enumerate(rows):
        try:
            p = predict_one(row, model, history)
        except (ValueError, KeyError) as e:
            print(f"row {i + 2}: {e}; skipped", file=sys.stderr)
            continue
        out.writerow([row["day"], row["hour"], row["dock"], f"{p:.6f}"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''
(SHIP / "predict.py").write_text(PREDICT_PY)

INPUT_COLS = model_doc["input_columns"]
test_idx = np.where(TE)[0]
with open(SHIP / "example_input.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(INPUT_COLS)
    for i in test_idx:
        w.writerow([ROWS[i][c] for c in INPUT_COLS])
with open(SHIP / "history.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(INPUT_COLS + ["empty_next_hour"])
    for i in range(len(ROWS)):  # every dock-hour with its outcome; predict.py only looks back
        w.writerow([ROWS[i][c] for c in INPUT_COLS] + [ROWS[i]["empty_next_hour"]])

(SHIP / "README.md").write_text(f"""# {model_doc['name']} {model_doc['version']}

Predicts, at the top of each hour, the probability that a Mji Bikes dock runs
out of bikes during the **next** hour.

## Run it

    python predict.py model.json example_input.csv history.csv > predictions.csv

Needs only Python 3 and its standard library.

## What's inside

- `model.json`: feature names, weights, the list of known docks, and the
  baseline kept as a fallback.
- `predict.py`: builds the features and scores each row.
- `example_input.csv`: the test weeks (weeks 9-10), without labels.
- `history.csv`: earlier dock-hours with their outcomes, for the recent-rate
  feature. Only days before the row being scored are used.

## Known limits

- Trained on simulated data; see the lesson 048 data card.
- On the test weeks it scored Brier 0.0558 against the baseline's 0.0577,
  a gain whose 95% interval includes zero.
- Westlands weekday mornings changed in week 7; the recent-rate feature
  follows such changes with a lag of about three days.
""")
for f in sorted(p for p in SHIP.iterdir() if p.is_file()):
    show(f"output/ship/{f.name}", f"{f.stat().st_size:,} bytes")

# ---------------------------------------------------------------------------
# 3. Check the package
# Run it as a separate process, the way a user would, and compare with part 2.
# ---------------------------------------------------------------------------
print("\n3. Check the package")
t0 = time.perf_counter()
run = subprocess.run([sys.executable, "predict.py", "model.json", "example_input.csv", "history.csv"],
                     cwd=SHIP, capture_output=True, text=True)
elapsed = time.perf_counter() - t0
pkg = np.array([float(r["probability"]) for r in csv.DictReader(run.stdout.splitlines())])
show("rows scored by the package", f"{len(pkg):,}")
show("largest difference from part 2's predictions", f"{np.abs(pkg - p_c).max():.2e}")
show("package Brier on the test weeks", f"{brier(pkg, y[TE]):.4f}")
show("time to start and score the test weeks", f"{elapsed:.2f} s")

# Bad input: an unknown dock, an impossible bike count, a missing column.
bad = SHIP / "bad_input.csv"
with open(bad, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(INPUT_COLS)
    good = [ROWS[test_idx[0]][c] for c in INPUT_COLS]
    w.writerow(good)
    w.writerow([good[0], good[1], good[2], "Kilimani North"] + good[4:])
    w.writerow(good[:5] + [35] + good[6:])
r = subprocess.run([sys.executable, "predict.py", "model.json", "bad_input.csv", "history.csv"], cwd=SHIP,
                   capture_output=True, text=True)
show("bad input: rows scored", len(r.stdout.strip().splitlines()) - 1)
for line in r.stderr.strip().splitlines():
    print(f"    stderr: {line}")
bad.unlink()
r = subprocess.run([sys.executable, "predict.py", "model.json", "example_input.csv"], cwd=SHIP,
                   capture_output=True, text=True)
show("called without history.csv: exit code", r.returncode)

# What would have happened if it had guessed instead? Score with an empty history.
sys.dont_write_bytecode = True  # keep __pycache__ out of the package folder
sys.path.insert(0, str(SHIP))
import predict as shipped  # noqa: E402
model_loaded = json.loads((SHIP / "model.json").read_text())
guessed = np.array([shipped.predict_one({c: str(ROWS[i][c]) for c in INPUT_COLS}, model_loaded, []) for i in test_idx])
show("if it had guessed (recent rate = 0): test Brier", f"{brier(guessed, y[TE]):.4f}")
show("  on Westlands mornings, guessed | correct", f"{brier(guessed[wm], y[TE][wm]):.4f} | {brier(p_c[wm], y[TE][wm]):.4f}")

# ---------------------------------------------------------------------------
# 4. Write it up
# ---------------------------------------------------------------------------
print("\n4. Write it up")
report = f"""# Dock-empty early warning: capstone report

**Question.** At the start of each hour, which Mji Bikes docks will run out of
bikes during the next hour, so the rebalancing van can be sent in time?

**Data.** Ten weeks of simulated dock-hours (12,600 rows), split by time:
weeks 1-6 train, 7-8 validation, 9-10 test. The test set was sealed in part 1
(fingerprint 2e90cab2c645) and opened once, in part 2.

**Models.** Baseline: logistic regression on bikes now, change over the last
hour, empty last hour, rain. Shipped: the same, plus the dock and the share of
Westlands weekday-morning dock-hours that ran empty over the previous 3 days.

| Test weeks (9-10) | Brier | 
|---|---|
| baseline | {brier(p_b, y[TE]):.4f} |
| shipped model | {brier(p_c, y[TE]):.4f} |

**Result.** The shipped model scored {brier(p_b, y[TE]) - brier(p_c, y[TE]):.4f} better in Brier, with a 95%
interval by day of [-0.0005, +0.0043]. The pre-registered success rule was
**not met**: the improvement is plausible but not conclusive. Most of it comes
from Westlands weekday mornings (Brier {brier(p_b[wm], y[TE][wm]):.4f} to {brier(p_c[wm], y[TE][wm]):.4f}).

**Failure cases.** Missed empties were docks with 4 or more bikes at the top of
the hour that emptied quickly. Confident false alarms were docks that were
empty at the top of the hour but refilled before or during the next hour.

**Limits.** Simulated data; 14 test days; an alert rule that depends on a
budget operations hasn't confirmed.
"""
(OUT / "report.md").write_text(report)
show("written", f"output/report.md ({len(report.splitlines())} lines)")

# ---------------------------------------------------------------------------
# 5. After shipping: watch the model week by week
# Replay the test weeks as if they arrived one week at a time after shipping,
# scoring predictions that were made before each week's outcomes were known.
# ---------------------------------------------------------------------------
print("\n5. After shipping: watch the model week by week")
print(f"    {'week':<6} {'rows':>5} {'Brier':>7} {'baseline':>9} {'mean pred':>9} {'ran empty':>9} {'Westlands AM Brier':>19}")
weekly = {}
for wk in (9, 10):
    m = A["week"][TE] == wk
    wmw = WEST_AM[TE][m]
    weekly[wk] = (brier(p_c[m], y[TE][m]), brier(p_b[m], y[TE][m]))
    print(f"    {wk:<6} {m.sum():>5} {weekly[wk][0]:>7.4f} {weekly[wk][1]:>9.4f} {p_c[m].mean():>9.1%} "
          f"{y[TE][m].mean():>9.1%} {brier(p_c[m][wmw], y[TE][m][wmw]):>19.4f}")
show("model file fingerprint (sha256, first 12)", hashlib.sha256((SHIP / "model.json").read_bytes()).hexdigest()[:12])

# ---------------------------------------------------------------------------
# 6. Reflect, and list what you'd do next
# ---------------------------------------------------------------------------
print("\n6. Reflect, and list what you'd do next")
NEXT = [
    ("Collect more weeks, and score the frozen model on them", "high", "low",
     "about 22 test days would settle a gain of 0.002; the cheapest real evidence"),
    ("Replace the fixed alert threshold with a daily budget rule", "high", "medium",
     "the fixed threshold sent about 13 of 20 alerts a day"),
    ("Add information about the next hour's demand", "medium", "high",
     "all 40 confident misses were docks with 4+ bikes that emptied fast"),
    ("Watch for changes like Westlands, at every dock", "medium", "medium",
     "the recent-rate feature was built for one known quirk only"),
    ("Try a bigger model", "low", "medium",
     "extra features and boosted trees did not help on validation"),
]
print(f"    {'next step':<58} {'value':<7} {'effort':<7}")
for name, value, effort, why in NEXT:
    print(f"    {name:<58} {value:<7} {effort:<7}")
(OUT / "next_steps.md").write_text("# What I'd do next\n\n| Next step | Value | Effort | Why |\n|---|---|---|---|\n" +
                                   "".join(f"| {n} | {v} | {e} | {w} |\n" for n, v, e, w in NEXT))
show("written", "output/next_steps.md")

# ---------------------------------------------------------------------------
# 7. The end of the track
# ---------------------------------------------------------------------------
print("\n7. The end of the track")
show("lessons in this track", "50, in five phases")
show("the last three", "048 scope, 049 build and evaluate, 050 ship and reflect")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
days_u = np.unique(A["day"])
for wk_start, col in [(0, "0.85"), (42, "tab:blue")]:
    pass
west_daily = []
for d in days_u:
    m = WEST_AM & (A["day"] == d)
    west_daily.append(y[m].mean() if m.any() else np.nan)
ax1.plot(days_u, west_daily, "o-", color="tab:red", ms=3, label="Westlands weekday mornings, ran empty")
rec_daily = [REC3[WEST_AM & (A["day"] == d)][0] if (WEST_AM & (A["day"] == d)).any() else np.nan for d in days_u]
ax1.plot(days_u, rec_daily, "s-", color="tab:orange", ms=3, label="recent 3-day rate the model sees")
ax1.axvspan(55.5, 69.5, color="0.5", alpha=0.12, label="test weeks")
ax1.set_xlabel("day")
ax1.set_ylabel("share")
ax1.set_title("A change, and a feature that follows it")
ax1.legend(fontsize=7)
labels = ["baseline", "shipped model"]
x = np.arange(2)
ax2.bar(x - 0.2, [brier(p_b, y[TE]), brier(p_c, y[TE])], 0.4, color="tab:blue", label="all test dock-hours")
ax2.bar(x + 0.2, [brier(p_b[wm], y[TE][wm]), brier(p_c[wm], y[TE][wm])], 0.4, color="tab:red", label="Westlands mornings")
ax2.set_xticks(x, labels)
ax2.set_ylabel("Brier score on the test weeks")
ax2.set_title("Where the difference lives")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "shipping.png", dpi=120)
print("\nSaved output/ship/, output/report.md, output/next_steps.md and output/shipping.png")
show("runtime", f"{time.perf_counter() - T_START:.1f} s")
