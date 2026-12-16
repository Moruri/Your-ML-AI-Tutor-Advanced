"""
Lesson 048 - Capstone, part 1: choose and scope

The last three lessons are one project, built by you, using what this track has
taught. Part 1 is the part people skip and regret: deciding what to build,
writing down what "it worked" will mean before you look, and getting the data
into a shape that can't fool you later. This script works through all of it
for one example capstone, an early warning for Mji Bikes docks that are about
to run out of bikes, so you can see each step with real numbers before you do
it for your own project:

  1. Choose: score candidate projects against a written rubric, and name the
     one question that would sink each of them.
  2. Make it measurable: the unit of prediction, the metric, the baselines,
     and the decision rule, fixed before any results exist.
  3. Gather or generate the data: ten weeks of simulated dock-hours, a data
     card, and a split by time with a sealed test set.
  4. Check the data can't fool you: a leaky feature, and a random split that
     hides a change in the world.
  5. How much test data is enough: bootstrap by day, and the smallest
     improvement this test set can actually detect.
  6. Baselines now, so part 2 has a number to beat, and a plan written to disk.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It writes `output/capstone_data.csv`,
`output/data_card.json`, `output/plan.md` and `output/scoping.png` into
`output/` (ignored by git). It needs only the standard library, numpy and
matplotlib, downloads nothing, and runs in a few seconds on a laptop CPU.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
SEED = 48


def show(label, value):
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# 1. Choose
# Five candidates, scored 1-5 on six questions. The scores are judgements; the
# point of writing them down is that you can argue with a number, and you can't
# argue with a vague feeling that one idea is "more interesting".
# ---------------------------------------------------------------------------
RUBRIC = {  # weight: why it matters
    "data this week": 3,      # no data, no project
    "metric you can compute": 3,
    "simple baseline exists": 2,
    "fits in 3 sessions": 3,
    "uses 2+ phases": 2,
    "you care about it": 2,
}
CANDIDATES = {
    "Dock-empty early warning": ([5, 5, 5, 4, 4, 4], "can we predict an empty dock early enough to act on it?"),
    "Grounded rider-FAQ assistant": ([4, 4, 4, 3, 3, 4], "is there a test set of real questions with known answers?"),
    "Next-destination recommender": ([3, 4, 5, 4, 3, 3], "do riders' trips repeat enough to be predictable?"),
    "Effect of a price change on rides": ([2, 3, 3, 3, 3, 5], "was there ever a price change, with data either side?"),
    "Small Transformer on trip sequences": ([3, 3, 3, 2, 4, 5], "will it train to anything useful on a laptop in a day?"),
}
weights = np.array(list(RUBRIC.values()))
print("1. Choose")
print(f"    {'candidate':<36} {'score':>6}   the question that could sink it")
scores = {}
for name, (marks, kill) in CANDIDATES.items():
    scores[name] = float(np.dot(weights, marks) / (5 * weights.sum()))
for name in sorted(scores, key=scores.get, reverse=True):
    print(f"    {name:<36} {scores[name]:>6.0%}   {CANDIDATES[name][1]}")
CHOSEN = max(scores, key=scores.get)
show("chosen", CHOSEN)

# ---------------------------------------------------------------------------
# 2. Make it measurable
# Every field here is decided now, before any model exists.
# ---------------------------------------------------------------------------
PLAN = {
    "question": "At the start of each hour, which docks will run out of bikes during the hour after this one?",
    "unit": "one dock-hour: a dock, at the top of an hour from 06:00 to 20:00",
    "lead time": "one hour: the van needs about that long to load up and get there",
    "decision it supports": "the rebalancing van can top up about 20 docks a day; send it where it matters",
    "primary metric": "Brier score (mean squared error of the predicted probability), lower is better",
    "operational metric": "recall at 20 alerts a day: of the dock-hours that ran empty, the share in the day's top 20",
    "baselines": "base rate; empty rate per dock and hour from training; logistic regression on four live features",
    "success": "Brier better than the best baseline, with the 95% bootstrap interval (by day) for the gain above 0",
    "test set": "the last 2 weeks, opened once, in part 2, after every choice is made",
}
print("\n2. Make it measurable")
for k, v in PLAN.items():
    print(f"    {k + ':':<22} {v}")

# ---------------------------------------------------------------------------
# 3. Gather or generate the data
# Ten weeks, 12 docks, 16 hours a day. Inside each hour, bikes leave and arrive
# in four 15-minute steps; a dock "runs empty" if it hits zero at any step.
# Each day has its own mood (events, school holidays, a matatu strike) that
# moves every dock at once. Overnight, the van resets every dock to its usual
# morning level. In week 7 a new office opens near Westlands, and its weekday
# morning demand jumps. Each row is a prediction made at the top of an hour; its
# label is whether the dock runs empty during the NEXT hour.
# ---------------------------------------------------------------------------
DOCKS = ["Kenyatta Ave", "Moi Ave", "Uhuru Park", "Railways", "Westlands", "Kilimani",
         "Ngara", "Upper Hill", "Parklands", "Hurlingham", "Yaya Centre", "Museum Hill"]
DAYS, HOURS, CAP = 70, range(6, 22), 20
OFFICE_DAY = 42  # first day of week 7


def make_data(seed):
    rng = np.random.default_rng(seed)
    morning = rng.integers(8, 16, len(DOCKS))
    pull = rng.uniform(0.6, 1.6, len(DOCKS))          # how busy each dock is
    commuter = rng.uniform(-1, 1, len(DOCKS))         # >0: people leave in the morning, return at night
    west = DOCKS.index("Westlands")
    morning[west], pull[west], commuter[west] = 9, 1.2, 0.8
    rows = []
    for day in range(DAYS):
        weekend = day % 7 >= 5
        rain_day = rng.random() < 0.3
        mood = rng.lognormal(0, 0.2)                 # shared by every dock that day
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
            for now, nxt in zip(hour_rows, hour_rows[1:]):  # label = the next hour
                now["empty_next_hour"] = nxt["empty"]
                del now["empty"]
                rows.append(now)
            hour_rows = []
    return rows


ROWS = make_data(SEED)
COLS = list(ROWS[0])
with open(OUT / "capstone_data.csv", "w", newline="") as f:
    w = csv.DictWriter(f, COLS)
    w.writeheader()
    w.writerows(ROWS)
A = {c: np.array([r[c] for r in ROWS]) for c in COLS}
split = np.where(A["week"] <= 6, "train", np.where(A["week"] <= 8, "val", "test"))
TR, VA, TE = split == "train", split == "val", split == "test"
test_hash = hashlib.sha256(json.dumps([r for r, s in zip(ROWS, split) if s == "test"]).encode()).hexdigest()
card = {
    "file": "capstone_data.csv", "rows": len(ROWS), "seed": SEED,
    "sha256": hashlib.sha256((OUT / "capstone_data.csv").read_bytes()).hexdigest(),
    "source": "simulated: see make_data() in lesson.py",
    "unit": PLAN["unit"], "label": "empty_next_hour: the dock hit zero bikes at some point in the following hour",
    "known at prediction time": ["day", "weekday", "hour", "dock", "rain", "bikes_now",
                                 "change_last_hour", "empty_last_hour"],
    "NOT known at prediction time": ["bikes_at_end_of_hour", "empty_next_hour"],
    "split": {"train": "weeks 1-6", "val": "weeks 7-8", "test": "weeks 9-10, sealed"},
    "test_sha256": test_hash,
    "known quirks": ["Westlands morning demand jumps from week 7 (a new office)",
                     "overnight rebalancing resets every dock each morning"],
}
(OUT / "data_card.json").write_text(json.dumps(card, indent=2))
print("\n3. Gather or generate the data")
show("dock-hours", f"{len(ROWS):,} ({len(DOCKS)} docks x {DAYS} days x {len(HOURS) - 1} hours)")
show("rows in train | val | test", f"{TR.sum():,} | {VA.sum():,} | {TE.sum():,}")
show("dock-hours that ran empty, train | val", f"{A['empty_next_hour'][TR].mean():.1%} | {A['empty_next_hour'][VA].mean():.1%}")
show("test set fingerprint (sealed)", test_hash[:12])
by_dock = {d: A["empty_next_hour"][TR & (A["dock"] == d)].mean() for d in DOCKS}
busiest = max(by_dock, key=by_dock.get)
show("emptiest dock in training", f"{busiest} ({by_dock[busiest]:.0%} of hours)")


# ---------------------------------------------------------------------------
# Small tools: logistic regression by Newton's method, Brier, AUC, recall@k
# ---------------------------------------------------------------------------
def design(mask, cols):
    X = np.column_stack([A[c][mask].astype(float) for c in cols])
    return np.column_stack([np.ones(mask.sum()), X])


def fit_logistic(X, y, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, X.T @ (p - y) + l2 * w)
    return w


def predict(w, X):
    return 1 / (1 + np.exp(-X @ w))


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def auc(p, y):
    r = np.argsort(np.argsort(p)) + 1
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def recall_at_k(p, y, days, k=20):
    caught = 0
    for d in np.unique(days):
        m = days == d
        top = np.argsort(-p[m], kind="stable")[:k]
        caught += y[m][top].sum()
    return caught / y.sum()


def table_rate(train_mask, keys=("dock", "hour")):
    # empty rate per (dock, hour), lightly pulled toward the overall rate
    overall = A["empty_next_hour"][train_mask].mean()
    rate = {}
    for key in set(zip(*(A[k][train_mask] for k in keys))):
        m = train_mask & np.logical_and.reduce([A[k] == v for k, v in zip(keys, key)])
        rate[key] = (A["empty_next_hour"][m].sum() + 5 * overall) / (m.sum() + 5)
    return lambda mask: np.array([rate.get(key, overall) for key in zip(*(A[k][mask] for k in keys))])


# ---------------------------------------------------------------------------
# 4. Check the data can't fool you
# ---------------------------------------------------------------------------
print("\n4. Check the data can't fool you")
y_tr, y_va = A["empty_next_hour"][TR].astype(float), A["empty_next_hour"][VA].astype(float)
honest = ["bikes_now", "change_last_hour", "empty_last_hour", "rain"]
w_h = fit_logistic(design(TR, honest), y_tr)
w_l = fit_logistic(design(TR, honest + ["bikes_at_end_of_hour"]), y_tr)
show("AUC with honest features (known at :00)", f"{auc(predict(w_h, design(VA, honest)), y_va):.3f}")
show("AUC adding bikes_at_end_of_hour (known at :59)", f"{auc(predict(w_l, design(VA, honest + ['bikes_at_end_of_hour'])), y_va):.3f}")

# A random split mixes weeks 7-8 into training, so the Westlands change is
# "already known" and the validation score is flattering.
rng = np.random.default_rng(SEED)
days_all = np.arange(56)
rand_val_days = rng.choice(days_all, 14, replace=False)
RV = np.isin(A["day"], rand_val_days)
RT = (A["day"] < 56) & ~RV
west_am = (A["dock"] == "Westlands") & (A["hour"] >= 7) & (A["hour"] <= 9) & (A["weekday"] < 5)
for name, trm, vam in [("random days from weeks 1-8", RT, RV), ("by time: 1-6 train, 7-8 val", TR, VA)]:
    f = table_rate(trm)
    m = vam & west_am
    show(f"Westlands mornings, {name}", f"predicted {f(m).mean():.0%}, actual {A['empty_next_hour'][m].mean():.0%}")

# ---------------------------------------------------------------------------
# 5. How much test data is enough?
# Dock-hours on the same day share weather, events and a van schedule, so they
# are not independent. Resample whole days, not rows.
# ---------------------------------------------------------------------------
print("\n5. How much test data is enough?")
p_table = table_rate(TR)(VA)
p_logit = predict(w_h, design(VA, honest))
gain = (p_table - y_va) ** 2 - (p_logit - y_va) ** 2  # >0 means the logistic is better
vdays = A["day"][VA]
uniq = np.unique(vdays)
day_gain = np.array([gain[vdays == d].sum() for d in uniq])
day_n = np.array([(vdays == d).sum() for d in uniq])
B = 4000
idx = rng.integers(0, len(uniq), (B, len(uniq)))
boot_day = day_gain[idx].sum(1) / day_n[idx].sum(1)
boot_row = np.array([gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(B)])
lo, hi = np.percentile(boot_day, [2.5, 97.5])
rlo, rhi = np.percentile(boot_row, [2.5, 97.5])
show("Brier gain, logistic over the dock-hour table", f"{gain.mean():+.4f}")
show("95% interval, resampling days", f"[{lo:+.4f}, {hi:+.4f}]")
show("95% interval, resampling rows (too narrow)", f"[{rlo:+.4f}, {rhi:+.4f}]")
print("\n    days of test data   95% interval half-width (by day)")
half = {}
for nd in (7, 14, 28, 56):
    idx = rng.integers(0, len(uniq), (B, nd))
    bd = day_gain[idx].sum(1) / day_n[idx].sum(1)
    half[nd] = float(np.diff(np.percentile(bd, [2.5, 97.5]))[0] / 2)
    print(f"    {nd:>17} {half[nd]:>29.4f}")
show("smallest gain 14 test days can see, roughly", f"{half[14]:.4f} Brier ({half[14] / brier(p_logit, y_va):.0%} of the score)")

# ---------------------------------------------------------------------------
# 6. Baselines now, and the plan on disk
# ---------------------------------------------------------------------------
print("\n6. Baselines (validation only; the test set stays sealed)")
base = np.full(VA.sum(), y_tr.mean())
results = {"base rate": base, "dock x hour table": p_table, "logistic, 4 honest features": p_logit}
print(f"    {'baseline':<30} {'Brier':>7} {'AUC':>6} {'recall @ 20/day':>16}")
for name, p in results.items():
    if np.ptp(p) == 0:  # a constant ranks nothing
        print(f"    {name:<30} {brier(p, y_va):>7.4f} {'0.5':>6} {'-':>16}")
        continue
    print(f"    {name:<30} {brier(p, y_va):>7.4f} {auc(p, y_va):>6.3f} {recall_at_k(p, y_va, vdays):>16.1%}")
ceiling = sum(min(20, y_va[vdays == d].sum()) for d in uniq) / y_va.sum()
print(f"    {'(perfect foresight)':<30} {0:>7.4f} {1:>6.3f} {ceiling:>16.1%}")
best = min(results, key=lambda k: brier(results[k], y_va))
target = brier(results[best], y_va)
show("the number part 2 has to beat", f"{best}: Brier {target:.4f}")

plan_md = [f"# Capstone plan: {CHOSEN}", ""]
plan_md += [f"- **{k.capitalize()}:** {v}" for k, v in PLAN.items()]
plan_md += ["", "## Baselines on validation (weeks 7-8)", "", "| Baseline | Brier | Recall @ 20/day |", "|---|---|---|"]
plan_md += [f"| {n} | {brier(p, y_va):.4f} | {recall_at_k(p, y_va, vdays):.1%} |" if np.ptp(p) else
            f"| {n} | {brier(p, y_va):.4f} | - |" for n, p in results.items()]
plan_md += ["", f"Target: Brier below **{target:.4f}**, with the day-bootstrap 95% interval for the gain above 0.",
            f"With 14 test days, gains smaller than about {half[14]:.4f} cannot be told apart from noise.",
            "", f"Test set sealed. Fingerprint: `{test_hash[:12]}`. Opened once, in part 2.",
            "", "## Out of scope", "", "- Live deployment, the app, real-time data feeds.",
            "- Routing the van. We rank docks; someone else plans the route.", "",
            "## Risks", "", "- Demand changes (like Westlands in week 7) faster than the model learns.",
            "- 20 alerts a day is a guess; check it with operations before tuning for it."]
(OUT / "plan.md").write_text("\n".join(plan_md) + "\n")
print("\nSaved output/plan.md, output/data_card.json and output/capstone_data.csv")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
weeks = np.arange(1, 9)  # never plot the sealed weeks
wm = [A["empty_next_hour"][west_am & (A["week"] == k)].mean() for k in weeks]
om = [A["empty_next_hour"][~west_am & (A["week"] == k)].mean() for k in weeks]
ax1.plot(weeks, wm, "o-", color="tab:red", label="Westlands, weekday 07:00-09:00")
ax1.plot(weeks, om, "s-", color="0.4", label="every other dock-hour")
ax1.axvspan(6.5, 8.5, color="tab:blue", alpha=0.08, label="validation")
ax1.axvspan(8.5, 10.5, color="0.5", alpha=0.15, label="test (sealed)")
ax1.set_xticks(range(1, 11))
ax1.set_xlim(0.5, 10.5)
ax1.set_xlabel("week")
ax1.set_ylabel("share of dock-hours that ran empty")
ax1.set_title("The world changed in week 7")
ax1.legend(fontsize=7)
nds = list(half)
ax2.plot(nds, [half[n] for n in nds], "o-", color="tab:green", label="by day (honest)")
ax2.plot(nds, [half[14] * np.sqrt(14 / n) for n in nds], "k:", label="1 / sqrt(days)")
ax2.axhline((rhi - rlo) / 2, color="tab:orange", ls="--", label="by row, 14 days (too optimistic)")
ax2.set_xticks(nds, [str(n) for n in nds])
ax2.set_xlabel("days of test data")
ax2.set_ylabel("95% interval half-width, Brier gain")
ax2.set_title("How small a gain can you see?")
ax2.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "scoping.png", dpi=120)
print("Saved output/scoping.png")
