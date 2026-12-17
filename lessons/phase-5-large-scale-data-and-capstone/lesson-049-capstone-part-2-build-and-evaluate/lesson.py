"""
Lesson 049 - Capstone, part 2: build and evaluate

Part 1 (lesson 048) chose a project, wrote a plan, and sealed a test set.
Part 2 builds the pipeline and finds out, honestly, whether it beats the
baseline. This script continues the example capstone from lesson 048, an
early warning for Mji Bikes docks that are about to run out of bikes:

  1. Reopen the plan, not the test set: regenerate the same data, check the
     test fingerprint, and reproduce the baseline.
  2. Build the pipeline: one function from raw rows to features, so training
     and prediction can never disagree.
  3. Try candidates on validation only, and let the failures point the way.
  4. Choose, and write the choice down before opening the test set.
  5. Open the test set once: the success rule, with a bootstrap by day.
  6. Failure cases: where the model is wrong, and the operational metric
     measured the way a dispatcher could actually use it.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It writes `output/validation_results.csv`,
`output/chosen.json`, `output/test_results.json`,
`output/failure_cases.csv` and `output/evaluation.png` into
`output/` (ignored by git). It needs only the standard library, numpy and
matplotlib, downloads nothing, and runs in a few seconds on a laptop CPU.
"""

import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
SEED = 48          # lesson 048's seed: the same data, exactly
RNG = np.random.default_rng(49)
T_START = time.perf_counter()


def show(label, value):
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# The data, exactly as lesson 048 generated it (make_data is copied unchanged,
# so this lesson runs on its own and reproduces the same rows and fingerprint).
# ---------------------------------------------------------------------------
DOCKS = ["Kenyatta Ave", "Moi Ave", "Uhuru Park", "Railways", "Westlands", "Kilimani",
         "Ngara", "Upper Hill", "Parklands", "Hurlingham", "Yaya Centre", "Museum Hill"]
DAYS, HOURS, CAP = 70, range(6, 22), 20
OFFICE_DAY = 42  # first day of week 7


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

# ---------------------------------------------------------------------------
# Small tools, the same as lesson 048
# ---------------------------------------------------------------------------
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


def auc(p, t):
    r = np.argsort(np.argsort(p)) + 1
    n1 = t.sum()
    return float((r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(t) - n1)))


def recall_at_k(p, t, days, k=20):
    caught = 0
    for d in np.unique(days):
        m = days == d
        top = np.argsort(-p[m], kind="stable")[:k]
        caught += t[m][top].sum()
    return caught / t.sum()


def boot_gain(p_old, p_new, mask, B=4000):
    """Gain in Brier (old minus new, >0 means new is better) and a 95% interval
    from resampling whole days, because dock-hours on one day move together."""
    t, days = y[mask], A["day"][mask]
    g = (p_old - t) ** 2 - (p_new - t) ** 2
    u = np.unique(days)
    dg = np.array([g[days == d].sum() for d in u])
    dn = np.array([(days == d).sum() for d in u])
    idx = RNG.integers(0, len(u), (B, len(u)))
    bd = dg[idx].sum(1) / dn[idx].sum(1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return float(g.mean()), float(lo), float(hi), bd


# ---------------------------------------------------------------------------
# 1. Reopen the plan, not the test set
# ---------------------------------------------------------------------------
print("1. Reopen the plan, not the test set")
test_hash = hashlib.sha256(json.dumps([r for r, s in zip(ROWS, split) if s == "test"]).encode()).hexdigest()
SEALED = "2e90cab2c645"  # from lesson 048's plan.md
show("rows in train | val | test", f"{TR.sum():,} | {VA.sum():,} | {TE.sum():,}")
show("test fingerprint now | in the plan", f"{test_hash[:12]} | {SEALED}")
assert test_hash.startswith(SEALED), "the test set is not the one that was sealed"
show("fingerprint matches: same test set, still unopened", "yes")


def design_base(mask):
    cols = [A[c][mask].astype(float) for c in ("bikes_now", "change_last_hour", "empty_last_hour", "rain")]
    return np.column_stack([np.ones(mask.sum())] + cols)


w_base = fit_logistic(design_base(TR), y[TR])
p_base_va = sigmoid(design_base(VA) @ w_base)
show("baseline: logistic, 4 honest features, val Brier", f"{brier(p_base_va, y[VA]):.4f}")

# ---------------------------------------------------------------------------
# 2. Build the pipeline
# One function turns rows into features. Every model below, and the shipped
# model in part 3, calls it, so a feature can never be computed one way in
# training and another way at prediction time.
# ---------------------------------------------------------------------------
WEST_AM = (A["dock"] == "Westlands") & (A["hour"] >= 7) & (A["hour"] <= 9) & (A["weekday"] < 5)


def recent_rate(block, k):
    """For rows in `block`, the share of block rows that ran empty over the
    previous k days. Uses only labels from earlier days, which are known."""
    out = np.zeros(len(y))
    for day in range(DAYS):
        past = block & (A["day"] < day) & (A["day"] >= day - k)
        out[block & (A["day"] == day)] = y[past].mean() if past.sum() else 0.0
    return out


def featurise(mask, spec):
    """spec is a list of feature names; the output always starts with a 1."""
    cols = [np.ones(mask.sum())]
    names = ["intercept"]
    for f in spec:
        if f == "honest4":
            for c in ("bikes_now", "change_last_hour", "empty_last_hour", "rain"):
                cols.append(A[c][mask].astype(float))
                names.append(c)
        elif f == "dock":
            for d in DOCKS[1:]:
                cols.append((A["dock"][mask] == d).astype(float))
                names.append(f"dock={d}")
        elif f == "shape":
            b, h = A["bikes_now"][mask], A["hour"][mask]
            extra = {"log1p(bikes)": np.log1p(b), "bikes<=2": b <= 2, "bikes>=10": b >= 10,
                     "sin(hour)": np.sin(2 * np.pi * h / 24), "cos(hour)": np.cos(2 * np.pi * h / 24),
                     "weekday": A["weekday"][mask] < 5}
            for n, v in extra.items():
                cols.append(np.asarray(v, float))
                names.append(n)
        elif f == "west_am_flag":
            cols.append(WEST_AM[mask].astype(float))
            names.append("west_am_flag")
        elif f.startswith("west_am_recent"):
            k = int(f.split("_")[-1])
            cols.append(recent_rate(WEST_AM, k)[mask])
            names.append(f)
        else:
            raise ValueError(f)
    return np.column_stack(cols), names


CANDIDATES = {
    "baseline: logistic, 4 honest features": ["honest4"],
    "+ dock (one-hot)": ["honest4", "dock"],
    "+ dock, curved bikes, hour, weekday": ["honest4", "dock", "shape"],
    "+ dock, Westlands-morning flag": ["honest4", "dock", "west_am_flag"],
    "+ dock, recent Westlands-morning rate": ["honest4", "dock", "west_am_recent_3"],
}
MODELS = {}
for name, spec in CANDIDATES.items():
    X, names = featurise(TR, spec)
    MODELS[name] = {"spec": spec, "w": fit_logistic(X, y[TR]), "names": names}


def predict_model(name, mask):
    X, _ = featurise(mask, MODELS[name]["spec"])
    return sigmoid(X @ MODELS[name]["w"])


print("\n2. Build the pipeline")
Xb, nb = featurise(VA, CANDIDATES["baseline: logistic, 4 honest features"])
show("pipeline reproduces the baseline on validation", f"{brier(sigmoid(Xb @ MODELS['baseline: logistic, 4 honest features']['w']), y[VA]):.4f}")
for name, m in MODELS.items():
    show(f"features in '{name}'", len(m["names"]) - 1)

# ---------------------------------------------------------------------------
# 3. Candidates on validation only
# ---------------------------------------------------------------------------
print("\n3. Candidates on validation (weeks 7-8; the test set stays sealed)")
print(f"    {'candidate':<40} {'Brier':>7} {'AUC':>6} {'gain vs baseline [95% by day]':>32}")
val_rows = []
for name in CANDIDATES:
    p = predict_model(name, VA)
    if name.startswith("baseline"):
        gain_txt, g, lo, hi = "-", 0.0, 0.0, 0.0
    else:
        g, lo, hi, _ = boot_gain(p_base_va, p, VA)
        gain_txt = f"{g:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    print(f"    {name:<40} {brier(p, y[VA]):>7.4f} {auc(p, y[VA]):>6.3f} {gain_txt:>32}")
    val_rows.append({"candidate": name, "val_brier": round(brier(p, y[VA]), 4), "val_auc": round(auc(p, y[VA]), 4),
                     "gain_vs_baseline": round(g, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
with open(OUT / "validation_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(val_rows[0]))
    w.writeheader()
    w.writerows(val_rows)

# Where does the baseline go wrong? Slice validation by the quirk in the data card.
wm = WEST_AM[VA]
print("\n    validation slices of the baseline")
for label, m in [("Westlands, weekday 07:00-09:00", wm), ("every other dock-hour", ~wm)]:
    print(f"    {label:<32} rows {m.sum():>5}  ran empty {y[VA][m].mean():>5.0%}  "
          f"baseline predicts {p_base_va[m].mean():>5.0%}  Brier {brier(p_base_va[m], y[VA][m]):.4f}")
share = ((p_base_va - y[VA]) ** 2)[wm].sum() / ((p_base_va - y[VA]) ** 2).sum()
show("share of the baseline's validation Brier from Westlands mornings", f"{share:.1%} (from {wm.mean():.1%} of rows)")

# How long does the recent-rate feature take to notice the change?
rec3 = recent_rate(WEST_AM, 3)
print("\n    Westlands mornings, day by day in week 7 (recent 3-day rate the model sees)")
for day in range(42, 47):
    m = WEST_AM & (A["day"] == day)
    print(f"    day {day} ({['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][day % 7]})   ran empty {y[m].mean():>4.0%}   recent rate {rec3[m][0]:>4.0%}")

# ---------------------------------------------------------------------------
# 4. Choose, and write it down before opening the test set
# ---------------------------------------------------------------------------
print("\n4. Choose, before opening the test set")
CHOSEN = min(CANDIDATES, key=lambda n: brier(predict_model(n, VA), y[VA]))
show("chosen on validation", CHOSEN)
# Refit the chosen model and the baseline on weeks 1-8: more data, and the
# most recent data, which matters when the world has changed.
TV = TR | VA
FINAL = {}
for name in ["baseline: logistic, 4 honest features", CHOSEN]:
    X, names = featurise(TV, CANDIDATES[name])
    FINAL[name] = {"spec": CANDIDATES[name], "features": names, "weights": fit_logistic(X, y[TV]).tolist()}
show("refit on weeks 1-8", "baseline and chosen model")
chosen_doc = {
    "chosen": CHOSEN,
    "chosen_on": "validation Brier, weeks 7-8",
    "validation_results": val_rows,
    "refit_on": "weeks 1-8 (train + validation)",
    "models": FINAL,
    "success_rule": "test Brier below the baseline's, with the 95% day-bootstrap interval for the gain above 0",
    "test_fingerprint": test_hash[:12],
}
(OUT / "chosen.json").write_text(json.dumps(chosen_doc, indent=2))
show("written", "output/chosen.json")

# ---------------------------------------------------------------------------
# 5. Open the test set once
# ---------------------------------------------------------------------------
print("\n5. Open the test set once (weeks 9-10)")
chosen_doc = json.loads((OUT / "chosen.json").read_text())  # read the decision back from disk


def predict_final(name, mask):
    m = chosen_doc["models"][name]
    X, _ = featurise(mask, m["spec"])
    return sigmoid(X @ np.array(m["weights"]))


p_base_te = predict_final("baseline: logistic, 4 honest features", TE)
p_new_te = predict_final(chosen_doc["chosen"], TE)
yte, tdays = y[TE], A["day"][TE]
g, lo, hi, bd = boot_gain(p_base_te, p_new_te, TE)
print(f"    {'model':<40} {'Brier':>7} {'AUC':>6} {'recall @ 20/day':>16}")
for name, p in [("baseline: logistic, 4 honest features", p_base_te), (chosen_doc["chosen"], p_new_te)]:
    print(f"    {name:<40} {brier(p, yte):>7.4f} {auc(p, yte):>6.3f} {recall_at_k(p, yte, tdays):>16.1%}")
ceiling = sum(min(20, yte[tdays == d].sum()) for d in np.unique(tdays)) / yte.sum()
print(f"    {'(perfect foresight)':<40} {0:>7.4f} {1:>6.3f} {ceiling:>16.1%}")
show("test Brier gain over the baseline", f"{g:+.4f}")
show("95% interval, resampling days", f"[{lo:+.4f}, {hi:+.4f}]")
show("bootstrap resamples where the gain is <= 0", f"{(bd <= 0).mean():.1%}")
SUCCESS = lo > 0
show("success rule met?", "yes" if SUCCESS else "no")
show("gain as a share of the baseline's test Brier", f"{g / brier(p_base_te, yte):.1%}")

# ---------------------------------------------------------------------------
# 6. Failure cases
# ---------------------------------------------------------------------------
print("\n6. Failure cases on the test weeks")
wm_te = WEST_AM[TE]
slices = {
    "Westlands, weekday 07:00-09:00": wm_te,
    "all other dock-hours": ~wm_te,
    "bikes_now <= 2": A["bikes_now"][TE] <= 2,
    "rain": A["rain"][TE] == 1,
    "weekends": A["weekday"][TE] >= 5,
}
print(f"    {'slice':<32} {'rows':>5} {'ran empty':>9} {'base pred':>9} {'new pred':>9} {'base Brier':>10} {'new Brier':>9}")
slice_rows = {}
for label, m in slices.items():
    row = (m.sum(), yte[m].mean(), p_base_te[m].mean(), p_new_te[m].mean(), brier(p_base_te[m], yte[m]), brier(p_new_te[m], yte[m]))
    slice_rows[label] = row
    print(f"    {label:<32} {row[0]:>5} {row[1]:>9.0%} {row[2]:>9.0%} {row[3]:>9.0%} {row[4]:>10.4f} {row[5]:>9.4f}")

# Confident misses: the dock ran empty but the model gave it under 20%.
missed = (yte == 1) & (p_new_te < 0.2)
false_alarm = (yte == 0) & (p_new_te > 0.8)
show("ran empty, yet predicted under 20%", f"{missed.sum()} of {int(yte.sum())} empties")
show("  of those, at docks with 4+ bikes at :00", f"{(A['bikes_now'][TE][missed] >= 4).sum()}")
show("did not run empty, yet predicted over 80%", f"{false_alarm.sum()}")
idx_te = np.where(TE)[0]
with open(OUT / "failure_cases.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["kind", "day", "hour", "dock", "bikes_now", "change_last_hour", "predicted", "ran_empty"])
    for kind, m in [("missed empty", missed), ("false alarm", false_alarm)]:
        for i in np.where(m)[0][:15]:
            r = ROWS[idx_te[i]]
            w.writerow([kind, r["day"], r["hour"], r["dock"], r["bikes_now"], r["change_last_hour"],
                        round(float(p_new_te[i]), 3), int(yte[i])])

# The operational metric a dispatcher could actually follow (lesson 048,
# exercise 5): a threshold fixed in advance, at most 20 alerts a day, first
# come first served, walking through the day hour by hour.
def threshold_for(p, days, budget=20):
    per_day = len(np.unique(days))
    s = np.sort(p)[::-1]
    return float(s[min(budget * per_day, len(s)) - 1])


def recall_online(p, t, days, hours, docks, thr, budget=20):
    caught, sent_total = 0, 0
    for d in np.unique(days):
        m = np.where(days == d)[0]
        m = m[np.lexsort((docks[m], hours[m]))]
        sent = 0
        for i in m:
            if sent >= budget:
                break
            if p[i] >= thr:
                sent += 1
                caught += t[i]
        sent_total += sent
    return caught / t.sum(), sent_total / len(np.unique(days))


thr_b = threshold_for(predict_final("baseline: logistic, 4 honest features", TV), A["day"][TV])
thr_n = threshold_for(predict_final(CHOSEN, TV), A["day"][TV])
hours_te, docks_te = A["hour"][TE], A["dock"][TE]
on_b = recall_online(p_base_te, yte, tdays, hours_te, docks_te, thr_b)
on_n = recall_online(p_new_te, yte, tdays, hours_te, docks_te, thr_n)
print()
show("threshold fixed on weeks 1-8 (about 20 alerts/day)", f"baseline {thr_b:.2f}, chosen {thr_n:.2f}")
show("recall, hindsight top 20 of the day: base | new", f"{recall_at_k(p_base_te, yte, tdays):.1%} | {recall_at_k(p_new_te, yte, tdays):.1%}")
show("recall, online threshold: base | new", f"{on_b[0]:.1%} | {on_n[0]:.1%}")
show("alerts per day actually sent online: base | new", f"{on_b[1]:.1f} | {on_n[1]:.1f}")

results = {
    "chosen": CHOSEN, "test_fingerprint": test_hash[:12],
    "test_brier_baseline": round(brier(p_base_te, yte), 4), "test_brier_chosen": round(brier(p_new_te, yte), 4),
    "gain": round(g, 4), "ci95_by_day": [round(lo, 4), round(hi, 4)], "success": bool(SUCCESS),
    "test_auc_baseline": round(auc(p_base_te, yte), 3), "test_auc_chosen": round(auc(p_new_te, yte), 3),
    "recall20_hindsight": [round(recall_at_k(p_base_te, yte, tdays), 3), round(recall_at_k(p_new_te, yte, tdays), 3)],
    "recall20_online": [round(on_b[0], 3), round(on_n[0], 3)],
    "slices": {k: [int(v[0])] + [round(float(x), 4) for x in v[1:]] for k, v in slice_rows.items()},
}
(OUT / "test_results.json").write_text(json.dumps(results, indent=2))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
edges = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.01])
for p, lab, c in [(p_base_te, "baseline", "0.5"), (p_new_te, "chosen model", "tab:blue")]:
    xs, ys = [], []
    for a, b in zip(edges, edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum() >= 10:
            xs.append(p[m].mean())
            ys.append(yte[m].mean())
    ax1.plot(xs, ys, "o-", color=c, label=lab)
ax1.plot([0, 1], [0, 1], "k:", label="perfectly calibrated")
ax1.set_xlabel("predicted probability")
ax1.set_ylabel("share that ran empty")
ax1.set_title("Calibration on the test weeks")
ax1.legend(fontsize=8)
days_u = np.unique(tdays)
gb = [brier(p_base_te[tdays == d], yte[tdays == d]) for d in days_u]
gn = [brier(p_new_te[tdays == d], yte[tdays == d]) for d in days_u]
ax2.bar(days_u - 0.2, gb, 0.4, color="0.6", label="baseline")
ax2.bar(days_u + 0.2, gn, 0.4, color="tab:blue", label="chosen model")
ax2.set_xlabel("test day")
ax2.set_ylabel("Brier score")
ax2.set_title("Each test day, side by side")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "evaluation.png", dpi=120)
print("\nSaved output/validation_results.csv, output/chosen.json, output/test_results.json, "
      "output/failure_cases.csv and output/evaluation.png")
show("runtime", f"{time.perf_counter() - T_START:.1f} s")
