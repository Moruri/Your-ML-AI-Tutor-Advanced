"""
Lesson 046 - Streaming, windows and late events

Lesson 045's file had an end. A stream doesn't: rides finish all day, every
dock sends an event when a bike comes back, and the answer you want ("how many
rides in the last five minutes?") has to be given *now*, before all the data
is in. Worse, the data arrives out of order: a phone that lost signal sends
its event ten minutes late, and a dock that goes offline sends half an hour of
events at once when it comes back.

Today, one simulated day of Mji Bikes ride events, processed in the order
they arrive:

  1. Running aggregates: a mean and variance in constant memory (Welford),
     and why anything about *time* cares about arrival order.
  2. Windows: tumbling and hopping windows over event time.
  3. Event time versus processing time: what goes wrong if you bucket events
     by when they arrived, including a false alarm.
  4. Watermarks: decide when a window is "done enough" to report, and measure
     the trade between waiting longer and being more complete.
  5. Late events: drop them, set them aside, or correct the answer, and what
     each costs in state.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It generates its own events and saves
`output/streaming.png` (ignored by git). It needs only the standard library,
numpy and matplotlib, downloads nothing, and runs in a couple of seconds on a
laptop CPU.
"""

import math
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
SEED = 46


def show(label, value):
    print(f"  {label:<54} -> {value}")


def hhmm(t):
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}" + (f":{t % 60:02d}" if t % 60 else "")


# ---------------------------------------------------------------------------
# The stream
# One day, 06:00 to 22:00. Each event is a ride ending at a dock: when it
# happened (event time), when the server received it (arrival time), the dock,
# and the ride's length. Most events arrive within seconds. Some don't:
#   - about 4% come from phones that lost signal, minutes late;
#   - the Ngara dock goes offline from 13:00 to 13:40 and sends everything it
#     buffered when it comes back;
#   - it starts raining at 15:00, and rides get shorter.
# ---------------------------------------------------------------------------
Event = namedtuple("Event", "t arrival dock minutes")
DOCKS = ["Kenyatta Ave", "Moi Ave", "Uhuru Park", "Railways", "Westlands", "Kilimani",
         "Ngara", "Upper Hill", "Parklands", "Hurlingham", "Yaya Centre", "Museum Hill"]
OUTAGE = ("Ngara", 13 * 3600, 13 * 3600 + 40 * 60)
RAIN = 15 * 3600


def make_stream(seed):
    rng = np.random.default_rng(seed)
    start, end = 6 * 3600, 22 * 3600
    grid = np.arange(start, end, 60)  # events per minute: two rush hours on a base
    h = grid / 3600
    rate = 4 + 10 * np.exp(-((h - 8) / 1.0) ** 2) + 9 * np.exp(-((h - 17.5) / 1.2) ** 2)
    n = rng.poisson(rate)
    t = np.repeat(grid, n) + rng.uniform(0, 60, n.sum())
    t.sort()
    dock = rng.integers(0, len(DOCKS), len(t))
    minutes = np.round(rng.gamma(2.0, np.where(t < RAIN, 8.0, 5.0)), 1) + 1
    delay = rng.lognormal(np.log(2.0), 0.6, len(t))              # seconds, the normal case
    lost = rng.random(len(t)) < 0.04                              # phone lost signal
    delay[lost] += rng.exponential(8 * 60, lost.sum())
    down = (dock == DOCKS.index(OUTAGE[0])) & (t >= OUTAGE[1]) & (t < OUTAGE[2])
    delay[down] = OUTAGE[2] - t[down] + rng.uniform(0, 20, down.sum())  # flushed on reconnect
    arrival = t + delay
    order = np.argsort(arrival, kind="stable")
    return [Event(float(t[i]), float(arrival[i]), DOCKS[dock[i]], float(minutes[i])) for i in order]


STREAM = make_stream(SEED)
delays = np.array([e.arrival - e.t for e in STREAM])
behind = sum(e.t < max_t for e, max_t in zip(STREAM, np.maximum.accumulate([e.t for e in STREAM])))
print("The stream")
show("events in the day", f"{len(STREAM):,}")
show("median delay, event to arrival", f"{np.median(delays):.1f} s")
show("events more than 1 minute late", f"{np.mean(delays > 60):.1%}")
show("worst delay", f"{delays.max() / 60:.0f} min")
show("events that arrive behind a later-timed one", f"{behind:,} ({behind / len(STREAM):.0%})")


# ---------------------------------------------------------------------------
# 1. Running aggregates
# Welford's algorithm keeps three numbers (count, mean, M2) and updates them
# one value at a time. It never stores the stream, and the order doesn't
# matter for the final answer. An exponentially weighted mean answers "what's
# typical *lately*", which does depend on order.
# ---------------------------------------------------------------------------
class Running:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def std(self):
        return math.sqrt(self.m2 / self.n)


class EWMA:
    """Exponentially weighted mean with a half-life measured in event time."""

    def __init__(self, half_life_s):
        self.k = math.log(2) / half_life_s
        self.value, self.t = None, None

    def add(self, x, t):
        if self.value is None:
            self.value, self.t = x, t
            return
        w = math.exp(-self.k * max(t - self.t, 0.0))  # an older event than the last: no decay
        self.value = w * self.value + (1 - w) * x
        self.t = max(self.t, t)


print("\n1. Running aggregates (ride minutes)")
run, ew_arrival, ew_sorted = Running(), EWMA(20 * 60), EWMA(20 * 60)
checkpoints = {14 * 3600, 15 * 3600 + 30 * 60, 17 * 3600}
seen_arrival = {}
for e in STREAM:
    run.add(e.minutes)
    ew_arrival.add(e.minutes, e.t)
    for c in list(checkpoints):
        if e.arrival >= c:
            seen_arrival[c] = ew_arrival.value
            checkpoints.discard(c)
values = np.array([e.minutes for e in STREAM])
show("Welford mean and std, one pass, 3 numbers of state", f"{run.mean:.4f}  {run.std:.4f}")
show("numpy on the whole array", f"{values.mean():.4f}  {values.std():.4f}")
by_time = sorted(STREAM, key=lambda e: e.t)
ew_true = {}
for e in by_time:
    ew_sorted.add(e.minutes, e.t)
    for c in seen_arrival:
        if c not in ew_true and e.t >= c:
            ew_true[c] = ew_sorted.value
for c in sorted(seen_arrival):
    show(f"typical ride lately, at {hhmm(c)}: arrival | event order",
         f"{seen_arrival[c]:.2f} | {ew_true[c]:.2f} min")


# ---------------------------------------------------------------------------
# 2. Windows
# A tumbling window cuts time into fixed, non-overlapping slots (rides per
# 5 minutes). A hopping window is longer than its step (rides in the last
# 15 minutes, reported every 5), so each event belongs to several. Here, with
# the whole day in hand, we compute them by *event time*: the truth any
# streaming answer should be compared with.
# ---------------------------------------------------------------------------
SIZE = 5 * 60


def tumbling(events, size=SIZE, key=lambda e: e.t):
    counts = Counter()
    for e in events:
        counts[int(key(e) // size * size)] += 1
    return counts


def hopping(events, size=15 * 60, step=SIZE):
    counts = Counter()
    for e in events:
        first = int((e.t - size) // step * step + step)  # earliest window start that contains t
        for s in range(max(first, 0), int(e.t) + 1, step):
            counts[s] += 1
    return counts


TRUTH = tumbling(STREAM)
TRUTH_NGARA = tumbling([e for e in STREAM if e.dock == "Ngara"])
hop = hopping(STREAM)
print("\n2. Windows (event time, the whole day in hand)")
print("    window start   rides in 5 min (tumbling)   rides in 15 min from here (hopping, step 5)")
for s in range(int(7.75 * 3600), int(8.25 * 3600), SIZE):
    print(f"    {hhmm(s):>12} {TRUTH[s]:>17} {hop[s]:>34}")
show("tumbling windows in the day", len(TRUTH))
show("hopping: each event is counted in", f"{15 * 60 // SIZE} windows")


# ---------------------------------------------------------------------------
# 3. Event time versus processing time
# The easy streaming answer: bucket each event by when it *arrived*. No
# waiting, no state beyond the current window. And wrong whenever delays are
# uneven.
# ---------------------------------------------------------------------------
PROC = tumbling(STREAM, key=lambda e: e.arrival)
PROC_NGARA = tumbling([e for e in STREAM if e.dock == "Ngara"], key=lambda e: e.arrival)
starts = sorted(set(TRUTH) | set(PROC))
err = np.array([PROC[s] - TRUTH[s] for s in starts])
print("\n3. Event time versus processing time (5-minute windows)")
show("windows where the processing-time count is wrong", f"{np.mean(err != 0):.0%} of {len(starts)}")
show("mean absolute error per window, all docks", f"{np.abs(err).mean():.1f} rides (a window averages {np.mean(list(TRUTH.values())):.0f})")
print("    Ngara, around its outage    window  event time  processing time")
for s in range(13 * 3600 - 2 * SIZE, 13 * 3600 + 50 * 60, SIZE):
    flag = "   <- 'dock dead?'" if PROC_NGARA[s] == 0 and TRUTH_NGARA[s] > 0 else (
        "   <- 'sudden rush?'" if PROC_NGARA[s] > 3 * max(TRUTH_NGARA[s], 1) else "")
    print(f"    {'':<27} {hhmm(s):>6} {TRUTH_NGARA[s]:>11} {PROC_NGARA[s]:>16}{flag}")


# ---------------------------------------------------------------------------
# 4. Watermarks
# Count by event time, but in a streaming way. The watermark is a guess about
# how far event time has progressed: the latest event time seen, minus an
# allowed lateness L. When the watermark passes the end of a window, we
# declare it complete and emit its count. Events for a window that's already
# been emitted are "late". Bigger L: more complete, but later answers and
# more windows held open.
#
# The same processor handles section 5: after emitting, keep the window for
# a grace period G and send a correction for each late event that arrives in
# time; drop (but count) anything later than that.
# ---------------------------------------------------------------------------
def windowed(stream, lateness, grace=0.0, size=SIZE):
    max_t = -math.inf
    open_, done = defaultdict(Counter), {}  # window start -> counts per dock
    first, latency, corrections, dropped = {}, {}, 0, []
    peak_state = 0
    for e in stream:
        max_t = max(max_t, e.t)
        wm = max_t - lateness
        w = int(e.t // size * size)
        if w + size <= wm:                   # its window has been declared complete
            if w in done:                    # still within the grace period: correct it
                done[w][e.dock] += 1
                corrections += 1
            else:
                dropped.append(e)            # too late: set it aside, and count it
        else:
            open_[w][e.dock] += 1
        for s in [s for s in open_ if s + size <= wm]:  # emit every window the watermark passed
            done[s] = open_.pop(s)
            first[s] = Counter(done[s])      # what we reported at the time
            latency[s] = e.arrival - (s + size)
        for s in [s for s in done if s + size + grace <= wm]:
            del done[s]                      # past the grace period: forget it
        peak_state = max(peak_state, len(open_) + len(done))
    for s, c in open_.items():               # end of the day: flush what's left
        first[s] = Counter(c)
        latency[s] = 0.0
    return first, latency, corrections, dropped, peak_state


def first_complete(first):
    return sum(sum(c.values()) for c in first.values()) / len(STREAM)


print("\n4. Watermarks: allowed lateness L, no corrections")
print(f"    {'L':>7} {'complete at first report':>25} {'windows exact':>14} {'median wait':>12} "
      f"{'95% wait':>9} {'late events':>12} {'open windows':>13}")
SWEEP = [0, 10, 30, 60, 5 * 60, 15 * 60, 45 * 60]
sweep = {}
for L in SWEEP:
    first, lat, _, dropped, peak = windowed(STREAM, L)
    exact = np.mean([sum(first.get(s, {}).values()) == TRUTH[s] for s in TRUTH])
    sweep[L] = (first_complete(first), np.median(list(lat.values())), exact)
    print(f"    {(str(L) + ' s') if L < 60 else (str(L // 60) + ' min'):>7} {first_complete(first):>25.2%} {exact:>14.0%} "
          f"{np.median(list(lat.values())):>10.0f} s {np.percentile(list(lat.values()), 95):>7.0f} s "
          f"{len(dropped):>12,} {peak:>13}")


# ---------------------------------------------------------------------------
# 5. Late events
# Pick a short L for fast answers, then decide what happens to late events.
# ---------------------------------------------------------------------------
L5 = 30
print(f"\n5. Late events, with L = {L5} s")
print(f"    {'strategy':<34} {'final counts exact':>18} {'corrections sent':>17} {'dropped':>8} {'windows held':>13}")
for name, grace in [("drop them", 0), ("correct for 10 minutes", 10 * 60),
                    ("correct for 1 hour", 3600), ("correct forever", math.inf)]:
    first, lat, corr, dropped, peak = windowed(STREAM, L5, grace)
    gone = set(dropped)
    final = tumbling([e for e in STREAM if e not in gone])
    exact = np.mean([final[s] == TRUTH[s] for s in TRUTH])
    print(f"    {name:<34} {exact:>18.0%} {corr:>17,} {len(dropped):>8,} {peak:>13}")

first30, _, _, dropped30, _ = windowed(STREAM, L5, 0)
late_ngara = sum(e.dock == "Ngara" and OUTAGE[1] <= e.t < OUTAGE[2] for e in dropped30)
show("of the dropped events, from Ngara's outage", f"{late_ngara} of {len(dropped30)}")
side = Counter(int(e.t // SIZE * SIZE) for e in dropped30)
worst = max(side, key=side.get)
show("side output: the window that lost the most", f"{hhmm(worst)}, {side[worst]} events")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
xs = list(range(12 * 3600, 15 * 3600, SIZE))
lab = [hhmm(s) if s % 1800 == 0 else "" for s in xs]
reported = [first30.get(s, Counter())["Ngara"] for s in xs]
ax1.plot(range(len(xs)), [TRUTH_NGARA[s] for s in xs], "k-o", ms=3, label="event time (the truth)")
ax1.plot(range(len(xs)), [PROC_NGARA[s] for s in xs], color="tab:red", marker="s", ms=3, label="processing time")
ax1.plot(range(len(xs)), reported, color="tab:blue", ls="--", marker="^", ms=3, label=f"watermark, L = {L5} s, first report")
ax1.axvspan(xs.index(OUTAGE[1]) - 0.5, xs.index(OUTAGE[2]) - 0.5, color="0.9", label="Ngara offline")
ax1.set_xticks(range(len(xs)), lab, fontsize=8)
ax1.set_ylabel("rides ending at Ngara per 5 min")
ax1.set_title("Ngara's outage, three ways")
ax1.legend(fontsize=7)
waits = [sweep[L][1] for L in SWEEP]
comp = [100 * sweep[L][0] for L in SWEEP]
ax2.plot(waits, comp, "o-", color="tab:green")
for L, x, y in zip(SWEEP, waits, comp):
    ax2.annotate(f"L={L}s" if L < 60 else f"L={L // 60}min", (x, y), textcoords="offset points",
                 xytext=(4, -10), fontsize=7)
ax2.set_xscale("symlog", linthresh=10)
ax2.set_xlabel("median wait after a window ends before it's reported (s)")
ax2.set_ylabel("% of events in the first report")
ax2.set_title("Waiting longer buys completeness")
fig.tight_layout()
fig.savefig(OUT / "streaming.png", dpi=120)
print("\nSaved output/streaming.png")
