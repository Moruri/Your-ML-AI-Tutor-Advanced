# Lesson 046 - Exercises

Two quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy the lesson's `lesson.py`
somewhere of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_046
cp lessons/phase-5-large-scale-data-and-capstone/lesson-046-streaming-windows-and-late-events/lesson.py my_work_046/
cd my_work_046
python lesson.py
```

A full run takes a second or two. The useful pieces: `make_stream(seed)`
returns the day's events in arrival order, each an `Event(t, arrival,
dock, minutes)` with times in seconds after midnight. `TRUTH` holds the
true count per five-minute window (keyed by start time). `tumbling`,
`hopping` and `windowed(stream, lateness, grace)` are the window
functions, and `SIZE` is the window length in seconds.

---

## 1. Run the watermark by hand

Five-minute tumbling windows, allowed lateness L = 60 seconds. Six
events arrive in this order; the times are **event** times:

```
07:44:50   07:45:10   07:50:30   07:49:40   07:51:20   07:48:00
```

a) Write down the watermark after each event.
b) When is the 07:45 to 07:50 window reported, and with what count?
c) Which events are late? Which are out of order but not late?
d) Redo b) and c) with L = 0.

<details>
<summary>Check yourself</summary>

a) The watermark is the latest event time so far minus 60 s: 07:43:50,
07:44:10, 07:49:30, 07:49:30 (the max didn't move), 07:50:20, 07:50:20.

b) The 07:45 window ends at 07:50:00, so it's reported when the
watermark first reaches 07:50:00: on the **fifth** event (watermark
07:50:20), with a count of **2** (07:45:10 and 07:49:40). The 07:40
window was reported on the third event, with a count of 1.

c) **07:48:00 is late**: it arrives after its window was reported.
**07:49:40 is out of order but not late**: it arrives after 07:50:30,
but its window was still open, so it's counted. Out of order is only a
problem when it crosses a report.

d) With L = 0, the third event (07:50:30) moves the watermark straight
past 07:50:00, so the 07:45 window is reported then with a count of
**1**. Both 07:49:40 and 07:48:00 are late. A minute of patience saved
one of the two.

</details>

---

## 2. Pick the policy

For each use, choose an allowed lateness (seconds, minutes or hours)
and what to do with late events (drop, correct within a grace period,
or side output for a batch job), and say why.

a) A live map in the app showing bikes available at each dock.
b) Charging riders for each ride.
c) An alert that pages a technician when a dock has had no returns for
   20 minutes.
d) The daily ride count that goes into the finance report.

<details>
<summary>One set of answers</summary>

a) **Seconds, and drop** (counting the drops). A map that's a little
wrong now beats one that's right in ten minutes, and the next update
replaces it anyway.

b) **Not a windowed aggregate at all.** Billing is per ride, keyed by
ride id, and every ride must be billed exactly once however late it
arrives. That's a job for a durable log and a batch (or per-event)
process, never for a window that might drop events.

c) **Event time with a watermark per dock, and an idle check.** The
Ngara example shows why: by processing time or with a single global
watermark, a dock whose network is down looks like a dock nobody uses.
The honest signal is "we've heard **nothing** from this dock", which is
a connectivity alert, different from "the dock reported zero returns".
Page for the first only if it lasts, and route it to the network team.

d) **Hours, with corrections, then a batch reconciliation**. Finance
wants the right number, not a fast one. Report the day after a
generous grace period, and reconcile against the side output and the
raw log before closing the books.

</details>

---

## 3. Hands-on: change the window size

Change `SIZE = 5 * 60` to `SIZE = 60`, run, then `SIZE = 15 * 60`. Before
you do, predict which way three numbers move: the share of windows the
processing-time count gets wrong, the completeness at first report for
L = 30 s, and the share of windows exact at first report. (Section 3's
heading will still say "5-minute windows", and section 2 prints more
rows for one-minute windows; ignore both.)

<details>
<summary>What you should see</summary>

```
SIZE     proc.-time windows wrong   L = 30 s: complete at first report   windows exact
1 min                         48%                               96.44%             81%
5 min                         71%                               97.14%             45%
15 min                        77%                               98.24%             25%
```

With bigger windows, almost every window has at least one event that
crossed its edge on the way in, so more of them are wrong by processing
time, but each is wrong by a smaller share (1.6 rides in 93 at 15 minutes, against 0.6 in
6 at one minute). The same goes for the watermark: a bigger window is
more complete at its first report, because an event has to be later
than the time left in its window, and on average there's more time
left. But "exact" falls, because a big window almost always contains
at least one straggler.

Small windows answer faster and are noisier; big ones are smoother and
almost never exactly right. If you need small windows *and* smooth
lines, that's what hopping windows are for. And if your activity comes
in bursts with gaps (one rider's trips in a day), a **session window**,
which closes after, say, 30 minutes of nothing, fits better than any
fixed size. Try writing one: keep, per key, the start and end of the
current session, and close it when the watermark passes end + gap.

</details>

---

## 4. Hands-on: one dock with a fast clock

Real devices have wrong clocks. Make Museum Hill's clock ten minutes
fast: replace the line `STREAM = make_stream(SEED)` with

```python
STREAM = [e._replace(t=e.t + 600) if e.dock == "Museum Hill" else e for e in make_stream(SEED)]
```

Predict section 4's table before you run it. One dock out of twelve:
how bad can it be?

<details>
<summary>What you should see</summary>

```
          L  complete at first report  windows exact  median wait  95% wait  late events  open windows
        0 s                    12.16%             1%       -510 s    -128 s        5,230             1
       30 s                    12.70%             1%       -484 s     -63 s        5,198             2
      5 min                    39.52%             6%       -209 s     102 s        3,601             2
     15 min                    98.64%            70%        387 s     698 s           81             4
```

Catastrophic. Every Museum Hill event claims to be ten minutes in the
future, so the **maximum** event time, and with it the watermark, runs
ten minutes ahead of everybody else. Windows are reported before
they've happened (the negative waits), and with L = 0 nearly every event
from the other eleven docks is late (5,230 of about 5,450). Only an allowed lateness
bigger than the skew brings it back.

A single global watermark trusts its fastest clock. Defences, all used
in practice:

- **Watermark per source**, and the overall watermark is the
  **minimum** over sources, so one fast clock can't drag it forward
  (but one slow or idle source holds everything back, which is why idle
  timeouts exist).
- **Sanity-check event times** against arrival: an event "from the
  future" is a clock problem, and should be flagged, clamped or sent to
  the side output.
- **Stamp time at the edge you trust.** If a dock's clock can't be
  trusted, have the server or a nearby gateway record when it first saw
  the event.

</details>

---

## 5. Optional puzzle: the same event twice

A phone that doesn't get an acknowledgement sends its event again. Now
some rides arrive twice, sometimes a minute apart, sometimes an hour.
Your windowed counts are too high. How do you count each ride once,
and what does it cost in memory?

<details>
<summary>One answer</summary>

Give every event a **unique id** at the source (the ride id, or the
dock plus its own sequence number), then **deduplicate**: keep a set of
ids you've seen and skip repeats. The cost is that set, and on a stream
that never ends it grows forever, exactly like lesson 045's per-rider
dict.

The watermark bounds it. A duplicate of an event older than the
watermark minus the grace period can't change any open window, so its
id can be forgotten. Keep ids **per window**, and drop a window's ids
when you drop the window. Memory then grows with events per grace
period, not with the whole stream. A duplicate that turns up even later
goes to the side output, like any other straggler.

This is the core of what stream processors mean by **exactly-once**: not
that each event arrives exactly once (the network can't promise that),
but that each one is **counted** once, using ids, bounded state and
checkpoints. Lesson 047's checkpoints are the same idea, applied to
training.

</details>
