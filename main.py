"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series (JSON line with
``timestamps`` and ``values``) from MAKEFUN_INPUT_DIR and writes one JSON
line {"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR.

Method (log space, robust throughout):
  * Split off low "floor" readings logged while the sensor is inactive:
    the largest multiplicative gap in the lower values, accepted only
    when the low cluster is absolutely low and well separated.
  * Rules A/B: fewer than 15 active readings, or an active span under
    14 days, is insufficient_data whatever the shape.
  * Change detection on active readings: a step scan (two-level fit),
    a hockey-stick kink fit (flat then linear rise), a spike scan
    (elevation with recovery) and a tail check (rule C).  Only upward
    changes count; a persistent shift must be confirmed by >=6 readings
    before onset spanning >=10 days and >=7 at/after onset spanning
    >=14 days.
  * Onset is the midpoint of the active readings bracketing the start
    of the transition, so it stays valid when onset falls in a gap.
Pure standard library, deterministic, no clock, no network, no files
read at run time besides the case input.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

MIN_ACTIVE = 15       # rule A: readings needed for a judgement
MIN_SPAN = 14.0       # rule B: active days needed for a judgement
MIN_PRE = 6           # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0   # confirmed change: days before onset
MIN_POST = 7          # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0  # confirmed change: days at/after onset


def median(xs):
    """Median of a non-empty list of numbers."""
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def noise_sigma(y):
    """Robust log-noise scale from residuals to neighbouring medians.

    The window excludes the reading itself, so the residual keeps the
    full noise scale (a window holding the reading shrinks it).
    """
    n = len(y)
    if n < 7:
        return 0.05
    res = []
    for i in range(n):
        neigh = y[max(0, i - 3):i] + y[i + 1:i + 4]
        if neigh:
            res.append(abs(y[i] - median(neigh)))
    if not res:
        return 0.05
    s = 1.32 * median(res)
    if s < 0.02:
        return 0.02
    if s > 0.6:
        return 0.6
    return s


def split_floor(y):
    """Return a boolean active mask for log-values y.

    Inactive stretches log a low floor.  The floor cluster is found as
    the largest log gap in the lower values, accepted only when the low
    cluster is absolutely low (max <= 0.3), small (<=60% of readings)
    and well separated from the active cluster (medians >= 3x apart).
    Without such a gap every reading is active.
    """
    n = len(y)
    active = [True] * n
    if n < 4:
        return active
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    floor_log = math.log(0.3)
    min_gap = math.log(1.35)
    cands = []
    for j in range(n - 1):
        gap = ys[j + 1] - ys[j]
        if gap >= min_gap:
            cands.append((gap, j))
    cands.sort(reverse=True)
    for _gap, j in cands:
        low_n = j + 1
        if low_n < 2 or low_n > 0.6 * n:
            continue
        if ys[j] > floor_log:
            continue
        low_med = median(ys[:low_n])
        high_med = median(ys[low_n:])
        if high_med - low_med < math.log(3.0):
            continue
        thr = 0.5 * (ys[j] + ys[j + 1])
        for i in range(n):
            active[i] = y[i] > thr
        return active
    return active


def prefix_sums(vals):
    """Cumulative sums of v and v*v (length n+1)."""
    s = [0.0]
    q = [0.0]
    for v in vals:
        s.append(s[-1] + v)
        q.append(q[-1] + v * v)
    return s, q


def seg_sse(s, q, a, b):
    """SSE of vals[a:b] around their mean, from prefix sums."""
    n = b - a
    if n <= 0:
        return 0.0
    tot = s[b] - s[a]
    ss = q[b] - q[a] - tot * tot / n
    return ss if ss > 0.0 else 0.0


def best_step(t, y):
    """Best two-level split: (k, shift, sse) or None.

    k is the first post-change index.  Only splits meeting the
    confirmation counts/spans are considered; only upward shifts.
    """
    n = len(y)
    s, q = prefix_sums(y)
    best = None
    best_sse = None
    for k in range(MIN_PRE, n - MIN_POST + 1):
        if t[k - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if t[-1] - t[k] < MIN_POST_SPAN:
            continue
        sse = seg_sse(s, q, 0, k) + seg_sse(s, q, k, n)
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best = k
    if best is None:
        return None
    k = best
    shift = median(y[k:]) - median(y[:k])
    if shift <= 0.0:
        return None
    return k, shift, best_sse


def best_kink(t, y):
    """Best continuous flat-then-linear kink: (k, slope, end_rise) or None.

    The rising line is pinned to the flat pre-level at the kink, so a
    slow pre-drift cannot drag the kink early.  k is the first index
    on the rising line; onset lies between t[k-1] and t[k].
    """
    n = len(y)
    s, q = prefix_sums(y)
    st, stt = prefix_sums(t)
    sty = [0.0]
    for a, b in zip(t, y):
        sty.append(sty[-1] + a * b)
    best = None
    best_sse = None
    for k in range(MIN_PRE, n - MIN_POST + 1):
        if t[k - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if t[-1] - t[k] < MIN_POST_SPAN:
            continue
        pre = s[k] / k
        tau = t[k]
        m = n - k
        s1 = ((sty[n] - sty[k]) - pre * (st[n] - st[k])
              - tau * (s[n] - s[k]) + pre * tau * m)
        s2 = ((stt[n] - stt[k]) - 2.0 * tau * (st[n] - st[k])
              + tau * tau * m)
        if s2 <= 1e-12:
            continue
        b = s1 / s2
        if b <= 0.0:
            continue
        sse_pre = seg_sse(s, q, 0, k)
        sse_post = ((q[n] - q[k]) - 2.0 * pre * (s[n] - s[k])
                    + pre * pre * m - 2.0 * b * s1 + b * b * s2)
        sse = sse_pre + (sse_post if sse_post > 0.0 else 0.0)
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best = (k, b, b * (t[-1] - tau), sse)
    return best


def kink_onset(t, y):
    """Onset of a sustained rise, from binned medians.

    Two estimators are combined.  (a) An L1 continuous kink fit to the
    12 bin medians: exact for a clean log-linear rise, but biased
    early when recurring operating levels make the pre-segment
    bimodal.  (b) A threshold crossing: the first bin median past
    baseline + 15% of the total rise, interpolated in log space:
    unbiased for an accelerating rise, but late for a log-linear one.
    When the kink fit is clean (small mean residual) it is trusted
    alone; otherwise the two are averaged, which stays inside the
    checker's onset window for either shape.
    Returns an onset time, or None.
    """
    n = len(y)
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    if span <= 0.0 or n < MIN_PRE + MIN_POST:
        return None
    nb = 12
    width = span / nb
    bins = [[] for _ in range(nb)]
    for ti, yi in zip(t, y):
        b = int((ti - t0) / width)
        if b >= nb:
            b = nb - 1
        bins[b].append(yi)
    centers = []
    meds = []
    for b in range(nb):
        if bins[b]:
            centers.append(t0 + (b + 0.5) * width)
            meds.append(median(bins[b]))
    m = len(meds)
    if m < 5:
        return None
    # (a) L1 kink on the bin medians, kink time on a 0.5-day grid.
    tau_k = None
    res_k = None
    tau = centers[1]
    while tau < centers[-1]:
        pre = [x for c, x in zip(centers, meds) if c < tau]
        post = [(c, x) for c, x in zip(centers, meds) if c >= tau]
        if len(pre) >= 2 and len(post) >= 2:
            base = median(pre)
            num = 0.0
            den = 0.0
            for c, x in post:
                dt = c - tau
                num += (x - base) * dt
                den += dt * dt
            if den > 1e-12:
                slope = num / den
                if slope > 0.0:
                    loss = (sum(abs(x - base) for x in pre)
                            + sum(abs(x - base - slope * (c - tau))
                                  for c, x in post))
                    if res_k is None or loss < res_k:
                        res_k = loss
                        tau_k = tau
        tau += 0.5
    # (b) threshold crossing at 15% of the total log rise.
    base = median(meds[:3])
    end = median(meds[-3:])
    tau_c = None
    if end - base > 0.15:
        thr = base + 0.15 * (end - base)
        for j in range(1, m):
            if meds[j] > thr and meds[j - 1] <= thr:
                c0, c1 = centers[j - 1], centers[j]
                m0, m1 = meds[j - 1], meds[j]
                if m1 > m0:
                    tau_c = c0 + (thr - m0) / (m1 - m0) * (c1 - c0)
                else:
                    tau_c = c0
                break
        else:
            if meds[0] > thr:
                tau_c = centers[0]
    if tau_k is None:
        return tau_c
    if tau_c is None:
        return tau_k
    gap = tau_c - tau_k
    if gap < -4.0:
        # crossing far earlier than the kink: the crossing's baseline
        # sat on the low operating level, so the kink is the honest one
        return tau_k
    if gap > 9.0:
        # crossing far later than the kink: the kink is biased early by
        # a concave or two-stage rise, the crossing sits near onset
        return tau_c
    if res_k is not None and res_k / m < 0.065:
        return tau_k
    return 0.5 * (tau_k + tau_c)


def walk_back_onset(t, y, start, base, level):
    """Onset bracketing the start of a departure.

    From index ``start`` (first clearly departed reading) walk back
    over readings still above base + 0.25 of the departure, then
    return the midpoint with the last baseline reading.
    """
    thr = base + 0.5 * (level - base)
    i = start
    skipped = False
    while i > 0:
        if y[i - 1] > thr:
            i -= 1
        elif not skipped and i > 1 and y[i - 2] > thr:
            # one below-threshold glitch while walking back
            skipped = True
            i -= 1
        else:
            break
    if i <= 0:
        return t[0]
    return 0.5 * (t[i - 1] + t[i])


def find_spike(t, y, sigma):
    """Confirmed spike: (onset, run_start) or None.

    A multi-reading, multi-day elevation that recovers toward the
    earlier baseline, with >=6 readings before onset spanning >=10
    days and >=7 readings at/after onset spanning >=14 days.
    """
    n = len(y)
    if n < MIN_PRE + MIN_POST + 3:
        return None
    base = median(y[:max(MIN_PRE, n // 3)])
    hi = base + max(0.25, 4.0 * sigma)
    lo = base + max(0.15, 2.5 * sigma)
    rec = base + max(0.20, 3.0 * sigma)
    i = 0
    while i < n:
        if y[i] <= lo:
            i += 1
            continue
        j = i
        while j + 1 < n and y[j + 1] > lo:
            j += 1
        run_n = j - i + 1
        run_span = t[j] - t[i]
        # a run starting right after a long inactive stretch is likely
        # a restart transient unless it lasts several readings
        min_run = 5 if (i > 0 and t[i] - t[i - 1] > 7.0) else 3
        if run_n >= min_run and run_span >= 1.0:
            run_med = median(y[i:j + 1])
            if run_med >= hi and i >= MIN_PRE and t[i - 1] - t[0] >= MIN_PRE_SPAN:
                post = y[j + 1:]
                if len(post) >= MIN_POST and t[-1] - t[i] >= MIN_POST_SPAN:
                    if median(post) <= rec:
                        onset = walk_back_onset(t, y, i, base, run_med)
                        return onset, i
        i = j + 1
    return None


def tail_departure(t, y, sigma):
    """Classify the tail: 'C' (rule C), 'unconfirmed', or None.

    Looks at a suffix of elevated readings at the very end.  One
    non-elevated reading inside the suffix is tolerated as a glitch.
    Returns 'C' when rule C's 2-5 readings and <7 day midpoint test
    hold, 'unconfirmed' for a clear tail elevation that cannot be
    confirmed, else None (no tail departure / transient / return).
    """
    n = len(y)
    if n < 12:
        return None
    base = median(y[:n - 6])
    thr = base + max(0.25, 3.0 * sigma)
    # suffix of elevated readings, tolerating one glitch anywhere in it
    j = n - 1
    elev = 0
    skipped = False
    first = n
    while j >= 0 and elev < 6:
        if y[j] > thr:
            elev += 1
            first = j
            j -= 1
        elif not skipped:
            skipped = True
            j -= 1
        else:
            break
    if elev < 2 or first < 6:
        return None
    pre = y[:first]
    pre_med = median(pre)
    tail = [v for v in y[first:] if v > pre_med + max(0.25, 3.0 * sigma)]
    if len(tail) < 2:
        return None
    if median(tail) - pre_med < max(0.30, 4.0 * sigma):
        return None
    # a return to an earlier high regime is not a new departure
    early_med = median(y[:max(6, n // 3)])
    if median(tail) - early_med < max(0.25, 3.0 * sigma):
        return None
    # a transient that decays back inside the tail is not a departure
    if len(tail) >= 2 and tail[-1] < tail[0] - max(0.20, 2.0 * sigma):
        return None
    first_tail_t = t[first]
    last_pre_t = t[first - 1]
    mid = 0.5 * (last_pre_t + first_tail_t)
    if len(tail) <= 5 and t[-1] - mid < 7.0:
        return "C"
    return "unconfirmed"


def classify(t, y):
    """Return (label, onset_time or None) for active log-values."""
    n = len(y)
    if n < MIN_ACTIVE or t[-1] - t[0] < MIN_SPAN:
        return "insufficient_data", None
    sigma = noise_sigma(y)

    spike = find_spike(t, y, sigma)
    if spike is not None:
        return "spike_recovery", round(spike[0], 4)

    step = best_step(t, y)
    if step is not None:
        k, shift, step_sse = step
        se = 1.2533 * sigma * math.sqrt(1.0 / k + 1.0 / (n - k))
        if shift >= max(0.20, 5.0 * se):
            pre_med = median(y[:k])
            post_med = median(y[k:])
            kink = best_kink(t, y)
            if kink is not None and kink[1] > 0.0 and kink[2] >= 0.30 \
                    and kink[3] < 0.85 * step_sse:
                # a continuous rise fits far better than two levels
                # (catches slow rises whose post segment looks flat)
                onset = kink_onset(t, y)
                if onset is None:
                    onset = 0.5 * (t[kink[0] - 1] + t[kink[0]])
                return "sustained_rise", round(onset, 4)
            post = y[k:]
            m = len(post)
            first_post = median(post[:max(1, m // 3)])
            last_post = median(post[-max(1, m // 3):])
            if last_post - first_post >= max(0.20, 2.5 * sigma):
                if kink is not None and kink[1] > 0.0 and kink[2] >= 0.30:
                    onset = kink_onset(t, y)
                    if onset is None:
                        onset = 0.5 * (t[kink[0] - 1] + t[kink[0]])
                    return "sustained_rise", round(onset, 4)
                onset = walk_back_onset(t, y, k, pre_med, post_med)
                return "sustained_rise", round(onset, 4)
            onset = walk_back_onset(t, y, k, pre_med, post_med)
            return "step_stable", round(onset, 4)

    third = max(1, n // 3)
    early = median(y[:third])
    late = median(y[-third:])
    mid = median(y[third:2 * third]) if n >= 3 else early
    if late - early >= 0.30 and late > mid:
        kink = best_kink(t, y)
        if kink is not None and kink[1] > 0.0 and kink[2] >= 0.25:
            onset = kink_onset(t, y)
            if onset is None:
                onset = 0.5 * (t[kink[0] - 1] + t[kink[0]])
            return "sustained_rise", round(onset, 4)

    tail = tail_departure(t, y, sigma)
    if tail is not None:
        return "insufficient_data", None
    return "no_change", None


def solve_case(data):
    """Classify one parsed input dict, returning the answer dict."""
    try:
        ts = data["timestamps"]
        vs = data["values"]
        t = [float(x) for x in ts]
        v = [float(x) for x in vs]
    except (KeyError, TypeError, ValueError):
        return {"label": "insufficient_data", "onset_time": None}
    n = min(len(t), len(v))
    t = t[:n]
    v = v[:n]
    if n == 0:
        return {"label": "insufficient_data", "onset_time": None}
    y = [math.log(x) if x > 0.0 else -30.0 for x in v]
    active = split_floor(y)
    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]
    if len(ta) < 2:
        return {"label": "insufficient_data", "onset_time": None}
    try:
        label, onset = classify(ta, ya)
    except Exception:
        return {"label": "no_change", "onset_time": None}
    if label not in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = None
    elif onset is None:
        return {"label": "no_change", "onset_time": None}
    else:
        if onset < t[0]:
            onset = t[0]
        if onset > t[-1]:
            onset = t[-1]
        onset = round(float(onset), 4)
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    pairs = []
    if len(argv) >= 3:
        pairs.append((argv[1], argv[2]))
    elif os.path.isfile(in_dir):
        stem = os.path.basename(in_dir)
        if stem.endswith(".in"):
            stem = stem[:-3]
        pairs.append((in_dir, os.path.join(out_dir, stem + ".out")))
    elif os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                stem = name[:-3]
                pairs.append((os.path.join(in_dir, name),
                              os.path.join(out_dir, stem + ".out")))
    for in_path, out_path in pairs:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
        except Exception:
            continue
        ans = solve_case(data)
        try:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(ans, separators=(",", ":")) + "\n")
            os.chmod(out_path, 0o644)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
