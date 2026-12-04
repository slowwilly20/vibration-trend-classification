#!/usr/bin/env python3
"""Vibration trend classifier + onset estimator.

Original implementation for the make.fun bounty
"Vibration Trend Classification and Onset Estimation".

Contract (from the bounty page + the program/v1 harness):
  - Input:  every ``*.in`` file in ``$MAKEFUN_INPUT_DIR`` (default ``/input``)
    is one JSON case: ``{"timestamps": [...], "values": [...]}``.
    Timestamps are irregularly spaced; values are positive amplitudes.
  - Output: for each ``<name>.in`` write ``<name>.out`` in
    ``$MAKEFUN_OUTPUT_DIR`` (default ``/output``) containing one JSON line:
    ``{"label": <str>, "onset_time": <float|null>}``.
  - Labels: ``no_change`` | ``insufficient_data`` | ``step_stable`` |
    ``sustained_rise`` | ``spike_recovery``.

Method (all standard library, deterministic, O(n log n)):
  1. Work in log space (amplitudes are multiplicative).
  2. Drop sensor-floor points (a small low cluster far below the bulk)
     and isolated one-sample spikes (Hampel-style, neighbours must agree).
  3. Bin the cleaned series into equal-time bins; each bin contributes its
     median level and centre time. Binning absorbs irregular sampling.
  4. Compare four nested models on the binned series by BIC:
     constant, step (one level shift), ramp (level grows linearly after
     the onset), bump (level rises for a while, then returns).
     The winner must beat the constant model by a clear BIC margin.
  5. Refine the winning onset at raw-sample resolution: scan candidate
     split points around the bin-level onset and keep the split with the
     lowest robust two-segment cost. Onset = midpoint of the two
     bracketing sample times.
"""

import json
import math
import os

LOG = math.log


# ---------------------------------------------------------------- helpers

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return (s[n // 2] + s[(n - 1) // 2]) / 2.0


def mad_sigma(xs, centre=None):
    """Robust noise scale (1.4826 * MAD), floored so silence is not 0."""
    if not xs:
        return 0.01
    c = median(xs) if centre is None else centre
    return max(0.01, 1.4826 * median([abs(v - c) for v in xs]))


def sse_const(ys):
    n = len(ys)
    if n == 0:
        return 0.0
    m = sum(ys) / n
    return sum((y - m) ** 2 for y in ys)


def bic(n, sse, nparams):
    """Lower is better. Guarded against a perfect fit."""
    if n <= 0:
        return float("inf")
    return n * LOG(max(sse, 1e-12) / n) + nparams * LOG(max(n, 2))


# ------------------------------------------------------- cleaning (log space)

def drop_floor(ts, ys):
    """Remove a small cluster of very low readings (sensor floor / dropouts).

    Finds the widest gap in the lower half of the sorted log values; when
    that gap is wide and the low side is a minority, the low side is floor.
    """
    n = len(ys)
    if n < 20:
        return ts, ys
    order = sorted(range(n), key=lambda i: ys[i])
    vals = [ys[i] for i in order]
    best_gap, best_k = 0.0, -1
    for k in range(1, n // 2):
        gap = vals[k] - vals[k - 1]
        if gap > best_gap:
            best_gap, best_k = gap, k
    # A real floor is a SMALL minority (<=15%) sitting FAR below the bulk
    # (>=1.2 log units, i.e. under a third of the typical amplitude). A
    # whole level segment before/after a step is neither small nor that far
    # below the bulk, so it must never be eaten here.
    if best_k > 0 and best_gap > 0.5 and best_k <= n // 7:
        low_med = median(vals[:best_k])
        bulk_med = median(vals[best_k:])
        if bulk_med - low_med >= 1.2:
            keep = set(order[best_k:])
            ts = [t for i, t in enumerate(ts) if i in keep]
            ys = [y for i, y in enumerate(ys) if i in keep]
    return ts, ys


def drop_isolated_spikes(ts, ys):
    """Remove one-sample spikes: a point far from both neighbours while the
    neighbours agree with each other. Real steps/bumps survive because
    their neighbours move with them."""
    n = len(ys)
    if n < 5:
        return ts, ys
    keep = [True] * n
    for i in range(1, n - 1):
        lo, hi = ys[i - 1], ys[i + 1]
        ref = (lo + hi) / 2.0
        if abs(ys[i] - ref) > 0.55 and abs(hi - lo) < 0.25:
            keep[i] = False
    ts = [t for i, t in enumerate(ts) if keep[i]]
    ys = [y for i, y in enumerate(ys) if keep[i]]
    return ts, ys


# ----------------------------------------------------------------- binning

def bin_series(ts, ys, target_bins=90):
    """Equal-time bins; each bin gives (centre_time, median_level, count).

    The bin count adapts to the sample count (~5 points per bin) so short
    series do not end up with one-sample bins that carry full raw noise.
    """
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0:
        return [], [], []
    nb = max(8, min(target_bins, len(ts) // 5))
    width = span / nb
    buckets = [[] for _ in range(nb)]
    for t, y in zip(ts, ys):
        k = int((t - t0) / width)
        if k >= nb:
            k = nb - 1
        buckets[k].append((t, y))
    ct, cy, cn = [], [], []
    for b in buckets:
        if not b:
            continue
        ct.append(median([t for t, _ in b]))
        cy.append(median([y for _, y in b]))
        cn.append(len(b))
    return ct, cy, cn


# ------------------------------------------------------------ model fitting

def best_split(ys):
    """Best one-split two-constant fit. Returns (sse, k) with k the first
    index of the second segment, or (sse_const, -1) when no split is sane."""
    m = len(ys)
    if m < 6:
        return sse_const(ys), -1
    pre_sum = [0.0] * (m + 1)
    pre_sq = [0.0] * (m + 1)
    for i, y in enumerate(ys):
        pre_sum[i + 1] = pre_sum[i] + y
        pre_sq[i + 1] = pre_sq[i] + y * y

    def seg_sse(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = pre_sum[b] - pre_sum[a]
        q = pre_sq[b] - pre_sq[a]
        return max(q - s * s / n, 0.0)

    best, best_k = float("inf"), -1
    for k in range(3, m - 2):
        e = seg_sse(0, k) + seg_sse(k, m)
        if e < best:
            best, best_k = e, k
    return best, best_k


def best_bump(ys):
    """Best two-split bump fit: base / high / base. Returns (sse, k1, k2)."""
    m = len(ys)
    if m < 10:
        return sse_const(ys), -1, -1
    pre_sum = [0.0] * (m + 1)
    pre_sq = [0.0] * (m + 1)
    for i, y in enumerate(ys):
        pre_sum[i + 1] = pre_sum[i] + y
        pre_sq[i + 1] = pre_sq[i] + y * y

    def seg_sse(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = pre_sum[b] - pre_sum[a]
        q = pre_sq[b] - pre_sq[a]
        return max(q - s * s / n, 0.0)

    best, bk1, bk2 = float("inf"), -1, -1
    for k1 in range(4, m - 5):
        for k2 in range(k1 + 3, m - 3):
            e = seg_sse(0, k1) + seg_sse(k1, k2) + seg_sse(k2, m)
            if e < best:
                best, bk1, bk2 = e, k1, k2
    return best, bk1, bk2


def best_ramp(us, ys):
    """Best ramp fit over every onset: constant before k, then a straight
    line in (normalised) time. Returns (sse, k, slope_per_span)."""
    m = len(ys)
    best, bk, bs = float("inf"), -1, 0.0
    for k in range(3, m - 3):
        e, slope = ramp_sse(us, ys, k)
        if e < best:
            best, bk, bs = e, k, slope
    return best, bk, bs


def ramp_sse(us, ys, k):
    """Ramp model: constant before k, then a straight line in (normalised)
    time. Returns (sse, slope_per_span)."""
    m = len(ys)
    n_pre = k
    if n_pre < 3 or m - k < 4:
        return float("inf"), 0.0
    pre = ys[:k]
    mu = sum(pre) / len(pre)
    sse_pre = sum((y - mu) ** 2 for y in pre)
    # Least squares line over the post segment, in u coordinates.
    xs = us[k:]
    zs = ys[k:]
    n = len(xs)
    mx = sum(xs) / n
    mz = sum(zs) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return float("inf"), 0.0
    sxz = sum((x - mx) * (z - mz) for x, z in zip(xs, zs))
    slope = sxz / sxx
    inter = mz - slope * mx
    sse_post = sum((z - (inter + slope * x)) ** 2 for x, z in zip(xs, zs))
    return sse_pre + sse_post, slope


def mean_of(xs, a, b):
    seg = xs[a:b]
    return sum(seg) / len(seg) if seg else 0.0


def post_climb(us, ys, k):
    """Fitted rise across the post-onset segment: the least-squares line
    over bins k..end, evaluated at its two ends. For a genuine ramp this
    is most of the total lift; for a step misread as a ramp it is ~0,
    because the post-step level is flat."""
    xs = us[k:]
    zs = ys[k:]
    n = len(xs)
    if n < 4:
        return 0.0
    mx = sum(xs) / n
    mz = sum(zs) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return 0.0
    slope = sum((x - mx) * (z - mz) for x, z in zip(xs, zs)) / sxx
    inter = mz - slope * mx
    return slope * (xs[-1] - xs[0])


def find_short_spike(ts, ys):
    """Rescue detector for a SHORT temporary excursion that binning can
    smooth away: 3-12 consecutive raw samples sitting well above the
    level on BOTH sides, then returning. Returns the onset time or None.

    The bar is deliberately high (>= max(0.30 log, 4 sigma)) so flat
    series with ordinary noise never trigger it.
    """
    n = len(ys)
    if n < 30:
        return None
    diffs = [ys[i + 1] - ys[i] for i in range(n - 1)]
    sigma = max(mad_sigma(diffs, 0.0) / math.sqrt(2.0), 0.02)
    thr = max(0.30, 4.0 * sigma)
    best = None  # (height, onset)
    for w in (3, 4, 5, 6, 8, 10, 12):
        if w > max(3, int(0.15 * n)):
            continue
        for i in range(5, n - w - 5):
            pre = median(ys[max(0, i - 15):i])
            post = median(ys[i + w:i + w + 15])
            win = median(ys[i:i + w])
            height = win - max(pre, post)
            if height >= thr:
                if best is None or height > best[0]:
                    best = (height, ts[i])
    return round(best[1], 4) if best else None


# -------------------------------------------------------------- classify

def classify_case(ts, vs):
    """Returns (label, onset_time_or_None)."""
    # --- load + log transform
    pts = sorted(
        (float(t), float(v)) for t, v in zip(ts, vs)
        if t == t and v == v  # drop NaN
    )
    if len(pts) < 15:
        return "insufficient_data", None
    ts = [p[0] for p in pts]
    ys = [LOG(max(p[1], 1e-9)) for p in pts]
    if ts[-1] - ts[0] <= 0:
        return "insufficient_data", None

    # --- clean
    ts, ys = drop_floor(ts, ys)
    ts, ys = drop_isolated_spikes(ts, ys)
    if len(ts) < 15 or ts[-1] - ts[0] <= 0:
        return "insufficient_data", None

    # --- bin
    ct, cy, cn = bin_series(ts, ys)
    m = len(cy)
    if m < 8:
        return "no_change", None
    span = ct[-1] - ct[0]
    if span <= 0:
        return "no_change", None
    us = [(t - ct[0]) / span for t in ct]

    # Noise scale from first differences of the binned medians (a step
    # moves only one difference, so this stays honest).
    diffs = [cy[i + 1] - cy[i] for i in range(m - 1)]
    sigma = mad_sigma(diffs, 0.0) / math.sqrt(2.0)
    sigma = max(sigma, 0.02)

    # --- model comparison on the binned series. A candidate only counts
    # when its effect clears the noise floor; otherwise a 5-parameter bump
    # can "win" BIC by fitting a wiggle at the edge of the series.
    sse0 = sse_const(cy)
    b0 = bic(m, sse0, 1)
    sse_step, k_step = best_split(cy)
    sse_bump, k1, k2 = best_bump(cy)
    sse_ramp, k_ramp, slope_ramp = best_ramp(us, cy)
    lift_min = max(0.15, 3.0 * sigma)

    cand = []  # (bic, model, params)
    if k_step > 0:
        lift_step = abs(mean_of(cy, k_step, m) - mean_of(cy, 0, k_step))
        if lift_step >= lift_min:
            cand.append((bic(m, sse_step, 3), "step", (k_step, sse_step)))
    if k_ramp > 0 and slope_ramp > 0.20:
        end_r = mean_of(cy, max(k_ramp, m - max(3, (m - k_ramp) // 6)), m)
        lift_r = end_r - mean_of(cy, 0, k_ramp)
        # The post-onset segment must actually keep climbing: a step's
        # post level is flat, so its fitted climb is ~0 even though its
        # total lift is large. Require the climb to be at least half the
        # total lift, otherwise the ramp is just a step in disguise.
        if lift_r >= lift_min and post_climb(us, cy, k_ramp) >= 0.5 * lift_r:
            cand.append((bic(m, sse_ramp, 4),
                         "ramp", (k_ramp, sse_ramp, slope_ramp)))
    if k1 > 0:
        peak_b = mean_of(cy, k1, k2) - mean_of(cy, 0, k1)
        if abs(peak_b) >= lift_min:
            cand.append((bic(m, sse_bump, 5), "bump", (k1, k2, sse_bump)))
    if not cand:
        spike_on = find_short_spike(ts, ys)
        if spike_on is not None:
            return "spike_recovery", spike_on
        return "no_change", None
    cand.sort(key=lambda z: z[0])
    best_bic, model, params = cand[0]
    if b0 - best_bic < 6.0:
        spike_on = find_short_spike(ts, ys)
        if spike_on is not None:
            return "spike_recovery", spike_on
        return "no_change", None

    # --- effect sizes (log units) for the winning model
    def seg_mean(a, b):
        seg = cy[a:b]
        return sum(seg) / len(seg) if seg else 0.0

    if model == "step":
        k = params[0]
        pre, post = seg_mean(0, k), seg_mean(k, m)
        lift = post - pre
        end = seg_mean(max(k, m - max(3, (m - k) // 4)), m)
        if abs(lift) < max(0.15, 3.0 * sigma):
            return "no_change", None
        if lift < 0 and end - pre > 0.5 * lift:
            # fell, then climbed most of the way back: not a stable step
            return "no_change", None
        if lift > 0 and end - pre < 0.6 * lift:
            return "no_change", None
        onset_bin = k
    elif model == "ramp":
        k, _, slope = params
        pre = seg_mean(0, k)
        end = seg_mean(max(k, m - max(3, (m - k) // 6)), m)
        lift = end - pre
        if slope <= 0.05 or lift < max(0.15, 3.0 * sigma):
            # ramp does not actually climb: fall back to the step reading
            sse_s, k_s = best_split(cy)
            if k_s <= 0:
                return "no_change", None
            pre2, post2 = seg_mean(0, k_s), seg_mean(k_s, m)
            if abs(post2 - pre2) < max(0.15, 3.0 * sigma):
                return "no_change", None
            return "step_stable", refine_onset(ts, ys, k_s, ct, cy)
        onset_bin = k
    else:  # bump
        k1, k2 = params[0], params[1]
        base = seg_mean(0, k1)
        mid = seg_mean(k1, k2)
        tail = seg_mean(k2, m)
        peak = mid - base
        if peak >= 0:
            if peak < max(0.15, 3.0 * sigma):
                return "no_change", None
            if abs(tail - base) > 0.5 * peak:
                # never really came back: this is a step, not a spike
                return "step_stable", refine_onset(ts, ys, k1, ct, cy)
        else:
            # middle sits BELOW the base: a downward bump. If the level
            # stayed down it is a downward step; a dip that recovered is
            # not one of the graded shapes.
            drop = base - mid
            if base - tail < 0.5 * drop:
                return "no_change", None
            return "step_stable", refine_onset(ts, ys, k1, ct, cy)
        onset_bin = k1

    label = {"step": "step_stable", "ramp": "sustained_rise",
             "bump": "spike_recovery"}[model]
    return label, refine_onset(ts, ys, onset_bin, ct, cy)


def refine_onset(ts, ys, k_bin, ct, cy):
    """Refine the bin-level onset at raw-sample resolution.

    Scan sample splits in a window around the bin boundary and keep the
    split with the lowest two-segment SSE on the log values. The onset is
    the midpoint of the two bracketing sample times.
    """
    if k_bin <= 0 or k_bin >= len(ct):
        return None
    edge = ct[k_bin]
    lo = max(0, _bisect_left(ts, edge) - 25)
    hi = min(len(ts) - 1, _bisect_left(ts, edge) + 25)
    if hi - lo < 6:
        return round(edge, 4)
    best, best_i = float("inf"), None
    pre_sum = [0.0] * (len(ys) + 1)
    pre_sq = [0.0] * (len(ys) + 1)
    for i, y in enumerate(ys):
        pre_sum[i + 1] = pre_sum[i] + y
        pre_sq[i + 1] = pre_sq[i] + y * y

    def seg(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = pre_sum[b] - pre_sum[a]
        q = pre_sq[b] - pre_sq[a]
        return max(q - s * s / n, 0.0)

    for i in range(max(lo + 3, 1), min(hi - 2, len(ys) - 1) + 1):
        e = seg(0, i) + seg(i, len(ys))
        if e < best:
            best, best_i = e, i
    if best_i is None:
        return round(edge, 4)
    return round((ts[best_i - 1] + ts[best_i]) / 2.0, 4)


def _bisect_left(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ------------------------------------------------------------------ driver

def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        label, onset = "no_change", None
        try:
            with open(os.path.join(inp, name), encoding="utf-8") as f:
                case = json.load(f)
            label, onset = classify_case(case["timestamps"], case["values"])
            if onset is not None:
                t0 = min(case["timestamps"])
                t1 = max(case["timestamps"])
                onset = round(min(max(onset, t0), t1), 4)
        except Exception:
            label, onset = "no_change", None
        with open(os.path.join(out, name[:-3] + ".out"), "w",
                  encoding="utf-8") as g:
            g.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
