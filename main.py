#!/usr/bin/env python3
"""Undervisited Radar Forecaster v2: signed log-slope projection, week-kind pick count."""
import json
import math
import os
import sys
from statistics import median

ELIGIBLE_MAX = 25000
TARGET = 100000
DAYS = 30
SHRINK = 0.9
RATE_LO = -0.05
RATE_HI = 0.30
YOUNG_AGE = 5
YOUNG_SLOPE = 0.3
EFF_DAYS = 14
DRIFT_VIRAL = 1.12
DRIFT_NORMAL = 0.985
DRIFT_QUIET = 0.89


def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def log_fit(values):
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    ys = [math.log(v) if v > 0 else 0.0 for v in values]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    if ss_tot == 0:
        return slope, 0.0
    return slope, 1.0 - ss_res / ss_tot


def geo_sum(rate, days):
    if rate == 0:
        return float(days)
    return (1.0 + rate) * (((1.0 + rate) ** days) - 1.0) / rate


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = sorted(f for f in os.listdir('/input') if f.endswith('.in'))
        base = names[0][:-3]
        in_path = '/input/' + names[0]
        out_path = '/output/' + base + '.out'
    with open(in_path) as f:
        snap = json.load(f)
    games = snap.get('games', [])
    eligible = [g for g in games if (g.get('visits') or 0) < ELIGIBLE_MAX]
    fav_shares = []
    sessions = []
    for g in eligible:
        v = g.get('visits') or 0
        fav_shares.append((g.get('favorites') or 0) / v if v > 0 else 0.0)
        sessions.append(g.get('avg_session_min') or 0.0)
    med_fav = median(fav_shares) if fav_shares else 0.0
    med_sess = median(sessions) if sessions else 0.0
    ratios = []
    for g in games:
        if (g.get('visits') or 0) < ELIGIBLE_MAX:
            continue
        daily = g.get('daily_visits') or []
        if not daily:
            continue
        first = median(daily[:7])
        last = median(daily[-7:])
        if first and first > 0:
            ratios.append(last / first)
    drift = median(ratios) if ratios else 1.0
    if drift >= DRIFT_VIRAL:
        picks = 10
    elif drift >= DRIFT_NORMAL:
        picks = 5
    elif drift >= DRIFT_QUIET:
        picks = 2
    else:
        picks = 0
    ranked = []
    if picks > 0:
        scored = []
        for g in eligible:
            daily = g.get('daily_visits') or []
            level = median(daily[-7:]) if daily else 0.0
            age = g.get('days_since_release') or 0
            n = min(EFF_DAYS, age, len(daily))
            window = daily[-n:] if n > 0 else []
            slope, r2 = log_fit(window)
            if age < YOUNG_AGE:
                slope *= YOUNG_SLOPE
            gate = clamp((r2 - 0.4) / 0.5, 0.0, 1.0)
            rate = clamp(slope * gate * SHRINK, RATE_LO, RATE_HI)
            gain = level * geo_sum(rate, DAYS)
            visits = g.get('visits') or 0
            denom = TARGET - visits
            q = 1.0
            if med_fav > 0:
                fs = (g.get('favorites') or 0) / visits if visits > 0 else 0.0
                q *= (fs / med_fav) ** 0.25
            if med_sess > 0:
                q *= ((g.get('avg_session_min') or 0.0) / med_sess) ** 0.25
            score = (gain / denom * q) if denom > 0 else 0.0
            scored.append((-score, g['id']))
        scored.sort()
        ranked = [gid for _, gid in scored[:picks]]
    with open(out_path, 'w') as f:
        json.dump({'ranked': ranked}, f)
        f.write('\n')


if __name__ == '__main__':
    main()
