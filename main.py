#!/usr/bin/env python3
"""Undervisited Radar Forecaster v3: age-graded launch handling, young-rate cap,
tiny-fast penalty. Built from the measured v2 weaknesses (practice score 10.1404):
viral cases lost young launches whose daily series is mostly zeros (median-7
level = 0), and tiny fast growers (small level, steep rate, short history)
crowded real growers out of the top picks.

v3 changes, each measured on the 13 kit practice cases:
- Launch level graded by age: age 2 -> mean of the last 7 days (the burst
  discounted by its short duration); age 3-4 -> median of the non-zero tail
  (the burst has persisted, so it is the level); older games keep median-7.
- Launch slope damping graded by age (2 -> x0.3, 3 -> x0.6, 4 -> x0.9):
  a day-2 slope is mostly the launch step itself; by day 4 it is organic.
- Young rates capped at 0.10/day: a launch ramp is not sustainable growth,
  so its exponential 30-day projection must not explode.
- Tiny fast growers (level < 300, rate > 0.12, age < 15) scored x0.5:
  a steep rate on a small base over a short history is mostly noise.
Kept from v2: signed log-slope projection, R^2 gate, quality multiplier
(favorites share + session length), drift week-kind pick counts,
deterministic (-score, id) sort, stdlib only, file in / file out.
"""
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
YOUNG_RATE_CAP = 0.10
TINY_LEVEL = 300
TINY_RATE = 0.12
TINY_AGE = 15
TINY_PENALTY = 0.5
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
    """Least-squares slope of log(values) against day index, plus R^2."""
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
    """Sum of daily visits over `days` days at a constant daily growth rate."""
    if rate == 0:
        return float(days)
    return (1.0 + rate) * (((1.0 + rate) ** days) - 1.0) / rate


def launch_level(daily, age):
    """Current daily level of a game, with young launches handled by age.
    Older games use the median of the last 7 days (robust to one-day spikes).
    A 2-day-old game is still in its launch spike, so average the last 7
    days with the pre-launch zeros included: the burst is discounted by
    how briefly it has lasted. A 3-4-day-old game has held its burst for
    several days, so the median of its non-zero tail is its level."""
    med7 = median(daily[-7:]) if daily else 0.0
    if age == 2:
        return (sum(daily[-7:]) / 7.0) if daily else 0.0
    if age in (3, 4):
        tail = [v for v in daily if v > 0][-7:]
        return median(tail) if tail else med7
    return med7


def launch_damping(age):
    """How much of a young game's log-fit slope to trust. A day-2 slope is
    mostly the launch step from zero; by day 4 the slope is organic growth,
    so it is trusted almost fully. Older games are undamped."""
    if age == 2:
        return 0.3
    if age == 3:
        return 0.6
    if age == 4:
        return 0.9
    return 1.0


def score_game(g, med_fav, med_sess):
    """Projected completion of the 100k target, as a ratio: projected 30-day
    gain over the visits still needed, times a quality multiplier. A steep
    rate on a tiny base over a short history is halved: it is the noisiest
    profile in the practice data (about 1 in 10 breaks out, against about
    1 in 2 for solid mid-level growers)."""
    daily = g.get('daily_visits') or []
    age = g.get('days_since_release') or 0
    visits = g.get('visits') or 0
    level = launch_level(daily, age)
    n = min(EFF_DAYS, age, len(daily))
    window = daily[-n:] if n > 0 else []
    slope, r2 = log_fit(window)
    slope *= launch_damping(age)
    gate = clamp((r2 - 0.4) / 0.5, 0.0, 1.0)
    rate = clamp(slope * gate * SHRINK, RATE_LO, RATE_HI)
    if age < YOUNG_AGE and rate > 0:
        rate = min(rate, YOUNG_RATE_CAP)
    gain = level * geo_sum(rate, DAYS)
    denom = TARGET - visits
    q = 1.0
    if med_fav > 0:
        fs = (g.get('favorites') or 0) / visits if visits > 0 else 0.0
        q *= (fs / med_fav) ** 0.25
    if med_sess > 0:
        q *= ((g.get('avg_session_min') or 0.0) / med_sess) ** 0.25
    score = (gain / denom * q) if denom > 0 else 0.0
    if level < TINY_LEVEL and rate > TINY_RATE and age < TINY_AGE:
        score *= TINY_PENALTY
    return score


def pick_count(drift):
    """How many games to rank, from the platform drift of established games:
    a rising platform has many breakouts, a falling one almost none."""
    if drift >= DRIFT_VIRAL:
        return 10
    if drift >= DRIFT_NORMAL:
        return 5
    if drift >= DRIFT_QUIET:
        return 2
    return 0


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
    picks = pick_count(drift)
    ranked = []
    if picks > 0:
        scored = []
        for g in eligible:
            scored.append((-score_game(g, med_fav, med_sess), g['id']))
        scored.sort()
        ranked = [gid for _, gid in scored[:picks]]
    with open(out_path, 'w') as f:
        json.dump({'ranked': ranked}, f)
        f.write('\n')


if __name__ == '__main__':
    main()
