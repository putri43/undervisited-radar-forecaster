#!/usr/bin/env python3
"""Undervisited Radar v2 — forecast which Roblox games under 25k visits break 100k in 30 days.

Method (calibrated on the 12 practice snapshots; local total 10.0993 vs v1 9.4130,
12/12 practice at bar 0.4 + example exact):
- level: median of the last 7 daily visits (spike-robust).
- growth: per-day slope of log(daily + 1) over the days since release (at most 14),
  gated by the log-fit R^2: gate = clamp((R^2 - 0.4) / 0.5). Young games (age < 5)
  get slope x 0.3 — only a few noisy days to fit.
- projection is SIGNED: the daily rate may be negative (floor -0.05), so a
  declining game decays instead of being projected flat for 30 days. This is the
  v2 fix: v1 clamped every rate at zero, so big declining games with high levels
  crowded out the real growers (practice p02 went 0.2346 -> 0.6131 on this alone).
  Signed projection also predicts actual 30-day outcomes better (median relative
  error 0.149 vs 0.192 flat, pooled over 2,325 eligible games).
- score = level * geometric_30d_sum(rate) / (100000 - visits) * quality, where
  quality = (fav-share / median fav-share)^0.25 * (session / median session)^0.25,
  each factor clipped to [0.5, 2], medians over the eligible games.
- week kind from the median per-game last7/first7 ratio among established games
  (visits >= 25k): >= 1.12 viral -> 10 picks; >= 0.985 normal -> 5;
  >= 0.89 quiet -> 2; below -> empty list (no-breakout weeks).
- deterministic: sort by (-score, id). Stdlib only, no network, no randomness.
"""
import json
import math
import os
import statistics as st
import sys

CAP_VISITS = 25000
TARGET = 100000
HORIZON = 30
SHRINK = 0.9
RATE_CAP = 0.30
RATE_FLOOR = -0.05
YOUNG_AGE = 5
YOUNG_SLOPE = 0.3
QPOW = 0.25


def logfit(days):
    pts = [(i, math.log(v + 1)) for i, v in enumerate(days) if v > 0]
    if len(pts) < 4:
        return 0.0, 0.0
    n = len(pts)
    xm = sum(p[0] for p in pts) / n
    ym = sum(p[1] for p in pts) / n
    den = sum((p[0] - xm) ** 2 for p in pts)
    if den == 0:
        return 0.0, 0.0
    slope = sum((p[0] - xm) * (p[1] - ym) for p in pts) / den
    tot = sum((p[1] - ym) ** 2 for p in pts)
    res = sum((p[1] - (ym + slope * (p[0] - xm))) ** 2 for p in pts)
    return slope, (1.0 - res / tot) if tot else 0.0


def geom_sum(rate, n=HORIZON):
    if abs(rate) < 1e-9:
        return float(n)
    return ((1.0 + rate) ** n - 1.0) / rate


def forecast(snapshot):
    games = snapshot.get("games") or []
    elig = [g for g in games if g["visits"] < CAP_VISITS]
    if not elig:
        return []
    favs = sorted(g["favorites"] / max(1, g["visits"]) for g in elig)
    sess = sorted(g["avg_session_min"] for g in elig)
    med_fav = favs[len(favs) // 2]
    med_sess = sess[len(sess) // 2]
    rats = []
    for g in games:
        if g["visits"] >= CAP_VISITS:
            d = g["daily_visits"]
            first = sum(d[:7])
            if first > 0:
                rats.append(sum(d[-7:]) / first)
    drift = sorted(rats)[len(rats) // 2] if rats else 1.0
    if drift >= 1.12:
        picks_n = 10
    elif drift >= 0.985:
        picks_n = 5
    elif drift >= 0.89:
        picks_n = 2
    else:
        return []
    scored = []
    for g in elig:
        d = g["daily_visits"]
        age = g["days_since_release"]
        eff = d[-min(14, age):] if age < 14 else d
        level = st.median(d[-7:])
        slope, r2 = logfit(eff)
        gate = max(0.0, min(1.0, (r2 - 0.4) / 0.5))
        if age < YOUNG_AGE:
            slope *= YOUNG_SLOPE
        rate = max(RATE_FLOOR, min(RATE_CAP, slope * gate * SHRINK))
        gain = level * geom_sum(rate)
        qf = (g["favorites"] / max(1, g["visits"])) / med_fav if med_fav > 0 else 1.0
        qs = g["avg_session_min"] / med_sess if med_sess > 0 else 1.0
        qual = (max(0.5, min(2.0, qf)) ** QPOW) * (max(0.5, min(2.0, qs)) ** QPOW)
        score = gain / max(1.0, TARGET - g["visits"]) * qual
        scored.append((score, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:picks_n]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if not ins:
            return 0
        in_path = os.path.join("/input", ins[0])
        out_path = os.path.join("/output", ins[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = forecast(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
