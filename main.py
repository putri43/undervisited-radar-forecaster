import json, math, os, sys
from statistics import median

SHRINK = 0.7
CAP = 0.30
QPOW = 0.25
YOUNG_M = 2.0
TARGET = 100000
ELIGIBLE = 25000


def med(xs):
    return float(median(xs))


def log_r2(d):
    n = len(d)
    ys = [math.log(v if v > 1 else 1) for v in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxy = 0.0
    sxx = 0.0
    for i, y in enumerate(ys):
        sxy += (i - mx) * (y - my)
        sxx += (i - mx) * (i - mx)
    if sxx == 0:
        return 0.0
    b = sxy / sxx
    a = my - b * mx
    tot = sum((y - my) ** 2 for y in ys)
    if tot == 0:
        return 0.0
    res = sum((y - (a + b * i)) ** 2 for i, y in enumerate(ys))
    return max(0.0, 1.0 - res / tot)


def score_game(g, med_fav, med_sess):
    d = g["daily_visits"]
    level = med(d[-7:])
    f5 = med(d[:5])
    l5 = med(d[-5:])
    if f5 > 0:
        ratio = l5 / f5
    else:
        nz = [v for v in d if v > 0]
        ratio = (l5 / nz[0]) if nz else 1.0
    r = ratio ** (1.0 / 9.0) - 1.0
    gate = (log_r2(d) - 0.4) / 0.5
    gate = 0.0 if gate < 0.0 else (1.0 if gate > 1.0 else gate)
    rate = r * gate * SHRINK
    if rate > CAP:
        rate = CAP
    gain = level * sum((1.0 + rate) ** k for k in range(1, 31))
    need = TARGET - g["visits"]
    sc = gain / need if need > 0 else 0.0
    fav = g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0
    fm = (fav / med_fav) if med_fav > 0 else 1.0
    sm = (g["avg_session_min"] / med_sess) if med_sess > 0 else 1.0
    sc *= max(fm, 0.0) ** QPOW * max(sm, 0.0) ** QPOW
    # Young launches are near-unpredictable from a few days of history:
    # keep them low in the ranking instead of trusting their spike.
    if g["days_since_release"] < 5:
        sc /= YOUNG_M
    return sc


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_path = sys.argv[1]
        out_path = os.path.join("/output", os.path.splitext(os.path.basename(in_path))[0] + ".out")
    else:
        in_dir = "/input" if os.path.isdir("/input") else "input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join("/output", os.path.splitext(names[0])[0] + ".out")
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    games = snap["games"]
    elig = [g for g in games if g["visits"] < ELIGIBLE]
    est = [g for g in games if g["visits"] >= ELIGIBLE]
    rs = []
    for g in est:
        d = g["daily_visits"]
        f7, l7 = med(d[:7]), med(d[-7:])
        if f7 > 0:
            rs.append(l7 / f7)
    drift = med(rs) if rs else 1.0
    if drift >= 1.12:
        n_pick = 10
    elif drift >= 0.985:
        n_pick = 5
    elif drift >= 0.89:
        n_pick = 3
    else:
        n_pick = 0
    picks = []
    if n_pick:
        favs = [g["favorites"] / g["visits"] for g in elig if g["visits"] > 0]
        med_fav = med(favs) if favs else 0.05
        med_sess = med([g["avg_session_min"] for g in elig]) if elig else 5.0
        ranked = sorted(elig, key=lambda g: (-score_game(g, med_fav, med_sess), g["id"]))
        picks = [g["id"] for g in ranked[:n_pick]]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
