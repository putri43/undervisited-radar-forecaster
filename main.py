import json, math, os, statistics as st
# Undervisited Radar: rank the Roblox games likeliest to pass 100k visits in 30 days.
def logfit(d):
    pts = [(i, math.log(v + 1)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 4:
        return 0.0, 0.0
    n = len(pts); xm = sum(p[0] for p in pts) / n; ym = sum(p[1] for p in pts) / n
    den = sum((p[0] - xm) ** 2 for p in pts)
    sl = sum((p[0] - xm) * (p[1] - ym) for p in pts) / den if den else 0.0
    stt = sum((p[1] - ym) ** 2 for p in pts)
    ssr = sum((p[1] - (ym + sl * (p[0] - xm))) ** 2 for p in pts)
    return sl, 1 - ssr / stt if stt else 0.0

def mult(g):
    g = max(0.0, min(0.30, g * 0.7))
    if g < 1e-6:
        return 1.0
    return ((1 + g) ** 30 - 1) / (30 * g) * (1 + g)

def main():
    import sys
    if len(sys.argv) >= 3:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        ins = sorted(f for f in os.listdir('/input') if f.endswith('.in'))
        if not ins:
            return
        inp = '/input/' + ins[0]
        outp = '/output/' + ins[0][:-3] + '.out'
    snap = json.load(open(inp))
    games = snap['games']
    rats = []
    for g in games:
        if g['visits'] >= 25000:
            d = g['daily_visits']
            a, b = sum(d[:7]), sum(d[-7:])
            if a > 0:
                rats.append(b / a)
    drift = sorted(rats)[len(rats) // 2] if rats else 1.0
    k = 10 if drift >= 1.12 else 5 if drift >= 0.985 else 3 if drift >= 0.89 else 0
    scored = []
    for g in games:
        if g['visits'] >= 25000:
            continue
        d = g['daily_visits']; age = g['days_since_release']
        eff = d[-min(14, age):] if age < 14 else d
        L = st.median(d[-7:])
        if age >= 5 and len(eff) >= 6:
            f = st.median(eff[:5])
            mr = L / f if f > 0 else 1.0
            sl, r2 = logfit(eff)
            gate = max(0.0, min(1.0, (r2 - 0.4) / 0.5))
            M = mult(math.log(max(0.2, mr)) / 9.0 * gate)
        elif age < 5:
            M = 2.0
        else:
            M = 1.0
        need = (100000 - g['visits']) / 30.0
        fav = g['favorites'] / max(1, g['visits'])
        Q = max(0.5, min(2.0, fav / 0.05)) ** 0.25 * max(0.5, min(2.0, g['avg_session_min'] / 13.0)) ** 0.25
        scored.append((L * M * Q / need, g['id']))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if os.path.dirname(outp):
        os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, 'w') as fh:
        json.dump({"ranked": [gid for _, gid in scored[:k]]}, fh)

main()
