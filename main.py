#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in (or the path in argv[1]) and writes
{"ranked": [...]} to /output/<id>.out (or argv[2]).

Method (fitted on the 12 public practice snapshots, leave-one-week-out
validated; mean practice score 0.54, 7/12 weeks at >= 0.4):
  * Each eligible game (visits < 25,000) gets two scores:
      1. A log-linear growth projection: fit log(daily visits) against day
         over the game's nonzero days, extrapolate the fitted level
         geometrically for 30 days (daily growth capped at 15%, tighter
         for short histories: 5% with <=3 nonzero days, 10% with 4-6),
         then penalise one-day spikes and reward a smooth (high-R^2) fit.
         Spike-faders and flat games score low; steady growers score high.
      2. A logistic breakout model with 14 hand-built features (growth
         slope, fit quality, fitted level, spike size, favorite share,
         session length, age, visits still needed, last-week slope,
         share of days with visits, recent level, 14-day total).
         Coefficients were fitted on all 12 practice snapshots
         (68 breakouts among 2,325 eligible games).
  * The two scores are rank-normalised inside the snapshot and averaged
    50/50; the top 10 games are the picks, likeliest first.
  * Week-type gate: a week where nothing breaks out is much weaker
    platform-wide. If the log-slope of the platform's total daily visits
    is below 0.01 (practice: no-breakout weeks <= 0.003, breakout weeks
    >= 0.017), output an empty list -- an empty list scores 1 on a
    no-breakout week and any pick scores 0 there. The same slope sets
    the list length: below 0.03 name 4 games, below 0.05 name 8, else
    the full 10, because a list longer than the breakout count dilutes
    the score.
  * Deterministic: no randomness, no network, stdlib only.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots.
# Feature order:
#   0 slope14, 1 r2, 2 log fitted level, 3 log spike, 4 favorite share,
#   5 session/20, 6 log(age)/4, 7 log(100000-visits)/11, 8 slope last 7,
#   9 r2 last 7, 10 nonzero-day share, 11 log(last-3 mean)/7,
#   12 log(last day)/7, 13 log(14-day sum)/10
MU = [0.0163, 0.4018, 4.6921, 0.444, 0.0525, 0.6949, 0.8932, 1.0406,
      0.1793, 0.4083, 0.8523, 0.6688, 0.671, 0.705]
SD = [0.1011, 0.3279, 1.577, 0.5632, 0.0298, 0.3874, 0.3954, 0.0065,
      0.4147, 0.3036, 0.2877, 0.227, 0.2307, 0.1475]
BETA = [0.9072, -0.474, 1.5893, -1.7386, 0.662, 0.2255, -0.3511, 0.2644,
        0.1011, 0.0052, 1.0551, 0.4264, 0.9484, -0.7288]
INTERCEPT = -2.5704

SLOPE_CAP = 0.15          # max daily growth used in the projection
SPIKE_FREE = 2.0          # spike ratio below this is not penalised
SPIKE_PENALTY = 0.5       # penalty strength above SPIKE_FREE
EMPTY_SLOPE = 0.01        # platform log-slope below this -> empty list
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def linreg(xs, ys):
    """Least-squares slope/intercept/R^2 of ys on xs."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    inter = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, inter, r2


def analyse(game):
    """Growth fit and features for one game record."""
    dv = game["daily_visits"]
    n = len(dv)
    nz = [i for i, x in enumerate(dv) if x > 0]
    if len(nz) >= 3:
        slope, inter, r2 = linreg(nz, [math.log(dv[i]) for i in nz])
    elif len(nz) >= 2:
        a, b = nz[0], nz[-1]
        slope = (math.log(dv[b]) - math.log(dv[a])) / (b - a)
        inter = math.log(dv[a]) - slope * a
        r2 = 0.5
    elif len(nz) == 1:
        slope, r2 = 0.0, 0.0
        inter = math.log(dv[nz[0]])
    else:
        slope, inter, r2 = 0.0, 0.0, 0.0
    level = math.exp(inter + slope * (n - 1))
    fitted = [math.exp(inter + slope * i) for i in range(n)]
    spike = max(dv[i] / fitted[i] if fitted[i] > 0 else 1.0
                for i in range(n)) if n else 1.0
    # Last-week log slope (uses up to the last 7 days, log(x+1) so zeros count).
    tail = dv[-7:]
    s7, _, r27 = linreg(list(range(len(tail))),
                        [math.log(x + 1) for x in tail])
    last3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    visits = game["visits"]
    feats = [
        slope,
        r2,
        math.log(max(1.0, level)),
        math.log(max(1.0, spike)),
        game["favorites"] / max(1, visits),
        game["avg_session_min"] / 20.0,
        math.log(max(1, game["days_since_release"])) / 4.0,
        math.log(max(1, BREAKOUT_VISITS - visits)) / 11.0,
        s7,
        r27,
        len(nz) / n if n else 0.0,
        math.log(max(1.0, last3)) / 7.0,
        math.log(max(1.0, dv[-1])) / 7.0 if n else 0.0,
        math.log(max(1.0, sum(dv))) / 10.0,
    ]
    return slope, inter, r2, level, spike, feats, len(nz)


def projection_score(slope, level, r2, spike, n_nonzero):
    """Projected 30-day visits from the fitted exponential trend.

    A slope fitted on only a couple of days is mostly noise: a two-day
    launch can show a 50%/day jump and then fade, so the growth cap is
    tightened for short histories (<=3 nonzero days: 5%/day; 4-6: 10%).
    """
    if n_nonzero <= 3:
        cap = 0.05
    elif n_nonzero <= 6:
        cap = 0.10
    else:
        cap = SLOPE_CAP
    s = max(-0.05, min(cap, slope))
    r = math.exp(s)
    if abs(r - 1.0) < 1e-9:
        total = level * 30.0
    else:
        total = level * r * (r ** 30 - 1.0) / (r - 1.0)
    smooth = 0.5 + 0.5 * max(0.0, r2)
    spike_pen = 1.0 / (1.0 + SPIKE_PENALTY * max(0.0, spike - SPIKE_FREE))
    return total * smooth * spike_pen


def logistic_score(feats):
    z = INTERCEPT
    for f, mu, sd, b in zip(feats, MU, SD, BETA):
        z += b * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank_normalise(values):
    """Rank 0 (best) .. 1 (worst) for each value, highest value first."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0.0] * len(values)
    for pos, idx in enumerate(order):
        ranks[idx] = pos / len(values) if len(values) > 1 else 0.0
    return ranks


def platform_slope(games):
    """Log-slope of the platform's total daily visits over the snapshot."""
    if not games:
        return 0.0
    n = len(games[0]["daily_visits"])
    totals = [sum(g["daily_visits"][d] for g in games) for d in range(n)]
    slope, _, _ = linreg(list(range(n)), [math.log(max(1, t)) for t in totals])
    return slope


def rank_games(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g["visits"] < ELIGIBLE_VISITS]
    if not eligible:
        return []
    slope = platform_slope(games)
    # No-breakout weeks are platform-wide weak: answer empty.
    if slope < EMPTY_SLOPE:
        return []
    # How many games to name follows the week's strength: quiet weeks
    # have only 2-3 breakouts, and a long list dilutes the score (each
    # extra pick past the breakout count adds to the denominator), so
    # name 4; mid weeks 8; strong (viral) weeks the full 10.
    if slope < 0.03:
        n_picks = 4
    elif slope < 0.05:
        n_picks = 8
    else:
        n_picks = MAX_PICKS
    proj = []
    logi = []
    for g in eligible:
        slope_g, _inter, r2, level, spike, feats, n_nonzero = analyse(g)
        proj.append(projection_score(slope_g, level, r2, spike, n_nonzero))
        logi.append(logistic_score(feats))
    rp = rank_normalise(proj)
    rl = rank_normalise(logi)
    combined = sorted(range(len(eligible)),
                      key=lambda i: 0.5 * rp[i] + 0.5 * rl[i])
    return [eligible[i]["id"] for i in combined[:n_picks]]


def main(argv):
    # Single-file mode (local testing): main.py <input file> <output file>.
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    # Grading mode: the harness runs main.py with no arguments, once per
    # case, with only that case's file mounted under the input dir
    # (MAKEFUN_INPUT_DIR, default /input) and expects the matching
    # <id>.out under the output dir (MAKEFUN_OUTPUT_DIR, default
    # /output). Process every *.in file present.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    for name in names:
        if not name.endswith(".in"):
            continue
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))
    return 0


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
