#!/usr/bin/env python3
"""TRACK-XSOMA generation 12: gradient blow-ups in the training log of long xsoma runs. Text only.
A blow-up row = a log row after iteration 1000 whose imagined survival is below 0.9 or whose gradient norm is above 1e3.
use: python3 -I xm1/work/xsoma/blowups.py RUNDIR [RUNDIR ...]   (folders with log.jsonl, and eval.jsonl for the checkpoints below the bar)"""
import json, math, os, sys
for d in sys.argv[1:]:
    try:
        lg = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    except OSError:
        continue
    late = [r for r in lg if r["it"] > 1000]
    if not late:
        print("%s: no row after iteration 1000" % os.path.basename(d)); continue
    # a missing or non-finite value is a blow-up row too (nan < 0.9 and nan > 1e3 are both false)
    fin = lambda r, k: math.isfinite(r.get(k, math.nan))
    bad = [r for r in late if not fin(r, "surv") or not fin(r, "gn") or r["surv"] < 0.9 or r["gn"] > 1e3]
    below = n_ev = "-"
    try:
        ev = [json.loads(l) for l in open(os.path.join(d, "eval.jsonl"))]
        ok = [r["rew_tracking_lin_vel"] >= 0.95 and r["rew_tracking_ang_vel"] >= 0.8 for r in ev]
        first = next((i for i in range(len(ok)) if ok[i]), len(ok))
        below, n_ev = sum(1 for x in ok[first:] if not x), len(ok)
    except OSError:
        pass
    print("%s: last iteration %d | blow-up rows %d of %d, first at iteration %s | gradient norm max %.3g | imagined survival min %.3f | world-model loss max %.3g | checkpoints below the bar after the first pass %s of %s" % (
        os.path.basename(d)[:60], lg[-1]["it"], len(bad), len(late), bad[0]["it"] if bad else "-", max(r.get("gn", 0) for r in late), min(r.get("surv", 1) for r in late), max(r.get("wm", 0) for r in late), below, n_ev))
