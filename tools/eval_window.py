"""xm campaign (TRACK-XSALGO): the repository's evaluator on the checkpoints of ONE run whose training time lies in a window.

    python tools/eval_window.py RUN T_LO_MIN T_HI_MIN [avg|live] [STRIDE]

It calls xsoma.evaluate.run_all with the defaults of `python -m xsoma.evaluate` (2048 envs, terrain scale 0.5, soles at
friction 0.8, preset fast_sac, terrain mix, seed 1). It adds the checkpoint's training time and iteration to every record and
appends the records to RUN/eval.jsonl (averaged policy) or RUN/eval_live.jsonl (live policy). A run that saves a checkpoint at
every log line can so be scored on a fine clock, and on the published clock by picking the checkpoints of that clock.
"""

import json
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # as the standalone evaluator
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xsoma import evaluate as ev  # noqa: E402


def main():
    run, t_lo, t_hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    which = sys.argv[4] if len(sys.argv) > 4 else "avg"
    stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1  # TRACK-XSOMA generation 12: every stride-th checkpoint of the window
    out = os.path.join(run, "eval.jsonl" if which == "avg" else f"eval_{which}.jsonl")
    jobs, metas = [], {}
    for path, wall, steps in ev.checkpoints(run):
        meta = json.load(open(path[: -len(".npz")] + ".json"))
        if 60 * t_lo <= meta["train_s"] <= 60 * t_hi:
            jobs.append((path, wall, steps, None))
            metas[path] = meta
    jobs = jobs[::stride]
    print(f"[eval_window] {run}: {len(jobs)} checkpoints in [{t_lo}, {t_hi}] min, policy {which}, stride {stride}", flush=True)
    if not jobs:
        return
    sim = ev.make_sim(2048, 0.5, False, "fast_sac", "mix")
    with open(out, "a") as f:
        for rec in ev.run_all(sim, jobs, 1, which, None):
            rec["train_s"], rec["it"], rec["which"] = metas[rec["ckpt"]]["train_s"], metas[rec["ckpt"]]["it"], which
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[eval_window] it {rec['it']} {rec['train_s'] / 60:.2f} min: lin {rec['rew_tracking_lin_vel']:.3f} "
                  f"ang {rec['rew_tracking_ang_vel']:.3f} no fall {rec['success']:.3f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
