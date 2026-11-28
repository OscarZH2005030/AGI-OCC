"""Control: same CEM planner but with the TRUE simulator as the model (upper bound for the WM planners).
Belief modes show how much knowing the hidden opponent type is worth in this task."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from occ.env2 import TYPES5
from occ import evalL2 as ev

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/sim_control.json")
a = ap.parse_args()
out = {}
for bm in ["oracle", "belief", "uniform"]:
    t0 = time.time()
    r = ev.play2(None, a.games, seed=3000 + a.seed, belief_mode=bm, sim=True)
    out[bm] = r
    print(f"sim-CEM {bm:8s} mean={r['mean']:+.2f}  " + " ".join(f"{k}={v:+.2f}" for k, v in r["per_type"].items()) + f"  ({time.time()-t0:.0f}s)", flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
