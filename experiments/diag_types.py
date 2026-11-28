"""Task validity check: does the best response depend on the hidden opponent type?
Heuristic ego behaviours vs each opponent type: win / draw / loss and mean capture-score difference."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from occ.env2 import Arena, type_policy, TYPES5, EXTRA

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
egos = TYPES5 + EXTRA
print("ego \\ opp".ljust(11), *[t.rjust(22) for t in TYPES5], "   (W/D/L, score diff)")
for eg in egos:
    row = []
    for ti, tp in enumerate(TYPES5):
        rng = np.random.default_rng(100 + ti)
        env = Arena(7)  # same maps for every ego
        w = d = l = 0; sd = []
        for _ in range(n):
            env.reset(); done = False
            while not done:
                _, _, done = env.step(type_policy(eg, env, rng, "blue"), type_policy(tp, env, rng, "red"))
            r = env.winner(); w += r == 1; d += r == 0; l += r == -1; sd.append(env.score[0] - env.score[1])
        row.append(f"{w}/{d}/{l} {np.mean(sd):+.1f}".rjust(22))
    print(eg.ljust(11), *row, flush=True)
