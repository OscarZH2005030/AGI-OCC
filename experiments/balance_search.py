"""Search env parameters for a game with NO dominant ego behaviour (best response depends on hidden opponent type)."""
import sys, os, itertools, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from occ import env2
from occ.env2 import Arena, type_policy, TYPES5

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
res = []
for hp_w, mdmg, tmax in itertools.product([0.0], [3, 4, 5, 6], [30]):
    env2.HP_W, env2.MOVER_DMG, env2.T_MAX = hp_w, mdmg, tmax
    V = np.zeros((5, 5))
    for ei, eg in enumerate(TYPES5):
        for oi, tp in enumerate(TYPES5):
            rng = np.random.default_rng(100 + oi); env = Arena(7); r = []
            for _ in range(n):
                env.reset(); done = False
                while not done:
                    _, _, done = env.step(type_policy(eg, env, rng, "blue"), type_policy(tp, env, rng, "red"))
                r.append(env.winner())
            V[ei, oi] = np.mean(r)
    br = V.argmax(0); best_avg = V.mean(1).argmax()
    regret = float(np.mean(V.max(0) - V[best_avg]))
    row = dict(hp_w=hp_w, mover_dmg=mdmg, t_max=tmax, distinct_br=int(len(set(br))), regret_single=regret,
               best_single=TYPES5[best_avg], br=[TYPES5[i] for i in br], V=V.round(2).tolist())
    res.append(row)
    print(f"HP_W={hp_w} MOVER={mdmg} T={tmax}  distinct_BR={row['distinct_br']}  regret_of_best_single={regret:.2f}  single={row['best_single']}  BR={row['br']}", flush=True)
json.dump(res, open("results/balance_search2.json", "w"), indent=1)
