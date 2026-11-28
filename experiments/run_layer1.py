"""Layer 1 reproduction: OCC diagnosis + OAS loss + 1-step MPC closed loop.
Usage: python experiments/run_layer1.py [--seeds 3] [--games 200]
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from occ.env import TacticalGrid, POLICIES, random_policy, enc_joint, T_MAX
from occ import env as E
from occ.models import train, gaps
from occ.evalcf import near_contact_states, cf_eval, output_sensitivity, rollout_error

MODES = ["dec", "cen", "occ", "occ_multi"]
OPP_CANDS = [[0, 0], [1, 1], [2, 2], [3, 3]]  # stay, north, south, east (both units)
EGO_ACTS = [(i, j) for i in range(5) for j in range(5)]
EGO_ENC = torch.tensor(np.stack([enc_joint(i, j) for i, j in EGO_ACTS]))
OPP_ENC = torch.tensor(np.stack([enc_joint(*a) for a in OPP_CANDS]))


@torch.no_grad()
def mpc_action(m, env, rng):
    s = torch.as_tensor(env.state())
    n_e, n_o = len(EGO_ACTS), len(OPP_CANDS)
    S = s.expand(n_e * n_o, -1)
    ego = EGO_ENC.repeat_interleave(n_o, 0)
    opp = OPP_ENC.repeat(n_e, 1)
    pred = m(S, ego, opp)
    adv = (pred[:, [2, 5]].sum(1) - pred[:, [8, 11]].sum(1)).view(n_e, n_o).mean(1)
    adv = adv + 1e-6 * torch.as_tensor(rng.random(n_e), dtype=adv.dtype)  # random tie-break
    return EGO_ACTS[int(adv.argmax())]


def play(agent, n_games, seed, opp_name="aggressive"):
    rng = np.random.default_rng(seed)
    env = TacticalGrid(seed)
    wins, draws, adv = 0, 0, []
    for _ in range(n_games):
        env.reset(); done = False
        while not done:
            ego = random_policy(env, rng, "blue") if agent is None else mpc_action(agent, env, rng)
            _, _, done = env.step(list(ego), POLICIES[opp_name](env, rng, "red"))
        wins += env.winner() == 1
        draws += env.winner() == 0
        adv.append(env.hp[:2].sum() - env.hp[2:].sum())
    return wins / n_games, draws / n_games, float(np.mean(adv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--games", type=int, default=0, help="closed-loop games (0 = skip; saturated in Layer 1)")
    ap.add_argument("--eps", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--cf_states", type=int, default=300)
    ap.add_argument("--out", default="results/layer1_metrics.json")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    res = {m: [] for m in MODES}
    envs = near_contact_states(a.cf_states, seed=4000)
    res["random"] = []
    for seed in range(a.seeds):
        t0 = time.time()
        tr = E.collect(a.eps, seed=1000 + seed)
        te = E.collect(50, seed=2000 + seed, policies=("aggressive", "defensive"))
        log(f"seed {seed}: train transitions={len(tr['s'])}, test={len(te['s'])}")
        for mode in MODES:
            m = train(mode, tr, epochs=a.epochs, seed=seed, log=log)
            r = gaps(m, te)
            r.update(cf_eval(m, envs, seed=seed))
            r.update(output_sensitivity(m, envs[:a.cf_states // 2], seed=seed))
            r.update(rollout_error(m, te, H=5))
            if a.games > 0:
                r["win"], r["draw"], r["hp_adv"] = play(m, a.games, seed=3000 + seed)
            res[mode].append(r)
            log(f"  {mode:10s} " + " ".join(f"{k}={v:.4f}" for k, v in r.items()))
        if a.games > 0:
            w, d, h = play(None, a.games, seed=3000 + seed)
            res["random"].append(dict(win=w, draw=d, hp_adv=h))
            log(f"  random     win={w:.3f} draw={d:.3f} hp_adv={h:.2f}")
        log(f"  ({time.time() - t0:.0f}s)")
    log("\n=== mean ± std over seeds ===")
    summary = {}
    for k, rows in res.items():
        if not rows:
            continue
        summary[k] = {f: (float(np.nanmean([r[f] for r in rows])), float(np.nanstd([r[f] for r in rows]))) for f in rows[0]}
        log(f"{k:10s} " + "  ".join(f"{f}={mu:.3f}±{sd:.3f}" for f, (mu, sd) in summary[k].items()))
    os.makedirs("results", exist_ok=True)
    json.dump(dict(args=vars(a), per_seed=res, summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
