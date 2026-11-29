"""Export pre-recorded cases for the Layer 2 demo (demo/index.html).
Trains two world models (cen = joint-action baseline, occ_multi = +multi-reference OAS), then records
  (a) closed-loop games vs each hidden opponent type: heuristic best response / true-simulator CEM / world-model CEM
  (b) counterfactual cases: same state + ego action, opponent action switched -> true vs predicted next state.
Usage: python experiments/export_demo.py [--eps 150 --epochs 40 --seed 0 --n_cf 14]"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from occ.env2 import Arena, collect2, type_policy, onehot_terr, enc_pair, TYPES5, make_terrain, G
from occ.models2 import train2
from occ import evalL2 as ev

BR = dict(zip(TYPES5, ["ambusher", "rusher", "rusher", "rusher", "guard"]))  # best heuristic per type


def units(dyn):
    d = np.asarray(dyn)
    return [[round(float(d[3 * i] * 7), 2), round(float(d[3 * i + 1] * 7), 2), round(float(d[3 * i + 2] * 10), 2)] for i in range(4)]


def own_list(dyn):
    o = np.asarray(dyn)[12:]
    return [[int(c), int(np.sign(o[c]))] for c in np.where(np.abs(o) > 0.5)[0]]


def frame(env):
    return dict(u=units(env.dyn()), own=own_list(env.dyn()), score=[int(env.score[0]), int(env.score[1])])


@torch.no_grad()
def pred(m, env, ego, opp):
    return ev._pred(m, env, ego, opp)


def record_game(terr, tp, mode, m, seed, ego_name=None):
    """mode: 'heur' | 'sim' | 'wm'. Returns list of turns."""
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    env = Arena(seed)
    env.reset(terr=terr)
    b = torch.full((5,), 0.2)
    turns, done = [], False
    frames = [frame(env)]
    while not done:
        dyn = torch.as_tensor(env.dyn())
        if mode == "heur":
            a = type_policy(ego_name, env, rng, "blue")
        elif mode == "sim":
            a = ev.cem_plan(None, env, b, g, npop=24, iters=2)
        else:
            a = ev.cem_plan(m, env, b, g)
        o = type_policy(tp, env, rng, "red")
        belief = None
        if mode != "heur":
            b = ev.belief_update(b, dyn, o, env.ctx)
            belief = [round(float(x), 3) for x in b]
        env.step(a, o)
        turns.append(dict(ego=a, opp=o, belief=belief))
        frames.append(frame(env))
        done = env.t >= 30 or env.hp[:2].sum() == 0 or env.hp[2:].sum() == 0
    return dict(opp_type=tp, mode=mode, frames=frames, turns=turns, winner=env.winner())


def cf_cases(models, snaps, n_cf, seed):
    rng = np.random.default_rng(seed)
    cases = []
    order = rng.permutation(len(snaps))
    for idx in order:
        env, tp = snaps[idx]
        near = min(abs(env.pos[i] - env.pos[j]).sum() for i in (0, 1) for j in (2, 3) if env.hp[i] > 0 and env.hp[j] > 0) \
            if env.hp[:2].sum() > 0 and env.hp[2:].sum() > 0 else 99
        if near > 3:
            continue
        opts = {}
        for t in TYPES5:
            o = tuple(type_policy(t, env, rng, "red"))
            opts.setdefault(o, []).append(t)
        if len(opts) < 3:
            continue
        for _ in range(12):  # find an ego action for which the true outcome depends on the opponent action
            ego = list(ev.EGO_ALL[int(rng.integers(25))])
            tn = {o: env.clone().step(ego, list(o))[0] for o in opts}
            vals = list(tn.values())
            spread = max(np.linalg.norm(vals[i] - vals[j]) for i in range(len(vals)) for j in range(i + 1, len(vals)))
            if spread > 0.3:
                break
        else:
            continue
        ropts = []
        for o, types in opts.items():
            row = dict(opp=list(o), types=types, true=dict(u=units(tn[o]), own=own_list(tn[o])))
            for name, m in models.items():
                p = pred(m, env, ego, list(o))
                row[name] = dict(u=units(p), own=own_list(p))
            ropts.append(row)
        # ratio of predicted to true spread (output-level opponent sensitivity for this case)
        def spread_of(key):
            arr = [np.asarray(tn[tuple(r["opp"])]) if key == "true" else pred(models[key], env, ego, r["opp"]) for r in ropts]
            return float(np.mean([np.linalg.norm(arr[i] - arr[j]) for i in range(len(arr)) for j in range(i + 1, len(arr))]))
        ts = spread_of("true")
        ratio = {name: round(spread_of(name) / max(ts, 1e-9), 2) for name in models}
        cases.append(dict(terr=[int(x) for x in env.terr], state=frame(env), ego=ego, true_type=tp, options=ropts, ratio=ratio,
                          turn=int(env.t)))
        if len(cases) >= n_cf:
            break
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_cf", type=int, default=14)
    ap.add_argument("--out", default="demo/data.js")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    tr = collect2(a.eps, seed=1000 + a.seed)
    log(f"train data {len(tr['s'])} ({time.time() - t0:.0f}s)")
    models = {"cen": train2("cen", tr, epochs=a.epochs, seed=a.seed, log=log),
              "occ": train2("occ_multi", tr, epochs=a.epochs, seed=a.seed, log=log)}
    log(f"models trained ({time.time() - t0:.0f}s)")

    rng = np.random.default_rng(777 + a.seed)
    games = []
    for ti, tp in enumerate(TYPES5):
        terr = make_terrain(rng)
        entry = dict(opp_type=tp, terr=[int(x) for x in terr], runs={})
        entry["runs"]["heur"] = record_game(terr, tp, "heur", None, a.seed, ego_name=BR[tp])
        entry["runs"]["heur"]["name"] = f"启发式最优应对（{BR[tp]}）"
        entry["runs"]["sim"] = record_game(terr, tp, "sim", None, a.seed)
        entry["runs"]["sim"]["name"] = "真模拟器 CEM（上界）"
        entry["runs"]["wm"] = record_game(terr, tp, "wm", models["cen"], a.seed)
        entry["runs"]["wm"]["name"] = "World model CEM（cen）"
        entry["runs"]["wm_occ"] = record_game(terr, tp, "wm", models["occ"], a.seed)
        entry["runs"]["wm_occ"]["name"] = "World model CEM（OAS）"
        games.append(entry)
        log(f"game {tp}: " + " ".join(f"{k}={r['winner']:+d}" for k, r in entry["runs"].items()) + f" ({time.time() - t0:.0f}s)")

    snaps = ev.snapshots(400, seed=4000 + a.seed)
    cfs = cf_cases(models, snaps, a.n_cf, a.seed)
    log(f"{len(cfs)} counterfactual cases; mean ratio " + str({k: round(float(np.mean([c['ratio'][k] for c in cfs])), 2) for k in models}))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("window.DEMO = " + json.dumps(dict(games=games, cf=cfs, types=TYPES5, seed=a.seed), ensure_ascii=False) + ";\n")
    log(f"wrote {a.out} ({os.path.getsize(a.out) / 1e3:.0f} KB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
