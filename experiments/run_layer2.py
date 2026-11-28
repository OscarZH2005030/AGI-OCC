"""Layer 2: terrain + resource arena with hidden opponent types.
Usage: python experiments/run_layer2.py [--seeds 3 --eps 150 --epochs 40 --games 6]"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from occ.env2 import collect2, TYPES5
from occ.models2 import train2, gaps2
from occ import evalL2 as ev

MODES = ["dec", "cen", "cen_noterr", "occ_multi"]
BR = dict(zip(TYPES5, ["ambusher", "rusher", "rusher", "rusher", "guard"]))  # best heuristic per type (balance search)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eps", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--games", type=int, default=6, help="closed-loop games per opponent type")
    ap.add_argument("--snaps", type=int, default=150)
    ap.add_argument("--extra_belief", action="store_true", help="also run oracle/uniform belief for every model")
    ap.add_argument("--out", default="results/layer2.json")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    res = {}
    for seed in range(a.seeds):
        t0 = time.time()
        tr = collect2(a.eps, seed=1000 + seed)
        te = collect2(max(a.eps // 5, 10), seed=2000 + seed)
        snaps = ev.snapshots(a.snaps, seed=4000 + seed)
        log(f"seed {seed}: train={len(tr['s'])} test={len(te['s'])} snaps={len(snaps)} ({time.time() - t0:.0f}s)")
        for mode in MODES:
            m = train2(mode, tr, epochs=a.epochs, seed=seed, log=log)
            r = gaps2(m, te)
            r.update(ev.opp_sensitivity(m, snaps, seed=seed))
            r.update(ev.terrain_sensitivity(m, snaps, seed=seed))
            r.update(ev.drift(m, te))
            for bm in (["belief", "oracle", "uniform"] if (a.extra_belief or mode == "cen") else ["belief"]):
                p = ev.play2(m, a.games, seed=3000 + seed, belief_mode=bm)
                r[f"play_{bm}"] = p["mean"]
                if bm == "belief":
                    r["per_type"] = p["per_type"]
            res.setdefault(mode, []).append(r)
            log(f"  {mode:10s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if isinstance(v, float)))
        # heuristic references (no world model)
        for ego in TYPES5:
            res.setdefault(f"heur_{ego}", []).append(dict(play=ev.play2(None, a.games, seed=3000 + seed, ego=ego)["mean"]))
        from occ.env2 import Arena, type_policy
        wl = []
        for ti, tp in enumerate(TYPES5):
            p = ev.play2(None, a.games, seed=3000 + seed, ego=BR[tp])["per_type"][tp]
            wl.append(p)
        res.setdefault("heur_BR_oracle", []).append(dict(play=float(np.mean(wl))))
        log(f"  heuristics: " + " ".join(f"{k[5:]}={v[-1]['play']:+.2f}" for k, v in res.items() if k.startswith("heur_")))
        log(f"  ({time.time() - t0:.0f}s)")
    summary = {}
    log("\n=== mean ± std over seeds ===")
    for k, rows in res.items():
        fields = [f for f in rows[0] if isinstance(rows[0][f], float)]
        summary[k] = {f: (float(np.nanmean([r[f] for r in rows])), float(np.nanstd([r[f] for r in rows]))) for f in fields}
        log(f"{k:14s} " + "  ".join(f"{f}={mu:.3f}±{sd:.3f}" for f, (mu, sd) in summary[k].items()))
    os.makedirs("results", exist_ok=True)
    json.dump(dict(args=vars(a), per_seed=res, summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
