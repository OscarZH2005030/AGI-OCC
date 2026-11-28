"""Does latent separation reach the predicted next state? Compare true vs predicted effect of switching opp action."""
import sys, os, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from occ import env as E
from occ.models import train
from occ.evalcf import near_contact_states, opp_candidates, EGO_ACTS
from occ.env import enc_joint

tr = E.collect(300, seed=1000)
envs = near_contact_states(200, seed=4000)
rng = np.random.default_rng(0)
for mode in ["dec", "cen", "occ", "occ_multi"]:
    m = train(mode, tr, epochs=40, seed=0)
    dt, dp, cor = [], [], []
    with torch.no_grad():
        for env in envs:
            c = opp_candidates(env, rng)  # stay, aggr, def, north
            for ea in EGO_ACTS[::6]:
                nxt = []
                for oa in (c[1], c[2]):  # aggressive vs defensive
                    en = copy.deepcopy(env); s2, _, _ = en.step(list(ea), list(oa)); nxt.append(s2)
                s = torch.as_tensor(env.state()).unsqueeze(0); eg = torch.as_tensor(enc_joint(*ea)).unsqueeze(0)
                p = [m(s, eg, torch.as_tensor(enc_joint(*oa)).unsqueeze(0))[0].numpy() for oa in (c[1], c[2])]
                dt.append(np.linalg.norm(nxt[0] - nxt[1])); dp.append(np.linalg.norm(p[0] - p[1]))
    dt, dp = np.array(dt), np.array(dp)
    print(f"{mode:10s} true|Δ|={dt.mean():.3f} pred|Δ|={dp.mean():.3f} ratio={dp.mean()/dt.mean():.3f} corr={np.corrcoef(dt, dp)[0,1]:.3f}", flush=True)
