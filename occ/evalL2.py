"""Layer 2 evaluation: output-level opponent / terrain sensitivity, multi-step drift, and CEM planning with opponent belief."""
import numpy as np
import torch
from .env2 import (Arena, type_policy, type_action, enc_pair, onehot_terr, TYPES5, GRASS, COVER, NC, RES)

EGO_ALL = [(i, j) for i in range(5) for j in range(5)]


# ------------------------------------------------------------------ snapshots
def snapshots(n, seed, every=4):
    rng = np.random.default_rng(seed)
    env = Arena(seed)
    out = []
    while len(out) < n:
        tp = TYPES5[int(rng.integers(5))]
        ego_tp = ["random", "rusher", "guard", "expander", "stealer", "ambusher"][int(rng.integers(6))]
        env.reset(); done = False
        while not done:
            if env.t % every == 0 and len(out) < n:
                out.append((env.clone(), tp))
            _, _, done = env.step(type_policy(ego_tp, env, rng, "blue"), type_policy(tp, env, rng, "red"))
    return out


def _pred(m, env, ego, opp):
    c = onehot_terr(torch.as_tensor(env.terr)[None])
    s = torch.as_tensor(env.dyn())[None]
    return m(s, c, enc_pair(torch.tensor([ego])), enc_pair(torch.tensor([opp])))[0].numpy()


# ------------------------------------------------------------------ metrics
@torch.no_grad()
def opp_sensitivity(m, snaps, seed=0, n_ego=3):
    """Output-level opponent sensitivity: predicted vs TRUE next-state change when the opponent's action is switched
    between behaviour types. ratio -> 1 and corr -> 1 are ideal; ratio 0 means the model ignores the opponent."""
    rng = np.random.default_rng(seed)
    t, p = [], []
    for env, _ in snaps:
        opps = {tuple(type_policy(tp, env, rng, "red")) for tp in TYPES5}
        opps = [list(o) for o in opps]
        if len(opps) < 2:
            continue
        for _ in range(n_ego):
            ego = list(EGO_ALL[int(rng.integers(25))])
            tn, pn = [], []
            for o in opps:
                e = env.clone(); tn.append(e.step(ego, o)[0]); pn.append(_pred(m, env, ego, o))
            for i in range(len(opps)):
                for j in range(i + 1, len(opps)):
                    t.append(np.linalg.norm(tn[i] - tn[j])); p.append(np.linalg.norm(pn[i] - pn[j]))
    t, p = np.array(t), np.array(p)
    ok = t.std() > 1e-9 and p.std() > 1e-9
    return dict(opp_ratio=float(p.mean() / max(t.mean(), 1e-9)), opp_corr=float(np.corrcoef(t, p)[0, 1]) if ok else float("nan"))


def swap_cover_grass(terr):
    t = terr.copy()
    t[terr == COVER] = GRASS
    t[terr == GRASS] = COVER
    return t


@torch.no_grad()
def terrain_sensitivity(m, snaps, seed=0):
    """Same state & actions, terrain with cover<->grass swapped. Reports, on samples where the TRUE next state differs
    (combat involving a covered unit): ratio of predicted to true change; and 'false' change where the truth is identical."""
    rng = np.random.default_rng(seed)
    tt, pp, false = [], [], []
    for env, tp in snaps:
        near = min(abs(env.pos[i] - env.pos[j]).sum() for i in (0, 1) for j in (2, 3) if env.hp[i] > 0 and env.hp[j] > 0) \
            if env.hp[:2].sum() > 0 and env.hp[2:].sum() > 0 else 99
        if near > 2:
            continue
        env2 = env.clone(terr=swap_cover_grass(env.terr))
        for _ in range(4):
            ego = list(EGO_ALL[int(rng.integers(25))])
            opp = type_policy(tp, env, rng, "red")
            ta = env.clone().step(ego, opp)[0]; tb = env2.clone().step(ego, opp)[0]
            d_true = np.linalg.norm(ta - tb)
            d_pred = np.linalg.norm(_pred(m, env, ego, opp) - _pred(m, env2, ego, opp))
            (tt if d_true > 1e-9 else false).append(d_true if d_true > 1e-9 else d_pred)
            if d_true > 1e-9:
                pp.append(d_pred)
    if not tt:
        return dict(terr_ratio=float("nan"), terr_false=float("nan"), terr_n=0)
    return dict(terr_ratio=float(np.mean(pp) / np.mean(tt)), terr_false=float(np.mean(false)) if false else float("nan"),
                terr_n=len(tt))


@torch.no_grad()
def drift(m, data, H=5):
    ep = data["ep"]
    s, s2 = torch.as_tensor(data["s"]), torch.as_tensor(data["s2"])
    c = onehot_terr(torch.as_tensor(data["terr"]))
    ego, opp = torch.as_tensor(data["ego"]), torch.as_tensor(data["opp"])
    starts = [i for i in range(len(ep) - H + 1) if ep[i] == ep[i + H - 1]]
    idx = torch.as_tensor(starts)
    cur, res = s[idx], {}
    for k in range(H):
        cur = m(cur, c[idx + k], ego[idx + k], opp[idx + k])
        res[f"drift_{k + 1}"] = float(((cur - s2[idx + k]) ** 2).mean())
    return res


# ------------------------------------------------------------------ planning
def _clamp(x):
    return torch.cat([x[:, :12].clamp(0, 1), x[:, 12:].clamp(-1, 1)], dim=1)


@torch.no_grad()
def _eval_seqs(m, seqs, dyn0, c_oh, pctx, belief, gamma, w_hp):
    N, H = seqs.shape
    K = len(TYPES5)
    x = dyn0.expand(N * K, -1).clone()
    c = c_oh.expand(N * K, -1)
    res = pctx["res_mask"].float()[None, :]
    total = torch.zeros(N * K)
    for h in range(H):
        a = seqs[:, h]
        ego = enc_pair(torch.stack([a // 5, a % 5], 1)).repeat_interleave(K, 0)
        xv = x.view(N, K, -1)
        opp = torch.stack([enc_pair(type_action(tp, xv[:, k], pctx, "red")) for k, tp in enumerate(TYPES5)], dim=1)
        x = _clamp(m(x, c, ego, opp.reshape(N * K, 8)))
        v = (x[:, 12:] * res).sum(1) + w_hp * 10 * (x[:, [2, 5]].sum(1) - x[:, [8, 11]].sum(1))
        total += gamma ** h * v
    return (total.view(N, K) * belief[None]).sum(1)


def _sim_eval(env, seqs, belief, gamma, w_hp):
    """Same objective as _eval_seqs but rolled out with the TRUE simulator (upper-bound control for the planner)."""
    N, H = seqs.shape
    K = len(TYPES5)
    envs = [[env.clone() for _ in range(K)] for _ in range(N)]
    total = np.zeros((N, K))
    res = env.terr == RES
    for h in range(H):
        for k, tp in enumerate(TYPES5):
            dyn = torch.as_tensor(np.stack([envs[n][k].dyn() for n in range(N)]))
            opp = type_action(tp, dyn, env.ctx, "red").numpy()
            for n in range(N):
                a = int(seqs[n, h])
                e = envs[n][k]
                e.step([a // 5, a % 5], opp[n].tolist())
                v = float(e.own[res].sum()) + w_hp * float(e.hp[:2].sum() - e.hp[2:].sum())
                total[n, k] += gamma ** h * v
    return (torch.as_tensor(total, dtype=torch.float32) * belief[None]).sum(1)


@torch.no_grad()
def cem_plan(m, env, belief, g, H=4, npop=48, iters=3, nel=8, gamma=0.9, w_hp=0.3):
    dyn0 = torch.as_tensor(env.dyn())[None]
    c_oh = onehot_terr(torch.as_tensor(env.terr)[None])
    probs = torch.full((H, 25), 1 / 25)
    for _ in range(iters):
        seqs = torch.multinomial(probs, npop, replacement=True, generator=g).T  # (npop,H)
        val = _sim_eval(env, seqs, belief, gamma, w_hp) if m is None else _eval_seqs(m, seqs, dyn0, c_oh, env.ctx, belief, gamma, w_hp)
        elite = seqs[val.topk(nel).indices]
        cnt = torch.stack([torch.bincount(elite[:, h], minlength=25).float() / nel for h in range(H)])
        probs = 0.5 * probs + 0.5 * cnt
        probs = probs / probs.sum(1, keepdim=True)
    a = int(probs[0].argmax())
    return [a // 5, a % 5]


def belief_update(b, dyn_prev, opp_obs, pctx, eps=0.05):
    lik = torch.empty(len(TYPES5))
    for k, tp in enumerate(TYPES5):
        a = type_action(tp, dyn_prev[None], pctx, "red")[0].tolist()
        lik[k] = 0.9 if a == list(opp_obs) else eps
    b = b * lik
    b = b / b.sum()
    return (b + 1e-3) / (b + 1e-3).sum()


def play2(m, games_per_type, seed, belief_mode="belief", ego=None, sim=False):
    """Closed loop vs each hidden opponent type. `m` = world model (CEM planner) or None with `ego` a heuristic name.
    belief_mode: 'belief' (Bayes posterior over types), 'uniform' (never updated), 'oracle' (true type known)."""
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    env = Arena(seed)
    per_type = {}
    for ti, tp in enumerate(TYPES5):
        wl = []
        for _ in range(games_per_type):
            env.reset(); done = False
            b = torch.full((5,), 0.2)
            if belief_mode == "oracle":
                b = torch.full((5,), 1e-3); b[ti] = 1.0; b = b / b.sum()
            while not done:
                dyn = torch.as_tensor(env.dyn())
                if sim:
                    a = cem_plan(None, env, b, g, npop=24, iters=2)
                else:
                    a = type_policy(ego, env, rng, "blue") if m is None else cem_plan(m, env, b, g)
                o = type_policy(tp, env, rng, "red")
                if (m is not None or sim) and belief_mode == "belief":
                    b = belief_update(b, dyn, o, env.ctx)
                _, _, done = env.step(a, o)
            wl.append(env.winner())
        per_type[tp] = float(np.mean(wl))  # mean of +1 win / 0 draw / -1 loss
    return dict(per_type=per_type, mean=float(np.mean(list(per_type.values()))))
