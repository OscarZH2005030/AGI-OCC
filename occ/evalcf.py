"""Non-saturating evaluation: counterfactual prediction + one-step decision regret against the TRUE simulator.

For states near contact (some blue-red pair within Manhattan distance 3) we enumerate 25 ego joint actions x 4 opponent
candidates (stay, aggressive, defensive, all-north), query the true env and the model, and report:
  cf_hp_mse : error of predicted next HP (counterfactual, per ego/opp pair)
  regret    : true score of the best ego action minus true score of the action the model's MPC picks (score = mean over
              opp candidates of blue_hp - red_hp after one step)
  top1      : fraction of states where the model picks a true-optimal ego action
"""
import copy
import numpy as np
import torch
from .env import (TacticalGrid, POLICIES, random_policy, aggressive_policy, defensive_policy, enc_joint)

EGO_ACTS = [(i, j) for i in range(5) for j in range(5)]
EGO_ENC = torch.tensor(np.stack([enc_joint(i, j) for i, j in EGO_ACTS]))
HP_IDX = [2, 5, 8, 11]


def near_contact_states(n, seed, mix=("random", "aggressive", "defensive", "stay", "ambusher")):
    rng = np.random.default_rng(seed)
    env = TacticalGrid(seed)
    out = []
    while len(out) < n:
        env.reset(); done = False
        opp_name = mix[rng.integers(len(mix))]
        while not done:
            d = min(abs(env.pos[i] - env.pos[j]).sum() for i in (0, 1) for j in (2, 3) if env.alive(i) and env.alive(j))
            if d <= 3 and rng.random() < 0.5:
                out.append(copy.deepcopy(env))
            _, _, done = env.step(random_policy(env, rng, "blue"), POLICIES[opp_name](env, rng, "red"))
    return out[:n]


def opp_candidates(env, rng):
    return [[0, 0], aggressive_policy(env, rng), defensive_policy(env, rng), [1, 1]]


@torch.no_grad()
def cf_eval(m, envs, seed=0):
    rng = np.random.default_rng(seed)
    regs, top1, mses = [], [], []
    for env in envs:
        cands = opp_candidates(env, rng)
        opp_enc = torch.tensor(np.stack([enc_joint(*c) for c in cands]))
        true_hp = np.zeros((25, 4, 4)); true_adv = np.zeros((25, 4))
        for e, ea in enumerate(EGO_ACTS):
            for c, oa in enumerate(cands):
                en = copy.deepcopy(env)
                s2, _, _ = en.step(list(ea), list(oa))
                true_hp[e, c] = s2[HP_IDX]
                true_adv[e, c] = en.hp[:2].sum() - en.hp[2:].sum()
        s = torch.as_tensor(env.state()).expand(100, -1)
        pred = m(s, EGO_ENC.repeat_interleave(4, 0), opp_enc.repeat(25, 1)).view(25, 4, 12)
        mses.append(float(((pred[..., HP_IDX].numpy() - true_hp) ** 2).mean()))
        padv = (pred[..., [2, 5]].sum(-1) - pred[..., [8, 11]].sum(-1)).mean(1).numpy()
        padv = padv + 1e-6 * rng.random(25)
        tadv = true_adv.mean(1)
        regs.append(tadv.max() - tadv[padv.argmax()])
        top1.append(tadv[padv.argmax()] >= tadv.max() - 1e-9)
    return dict(cf_hp_mse=float(np.mean(mses)), regret=float(np.mean(regs)), top1=float(np.mean(top1)))


@torch.no_grad()
def output_sensitivity(m, envs, seed=0, stride=6):
    """Functional (output-level) opponent sensitivity: how much does the PREDICTED next state change when the opponent
    action is switched, compared to the TRUE change from the simulator? Pairs: aggressive-vs-defensive (ad), stay-vs-aggressive (sa).
    ratio = mean|pred delta| / mean|true delta| (1 is ideal); corr = per-sample correlation of the two."""
    rng = np.random.default_rng(seed)
    out = {}
    pairs = {"ad": (1, 2), "sa": (0, 1)}
    acc = {k: ([], []) for k in pairs}
    for env in envs:
        c = opp_candidates(env, rng)
        s = torch.as_tensor(env.state()).unsqueeze(0)
        for ea in EGO_ACTS[::stride]:
            eg = torch.as_tensor(enc_joint(*ea)).unsqueeze(0)
            true_next, pred_next = {}, {}
            for ci in (0, 1, 2):
                en = copy.deepcopy(env)
                true_next[ci] = en.step(list(ea), list(c[ci]))[0]
                pred_next[ci] = m(s, eg, torch.as_tensor(enc_joint(*c[ci])).unsqueeze(0))[0].numpy()
            for k, (i, j) in pairs.items():
                if c[i] == c[j]:
                    continue
                acc[k][0].append(np.linalg.norm(true_next[i] - true_next[j]))
                acc[k][1].append(np.linalg.norm(pred_next[i] - pred_next[j]))
    for k, (t, p) in acc.items():
        t, p = np.array(t), np.array(p)
        out[f"out_ratio_{k}"] = float(p.mean() / max(t.mean(), 1e-9))
        out[f"out_corr_{k}"] = float(np.corrcoef(t, p)[0, 1]) if p.std() > 1e-9 and t.std() > 1e-9 else float("nan")
    return out


@torch.no_grad()
def rollout_error(m, data, H=5):
    """Open-loop multi-step rollout from logged episodes with logged ego/opp actions. Returns state-MSE at steps 1..H
    (step-drift protocol); data must contain 'ep' ids in temporal order."""
    ep, s, s2 = data["ep"], torch.as_tensor(data["s"]), torch.as_tensor(data["s2"])
    ego, opp = torch.as_tensor(data["ego"]), torch.as_tensor(data["opp"])
    starts = [i for i in range(len(ep) - H + 1) if ep[i] == ep[i + H - 1]]
    idx = torch.as_tensor(starts)
    cur = s[idx]
    res = {}
    for k in range(H):
        cur = m(cur, ego[idx + k], opp[idx + k])
        res[f"drift_{k + 1}"] = float(((cur - s2[idx + k]) ** 2).mean())
    return res
