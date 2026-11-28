"""Layer 2: 8x8 2v2 arena with terrain, resource points and hidden opponent types.

Terrain: 0 grass, 1 mountain (impassable), 2 cover (damage taken is halved), 3 resource point (capturable).
Maps are point-symmetric (cell i <-> 63-i) so blue and red are on equal footing.
Dynamic state (76-d): 4 units x (r/7, c/7, hp/10) + ownership of the 64 cells (+1 blue, -1 red, 0 neutral).
Terrain is static context (one-hot, 256-d).
Combat: units that held position deal 2 damage, units that moved (charge) deal MOVER_DMG=4; cover halves damage taken (rounding down). Wiping out the enemy wins outright.
Capture: a side that alone occupies a resource cell at end of turn holds it and scores 1 for it that turn (no persistence).
Winner: higher capture score, ties broken by total HP.

Opponent types (hidden, fixed per episode): rusher, capturer, turtle, ambusher, flee (+ random in training only).
Every type is implemented by ONE batched torch function (`type_action`) used both for the simulator opponents and for
opponent modelling inside the planner, so the planner's opponent library is exactly consistent with the simulator.
"""
from collections import deque
import numpy as np
import torch

G, NC = 8, 64
MAX_HP, DMG, T_MAX = 10, 2, 30
MOVER_DMG = 4  # charge: a unit that moved this turn and attacks deals this damage (holders deal DMG=2)
ELIM_WINS = True  # wiping out the enemy wins outright
HP_W = 0.0  # final result = capture-score diff + HP_W * total-HP diff
PERSIST = False  # ownership persists after leaving a resource cell (False: points only while holding)
GRASS, MOUNT, COVER, RES = 0, 1, 2, 3
MOVES = [(0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)]
BLUE_START = [(6, 1), (5, 2)]
RED_START = [(1, 6), (2, 5)]
TYPES5 = ["rusher", "guard", "expander", "stealer", "ambusher"]
EXTRA = ["capturer", "turtle", "flee"]
ACT_ENC = torch.cat([torch.zeros(1, 4), torch.eye(4)])  # stay = zeros


def enc_pair(a):
    """(B,2) long actions -> (B,8) float encoding."""
    return torch.cat([ACT_ENC[a[:, 0]], ACT_ENC[a[:, 1]]], dim=1)


def onehot_terr(terr):
    """(B,64) long -> (B,256) float."""
    return torch.nn.functional.one_hot(terr.long(), 4).flatten(1).float()


def nbr_table(terr):
    NB = -np.ones((NC, 5), dtype=np.int64)
    for c in range(NC):
        r, cc = divmod(c, G)
        NB[c, 0] = c
        for a in range(1, 5):
            nr, nc = r + MOVES[a][0], cc + MOVES[a][1]
            if 0 <= nr < G and 0 <= nc < G and terr[nr * G + nc] != MOUNT:
                NB[c, a] = nr * G + nc
    return NB


def dist_matrix(NB):
    D = np.full((NC, NC), 99.0, dtype=np.float32)
    for s in range(NC):
        D[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for a in range(1, 5):
                v = NB[u, a]
                if v >= 0 and D[s, v] == 99.0:
                    D[s, v] = D[s, u] + 1
                    q.append(v)
    return D


def make_terrain(rng):
    starts = [r * G + c for r, c in BLUE_START + RED_START]
    while True:
        half = rng.choice(4, size=32, p=[0.55, 0.15, 0.15, 0.15])
        t = np.zeros(NC, dtype=np.int64)
        t[:32] = half
        t[63 - np.arange(32)] = half
        for s in starts:
            t[s] = GRASS
        while (t == RES).sum() < 4:
            i = int(rng.integers(8, 28))
            if i not in starts and (63 - i) not in starts:
                t[i] = t[63 - i] = RES
        D = dist_matrix(nbr_table(t))
        sb, sr = BLUE_START[0][0] * G + BLUE_START[0][1], RED_START[0][0] * G + RED_START[0][1]
        if D[sb, sr] < 99 and all(D[sb, c] < 99 for c in np.where(t == RES)[0]):
            return t


class Arena:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, terr=None):
        self.terr = make_terrain(self.rng) if terr is None else np.asarray(terr)
        NB = nbr_table(self.terr)
        D = dist_matrix(NB)
        self.ctx = dict(NBn=NB, NB=torch.as_tensor(NB), D=torch.as_tensor(D),
                        res_mask=torch.as_tensor(self.terr == RES), cover_mask=torch.as_tensor(self.terr == COVER))
        self.res_cells = np.where(self.terr == RES)[0]
        self.pos = np.array(BLUE_START + RED_START)
        self.hp = np.full(4, MAX_HP, dtype=np.int64)
        self.own = np.zeros(NC, dtype=np.float32)
        self.score = np.zeros(2, dtype=np.int64)
        self.t = 0
        return self.dyn()

    def clone(self, terr=None):
        e = Arena.__new__(Arena)
        e.rng = self.rng
        e.terr = self.terr if terr is None else terr  # caller guarantees same passability
        e.ctx, e.res_cells = self.ctx, self.res_cells
        e.pos, e.hp, e.own, e.score, e.t = self.pos.copy(), self.hp.copy(), self.own.copy(), self.score.copy(), self.t
        return e

    def dyn(self):
        s = np.zeros(12 + NC, dtype=np.float32)
        for i in range(4):
            s[3 * i:3 * i + 3] = [self.pos[i, 0] / 7, self.pos[i, 1] / 7, self.hp[i] / MAX_HP]
        s[12:] = self.own
        return s

    def step(self, ego, opp):
        acts = list(ego) + list(opp)
        moved = np.zeros(4, dtype=bool)
        for i in range(4):
            if self.hp[i] <= 0 or acts[i] == 0:
                continue
            nb = self.ctx["NBn"][self.pos[i, 0] * G + self.pos[i, 1], acts[i]]
            if nb < 0:
                continue
            nr, nc = divmod(int(nb), G)
            if any(self.hp[j] > 0 and j != i and self.pos[j, 0] == nr and self.pos[j, 1] == nc for j in range(4)):
                continue
            self.pos[i] = (nr, nc)
            moved[i] = True
        dmg = np.zeros(4, dtype=np.int64)
        alive0 = self.hp > 0
        for i in range(4):
            if not alive0[i]:
                continue
            enemies = (2, 3) if i < 2 else (0, 1)
            adj = [j for j in enemies if alive0[j] and abs(self.pos[i] - self.pos[j]).sum() == 1]
            if adj:
                j = min(adj, key=lambda k: self.hp[k])
                cj = self.pos[j, 0] * G + self.pos[j, 1]
                base = MOVER_DMG if moved[i] else DMG
                dmg[j] += base // 2 if self.terr[cj] == COVER else base
        self.hp = np.maximum(self.hp - dmg, 0)
        if not PERSIST:
            self.own[:] = 0
        for c in self.res_cells:
            r, cc = divmod(int(c), G)
            blue = any(self.hp[i] > 0 and self.pos[i, 0] == r and self.pos[i, 1] == cc for i in (0, 1))
            red = any(self.hp[i] > 0 and self.pos[i, 0] == r and self.pos[i, 1] == cc for i in (2, 3))
            if blue and not red:
                self.own[c] = 1
            elif red and not blue:
                self.own[c] = -1
        self.score += [int((self.own == 1).sum()), int((self.own == -1).sum())]
        self.t += 1
        done = self.t >= T_MAX or self.hp[:2].sum() == 0 or self.hp[2:].sum() == 0
        return self.dyn(), float(self.score[0] - self.score[1]), done

    def winner(self):
        if ELIM_WINS:
            if self.hp[2:].sum() == 0 and self.hp[:2].sum() > 0:
                return 1
            if self.hp[:2].sum() == 0 and self.hp[2:].sum() > 0:
                return -1
        v = (self.score[0] - self.score[1]) + HP_W * (self.hp[:2].sum() - self.hp[2:].sum())
        if v != 0:
            return int(np.sign(v))
        return int(np.sign(self.hp[:2].sum() - self.hp[2:].sum()))


# ---------------- batched opponent-type policies ----------------
def decode(dyn):
    r = (dyn[:, 0:12:3] * 7).round().long().clamp(0, 7)
    c = (dyn[:, 1:12:3] * 7).round().long().clamp(0, 7)
    return r * G + c, dyn[:, 2:12:3] > 0.05, dyn[:, 12:12 + NC]


def type_action(tp, dyn, ctx, side="red"):
    """dyn (B,76) -> (B,2) long actions (0 stay,1 N,2 S,3 E,4 W) for the two units of `side` following behaviour `tp`."""
    B = dyn.shape[0]
    acts = torch.zeros(B, 2, dtype=torch.long)
    if tp == "turtle":
        return acts
    cell, alive, own = decode(dyn)
    me, en = ([2, 3], [0, 1]) if side == "red" else ([0, 1], [2, 3])
    NB, D = ctx["NB"], ctx["D"]
    ecell, ealive = cell[:, en], alive[:, en]
    mine = -1.0 if side == "red" else 1.0
    t0 = None
    for u in range(2):
        p = cell[:, me[u]]
        de = torch.where(ealive, D[p[:, None], ecell], torch.full((B, 2), 1e3))
        man = torch.where(ealive, (p[:, None] // G - ecell // G).abs() + (p[:, None] % G - ecell % G).abs(),
                          torch.full((B, 2), 1000, dtype=torch.long))
        target = ecell.gather(1, de.argmin(1)[:, None])[:, 0]
        gate = ealive.any(1)
        if tp == "rusher":  # focus fire: both units hunt the enemy nearest to unit 0
            if u == 0:
                t0 = target
            else:
                target = t0
            man = torch.where(ealive, (p[:, None] // G - ecell // G).abs() + (p[:, None] % G - ecell % G).abs(),
                              torch.full((B, 2), 1000, dtype=torch.long))
        if tp == "capturer":
            cand = ctx["res_mask"][None, :] & (own * mine < 0.5)
            dist = torch.where(cand, D[p], torch.full((B, NC), 1e3))
            target = dist.argmin(1)
            gate = dist.min(1).values < 1e2
        elif tp == "expander":  # unit 0 takes the nearest resource, unit 1 a resource far (>=3 steps) from unit 0's
            resd = torch.where(ctx["res_mask"][None, :], D[p], torch.full((B, NC), 1e3))
            if u == 1 and t0 is not None:
                resd = torch.where(D[t0] >= 3, resd, torch.full((B, NC), 1e3))
            target = resd.argmin(1)
            gate = resd.min(1).values < 1e2
            if u == 0:
                t0 = target
        elif tp in ("guard", "stealer"):
            resd = torch.where(ctx["res_mask"][None, :], D[p], torch.full((B, NC), 1e3))
            if tp == "guard":  # hold the resource point nearest to my own unit
                target = resd.argmin(1)
            else:  # go for the resource point nearest to the closest enemy (steal it)
                ref = target  # nearest enemy cell
                rd = torch.where(ctx["res_mask"][None, :], D[ref], torch.full((B, NC), 1e3))
                target = rd.argmin(1)
            gate = (resd.min(1).values < 1e2)
        elif tp == "ambusher":  # dig in on the nearest cover cell (<5 steps) and hold; unit 1 takes a different cell
            cov = ctx["cover_mask"][None, :] & (D[p] < 5)
            if u == 1 and t0 is not None:
                cov = cov & (torch.arange(NC)[None, :] != t0[:, None])
            dist = torch.where(cov, D[p], torch.full((B, NC), 1e3))
            target = dist.argmin(1)
            gate = dist.min(1).values < 1e2
            if u == 0:
                t0 = target
        nb = NB[p]  # (B,5)
        cur = D[p, target]
        if tp == "flee":
            nd = torch.where(nb >= 0, D[nb.clamp(min=0), target[:, None]], torch.full((B, 5), -1e3))
            best = nd[:, 1:].argmax(1) + 1
            go = nd.gather(1, best[:, None])[:, 0] > cur
        else:
            nd = torch.where(nb >= 0, D[nb.clamp(min=0), target[:, None]], torch.full((B, 5), 1e3))
            best = nd[:, 1:].argmin(1) + 1
            go = nd.gather(1, best[:, None])[:, 0] < cur
            go = go & (man.min(1).values > 1)  # adjacent enemy: hold and fight
        a = torch.where(go & gate & alive[:, me[u]], best, torch.zeros_like(best))
        acts[:, u] = a
    return acts


def type_policy(tp, env, rng, side="red"):
    if tp == "random":
        idx = (2, 3) if side == "red" else (0, 1)
        return [int(rng.integers(5)) if env.hp[i] > 0 else 0 for i in idx]
    a = type_action(tp, torch.as_tensor(env.dyn())[None], env.ctx, side)[0]
    return [int(a[0]), int(a[1])]


ALL_TYPES = TYPES5 + ["random"]


def collect2(n_eps_per_type, seed, types=ALL_TYPES, ego_mix=("random", "rusher", "guard", "expander", "stealer", "ambusher")):
    """Random terrain per episode; ego behaviour mixed so that captures/fights are covered."""
    rng = np.random.default_rng(seed)
    env = Arena(seed)
    keys = ["s", "terr", "ego", "opp", "s2", "ref", "tp", "ep"]
    out = {k: [] for k in keys}
    ep_id = 0
    for ti, tp in enumerate(types):
        for _ in range(n_eps_per_type):
            ep_id += 1
            ego_tp = ego_mix[int(rng.integers(len(ego_mix)))]
            s = env.reset()
            done = False
            while not done:
                ego = type_policy(ego_tp, env, rng, "blue")
                opp = type_policy(tp, env, rng, "red")
                ref = type_action  # alternatives: what each of the 5 behaviours would do in this state
                refs = torch.stack([type_action(k, torch.as_tensor(s)[None], env.ctx, "red")[0] for k in TYPES5])
                s2, _, done = env.step(ego, opp)
                out["s"].append(s); out["terr"].append(env.terr.copy())
                out["ego"].append(enc_pair(torch.tensor([ego]))[0].numpy())
                out["opp"].append(enc_pair(torch.tensor([opp]))[0].numpy())
                out["ref"].append(enc_pair(refs).numpy())
                out["s2"].append(s2); out["tp"].append(ti); out["ep"].append(ep_id)
                s = s2
    d = {k: np.asarray(v) for k, v in out.items()}
    for k in ("s", "ego", "opp", "s2", "ref"):
        d[k] = d[k].astype(np.float32)
    return d
