"""8x8 turn-based 2v2 tactical grid (Layer 1: blank grid, no terrain).

Units 0,1 = blue (ego), 2,3 = red (opponent). Actions per unit:
0 stay, 1 north(r-1), 2 south(r+1), 3 east(c+1), 4 west(c-1).
Action encoding for models: 4-d one-hot of the 4 moves per unit, so "stay" == all zeros.
"""
import numpy as np

G = 8
MAX_HP = 10
DMG = 2
T_MAX = 30
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, 1], [0, -1]])


def enc_unit(a):
    v = np.zeros(4, dtype=np.float32)
    if a > 0:
        v[a - 1] = 1
    return v


def enc_joint(a0, a1):
    """Joint action of one side (2 units) -> 8-d vector."""
    return np.concatenate([enc_unit(a0), enc_unit(a1)])


class TacticalGrid:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.pos = np.array([[6, 1], [5, 2], [1, 6], [2, 5]])
        self.hp = np.full(4, MAX_HP, dtype=int)
        self.t = 0
        return self.state()

    def state(self):
        s = np.zeros(12, dtype=np.float32)
        for i in range(4):
            s[3 * i:3 * i + 3] = [self.pos[i, 0] / (G - 1), self.pos[i, 1] / (G - 1), self.hp[i] / MAX_HP]
        return s

    def alive(self, i):
        return self.hp[i] > 0

    def step(self, ego, opp):
        """ego, opp: length-2 action lists. Returns (state, reward, done)."""
        acts = list(ego) + list(opp)
        moved = np.zeros(4, dtype=bool)
        for i in range(4):
            if not self.alive(i) or acts[i] == 0:
                continue
            nr, nc = self.pos[i] + MOVES[acts[i]]
            if not (0 <= nr < G and 0 <= nc < G):
                continue
            if any(self.alive(j) and j != i and nr == self.pos[j, 0] and nc == self.pos[j, 1] for j in range(4)):
                continue
            self.pos[i] = [nr, nc]
            moved[i] = True
        # simultaneous attacks: only units that did NOT move this turn can attack (first strike goes to the one who holds position)
        dmg = np.zeros(4, dtype=int)
        alive0 = self.hp > 0
        for i in range(4):
            if not alive0[i] or moved[i]:
                continue
            enemies = [2, 3] if i < 2 else [0, 1]
            adj = [j for j in enemies if alive0[j] and abs(self.pos[i] - self.pos[j]).sum() == 1]
            if adj:
                dmg[min(adj, key=lambda j: self.hp[j])] += DMG
        self.hp = np.maximum(self.hp - dmg, 0)
        self.t += 1
        done = self.t >= T_MAX or self.hp[:2].sum() == 0 or self.hp[2:].sum() == 0
        reward = float(self.hp[:2].sum() - self.hp[2:].sum())
        return self.state(), reward, done

    def winner(self):
        b, r = self.hp[:2].sum(), self.hp[2:].sum()
        return 1 if b > r else (-1 if r > b else 0)


# ---------------- policies (act on a side's two units) ----------------
def _nearest_enemy(env, i):
    enemies = [2, 3] if i < 2 else [0, 1]
    live = [j for j in enemies if env.alive(j)]
    if not live:
        return None
    return min(live, key=lambda j: abs(env.pos[i] - env.pos[j]).sum())


def _toward(env, i, away=False):
    if not env.alive(i):
        return 0
    j = _nearest_enemy(env, i)
    if j is None:
        return 0
    d = env.pos[j] - env.pos[i]
    if not away and abs(d).sum() == 1:
        return 0  # adjacent: stay and attack
    if away:
        d = -d
    if abs(d[0]) >= abs(d[1]) and d[0] != 0:
        return 2 if d[0] > 0 else 1
    if d[1] != 0:
        return 3 if d[1] > 0 else 4
    return 0


def side_units(side):
    return (0, 1) if side == "blue" else (2, 3)


def aggressive_policy(env, rng, side="red"):
    return [_toward(env, i) for i in side_units(side)]


def defensive_policy(env, rng, side="red"):
    return [_toward(env, i, away=True) for i in side_units(side)]


def stay_policy(env, rng, side="red"):
    return [0, 0]


def random_policy(env, rng, side="red"):
    return [int(rng.integers(5)) if env.alive(i) else 0 for i in side_units(side)]


POLICIES = {"random": random_policy, "aggressive": aggressive_policy,
            "defensive": defensive_policy, "stay": stay_policy}


def collect(n_eps_per_policy, seed, policies=("random", "aggressive", "defensive", "stay")):
    """Ego plays randomly. Returns dict of arrays incl. aggressive/defensive reference encodings."""
    rng = np.random.default_rng(seed)
    env = TacticalGrid(seed)
    S, E, O, S2, OA, OD, PI, EP = [], [], [], [], [], [], [], []
    ep_id = 0
    for pi, name in enumerate(policies):
        for _ in range(n_eps_per_policy):
            ep_id += 1
            s = env.reset()
            done = False
            while not done:
                ego = random_policy(env, rng, "blue")
                opp = POLICIES[name](env, rng, "red")
                oa = aggressive_policy(env, rng, "red")
                od = defensive_policy(env, rng, "red")
                s2, _, done = env.step(ego, opp)
                S.append(s); E.append(enc_joint(*ego)); O.append(enc_joint(*opp))
                OA.append(enc_joint(*oa)); OD.append(enc_joint(*od)); S2.append(s2); PI.append(pi); EP.append(ep_id)
                s = s2
    f = lambda x: np.asarray(x, dtype=np.float32)
    return dict(s=f(S), ego=f(E), opp=f(O), s2=f(S2), opp_aggr=f(OA), opp_def=f(OD), pol=np.asarray(PI), ep=np.asarray(EP))


def ambusher_policy(env, rng, side="red"):
    """Hold position until an enemy is within Manhattan distance 3, then charge (held-out opponent type)."""
    out = []
    for i in side_units(side):
        j = _nearest_enemy(env, i)
        near = j is not None and abs(env.pos[i] - env.pos[j]).sum() <= 3
        out.append(_toward(env, i) if near else 0)
    return out


POLICIES["ambusher"] = ambusher_policy
