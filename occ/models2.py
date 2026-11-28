"""Layer 2 world models: dynamic state + static terrain context + joint actions. Residual next-state prediction.

mode: 'dec' (no opp input) | 'cen' (joint action) | 'cen_noterr' (joint action, terrain context dropped)
      | 'occ_multi' (joint action + multi-reference OAS: refs = zero, random, other opponent type's action)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env2 import onehot_terr

MARGIN, LAMBDA = 0.3, 2.0


class WM2(nn.Module):
    def __init__(self, mode, dyn=76, act=8, ctx=256, hidden=256, latent=64):
        super().__init__()
        self.mode = mode
        self.use_opp, self.use_ctx = mode != "dec", mode != "cen_noterr"
        in_dim = dyn + act + (act if self.use_opp else 0) + (ctx if self.use_ctx else 0)
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent), nn.ReLU())
        self.head = nn.Linear(latent, dyn)

    def latent(self, s, c, ego, opp):
        parts = [s, ego] + ([opp] if self.use_opp else []) + ([c] if self.use_ctx else [])
        return self.body(torch.cat(parts, dim=-1))

    def forward(self, s, c, ego, opp):
        return s + self.head(self.latent(s, c, ego, opp))


def to_tensors(d):
    T = {k: torch.as_tensor(d[k]) for k in ("s", "ego", "opp", "s2", "ref")}
    T["c"] = onehot_terr(torch.as_tensor(d["terr"]))
    return T


def _rand_opp(n, g):
    a = torch.randint(0, 5, (n, 2), generator=g)
    out = torch.zeros(n, 8)
    for u in range(2):
        for k in range(1, 5):
            out[a[:, u] == k, 4 * u + k - 1] = 1
    return out


def oas(h_real, h_ref, mask):
    cos = F.cosine_similarity(h_real, h_ref, dim=-1)
    return (F.relu(cos - (1 - MARGIN)) * mask).sum() / mask.sum().clamp(min=1)


def train2(mode, data, epochs=40, bs=256, lr=5e-4, lam=LAMBDA, seed=0, log=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = WM2(mode)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    T = to_tensors(data)
    n = len(T["s"])
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tm = to_ = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            s, c, ego, opp, y = T["s"][idx], T["c"][idx], T["ego"][idx], T["opp"][idx], T["s2"][idx]
            h = m.latent(s, c, ego, opp)
            loss = F.mse_loss(s + m.head(h), y)
            tm += loss.item() * len(idx)
            if mode == "occ_multi":
                j = torch.randint(0, 5, (len(idx),), generator=g)
                refs = [torch.zeros_like(opp), _rand_opp(len(idx), g), T["ref"][idx, j]]
                pen = 0.0
                for r in refs:
                    mask = ((r - opp).abs().sum(-1) > 0).float()
                    pen = pen + oas(h, m.latent(s, c, ego, r), mask)
                pen = pen / len(refs)
                loss = loss + lam * pen
                to_ += pen.item() * len(idx)
            opt.zero_grad(); loss.backward(); opt.step()
        if log and (ep + 1) % 20 == 0:
            log(f"  [{mode} seed{seed}] ep{ep + 1} mse={tm / n:.5f} oas={to_ / n:.4f}")
    return m.eval()


@torch.no_grad()
def gaps2(m, data):
    """Latent gap (raw and mean-centered) between the real opponent action and each other type's action."""
    T = to_tensors(data)
    raw, cen = [], []
    for j in range(5):
        a, b = T["opp"], T["ref"][:, j]
        mask = (a - b).abs().sum(-1) > 0
        if mask.sum() == 0:
            continue
        ha, hb = m.latent(T["s"], T["c"], T["ego"], a), m.latent(T["s"], T["c"], T["ego"], b)
        mu = torch.cat([ha, hb]).mean(0, keepdim=True)
        raw.append(float((1 - F.cosine_similarity(ha, hb, dim=-1))[mask].mean()))
        cen.append(float((1 - F.cosine_similarity(ha - mu, hb - mu, dim=-1))[mask].mean()))
    pred = m(T["s"], T["c"], T["ego"], T["opp"])
    return dict(gap_type=sum(raw) / len(raw), gap_type_c=sum(cen) / len(cen), test_mse=float(F.mse_loss(pred, T["s2"])))
