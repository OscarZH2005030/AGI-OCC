"""World models + OAS loss (PyTorch). Layer 1."""
import torch
import torch.nn as nn
import torch.nn.functional as F

MARGIN = 0.3
LAMBDA = 2.0


class WM(nn.Module):
    """mode: 'dec' (no opp input) | 'cen' (joint action) | 'occ' (OAS vs zero ref) | 'occ_multi' (OAS vs K refs)."""

    def __init__(self, mode, state_dim=12, act_dim=8, hidden=128, latent=64):
        super().__init__()
        self.mode = mode
        in_dim = state_dim + act_dim + (0 if mode == "dec" else act_dim)
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent), nn.ReLU())
        self.head = nn.Linear(latent, state_dim)

    def inp(self, s, ego, opp):
        return torch.cat([s, ego] if self.mode == "dec" else [s, ego, opp], dim=-1)

    def latent(self, s, ego, opp):
        return self.body(self.inp(s, ego, opp))

    def forward(self, s, ego, opp):
        return self.head(self.latent(s, ego, opp))


def oas(h_real, h_ref, mask, margin=MARGIN):
    cos = F.cosine_similarity(h_real, h_ref, dim=-1)
    pen = F.relu(cos - (1 - margin)) * mask
    return pen.sum() / mask.sum().clamp(min=1)


def _rand_opp(n, g):
    """Random joint opponent action: per unit uniform over 5 actions (stay=zeros)."""
    a = torch.randint(0, 5, (n, 2), generator=g)
    out = torch.zeros(n, 8)
    for u in range(2):
        for k in range(1, 5):
            out[a[:, u] == k, 4 * u + k - 1] = 1
    return out


def train(mode, data, epochs=60, bs=256, lr=5e-4, lam=LAMBDA, seed=0, log=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = WM(mode)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    T = {k: torch.as_tensor(v) for k, v in data.items()}
    n = len(T["s"])
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tot_mse = tot_oas = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            s, ego, opp, y = T["s"][idx], T["ego"][idx], T["opp"][idx], T["s2"][idx]
            h = m.latent(s, ego, opp)
            loss = F.mse_loss(m.head(h), y)
            tot_mse += loss.item() * len(idx)
            if mode.startswith("occ"):
                if mode == "occ":
                    refs = [torch.zeros_like(opp)]
                else:  # refs: zero, random, and aggressive-or-defensive (chosen per sample)
                    pick = torch.rand(len(idx), 1, generator=g) < 0.5
                    ad = torch.where(pick, T["opp_aggr"][idx], T["opp_def"][idx])
                    refs = [torch.zeros_like(opp), _rand_opp(len(idx), g), ad]
                pen = 0.0
                for r in refs:
                    mask = ((r - opp).abs().sum(-1) > 0).float()
                    pen = pen + oas(h, m.latent(s, ego, r), mask)
                pen = pen / len(refs)
                loss = loss + lam * pen
                tot_oas += pen.item() * len(idx)
            opt.zero_grad(); loss.backward(); opt.step()
        if log and (ep + 1) % 20 == 0:
            log(f"  [{mode} seed{seed}] ep{ep + 1} mse={tot_mse / n:.5f} oas={tot_oas / n:.4f}")
    return m.eval()


@torch.no_grad()
def gaps(m, data):
    """Latent gaps (1-cos) on held-out transitions.
    zero: real opp vs stay; az: aggressive vs stay; ad: aggressive vs defensive."""
    T = {k: torch.as_tensor(v) for k, v in data.items()}
    s, ego = T["s"], T["ego"]
    z = torch.zeros_like(T["opp"])

    def gap(a, b):
        mask = (a - b).abs().sum(-1) > 0
        if mask.sum() == 0:
            return float("nan"), float("nan")
        ha, hb = m.latent(s, ego, a), m.latent(s, ego, b)
        c = F.cosine_similarity(ha, hb, dim=-1)
        mu = torch.cat([ha, hb]).mean(0, keepdim=True)  # remove the shared (state-dependent) mean component
        cc = F.cosine_similarity(ha - mu, hb - mu, dim=-1)
        return float((1 - c)[mask].mean()), float((1 - cc)[mask].mean())

    gz, gzc = gap(T["opp"], z)
    gad, gadc = gap(T["opp_aggr"], T["opp_def"])
    return dict(gap_zero=gz, gap_zero_c=gzc, gap_az=gap(T["opp_aggr"], z)[0], gap_ad=gad, gap_ad_c=gadc,
                test_mse=float(F.mse_loss(m(s, ego, T["opp"]), T["s2"])))
