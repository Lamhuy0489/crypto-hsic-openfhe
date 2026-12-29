"""No-BatchNorm SiLU MLP, per-sample vectorized DP-SGD with R_bound, and exact RDP/Balle accounting."""

import math
import numpy as np
import torch
import torch.nn as nn
from scipy.special import gammaln
from sklearn.metrics import roc_auc_score


def compute_rdp_and_balle(
    n_train: int, batch_size: int, sigma: float, steps: int, delta: float = 1e-5
) -> tuple[float, float]:
    """Exact Poisson-subsampled Gaussian RDP (Mironov 2019) and tight conversion (Balle et al. 2020)."""
    if sigma <= 0 or steps <= 0:
        return float("inf"), float("inf")
    q = batch_size / float(n_train)
    orders = list(range(2, 65)) + [80, 100, 128, 256]
    best_m, best_b = float("inf"), float("inf")
    for alpha in orders:
        terms = [
            gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
            + (k * math.log(q) if k > 0 else 0.0)
            + ((alpha - k) * math.log(1.0 - q) if alpha > k else 0.0)
            + (k * (k - 1)) / (2.0 * sigma * sigma)
            for k in range(alpha + 1)
        ]
        m_t = max(terms)
        rdp = steps * ((m_t + math.log(sum(math.exp(t - m_t) for t in terms))) / (alpha - 1.0))
        best_m = min(best_m, rdp + math.log(1.0 / delta) / (alpha - 1.0))
        best_b = min(
            best_b,
            rdp + math.log((alpha - 1.0) / alpha) - (math.log(delta) + math.log(alpha)) / (alpha - 1.0),
        )
    return float(best_m), float(best_b)


def calibrate_sigma_for_eps(
    n_train: int, batch_size: int, steps: int, target_eps_renyi: float, delta: float = 1e-5
) -> float:
    """Binary search for minimum noise multiplier sigma achieving <= target_eps_renyi."""
    lo, hi = 0.35, 40.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        em, _ = compute_rdp_and_balle(n_train, batch_size, mid, steps, delta)
        if em > target_eps_renyi:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def forward_mlp(layers: list[dict], X: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """NumPy forward pass returning pre-activations per layer and final sigmoid probabilities."""
    h = np.atleast_2d(X).astype(np.float64)
    pres = []
    for li in range(len(layers) - 1):
        pre = h @ layers[li]["W"].T + layers[li]["b"]
        pres.append(pre)
        h = pre / (1.0 + np.exp(-np.clip(pre, -50.0, 50.0)))
    lg = np.atleast_1d((h @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1))
    pres.append(lg)
    p = 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))
    return pres, p


def train_dpsgd_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    hidden_dims: list[int] = (32, 16),
    noise_mult: float = 1.3,
    clip_norm: float = 1.0,
    use_rbound: bool = True,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3.5e-3,
    pos_weight: float = 1.0,
    seed: int = 42,
) -> dict:
    """Train a No-BatchNorm SiLU MLP with per-sample vectorized DP-SGD and R_bound."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    n_train, in_dim = Xt.shape
    dims = [in_dim] + list(hidden_dims) + [1]

    class NoBNMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

        def forward(self, x):
            h = x
            for lin in self.linears[:-1]:
                h = torch.nn.functional.silu(lin(h))
            return self.linears[-1](h).squeeze(-1)

    model = NoBNMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr if noise_mult > 0 else 2.5e-3)
    pnames = [n for n, _ in model.named_parameters()]
    n_layers = len(dims) - 1
    pw = torch.tensor(float(pos_weight), dtype=torch.float32)

    def loss_one(params, xi, yi):
        h = xi
        pen = torch.tensor(0.0)
        for li in range(n_layers - 1):
            pre = torch.mv(params[f"linears.{li}.weight"], h) + params[f"linears.{li}.bias"]
            if use_rbound:
                pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
            h = torch.nn.functional.silu(pre)
        lg = (torch.mv(params[f"linears.{n_layers-1}.weight"], h) + params[f"linears.{n_layers-1}.bias"]).squeeze(0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, yi, pos_weight=pw)
        if use_rbound:
            pen = pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
        return bce + pen

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0)) if noise_mult > 0 else None
    rng = np.random.default_rng(seed)
    steps = 0
    q = min(1.0, batch_size / float(n_train))
    n_iter = max(1, n_train // batch_size)
    best_auc, best_st = -1.0, None
    Xv = torch.from_numpy(X_va.astype(np.float32)) if X_va is not None else None

    for _ in range(epochs):
        if noise_mult > 0:
            for _ in range(n_iter):
                idx = np.where(rng.random(n_train) < q)[0]
                if len(idx) == 0:
                    continue
                grads = gfn(dict(model.named_parameters()), Xt[idx], yt[idx])
                B_eff = len(idx)
                sq = torch.zeros(B_eff)
                for n in pnames:
                    sq += grads[n].reshape(B_eff, -1).pow(2).sum(dim=1)
                cf = torch.clamp(clip_norm / torch.sqrt(sq + 1e-12), max=1.0)
                opt.zero_grad()
                for n, p in model.named_parameters():
                    g = grads[n]
                    cs = (g * cf.view([B_eff] + [1] * (g.ndim - 1))).sum(dim=0)
                    p.grad = (cs + torch.normal(0.0, noise_mult * clip_norm, size=cs.shape)) / float(batch_size)
                opt.step()
                steps += 1
        else:
            perm = rng.permutation(n_train)
            for s in range(0, n_train, batch_size):
                idx = perm[s : s + batch_size]
                h = Xt[idx]
                pen = 0.0
                for lin in model.linears[:-1]:
                    pre = lin(h)
                    if use_rbound:
                        pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
                    h = torch.nn.functional.silu(pre)
                lg = model.linears[-1](h).squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, yt[idx], pos_weight=pw)
                if use_rbound:
                    loss = loss + pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        if Xv is not None and y_va is not None:
            with torch.no_grad():
                va_auc = roc_auc_score(y_va, torch.sigmoid(model(Xv)).numpy())
            if va_auc > best_auc:
                best_auc = va_auc
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        model.load_state_dict(best_st)
    eps_r, eps_b = compute_rdp_and_balle(n_train, batch_size, noise_mult, steps, 1e-5)
    layers = [
        {"W": lin.weight.detach().numpy().astype(np.float64), "b": lin.bias.detach().numpy().astype(np.float64)}
        for lin in model.linears
    ]
    return {"layers": layers, "steps": steps, "eps_renyi": eps_r, "eps_balle": eps_b}
