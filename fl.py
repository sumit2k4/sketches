"""Federated learning testbed: HARP rule, baselines and attacks.

All numbers reported in the paper are produced by this file through run_grid.py.
"""
import math, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap, grad

DATA = os.environ.get("FL_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- data
def load_heart(seed):
    """Fed-Heart-Disease: four natural centres (Cleveland, Hungary, Switzerland, VA)."""
    rng = np.random.RandomState(seed)
    cents = []
    for c in ["cleveland", "hungarian", "switzerland", "va"]:
        rows = []
        for line in open(os.path.join(DATA, f"processed.{c}.data")):
            p = line.strip().split(",")
            if len(p) == 14:
                rows.append([np.nan if v == "?" else float(v) for v in p])
        cents.append(np.array(rows))
    allx = np.concatenate([a[:, :13] for a in cents])
    mu = np.nanmean(allx, 0)
    sd = np.nanstd(allx, 0) + 1e-8
    tr, te = [], []
    for a in cents:
        x = a[:, :13].copy()
        idx = np.where(np.isnan(x))
        x[idx] = np.take(mu, idx[1])
        x = (x - mu) / sd
        y = (a[:, 13] > 0).astype(np.int64)
        perm = rng.permutation(len(x))
        nt = int(round(0.66 * len(x)))
        tr.append((x[perm[:nt]].astype(np.float32), y[perm[:nt]]))
        te.append((x[perm[nt:]].astype(np.float32), y[perm[nt:]]))
    gx = np.concatenate([t[0] for t in te]); gy = np.concatenate([t[1] for t in te])
    # root set for FLTrust: 40 samples drawn from the pooled training data
    px = np.concatenate([t[0] for t in tr]); py = np.concatenate([t[1] for t in tr])
    r = rng.permutation(len(px))[:40]
    return dict(train=tr, local_test=te, test=(gx, gy), root=(px[r], py[r]), ncls=2, kind="tab")


def load_medmnist(name, n_clients, alpha, seed):
    rng = np.random.RandomState(seed)
    z = np.load(os.path.join(DATA, f"{name}.npz"))
    def prep(x):
        return (x.astype(np.float32) / 255.0 - 0.5).transpose(0, 3, 1, 2) / 0.5
    xtr, ytr = prep(z["train_images"]), z["train_labels"].reshape(-1).astype(np.int64)
    xva, yva = prep(z["val_images"]), z["val_labels"].reshape(-1).astype(np.int64)
    xte, yte = prep(z["test_images"]), z["test_labels"].reshape(-1).astype(np.int64)
    ncls = int(ytr.max()) + 1
    if len(xtr) > 30000:  # PathMNIST: fixed random subset keeps the grid tractable
        s = rng.permutation(len(xtr))[:30000]
        xtr, ytr = xtr[s], ytr[s]
    # Dirichlet label partition
    while True:
        parts = [[] for _ in range(n_clients)]
        for c in range(ncls):
            idx = rng.permutation(np.where(ytr == c)[0])
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for i, ch in enumerate(np.split(idx, cuts)):
                parts[i] += ch.tolist()
        if min(len(p) for p in parts) >= 40:
            break
    tr, te = [], []
    for p in parts:
        p = rng.permutation(p)
        nt = int(0.8 * len(p))
        tr.append((xtr[p[:nt]], ytr[p[:nt]]))
        te.append((xtr[p[nt:]], ytr[p[nt:]]))
    r = rng.permutation(len(xva))[:100]
    return dict(train=tr, local_test=te, test=(xte, yte), root=(xva[r], yva[r]), ncls=ncls, kind="img")


def load_ecg(n_clients, seed):
    """MIT-BIH Arrhythmia heartbeats (see prep_ecg.py). Each client is a gateway serving two or three
    patients, so the partition is the natural patient-wise one and no synthetic label skew is applied."""
    rng = np.random.RandomState(seed)
    z = np.load(os.path.join(DATA, "mitbih_beats.npz"))
    x, y, rec = z["x"][:, None, :], z["y"], z["rec"]
    recs = rng.permutation(np.unique(rec))
    owner = {int(r): i % n_clients for i, r in enumerate(recs)}
    tr_idx = [[] for _ in range(n_clients)]; lt_idx = [[] for _ in range(n_clients)]; te, va = [], []
    for r in recs:
        idx = rng.permutation(np.where(rec == r)[0])
        n_te, n_va = int(0.15 * len(idx)), int(0.05 * len(idx))
        te += idx[:n_te].tolist(); va += idx[n_te:n_te + n_va].tolist()
        rest = idx[n_te + n_va:]
        nt = int(0.8 * len(rest))
        tr_idx[owner[int(r)]] += rest[:nt].tolist(); lt_idx[owner[int(r)]] += rest[nt:].tolist()
    tr = [(x[i], y[i]) for i in tr_idx]; lt = [(x[i], y[i]) for i in lt_idx]
    va = np.array(va); r_ = rng.permutation(len(va))[:100]
    return dict(train=tr, local_test=lt, test=(x[te], y[te]), root=(x[va[r_]], y[va[r_]]), ncls=5, kind="ecg")


def load_ecg_dirichlet(n_clients, alpha, seed):
    """Same heartbeats, pooled and split with the Dirichlet label partition used for the image benchmarks."""
    rng = np.random.RandomState(seed)
    z = np.load(os.path.join(DATA, "mitbih_beats.npz"))
    x, y = z["x"][:, None, :], z["y"]
    perm = rng.permutation(len(x))
    n_te, n_va = int(0.15 * len(x)), int(0.05 * len(x))
    te, va, pool = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]
    ytr = y[pool]
    while True:
        parts = [[] for _ in range(n_clients)]
        for c in range(5):
            idx = rng.permutation(np.where(ytr == c)[0])
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for i, ch in enumerate(np.split(idx, cuts)):
                parts[i] += ch.tolist()
        if min(len(p) for p in parts) >= 40:
            break
    tr, lt = [], []
    for p in parts:
        p = pool[rng.permutation(p)]
        nt = int(0.8 * len(p))
        tr.append((x[p[:nt]], y[p[:nt]])); lt.append((x[p[nt:]], y[p[nt:]]))
    r_ = rng.permutation(len(va))[:100]
    return dict(train=tr, local_test=lt, test=(x[te], y[te]), root=(x[va[r_]], y[va[r_]]), ncls=5, kind="ecg")


# ----------------------------------------------------------------- models
class CNN1D(nn.Module):
    """One-dimensional counterpart of the image network for 200-sample heartbeat windows."""
    def __init__(self, ncls):
        super().__init__()
        self.c1 = nn.Conv1d(1, 16, 7, padding=3)
        self.c2 = nn.Conv1d(16, 32, 5, padding=2)
        self.f1 = nn.Linear(32 * 50, 64)
        self.f2 = nn.Linear(64, ncls)

    def forward(self, x):
        x = F.max_pool1d(F.relu(self.c1(x)), 2)
        x = F.max_pool1d(F.relu(self.c2(x)), 2)
        return self.f2(F.relu(self.f1(x.flatten(1))))


class CNN(nn.Module):
    def __init__(self, ncls):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.f1 = nn.Linear(32 * 7 * 7, 64)
        self.f2 = nn.Linear(64, ncls)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.f2(F.relu(self.f1(x.flatten(1))))


class LogReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(13, 2)

    def forward(self, x):
        return self.l(x)


def flat(pd):
    return torch.cat([v.reshape(v.shape[0], -1) for v in pd.values()], 1)


def unflat(vec, ref):
    out, i = {}, 0
    for k, v in ref.items():
        n = v.numel()
        out[k] = vec[i:i + n].view_as(v)
        i += n
    return out


# ----------------------------------------------------------------- attacks
def z_alie(n, m):
    s = math.floor(n / 2 + 1) - m
    p = (n - m - s) / (n - m)
    return float(torch.distributions.Normal(0, 1).icdf(torch.tensor(max(min(p, 0.999), 0.501))))


def craft(attack, H, n, m):
    """H: honest updates [n-m, d]. Returns the single malicious vector sent by all colluders."""
    mu, sd = H.mean(0), H.std(0)
    if attack == "alie":
        return mu - z_alie(n, m) * sd
    if attack == "ipm":
        return -3.0 * mu
    if attack in ("minmax", "minsum"):
        p = -sd
        D = torch.cdist(H, H)
        bound = D.max() if attack == "minmax" else (D ** 2).sum(1).max()
        lo, hi = 0.0, 50.0
        for _ in range(25):
            g = (lo + hi) / 2
            dist = (H - (mu + g * p)).norm(dim=1)
            val = dist.max() if attack == "minmax" else (dist ** 2).sum()
            if val <= bound:
                lo = g
            else:
                hi = g
        return mu + lo * p
    raise ValueError(attack)


# ----------------------------------------------------------------- aggregators
def agg_fedavg(U, **k):
    return U.mean(0)


def agg_median(U, **k):
    return U.median(0).values if U.shape[0] % 2 else 0.5 * (U.sort(0).values[U.shape[0] // 2 - 1] + U.sort(0).values[U.shape[0] // 2])


def agg_trimmed(U, f, **k):
    n = U.shape[0]
    b = min(f, (n - 1) // 2)
    if b == 0:
        return U.mean(0)
    return U.sort(0).values[b:n - b].mean(0)


def agg_geomed(U, **k):
    z = U.mean(0)
    for _ in range(30):
        w = 1.0 / (U - z).norm(dim=1).clamp_min(1e-8)
        z = (w[:, None] * U).sum(0) / w.sum()
    return z


def agg_cc(U, state, **k):
    v = state.get("cc_prev")
    if v is None:
        v = torch.zeros_like(U[0])
    tau = U.norm(dim=1).median()
    for _ in range(3):
        diff = U - v
        sc = (tau / diff.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)
        v = v + (sc[:, None] * diff).mean(0)
    state["cc_prev"] = v
    return v


def agg_fltrust(U, root, **k):
    cos = F.cosine_similarity(U, root[None], dim=1).clamp_min(0)
    sc = root.norm() / U.norm(dim=1).clamp_min(1e-12)
    if cos.sum() <= 0:
        return torch.zeros_like(root)
    return ((cos * sc)[:, None] * U).sum(0) / cos.sum()


def med1(x):
    """Lower median of a 1-D tensor (element of rank ceil(n/2))."""
    return x.sort().values[(len(x) - 1) // 2]


def agg_harp(U, state, cfg, gen, **k):
    """Heterogeneity-Aware Reputation-weighted Projection (HARP) aggregation.

    Every non-linear decision is taken on k-dimensional sketches; the final
    aggregate is a public-coefficient linear combination of the updates, so it
    can be evaluated directly on additive secret shares.
    """
    n, d = U.shape
    q = cfg.get("qbits", 16)
    if q:  # fixed-point quantisation of the updates
        U = torch.round(U * (1 << q)) / (1 << q)
    kdim = cfg.get("k", 64)
    if cfg.get("sketch", True):
        R = (torch.randint(0, 2, (kdim, d), generator=gen, device=U.device, dtype=torch.float32) * 2 - 1)
        S = U @ R.T / math.sqrt(kdim)
    else:
        S = U
    # (1) sketch-based scaling
    nu = S.norm(dim=1)
    if cfg.get("scale", True):
        tau = med1(nu)
        c = (tau / nu.clamp_min(1e-12)).clamp(max=1.0)
    else:
        c = torch.ones(n, device=U.device)
    Sh = c[:, None] * S
    # (2) robust centre (witness-based coordinate-wise median)
    if cfg.get("center", "median") == "median":
        srt = Sh.sort(0).values
        mctr = srt[(n - 1) // 2]
    else:
        mctr = Sh.mean(0)
    acc = torch.ones(n, dtype=torch.bool, device=U.device)
    # (3) sketch-norm test: boosted updates are outliers of the norm distribution
    if cfg.get("normtest", True):
        mn = med1(nu)
        madn = med1((nu - mn).abs()) * 1.4826
        acc &= nu <= mn + cfg.get("kappa_n", 4.0) * madn + 1e-12
    # (4) heterogeneity-adaptive deviation test
    dev = (Sh - mctr).norm(dim=1)
    if cfg.get("devtest", True):
        md = med1(dev)
        mad = med1((dev - md).abs()) * 1.4826
        acc &= dev <= md + cfg.get("kappa", 2.0) * mad + 1e-12
    # (5) collusion-coherence test: honest heterogeneity is diverse, collusion is coherent
    if cfg.get("cohtest", True) and n >= 5:
        D = torch.cdist(Sh, Sh)
        off = D[~torch.eye(n, dtype=torch.bool, device=U.device)]
        ref = med1(off)
        near = (D < cfg.get("eps", 0.25) * ref).sum(1) - 1
        acc &= near < 1
    # (6) longitudinal alignment reputation: hospitals are judged on long-run evidence
    rho = cfg.get("rho", 0.9)
    align = ((Sh @ mctr) / (mctr @ mctr).clamp_min(1e-12)).clamp(-2.0, 2.0)
    rep = state.get("rep")
    rep = align.clone() if rep is None else rho * rep + (1 - rho) * align
    state["rep"] = rep
    if cfg.get("reputation", True):
        mr = med1(rep)
        madr = med1((rep - mr).abs()) * 1.4826
        acc &= rep >= mr - cfg.get("kappa_r", 2.5) * madr - 1e-12
    if acc.sum() == 0:
        acc[:] = True
    w = acc.float()
    state.setdefault("acc_log", []).append(acc.cpu().numpy().copy())
    coef = w * c / w.sum()
    return (coef[:, None] * U).sum(0)


AGGS = dict(fedavg=agg_fedavg, median=agg_median, trimmed=agg_trimmed, geomed=agg_geomed, cc=agg_cc,
            fltrust=agg_fltrust, harp=agg_harp)


# ----------------------------------------------------------------- simulation
def run(dataset="bloodmnist", agg="harp", attack="none", byz_frac=0.2, seed=0, rounds=None,
        n_clients=20, alpha=0.5, local_steps=10, batch=32, lr=0.05, mom=0.9, cfg=None, verbose=False):
    cfg = cfg or {}
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed + 1000)
    if dataset == "heart":
        data = load_heart(seed); model = LogReg().to(DEV); n_clients = 4
        rounds = rounds or 60; lr = 0.1; batch = 16; local_steps = 5; mom = 0.0
    elif dataset in ("ecg", "ecg_dir"):
        data = load_ecg(n_clients, seed) if dataset == "ecg" else load_ecg_dirichlet(n_clients, alpha, seed)
        model = CNN1D(data["ncls"]).to(DEV)
        rounds = rounds or 100
    else:
        data = load_medmnist(dataset, n_clients, alpha, seed); model = CNN(data["ncls"]).to(DEV)
        rounds = rounds or 100
    n = n_clients
    m = int(round(byz_frac * n)) if attack != "none" else 0
    if dataset == "heart" and attack != "none":
        m = 1
    ncls = data["ncls"]
    byz = np.zeros(n, dtype=bool)
    if m:
        byz[np.random.RandomState(seed + 7).permutation(n)[:m]] = True
    byz_t = torch.tensor(byz, device=DEV)
    X = [torch.tensor(x, device=DEV) for x, _ in data["train"]]
    Y = [torch.tensor(y, device=DEV) for _, y in data["train"]]
    xt, yt = torch.tensor(data["test"][0], device=DEV), torch.tensor(data["test"][1], device=DEV)
    xr, yr = torch.tensor(data["root"][0], device=DEV), torch.tensor(data["root"][1], device=DEV)
    LT = [(torch.tensor(x, device=DEV), torch.tensor(y, device=DEV)) for x, y in data["local_test"]]
    params = {k: v.detach().clone() for k, v in model.named_parameters()}

    def loss_fn(p, x, y):
        return F.cross_entropy(functional_call(model, p, (x,)), y)

    vgrad = vmap(grad(loss_fn), in_dims=(0, 0, 0))

    def trigger(x):
        x = x.clone(); x[..., -4:, -4:] = 1.0
        return x

    def pack(Xs, Ys):
        lens = torch.tensor([len(x) for x in Xs], device=DEV)
        offs = torch.cumsum(lens, 0) - lens
        return torch.cat(Xs), torch.cat(Ys), lens, offs

    packs = {}

    def local(params, nb, Xs, Ys, poison, name="train"):
        if name not in packs:
            packs[name] = pack(Xs, Ys)
        XA, YA, lens, offs = packs[name]
        P = {k: v[None].repeat(nb, *[1] * v.dim()).clone() for k, v in params.items()}
        V = {k: torch.zeros_like(v) for k, v in P.items()}
        for _ in range(local_steps):
            idx = (torch.rand(nb, batch, device=DEV) * lens[:, None]).long()
            idx = torch.minimum(idx, lens[:, None] - 1) + offs[:, None]
            x, y = XA[idx], YA[idx]
            if poison is not None and poison.any():
                if attack == "labelflip":
                    y = torch.where(poison[:, None], ncls - 1 - y, y)
                elif attack == "backdoor":
                    h = batch // 2
                    pm = poison[:, None] & (torch.arange(batch, device=DEV)[None] < h)
                    x = torch.where(pm.view(nb, batch, 1, 1, 1), trigger(x), x)
                    y = torch.where(pm, torch.zeros_like(y), y)
            g = vgrad(P, x, y)
            V = {k: mom * V[k] + g[k] for k in P}
            P = {k: P[k] - lr * V[k] for k in P}
        return flat({k: P[k] - params[k][None] for k in P})

    def evaluate(p, x, y):
        with torch.no_grad():
            out = torch.cat([functional_call(model, p, (x[i:i + 4096],)) for i in range(0, len(x), 4096)])
        return out.argmax(1)

    state, hist = {}, []
    t0 = time.time()
    for r in range(rounds):
        U = local(params, n, X, Y, byz_t if attack in ("labelflip", "backdoor") else None)
        if m:
            if attack == "signflip":
                U[byz_t] = -U[byz_t]
            elif attack == "backdoor":
                U[byz_t] = U[byz_t] * cfg.get("boost", 3.0)
            elif attack in ("alie", "ipm", "minmax", "minsum"):
                mal = craft(attack, U[~byz_t], n, m)
                U[byz_t] = mal[None]
            elif attack == "adaptive":
                # coherence-aware colluders: ALIE-style shift plus independent noise matched to honest spread
                H = U[~byz_t]
                mal = craft("alie", H, n, m)
                U[byz_t] = mal[None] + torch.randn(m, U.shape[1], device=DEV) * H.std(0)[None]
        root = None
        if agg == "fltrust":
            root = local(params, 1, [xr], [yr], None, name="root")[0]
        delta = AGGS[agg](U, f=m, state=state, root=root, cfg=cfg, gen=gen)
        params = unflat(flat({k: v[None] for k, v in params.items()})[0] + delta, params)
        if r >= rounds - 5 or verbose:
            pred = evaluate(params, xt, yt)
            acc = (pred == yt).float().mean().item()
            f1 = []
            for c in range(ncls):
                tp = ((pred == c) & (yt == c)).sum().item(); fp = ((pred == c) & (yt != c)).sum().item()
                fn = ((pred != c) & (yt == c)).sum().item()
                f1.append(2 * tp / max(2 * tp + fp + fn, 1))
            rec = dict(round=r, acc=acc, f1=float(np.mean(f1)))
            if attack == "backdoor":
                mask = yt != 0
                rec["asr"] = (evaluate(params, trigger(xt[mask]), yt[mask]) == 0).float().mean().item()
            rec["local"] = [(evaluate(params, x, y) == y).float().mean().item() for x, y in LT]
            hist.append(rec)
            if verbose:
                print(r, round(acc, 4), round(rec["f1"], 4), rec.get("asr"))
    last = hist[-5:]
    loc = np.mean([h["local"] for h in last], 0)
    hon = loc[~byz]
    out = dict(dataset=dataset, agg=agg, attack=attack, byz_frac=byz_frac, seed=seed, m=m, n=n,
               acc=float(np.mean([h["acc"] for h in last])), f1=float(np.mean([h["f1"] for h in last])),
               worst=float(hon.min()), local_std=float(hon.std()), local_mean=float(hon.mean()),
               time=time.time() - t0, cfg=cfg)
    if attack == "backdoor":
        out["asr"] = float(np.mean([h["asr"] for h in last]))
    if agg == "harp":
        A = np.array(state["acc_log"])
        out["honest_reject"] = float(1 - A[:, ~byz].mean())
        out["byz_reject"] = float(1 - A[:, byz].mean()) if m else None
    if verbose:
        out["curve"] = [h["acc"] for h in hist]
    return out


if __name__ == "__main__":
    import sys
    kw = dict(a.split("=") for a in sys.argv[1:])
    for k in ("byz_frac", "alpha"):
        if k in kw: kw[k] = float(kw[k])
    for k in ("seed", "rounds"):
        if k in kw: kw[k] = int(kw[k])
    o = run(**kw)
    print(json.dumps({k: v for k, v in o.items() if k != "curve"}, indent=1))
