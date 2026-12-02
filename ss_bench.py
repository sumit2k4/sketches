"""One-server versus two-server (additive secret sharing over Z_2^64) overhead benchmark."""
import torch, time, json, numpy as np
torch.set_num_threads(4)
n, k, q = 20, 64, 16
res = []
for d in [105_960, 1_000_000, 10_000_000]:
    g = torch.Generator().manual_seed(0)
    upd = (torch.randn(n, d, generator=g) * 0.01)
    X = torch.round(upd * (1 << q)).to(torch.int64)            # fixed-point encoding
    coef = torch.randint(0, 1 << 12, (n,), generator=g, dtype=torch.int64)  # public integer coefficients
    def sketch(M):                                            # exact ring arithmetic, chunked
        out = torch.zeros(M.shape[0], k, dtype=torch.int64)
        gs = torch.Generator().manual_seed(1)
        ch = 250_000
        for s in range(0, d, ch):
            R = (torch.randint(0, 2, (k, min(ch, d - s)), generator=gs, dtype=torch.int64) * 2 - 1)
            out += M[:, s:s + ch] @ R.T
        return out
    def timeit(f, rep=3):
        ts = []
        for _ in range(rep):
            t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
        return float(np.median(ts)), r
    # single server: plaintext sketch + linear aggregate
    t_sk1, S = timeit(lambda: sketch(X))
    t_ag1, A = timeit(lambda: (coef[:, None] * X).sum(0))
    # two servers
    def share():
        r = torch.randint(-(1 << 63), (1 << 63) - 1, (d,), dtype=torch.int64)
        return r, X[0] - r
    t_share, _ = timeit(share)                               # per hospital
    Ra = torch.randint(-(1 << 63), (1 << 63) - 1, (n, d), dtype=torch.int64)
    Xa, Xb = Ra, X - Ra
    t_skA, Sa = timeit(lambda: sketch(Xa)); t_skB, Sb = timeit(lambda: sketch(Xb))
    t_agA, Aa = timeit(lambda: (coef[:, None] * Xa).sum(0)); t_agB, Ab = timeit(lambda: (coef[:, None] * Xb).sum(0))
    assert torch.equal(Sa + Sb, S) and torch.equal(Aa + Ab, A)   # exact reconstruction in the ring
    res.append(dict(d=d, n=n, k=k,
                    one_server_s=t_sk1 + t_ag1, two_server_wall_s=max(t_skA, t_skB) + max(t_agA, t_agB),
                    two_server_cpu_s=t_skA + t_skB + t_agA + t_agB, hospital_share_s=t_share,
                    upload_one_mb=d * 8 / 1e6, upload_two_mb=2 * d * 8 / 1e6,
                    inter_server_kb=2 * n * k * 8 / 1e3, open_aggregate_mb=2 * d * 8 / 1e6))
    print(res[-1], flush=True)
    del X, Xa, Xb, Ra, upd
import os; os.makedirs('results', exist_ok=True)
json.dump(res, open('results/ss_bench.json', 'w'), indent=1)
