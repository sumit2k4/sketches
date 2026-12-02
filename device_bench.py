"""Device-side cost of one ZK-HARP round, measured on ONE CPU thread without a GPU.
Steps a client performs: local training, fixed-point quantisation, additive sharing, upload.
Writes results/device_bench.json. The commitment hash is not timed here."""
import os, time, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, psutil
import torch.nn.functional as F
torch.set_num_threads(1)
import fl

proc = psutil.Process()
rss0 = proc.memory_info().rss
q = 16
out = {}
data = fl.load_ecg(20, 0)
x = torch.tensor(data["train"][0][0]); y = torch.tensor(data["train"][0][1])


def med(f, rep=7):
    ts = []
    for _ in range(rep):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), r


def train():
    torch.manual_seed(0)
    m = fl.CNN1D(5)
    w0 = torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
    for _ in range(10):
        idx = torch.randint(0, len(x), (32,))
        opt.zero_grad(); F.cross_entropy(m(x[idx]), y[idx]).backward(); opt.step()
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()]) - w0


t_train, upd = med(train)
d = upd.numel()
t_quant, X = med(lambda: torch.round(upd * (1 << q)).to(torch.int64))


def share():
    r = torch.randint(-(1 << 63), (1 << 63) - 1, (d,), dtype=torch.int64)
    return r, X - r


t_share, (a, b) = med(share)
assert torch.equal(a + b, X)
peak = proc.memory_info().peak_wset if hasattr(proc.memory_info(), "peak_wset") else proc.memory_info().rss
out = dict(params=d, threads=1, train_10_steps_s=t_train, quantise_ms=t_quant * 1e3, share_ms=t_share * 1e3,
           upload_plain_mb=d * 4 / 1e6, upload_two_shares_mb=2 * d * 8 / 1e6, model_mb=d * 4 / 1e6,
           working_buffers_mb=(d * 4 + 3 * d * 8) / 1e6, process_peak_mb=peak / 1e6, runtime_baseline_mb=rss0 / 1e6,
           poseidon_perms_per_share=int(np.ceil(d / 15)), cpu=__import__("platform").processor())
print(json.dumps(out, indent=1))
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/device_bench.json", "w"), indent=1)
