"""Runs the federated learning experiments and appends one JSON line per run to results/grid.jsonl.

usage: python run_grid.py [shard n_shards]
Finished runs are skipped, so the script can be stopped and restarted.
"""
import contextlib, io, json, os, sys
import torch
import fl

torch.backends.cudnn.benchmark = True
OUT = "results/grid.jsonl"
AGGS = ["fedavg", "median", "trimmed", "geomed", "cc", "fltrust", "harp"]
ATTACKS = ["none", "labelflip", "signflip", "alie", "ipm", "minmax", "minsum"]
S5, S3 = [0, 1, 2, 3, 4], [0, 1, 2]
ABLATION = {"no_norm": dict(normtest=False), "no_scale": dict(scale=False), "no_dev": dict(devtest=False),
            "no_coh": dict(cohtest=False), "no_rep": dict(reputation=False), "mean_center": dict(center="mean"),
            "no_sketch": dict(sketch=False)}

jobs = []


def add(tag, **kw):
    jobs.append(dict(tag=tag, **kw))


# main comparison: two image benchmarks (with the boosted backdoor) and the four-centre benchmark
for ds in ("bloodmnist", "pathmnist"):
    for at in ATTACKS + ["backdoor"]:
        for a in AGGS:
            for s in S5:
                add("main", dataset=ds, agg=a, attack=at, seed=s)
for at in ATTACKS:
    for a in AGGS:
        for s in S5:
            add("main", dataset="heart", agg=a, attack=at, seed=s)
# coherence-aware adaptive attack
for a in AGGS:
    for s in S5:
        add("adaptive", dataset="bloodmnist", agg=a, attack="adaptive", seed=s)
# fraction of malicious hospitals
for fr in (0.1, 0.3, 0.4):
    for a in AGGS:
        for s in S5:
            add("frac", dataset="bloodmnist", agg=a, attack="minmax", seed=s, byz_frac=fr)
# heterogeneity
for al in (0.1, 1.0):
    for at in ("none", "minmax"):
        for a in AGGS:
            for s in S3:
                add("alpha", dataset="bloodmnist", agg=a, attack=at, seed=s, alpha=al)
# backdoor without boosting
for a in AGGS:
    for s in S3:
        add("bd1", dataset="bloodmnist", agg=a, attack="backdoor", seed=s, cfg=dict(boost=1.0))
# ablation of the rule
for name, cfg in ABLATION.items():
    for at in ("none", "labelflip", "signflip", "ipm", "minmax", "backdoor"):
        for s in S3:
            add("abl:" + name, dataset="bloodmnist", agg="harp", attack=at, seed=s, cfg=cfg)
# sketch dimension and fixed-point precision
for k in (8, 16, 32, 128, 256):
    for at in ("none", "minmax"):
        for s in S3:
            add("k:%d" % k, dataset="bloodmnist", agg="harp", attack=at, seed=s, cfg=dict(k=k))
for q in (6, 8, 12, 24):
    for at in ("none", "minmax"):
        for s in S3:
            add("q:%d" % q, dataset="bloodmnist", agg="harp", attack=at, seed=s, cfg=dict(qbits=q))
# learning curves
for a in AGGS:
    for at in ("none", "minmax"):
        add("curve", dataset="bloodmnist", agg=a, attack=at, seed=0, verbose=True)


def key(j):
    return json.dumps(j, sort_keys=True)


if __name__ == "__main__":
    shard, n_shards = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    os.makedirs("results", exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    print(len(jobs), "jobs", flush=True)
    for i, j in enumerate(jobs):
        if i % n_shards != shard or key(j) in done:
            continue
        kw = {k: v for k, v in j.items() if k != "tag"}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                o = fl.run(**kw)
        except Exception as e:
            o = dict(error=str(e))
        o["tag"] = j["tag"]; o["key"] = key(j); o["alpha"] = j.get("alpha", 0.5)
        with open(OUT, "a") as f:
            f.write(json.dumps(o) + "\n")
        print(i, j["tag"], j["dataset"], j["agg"], j["attack"], o.get("acc"), flush=True)
