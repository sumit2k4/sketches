"""Electrocardiogram benchmark (Dirichlet and patient-wise partitions). Results are appended to results/grid_ecg.jsonl."""
import json, os, io, contextlib
import fl, torch
torch.backends.cudnn.benchmark = True
OUT = "results/grid_ecg.jsonl"
AGGS = ['fedavg', 'median', 'trimmed', 'geomed', 'cc', 'fltrust', 'harp']
ATT = ['none', 'labelflip', 'signflip', 'alie', 'ipm', 'minmax', 'minsum']
jobs = [dict(dataset=ds, agg=a, attack=at, seed=s) for ds in ('ecg_dir', 'ecg') for at in ATT for a in AGGS for s in range(5)]
key = lambda j: json.dumps(j, sort_keys=True)
os.makedirs('results', exist_ok=True)
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: done.add(json.loads(l)['key'])
        except Exception: pass
print(len(jobs), 'jobs', flush=True)
for i, j in enumerate(jobs):
    if key(j) in done: continue
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            o = fl.run(**j)
    except Exception as e:
        o = dict(error=str(e), **j)
    o['key'] = key(j)
    with open(OUT, 'a') as f: f.write(json.dumps(o) + '\n')
    print(i, j['dataset'], j['agg'], j['attack'], j['seed'], o.get('acc'), o.get('f1'), flush=True)
print('grid_done', flush=True)
