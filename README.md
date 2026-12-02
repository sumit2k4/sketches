# How to run

## 1. Environment

Python 3.10 or later with a CUDA-capable GPU (a CPU also works, more slowly), and Node.js 20 or later for the proof benchmarks.

```bash
pip install -r requirements.txt
```

## 2. Data

Create a folder `data/` and place the public datasets in it:

| File | Source |
|---|---|
| `data/bloodmnist.npz`, `data/pathmnist.npz` | MedMNIST v2, 28 x 28 version: https://zenodo.org/records/10519652 |
| `data/processed.cleveland.data`, `data/processed.hungarian.data`, `data/processed.switzerland.data`, `data/processed.va.data` | UCI Heart Disease: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/ |
| `data/mitdb_dl/mitdb.zip` | MIT-BIH Arrhythmia Database 1.0.0: https://physionet.org/content/mitdb/get-zip/1.0.0/ |

A different data folder can be set with the environment variable `FL_DATA`.

## 3. Federated learning experiments

```bash
python run_grid.py
```

Writes one line per run to `results/grid.jsonl`. Finished runs are skipped on restart. With the same seed, the convolutional models vary by about 0.1 percentage points between repeated GPU runs; the linear model is reproduced exactly. To split the work over several processes use `python run_grid.py <shard> <n_shards>`.

A single run:

```bash
python fl.py dataset=bloodmnist agg=harp attack=minmax seed=0
```

Aggregation rules: `fedavg`, `median`, `trimmed`, `geomed`, `cc`, `fltrust`, `harp`.
Attacks: `none`, `labelflip`, `signflip`, `alie`, `ipm`, `minmax`, `minsum`, `backdoor`, `adaptive`.
Datasets: `bloodmnist`, `pathmnist`, `heart`, `ecg_dir`, `ecg`.

## 4. Electrocardiogram benchmark

```bash
python prep_ecg.py
python run_ecg.py
```

`prep_ecg.py` reads the MIT-BIH archive and writes `data/mitbih_beats.npz`; `run_ecg.py` writes `results/grid_ecg.jsonl`.

## 5. Two-server and device-side cost

```bash
python ss_bench.py
python device_bench.py
```

Write `results/ss_bench.json` and `results/device_bench.json`.

## 6. Zero-knowledge proof benchmarks

```bash
cd zk
npm install
```

Each call generates a circuit, runs the Groth16 setup, proves, verifies, and appends the measurements to `zk_results.jsonl`. The powers-of-tau file is generated on first use.

```bash
node bench.mjs mw64 medw 64
node bench.mjs ms64 meds 64
node bench.mjs h_20_64 harp 20 64
node bench.mjs ch1024 chunk 1024 64
```

`medw` is the witness-based median for the given number of inputs, `meds` the sorting-network median, `harp` the rule circuit for `<hospitals> <sketch dimension>`, and `chunk` the commitment-consistency step for `<chunk length> <sketch dimension>`. Add `--noprove` to compile only and report the number of constraints:

```bash
node bench.mjs c_100_64 harp 100 64 --noprove
```

On-chain verification cost (run after `h_20_64`, which writes the verifier contract and the call data):

```bash
node gas.mjs
```
