"""Reads the MIT-BIH Arrhythmia Database (format 212 signals, MIT annotation files) straight from the
PhysioNet zip and writes per-record heartbeat windows with AAMI class labels to data/mitbih_beats.npz."""
import zipfile, os, io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("FL_DATA", os.path.join(HERE, "data"))
ZIP = os.path.join(DATA, "mitdb_dl", "mitdb.zip")
PRE, POST = 90, 110          # samples before / after the annotated R peak at 360 Hz (0.25 s + 0.31 s)
# annotation code -> AAMI class index (N, S, V, F, Q)
AAMI = {1: 0, 2: 0, 3: 0, 34: 0, 11: 0,      # N, L, R, e, j
        8: 1, 4: 1, 7: 1, 9: 1,              # A, a, J, S
        5: 2, 10: 2,                         # V, E
        6: 3,                                # F
        12: 4, 38: 4, 13: 4}                 # /, f, Q

z = zipfile.ZipFile(ZIP)
root = "mit-bih-arrhythmia-database-1.0.0/"
records = [r for r in z.read(root + "RECORDS").decode().split() if r]


def read_sig(rec):
    hea = z.read(root + rec + ".hea").decode().splitlines()
    first = hea[0].split()
    nsig, fs, nsamp = int(first[1]), int(first[2]), int(first[3])
    assert nsig == 2 and fs == 360
    l1 = hea[1].split()
    assert l1[1] == "212"
    gain = float(l1[2].split("/")[0]); base = int(l1[4])
    b = np.frombuffer(z.read(root + rec + ".dat"), dtype=np.uint8).astype(np.int32)
    b = b[: (len(b) // 3) * 3].reshape(-1, 3)
    s0 = ((b[:, 1] & 0x0F) << 8) | b[:, 0]
    s0 = np.where(s0 > 2047, s0 - 4096, s0)
    s0 = s0[:nsamp]
    return (s0 - base) / gain, l1[-1]


def read_ann(rec):
    b = z.read(root + rec + ".atr")
    t, i, out = 0, 0, []
    while i + 1 < len(b):
        w = b[i] | (b[i + 1] << 8); i += 2
        a, iv = w >> 10, w & 0x3FF
        if a == 0 and iv == 0:
            break
        if a == 59:                                     # SKIP: 32-bit interval, high word first
            hi = b[i] | (b[i + 1] << 8); lo = b[i + 2] | (b[i + 3] << 8); i += 4
            t += (hi << 16) | lo
        elif a in (60, 61, 62):                         # NUM, SUB, CHN
            pass
        elif a == 63:                                   # AUX string of iv bytes, padded to even
            i += iv + (iv & 1)
        else:
            t += iv
            out.append((t, a))
    return out


X, Y, R = [], [], []
for rec in records:
    sig, lead = read_sig(rec)
    sig = (sig - sig.mean()) / (sig.std() + 1e-8)       # per-record standardisation, computable on the device
    n = 0
    for t, a in read_ann(rec):
        if a in AAMI and t - PRE >= 0 and t + POST <= len(sig):
            X.append(sig[t - PRE:t + POST].astype(np.float32)); Y.append(AAMI[a]); R.append(int(rec)); n += 1
    print(rec, lead, n, flush=True)
X = np.stack(X); Y = np.array(Y, dtype=np.int64); R = np.array(R, dtype=np.int32)
print(X.shape, np.bincount(Y), len(set(R.tolist())))
np.savez_compressed(os.path.join(DATA, "mitbih_beats.npz"), x=X, y=Y, rec=R)
