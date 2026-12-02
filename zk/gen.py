"""Circuit and witness generators for the HARP zero-knowledge benchmarks."""
import json, math, random, sys, os

BS = 16      # signed sketch bit width
P = 8        # fractional bits of the scaling factor
PR = 16      # fractional bits of reputation
KN, KD = 2965, 1000   # kappa * 1.4826 with kappa = 2
EPS2 = 16    # 1 / eps^2 with eps = 0.25
KRN = 3706   # kappa_r * 1.4826 * 1000 with kappa_r = 2.5
QB = 32      # alignment quotient bits
CB = 96      # comparator width for the quotient check
KNN = 5930   # kappa_n * 1.4826 * 1000 with kappa_n = 4

HEAD = '''pragma circom 2.1.6;
include "node_modules/circomlib/circuits/comparators.circom";
include "node_modules/circomlib/circuits/poseidon.circom";
include "node_modules/circomlib/circuits/bitify.circom";

// m is the r-th smallest element of x (1-indexed); the prover supplies m as a witness
template OrderStat(n, B, r) {
    signal input x[n];
    signal input m;
    component lt[n];
    component eq[n];
    var cl = 0;
    var ce = 0;
    for (var i = 0; i < n; i++) {
        lt[i] = LessThan(B);
        lt[i].in[0] <== x[i];
        lt[i].in[1] <== m;
        eq[i] = IsEqual();
        eq[i].in[0] <== x[i];
        eq[i].in[1] <== m;
        cl += lt[i].out;
        ce += eq[i].out;
    }
    var L = 1;
    while ((1 << L) <= n + 1) { L++; }
    component a = LessThan(L);
    a.in[0] <== cl;
    a.in[1] <== r;
    a.out === 1;
    component b = LessThan(L);
    b.in[0] <== cl + ce;
    b.in[1] <== r;
    b.out === 0;
}

// Poseidon sponge over m field elements, 15 per permutation
template Digest(m) {
    signal input in[m];
    signal output out;
    var nb = (m + 14) \\ 15;
    component h[nb];
    signal st[nb + 1];
    st[0] <== 0;
    for (var b = 0; b < nb; b++) {
        h[b] = Poseidon(16);
        h[b].inputs[0] <== st[b];
        for (var j = 0; j < 15; j++) {
            if (b * 15 + j < m) {
                h[b].inputs[j + 1] <== in[b * 15 + j];
            } else {
                h[b].inputs[j + 1] <== 0;
            }
        }
        st[b + 1] <== h[b].out;
    }
    out <== st[nb];
}
'''


def batcher_pairs(n):
    """Comparator list of Batcher's odd-even merge sort for n a power of two."""
    pairs = []
    def merge(lo, hi, r):
        step = r * 2
        if step < hi - lo:
            merge(lo, hi, step); merge(lo + r, hi, step)
            for i in range(lo + r, hi - r, step):
                pairs.append((i, i + r))
        else:
            pairs.append((lo, lo + r))
    def sort(lo, hi):
        if hi - lo >= 1:
            mid = lo + (hi - lo) // 2
            sort(lo, mid); sort(mid + 1, hi); merge(lo, hi, 1)
    sort(0, n - 1)
    return pairs


def median_witness(n, B):
    return HEAD + f'''
template Main() {{
    signal input x[{n}];
    signal input m;
    signal output out;
    component rc[{n}];
    for (var i = 0; i < {n}; i++) {{ rc[i] = Num2Bits({B}); rc[i].in <== x[i]; }}
    component os = OrderStat({n}, {B}, {(n + 1) // 2});
    for (var i = 0; i < {n}; i++) {{ os.x[i] <== x[i]; }}
    os.m <== m;
    out <== m;
}}
component main = Main();
'''


def median_sortnet(n, B):
    pairs = batcher_pairs(n)
    L = [f'''
template Main() {{
    signal input x[{n}];
    signal output out;
    component rc[{n}];
    for (var i = 0; i < {n}; i++) {{ rc[i] = Num2Bits({B}); rc[i].in <== x[i]; }}
    signal w[{len(pairs) + 1}][{n}];
    for (var i = 0; i < {n}; i++) {{ w[0][i] <== x[i]; }}
    component lt[{len(pairs)}];
    signal hi[{len(pairs)}];
''']
    for t, (a, b) in enumerate(pairs):
        L.append(f"    lt[{t}] = LessThan({B}); lt[{t}].in[0] <== w[{t}][{a}]; lt[{t}].in[1] <== w[{t}][{b}];\n"
                 f"    hi[{t}] <== lt[{t}].out * (w[{t}][{b}] - w[{t}][{a}]) + w[{t}][{a}];\n"
                 f"    w[{t+1}][{b}] <== hi[{t}]; w[{t+1}][{a}] <== w[{t}][{a}] + w[{t}][{b}] - hi[{t}];\n")
        for i in range(n):
            if i not in (a, b):
                L.append(f"    w[{t+1}][{i}] <== w[{t}][{i}];\n")
    L.append(f"    out <== w[{len(pairs)}][{(n + 1) // 2 - 1}];\n}}\ncomponent main = Main();\n")
    return HEAD + "".join(L), len(pairs)


def harp_circuit(n, k):
    r = (n + 1) // 2
    npair = n * (n - 1) // 2
    rp = (npair + 1) // 2
    BN = 2 * BS + 8          # squared norm bits
    BH = BS + P + 2          # shifted scaled sketch bits
    BD = 2 * (BS + P) + 8    # squared deviation bits
    pk = 15                  # sketch values packed per field element
    npk = (k + pk - 1) // pk
    return HEAD + f'''
template Harp() {{
    var n = {n}; var k = {k};
    signal input s[n][k];          // offset sketch entries in [0, 2^{BS})
    signal input rep[n];           // previous reputation
    signal input tau2;             // advice: median squared norm
    signal input c[n];             // advice: scaling factors
    signal input med[k];           // advice: coordinate-wise medians (shifted)
    signal input dev[n];           // advice: floor sqrt of squared deviations
    signal input md;               // advice: median deviation
    signal input mad;              // advice: median absolute deviation
    signal input ref2;             // advice: median squared pairwise distance
    signal input repn[n];          // advice: updated reputation (offset by 4 * 2^PR)
    signal input qd[n];            // advice: alignment quotients (offset)
    signal input mr;               // advice: median reputation
    signal input madr;             // advice: MAD of reputation
    signal input nrm[n];           // advice: floor sqrt of squared norms
    signal input mnrm;             // advice: median norm
    signal input madn;             // advice: MAD of norms
    signal output din;             // digest of sketches and previous reputation
    signal output dout;            // digest of accept bits, scales, new reputation

    // range checks and signed decoding
    component rs[n][k];
    signal v[n][k];
    for (var i = 0; i < n; i++) {{ for (var j = 0; j < k; j++) {{
        rs[i][j] = Num2Bits({BS}); rs[i][j].in <== s[i][j];
        v[i][j] <== s[i][j] - {1 << (BS - 1)};
    }} }}
    // (1) squared norms and sketch-based scaling
    signal sq[n][k];
    signal N[n];
    for (var i = 0; i < n; i++) {{
        var a = 0;
        for (var j = 0; j < k; j++) {{ sq[i][j] <== v[i][j] * v[i][j]; a += sq[i][j]; }}
        N[i] <== a;
    }}
    component ost = OrderStat(n, {BN}, {r});
    for (var i = 0; i < n; i++) {{ ost.x[i] <== N[i]; }}
    ost.m <== tau2;
    component rc[n]; component gt[n]; component le1[n]; component lt2[n];
    signal c2[n]; signal lhs[n]; signal c12[n]; signal up[n];
    for (var i = 0; i < n; i++) {{
        rc[i] = Num2Bits({P + 1}); rc[i].in <== c[i];
        gt[i] = LessThan({BN}); gt[i].in[0] <== tau2; gt[i].in[1] <== N[i];
        c2[i] <== c[i] * c[i];
        lhs[i] <== c2[i] * N[i];
        le1[i] = LessEqThan({BN + 2 * P + 4}); le1[i].in[0] <== lhs[i]; le1[i].in[1] <== tau2 * {1 << (2 * P)};
        le1[i].out === 1;
        c12[i] <== (c[i] + 1) * (c[i] + 1);
        up[i] <== c12[i] * N[i];
        lt2[i] = LessThan({BN + 2 * P + 4}); lt2[i].in[0] <== tau2 * {1 << (2 * P)}; lt2[i].in[1] <== up[i];
        gt[i].out * (lt2[i].out - 1) === 0;
        (1 - gt[i].out) * (c[i] - {1 << P}) === 0;
    }}
    // (0) sketch-norm test: norms far above the median are rejected
    component nb[n]; component nc1[n]; component nc2[n]; signal nq[n]; signal nq1[n];
    component onm = OrderStat(n, {BN // 2 + 2}, {r});
    for (var i = 0; i < n; i++) {{
        nb[i] = Num2Bits({BN // 2 + 1}); nb[i].in <== nrm[i];
        nq[i] <== nrm[i] * nrm[i];
        nc1[i] = LessEqThan({BN + 2}); nc1[i].in[0] <== nq[i]; nc1[i].in[1] <== N[i]; nc1[i].out === 1;
        nq1[i] <== (nrm[i] + 1) * (nrm[i] + 1);
        nc2[i] = LessThan({BN + 2}); nc2[i].in[0] <== N[i]; nc2[i].in[1] <== nq1[i]; nc2[i].out === 1;
        onm.x[i] <== nrm[i];
    }}
    onm.m <== mnrm;
    component sn[n]; signal adn[n]; component tn[n];
    component onad = OrderStat(n, {BN // 2 + 2}, {r});
    for (var i = 0; i < n; i++) {{
        sn[i] = LessThan({BN // 2 + 2}); sn[i].in[0] <== nrm[i]; sn[i].in[1] <== mnrm;
        adn[i] <== (nrm[i] - mnrm) * (1 - 2 * sn[i].out);
        onad.x[i] <== adn[i];
    }}
    onad.m <== madn;
    for (var i = 0; i < n; i++) {{
        tn[i] = LessEqThan({BN // 2 + 16}); tn[i].in[0] <== {KD} * nrm[i]; tn[i].in[1] <== {KD} * mnrm + {KNN} * madn;
    }}
    // (2) scaled sketches and witness-based coordinate-wise median
    signal sh[n][k];
    for (var i = 0; i < n; i++) {{ for (var j = 0; j < k; j++) {{
        sh[i][j] <== c[i] * v[i][j] + {1 << (BS + P)};
    }} }}
    component om[k];
    for (var j = 0; j < k; j++) {{
        om[j] = OrderStat(n, {BH}, {r});
        for (var i = 0; i < n; i++) {{ om[j].x[i] <== sh[i][j]; }}
        om[j].m <== med[j];
    }}
    // (3) heterogeneity-adaptive deviation test
    signal dq[n][k]; signal D[n];
    component d1[n]; component d2[n]; component rd[n];
    signal dv2[n]; signal dv12[n];
    for (var i = 0; i < n; i++) {{
        var a = 0;
        for (var j = 0; j < k; j++) {{ dq[i][j] <== (sh[i][j] - med[j]) * (sh[i][j] - med[j]); a += dq[i][j]; }}
        D[i] <== a;
        rd[i] = Num2Bits({BD // 2 + 1}); rd[i].in <== dev[i];
        dv2[i] <== dev[i] * dev[i];
        d1[i] = LessEqThan({BD + 2}); d1[i].in[0] <== dv2[i]; d1[i].in[1] <== D[i]; d1[i].out === 1;
        dv12[i] <== (dev[i] + 1) * (dev[i] + 1);
        d2[i] = LessThan({BD + 2}); d2[i].in[0] <== D[i]; d2[i].in[1] <== dv12[i]; d2[i].out === 1;
    }}
    component omd = OrderStat(n, {BD // 2 + 2}, {r});
    for (var i = 0; i < n; i++) {{ omd.x[i] <== dev[i]; }}
    omd.m <== md;
    component sg[n]; signal ad[n];
    component oma = OrderStat(n, {BD // 2 + 2}, {r});
    for (var i = 0; i < n; i++) {{
        sg[i] = LessThan({BD // 2 + 2}); sg[i].in[0] <== dev[i]; sg[i].in[1] <== md;
        ad[i] <== (dev[i] - md) * (1 - 2 * sg[i].out);
        oma.x[i] <== ad[i];
    }}
    oma.m <== mad;
    component ta[n];
    for (var i = 0; i < n; i++) {{
        ta[i] = LessEqThan({BD // 2 + 16}); ta[i].in[0] <== {KD} * dev[i]; ta[i].in[1] <== {KD} * md + {KN} * mad;
    }}
    // (4) collusion-coherence test on pairwise sketch distances
    signal pq[{npair}][k]; signal PD[{npair}];
    component opr = OrderStat({npair}, {BD + 2}, {rp});
    component nr[{npair}];
    var cnt[n];
    for (var i = 0; i < n; i++) {{ cnt[i] = 0; }}
    var t = 0;
    for (var a = 0; a < n; a++) {{ for (var b = a + 1; b < n; b++) {{
        var acc = 0;
        for (var j = 0; j < k; j++) {{ pq[t][j] <== (sh[a][j] - sh[b][j]) * (sh[a][j] - sh[b][j]); acc += pq[t][j]; }}
        PD[t] <== acc;
        opr.x[t] <== PD[t];
        nr[t] = LessThan({BD + 5}); nr[t].in[0] <== {EPS2} * PD[t]; nr[t].in[1] <== ref2;
        cnt[a] += nr[t].out; cnt[b] += nr[t].out;
        t++;
    }} }}
    opr.m <== ref2;
    component cz[n];
    for (var i = 0; i < n; i++) {{
        cz[i] = IsZero(); cz[i].in <== cnt[i];
    }}
    // (5) longitudinal alignment reputation
    //     align = clamp(<sh, med> / <med, med>, -2, 2);  repn = floor((9 rep + align) / 10)
    signal mc[k]; signal mm[k]; signal M;
    var am = 0;
    for (var j = 0; j < k; j++) {{ mc[j] <== med[j] - {1 << (BS + P)}; mm[j] <== mc[j] * mc[j]; am += mm[j]; }}
    M <== am;
    signal ipj[n][k]; signal IP[n]; signal qM[n]; signal alc[n]; signal t1[n];
    component qr[n]; component qa[n]; component qb[n]; component clo[n]; component chi[n];
    component rr[n]; component rr2[n]; component q1[n]; component q2[n];
    for (var i = 0; i < n; i++) {{
        var a = 0;
        for (var j = 0; j < k; j++) {{ ipj[i][j] <== (sh[i][j] - {1 << (BS + P)}) * mc[j]; a += ipj[i][j]; }}
        IP[i] <== a;
        qr[i] = Num2Bits({QB + 1}); qr[i].in <== qd[i];          // offset quotient
        qM[i] <== (qd[i] - {1 << QB}) * M;
        qa[i] = LessEqThan({CB}); qa[i].in[0] <== qM[i] + {1 << (CB - 1)}; qa[i].in[1] <== IP[i] * {1 << PR} + {1 << (CB - 1)}; qa[i].out === 1;
        qb[i] = LessThan({CB}); qb[i].in[0] <== IP[i] * {1 << PR} + {1 << (CB - 1)}; qb[i].in[1] <== qM[i] + M + {1 << (CB - 1)}; qb[i].out === 1;
        clo[i] = LessThan({QB + 2}); clo[i].in[0] <== qd[i]; clo[i].in[1] <== {(1 << QB) - (2 << PR)};
        chi[i] = LessThan({QB + 2}); chi[i].in[0] <== {(1 << QB) + (2 << PR)}; chi[i].in[1] <== qd[i];
        t1[i] <== clo[i].out * ({(1 << QB) - (2 << PR)} - qd[i]) + qd[i];
        alc[i] <== chi[i].out * ({(1 << QB) + (2 << PR)} - t1[i]) + t1[i] - {(1 << QB) - (4 << PR)};   // in [2*2^PR, 6*2^PR]
        rr[i] = Num2Bits({PR + 4}); rr[i].in <== rep[i];
        rr2[i] = Num2Bits({PR + 4}); rr2[i].in <== repn[i];
        q1[i] = Num2Bits(4); q1[i].in <== 9 * rep[i] + alc[i] - 10 * repn[i];
        q2[i] = LessThan(4); q2[i].in[0] <== 9 * rep[i] + alc[i] - 10 * repn[i]; q2[i].in[1] <== 10; q2[i].out === 1;
    }}
    component orp = OrderStat(n, {PR + 5}, {r});
    for (var i = 0; i < n; i++) {{ orp.x[i] <== repn[i]; }}
    orp.m <== mr;
    component sr[n]; signal adr[n];
    component orm = OrderStat(n, {PR + 5}, {r});
    for (var i = 0; i < n; i++) {{
        sr[i] = LessThan({PR + 5}); sr[i].in[0] <== repn[i]; sr[i].in[1] <== mr;
        adr[i] <== (repn[i] - mr) * (1 - 2 * sr[i].out);
        orm.x[i] <== adr[i];
    }}
    orm.m <== madr;
    component tr[n]; signal acc_[n]; signal a1[n]; signal a0[n];
    for (var i = 0; i < n; i++) {{
        tr[i] = LessEqThan({PR + 20}); tr[i].in[0] <== {KD} * mr; tr[i].in[1] <== {KD} * repn[i] + {KRN} * madr;
        a1[i] <== ta[i].out * cz[i].out;
        a0[i] <== a1[i] * tn[i].out;
        acc_[i] <== a0[i] * tr[i].out;
    }}
    // digests binding the public statement
    component hin = Digest(n * {npk} + n);
    for (var i = 0; i < n; i++) {{
        for (var g = 0; g < {npk}; g++) {{
            var pkd = 0;
            for (var j = 0; j < {pk}; j++) {{ if (g * {pk} + j < k) {{ pkd += s[i][g * {pk} + j] * (1 << ({BS} * j)); }} }}
            hin.in[i * {npk} + g] <== pkd;
        }}
        hin.in[n * {npk} + i] <== rep[i];
    }}
    din <== hin.out;
    component hout = Digest(n);
    for (var i = 0; i < n; i++) {{ hout.in[i] <== acc_[i] + 2 * c[i] + {1 << (P + 2)} * repn[i]; }}
    dout <== hout.out;
}}
component main = Harp();
'''


def harp_witness(n, k, seed=0, nbyz=None):
    """Synthetic round: honest heterogeneous sketches plus a colluding group."""
    rnd = random.Random(seed)
    nbyz = n // 5 if nbyz is None else nbyz
    base = [rnd.gauss(0, 1) for _ in range(k)]
    V = []
    for i in range(n - nbyz):
        V.append([int(4000 * (0.5 * base[j] + rnd.gauss(0, 1))) for j in range(k)])
    mal = [int(-15000 * base[j] + rnd.gauss(0, 600)) for j in range(k)]
    for i in range(nbyz):
        V.append([x + rnd.randint(-3, 3) for x in mal])
    lim = (1 << (BS - 1)) - 1
    V = [[max(-lim, min(lim, x)) for x in row] for row in V]
    r = (n + 1) // 2
    N = [sum(x * x for x in row) for row in V]
    tau2 = sorted(N)[r - 1]
    c = [(1 << P) if N[i] <= tau2 else math.isqrt((tau2 << (2 * P)) // N[i]) for i in range(n)]
    off = 1 << (BS + P)
    sh = [[c[i] * V[i][j] + off for j in range(k)] for i in range(n)]
    med = [sorted(sh[i][j] for i in range(n))[r - 1] for j in range(k)]
    D = [sum((sh[i][j] - med[j]) ** 2 for j in range(k)) for i in range(n)]
    dev = [math.isqrt(x) for x in D]
    md = sorted(dev)[r - 1]
    ad = [abs(x - md) for x in dev]
    mad = sorted(ad)[r - 1]
    ta = [1 if KD * dev[i] <= KD * md + KN * mad else 0 for i in range(n)]
    PD, cnt = [], [0] * n
    for a in range(n):
        for b in range(a + 1, n):
            PD.append((a, b, sum((sh[a][j] - sh[b][j]) ** 2 for j in range(k))))
    ref2 = sorted(p[2] for p in PD)[(len(PD) + 1) // 2 - 1]
    for a, b, d in PD:
        if EPS2 * d < ref2:
            cnt[a] += 1; cnt[b] += 1
    nrm = [math.isqrt(x) for x in N]
    mnrm = sorted(nrm)[r - 1]
    madn = sorted(abs(x - mnrm) for x in nrm)[r - 1]
    tn = [1 if KD * nrm[i] <= KD * mnrm + KNN * madn else 0 for i in range(n)]
    a1 = [ta[i] * (1 if cnt[i] == 0 else 0) for i in range(n)]
    mc = [med[j] - off for j in range(k)]
    M = sum(x * x for x in mc)
    IP = [sum((sh[i][j] - off) * mc[j] for j in range(k)) for i in range(n)]
    q = [(IP[i] << PR) // M for i in range(n)]
    qd = [x + (1 << QB) for x in q]
    al = [max(-(2 << PR), min(2 << PR, x)) for x in q]
    alc = [x + (4 << PR) for x in al]
    rep = [(5 << PR)] * n              # previous reputation 1.0, offset by 4 * 2^PR
    repn = [(9 * rep[i] + alc[i]) // 10 for i in range(n)]
    mr = sorted(repn)[r - 1]
    adr = [abs(x - mr) for x in repn]
    madr = sorted(adr)[r - 1]
    tr = [1 if KD * mr <= KD * repn[i] + KRN * madr else 0 for i in range(n)]
    acc = [a1[i] * tn[i] * tr[i] for i in range(n)]
    inp = dict(s=[[str(x + (1 << (BS - 1))) for x in row] for row in V], rep=[str(x) for x in rep],
               tau2=str(tau2), c=[str(x) for x in c], med=[str(x) for x in med], dev=[str(x) for x in dev],
               md=str(md), mad=str(mad), ref2=str(ref2), repn=[str(x) for x in repn],
               qd=[str(x) for x in qd], mr=str(mr), madr=str(madr),
               nrm=[str(x) for x in nrm], mnrm=str(mnrm), madn=str(madn))
    return inp, acc


def chunk_circuit(L, k, seed=1):
    """Commitment-consistency step: absorb L share elements into a Poseidon chain and
    update k sketch accumulators with public +-1 projection coefficients."""
    rnd = random.Random(seed)
    rows = []
    for r in range(k):
        body = "".join(f"    acc{r} {'+=' if rnd.random() < 0.5 else '-='} x[{j}];\n" for j in range(L))
        rows.append(f"    var acc{r} = ain[{r}];\n{body}    aout[{r}] <== acc{r};\n")
    return HEAD + f'''
template Chunk() {{
    signal input hin;
    signal input ain[{k}];
    signal input x[{L}];
    signal output hout;
    signal output aout[{k}];
    component h[{L // 15 + (1 if L % 15 else 0)}];
    signal st[{L // 15 + (1 if L % 15 else 0) + 1}];
    st[0] <== hin;
    for (var b = 0; b < {L // 15 + (1 if L % 15 else 0)}; b++) {{
        h[b] = Poseidon(16);
        h[b].inputs[0] <== st[b];
        for (var j = 0; j < 15; j++) {{
            if (b * 15 + j < {L}) {{ h[b].inputs[j + 1] <== x[b * 15 + j]; }} else {{ h[b].inputs[j + 1] <== 0; }}
        }}
        st[b + 1] <== h[b].out;
    }}
    hout <== st[{L // 15 + (1 if L % 15 else 0)}];
{"".join(rows)}}}
component main {{public [hin, ain]}} = Chunk();
'''


if __name__ == "__main__":
    kind = sys.argv[1]
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rnd = random.Random(5)
    if kind == "medw":
        n, B = int(sys.argv[3]), 32
        open(f"{out}/c.circom", "w").write(median_witness(n, B))
        x = [rnd.randrange(1 << B) for _ in range(n)]
        json.dump(dict(x=[str(v) for v in x], m=str(sorted(x)[(n + 1) // 2 - 1])), open(f"{out}/input.json", "w"))
    elif kind == "meds":
        n, B = int(sys.argv[3]), 32
        src, npairs = median_sortnet(n, B)
        open(f"{out}/c.circom", "w").write(src)
        x = [rnd.randrange(1 << B) for _ in range(n)]
        json.dump(dict(x=[str(v) for v in x]), open(f"{out}/input.json", "w"))
    elif kind == "harp":
        n, k = int(sys.argv[3]), int(sys.argv[4])
        open(f"{out}/c.circom", "w").write(harp_circuit(n, k))
        inp, acc = harp_witness(n, k)
        json.dump(inp, open(f"{out}/input.json", "w"))
        print("accept bits", acc)
    elif kind == "chunk":
        L, k = int(sys.argv[3]), int(sys.argv[4])
        open(f"{out}/c.circom", "w").write(chunk_circuit(L, k))
        json.dump(dict(hin="0", ain=["0"] * k, x=[str(rnd.randrange(1 << 200)) for _ in range(L)]), open(f"{out}/input.json", "w"))
