# analyze.py ARM=PATH ...: PATH = a force_check TSV (main engine, + .meta.json) or a q4-lite --jobs out dir (<id>.tf.bin)
# per arm: perplexity (mean NLL) on the forced natural text, top-1 = the text's token, by kind; then pairwise same-argmax rates
import json, math, os, struct, sys, array, random
S = json.load(open('/workspace/qwen4-bench/quality/set.json'))['items']
def load_tsv(p):
    meta = json.load(open(p + '.meta.json')); lines = open(p).read().splitlines(); out = {}
    for it in meta['items']:
        P, ids = it['prompt_len'], it['ids']; rows = {}
        for ln in lines[it['first_line']:it['end_line']]:
            f = ln.split('\t'); pos = int(f[0])
            if pos < P - 1 or pos + 1 >= len(ids): continue
            rows[pos] = (float(f[2]), int(f[3]))
        out[it['id']] = [rows[P - 1 + k] for k in range(len(ids) - P)]
    return out
def load_tf(d):
    out = {}; miss = 0
    for it in S:
        b = open(os.path.join(d, it['id'] + '.tf.bin'), 'rb').read()
        P, K = struct.unpack_from('<ii', b, 0)
        ids = array.array('i'); ids.frombytes(b[8:8 + 4 * P * K])
        lg = array.array('f'); lg.frombytes(b[8 + 4 * P * K:8 + 8 * P * K])
        lse = array.array('f'); lse.frombytes(b[8 + 8 * P * K:8 + 8 * P * K + 4 * P])
        rows = []
        for r, t in enumerate(it['cont']):
            row = ids[r * K:(r + 1) * K]; L = lg[r * K:(r + 1) * K]
            try: lp = L[list(row).index(t)] - lse[r]
            except ValueError: lp = min(L) - lse[r]; miss += 1
            am = row[max(range(K), key=lambda j: L[j])]
            rows.append((lp, am))
        out[it['id']] = rows
    if miss: print(f'  ({d}: {miss} forced tokens outside the top-K, scored at the top-K floor)')
    return out
arms = {}
for a in sys.argv[1:]:
    n, p = a.split('=', 1); arms[n] = load_tsv(p) if p.endswith('.tsv') else load_tf(p)
def boot(vals, n=2000):
    random.seed(1); m = []
    for _ in range(n):
        s = [random.choice(vals) for _ in vals]; m.append(sum(s) / len(s))
    m.sort(); return m[int(.025 * n)], m[int(.975 * n)]
kinds = sorted({i['kind'] for i in S})
print('%-12s %-8s %8s %8s %8s' % ('arm', 'kind', 'ppl', 'nll', 'top1'))
for n, A in arms.items():
    for k in kinds + ['all']:
        its = [i for i in S if k in ('all', i['kind'])]
        nll = [-r[0] for i in its for r in A[i['id']]]
        t1 = [r[1] == t for i in its for r, t in zip(A[i['id']], i['cont'])]
        print('%-12s %-8s %8.4f %8.4f %7.2f%%' % (n, k, math.exp(sum(nll) / len(nll)), sum(nll) / len(nll), 100 * sum(t1) / len(t1)))
names = list(arms)
for x in range(len(names)):
    for y in range(x + 1, len(names)):
        a, b = arms[names[x]], arms[names[y]]
        # paired per-item NLL difference with a bootstrap CI over items
        d = [(sum(-r[0] for r in b[i['id']]) - sum(-r[0] for r in a[i['id']])) / len(i['cont']) for i in S]
        lo, hi = boot(d)
        same = [ra[1] == rb[1] for i in S for ra, rb in zip(a[i['id']], b[i['id']])]
        print('%s vs %s: same argmax %.2f%%, NLL(%s) - NLL(%s) = %+.4f nats/token, 95%% CI [%+.4f, %+.4f]' % (
            names[x], names[y], 100 * sum(same) / len(same), names[y], names[x], sum(d) / len(d), lo, hi))
