# drive.py CFG.json OUT_PREFIX [--wrap "rocprofv3 ... --"] [--set K=V ...] [--arg "--flag v"] [--mode decode|prefill|both]
# Runs the main engine's --serve protocol directly (no server): decode = 6 chat prompts x 384 tokens greedy (after one warm-up);
# prefill = fresh 4K/16K/32K reads (prompt cache off for those). Prints per-request tok/s, accepted/offered, and a summary line.
import json, os, subprocess, sys, time, argparse, statistics, signal, shlex
sys.path.insert(0, '/workspace/merge0229/terminal/tools')
from strata_tokenizer import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument('cfg'); ap.add_argument('out'); ap.add_argument('--wrap', default='')
ap.add_argument('--set', action='append', default=[]); ap.add_argument('--arg', action='append', default=[]); ap.add_argument('--mode', default='both')
ap.add_argument('--n', type=int, default=384); ap.add_argument('--reps', type=int, default=1)
a = ap.parse_args()
cfg = json.load(open(a.cfg))
tok = Tokenizer.from_gguf('/workspace/Strata/Strata-data/models/qwen4-gguf/q4km-first.gguf')
def chat(q): return tok.encode('<|im_start|>user\n' + q + '<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
QS = ['Write a Python implementation of an LRU cache with O(1) get and put, and explain the design briefly.',
      'Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle.',
      'Explain how public-key cryptography works to a high-school student, with a worked toy example.',
      'Compare TCP and UDP: when would you choose each? Give three concrete application examples.',
      'Solve step by step: a tank fills in 6 hours with pipe A and 9 hours with pipe B; pipe C drains it in 12 hours. With all three open, how long to fill it?',
      'Write a bash script that finds the 10 largest files under a directory and prints their sizes in human-readable form.']
args = list(cfg['args'])
for s in a.arg:
    p = s.split()
    if p[0] in args and len(p) == 2: args[args.index(p[0]) + 1] = p[1]
    elif p[0].startswith('-no'): 
        f = '--' + p[0][3:]; i = args.index(f); del args[i:i + 2]
    else: args += p
env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
env.update(cfg['env'])
for s in a.set:
    k, v = s.split('=', 1)
    if v == '-': env.pop(k, None)
    else: env[k] = v
env['LD_LIBRARY_PATH'] = ':'.join(cfg.get('lib_dirs', []) + [env.get('LD_LIBRARY_PATH', '')])
cmd = shlex.split(a.wrap) + [cfg['exe'], '--serve'] + args
log = open(a.out + '.engine.log', 'w')
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=cfg.get('cwd'), env=env, bufsize=1, start_new_session=True)
for line in p.stdout:
    if line.startswith('READY'): break
else: sys.exit('engine ended before READY, see ' + a.out + '.engine.log')
def gen(ids, n):
    p.stdin.write('GEN %d %s\n' % (n, ','.join(map(str, ids)))); p.stdin.flush(); toks = []
    for line in p.stdout:
        if line.startswith('T '): toks.append(int(line.split()[1]))
        elif line.startswith('DONE'): return toks, line.split()
        elif line.startswith('ERR'): sys.exit('engine: ' + line)
    sys.exit('engine closed')
res = {'dec': [], 'pp': {}, 'shas': []}
gen(chat('Say hello.'), 32)
if a.mode in ('decode', 'both'):
    for r in range(a.reps):
        for q in QS:
            toks, d = gen(chat(q), a.n)
            n, dms, acc, off = int(d[1]), float(d[4]), int(d[6]), int(d[7])
            res['dec'].append(1000 * n / dms); res['shas'].append(hash(tuple(toks)) & 0xffffff)
            print('dec %6.1f tok/s  n %d  acc %d/%d' % (1000 * n / dms, n, acc, off), flush=True)
if a.mode == 'long':
    txt = ''.join(open(f, errors='replace').read() for f in ['/usr/share/vim/vim90/doc/eval.txt', '/usr/share/vim/vim90/doc/options.txt', '/usr/share/vim/vim90/doc/builtin.txt', '/usr/share/vim/vim90/doc/version9.txt'])
    base = tok.encode(txt); print('long text', len(base), 'tokens', flush=True)
    for L in (32768, 131072):
        ids = chat('Summarize this document:\n')[:8] + base[:L] + chat('\nWhat are the three most important topics above? Explain each in a paragraph.')[8:]
        toks, d = gen(ids, 256)
        n, dms = int(d[1]), float(d[4]); res['pp'][L] = 1000 * L / float(d[3]); res['dec'].append(1000 * n / dms)
        print('long %d: prompt %.0f tok/s, decode %.1f tok/s (%d tokens, acc %s/%s)' % (L, res['pp'][L], 1000 * n / dms, n, d[6], d[7]), flush=True)
if a.mode in ('prefill', 'both'):
    txt = open('/usr/share/vim/vim90/doc/eval.txt', errors='replace').read() + open('/usr/share/vim/vim90/doc/options.txt', errors='replace').read()
    base = tok.encode(txt)
    for k, L in enumerate((4096, 16384, 32768)):
        ids = chat('Summarize this document:\n') [:8] + base[k * 7:k * 7 + L]   # a different start per size (no cache reuse)
        t = time.time(); toks, d = gen(ids, 1)
        res['pp'][L] = 1000 * L / float(d[3]); print('pp %d: %.0f tok/s (%.0f ms)' % (L, res['pp'][L], float(d[3])), flush=True)
try:
    p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=120)
except Exception:
    os.killpg(p.pid, signal.SIGKILL)
dm = statistics.median(res['dec']) if res['dec'] else 0
print('SUMMARY dec_median %.1f dec_mean %.1f pp %s shas %s' % (dm, statistics.mean(res['dec']) if res['dec'] else 0,
      ' '.join('%d:%.0f' % kv for kv in res['pp'].items()), ','.join('%06x' % s for s in res['shas'])))
json.dump(res, open(a.out + '.json', 'w'))
