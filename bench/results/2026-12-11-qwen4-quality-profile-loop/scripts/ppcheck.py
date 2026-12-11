# ppcheck.py CFG.json LABEL [--set K=V] [--arg "--f v"]: 24 prompts (natural text 600..6000 tokens + a question), greedy 32 tokens
# -> ppcheck-LABEL.json; with --ref REF.json also: per prompt, the length of the common prefix with REF (32 = identical)
import json, os, subprocess, sys, signal
sys.path.insert(0, '/workspace/merge0229/terminal/tools')
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_gguf('/workspace/Strata/Strata-data/models/qwen4-gguf/q4km-first.gguf')
cfg = json.load(open(sys.argv[1])); label = sys.argv[2]; rest = sys.argv[3:]
args = list(cfg['args']); env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}; env.update(cfg['env']); ref = None
i = 0
while i < len(rest):
    if rest[i] == '--set':
        k, v = rest[i + 1].split('=', 1)
        if v == '-': env.pop(k, None)
        else: env[k] = v
    elif rest[i] == '--arg':
        p = rest[i + 1].split()
        if p[0] in args: args[args.index(p[0]) + 1] = p[1]
        else: args += p
    elif rest[i] == '--ref': ref = json.load(open(rest[i + 1]))
    i += 2
env['LD_LIBRARY_PATH'] = '/opt/rocm/lib'
D = '/workspace/qwen4-bench/loop/'
p = subprocess.Popen([cfg['exe'], '--serve'] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(D + f'ppcheck-{label}.log', 'w'), text=True, env=env, bufsize=1, start_new_session=True)
for l in p.stdout:
    if l.startswith('READY'): break
srcs = ['/usr/share/common-licenses/GPL-3', '/usr/share/vim/vim90/doc/usr_05.txt', '/usr/lib/python3.11/argparse.py', '/usr/include/stdlib.h',
        '/usr/share/vim/vim90/doc/usr_10.txt', '/usr/lib/python3.11/dataclasses.py']
qs = ['Summarize the text above in two sentences.', 'What is the last complete sentence or statement in the text above? Quote it.',
      'List three specific names (functions, sections or terms) that appear in the text above.', 'What kind of document is this, and who is it for? One sentence.']
out = []
for j, (s, n) in enumerate([(s, n) for n in (600, 2000, 6000) for s in srcs][:24] if False else [(srcs[k % 6], (600, 1500, 3000, 6000)[k // 6]) for k in range(24)]):
    body = tok.decode(tok.encode(open(s, errors='replace').read())[200:200 + n])
    ids = tok.encode('<|im_start|>user\n' + body + '\n\n' + qs[j % 4] + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', parse_special=True)
    p.stdin.write('GEN 32 %s\n' % ','.join(map(str, ids))); p.stdin.flush(); t = []; ms = 0
    for l in p.stdout:
        if l.startswith('T '): t.append(int(l.split()[1]))
        elif l.startswith('DONE'): ms = float(l.split()[3]); break
        elif l.startswith('ERR'): break
    out.append({'n': len(ids), 'toks': t, 'pp_ms': ms})
p.stdin.write('QUIT\n'); p.stdin.flush()
try: p.wait(timeout=60)
except Exception: os.killpg(p.pid, signal.SIGKILL)
json.dump(out, open(D + f'ppcheck-{label}.json', 'w'))
if ref:
    cp = []
    for a, b in zip(out, ref):
        k = 0
        while k < min(len(a['toks']), len(b['toks'])) and a['toks'][k] == b['toks'][k]: k += 1
        cp.append(k)
    print(label, 'identical %d/24, first-token same %d/24, mean common prefix %.1f' % (sum(c == 32 for c in cp), sum(c > 0 for c in cp), sum(cp) / 24), cp)
else:
    print(label, 'written', [o['n'] for o in out][:6])
