# garble.py CFG.json LABEL [--set K=V] [--arg "--f v"]: direct engine, 4 prompts of rising length, prints the decoded answers
import json, os, subprocess, sys, signal, shlex
sys.path.insert(0, '/workspace/merge0229/terminal/tools')
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_gguf('/workspace/Strata/Strata-data/models/qwen4-gguf/q4km-first.gguf')
cfg = json.load(open(sys.argv[1])); label = sys.argv[2]; rest = sys.argv[3:]
args = list(cfg['args']); env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}; env.update(cfg['env'])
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
    i += 2
env['LD_LIBRARY_PATH'] = '/opt/rocm/lib'
p = subprocess.Popen([cfg['exe'], '--serve'] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f'/workspace/qwen4-bench/loop/garble-{label}.log', 'w'), text=True, env=env, bufsize=1, start_new_session=True)
for l in p.stdout:
    if l.startswith('READY'): break
def chat(q): return tok.encode('<|im_start|>user\n' + q + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', parse_special=True)
doc = open('/usr/share/common-licenses/GPL-3').read()
QS = ['What is the capital of France?',
      'A shop has 34 boxes with 7 pencils each. It sells 20 pencils on Monday and packs the rest equally into 4 bags. How many pencils are left over? Answer with the number.',
      'Here is a text:\n' + doc[:3000] + '\nWhat licence is this? One sentence.',
      'Here is a text:\n' + doc[:20000] + '\nWhat licence is this? One sentence.']
for q in QS:
    ids = chat(q)
    p.stdin.write('GEN 40 %s\n' % ','.join(map(str, ids))); p.stdin.flush(); t = []
    for l in p.stdout:
        if l.startswith('T '): t.append(int(l.split()[1]))
        elif l.startswith('DONE') or l.startswith('ERR'): break
    print(label, len(ids), repr(tok.decode(t)[:150]), flush=True)
p.stdin.write('QUIT\n'); p.stdin.flush()
try: p.wait(timeout=60)
except Exception: os.killpg(p.pid, signal.SIGKILL)
