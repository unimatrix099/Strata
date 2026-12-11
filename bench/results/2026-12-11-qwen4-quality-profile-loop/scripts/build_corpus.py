# build_corpus.py: fixed natural texts (not written by any model under test) -> set.json (force_check format) + jobs.jsonl (strata-q4-lite --jobs)
# 16 texts (licences, vim manual prose, Python stdlib, C headers) x 4 windows: prompt = the text up to the window, cont = the next 256 tokens.
import json, sys
sys.path.insert(0, '/workspace/merge0229/terminal/tools')
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_gguf('/workspace/Strata/Strata-data/models/qwen4-gguf/q4km-first.gguf')
src = {
 'prose': ['/usr/share/common-licenses/GPL-3', '/usr/share/common-licenses/LGPL-2.1', '/usr/share/common-licenses/GFDL-1.3', '/usr/share/common-licenses/MPL-2.0',
           '/usr/share/vim/vim90/doc/usr_02.txt', '/usr/share/vim/vim90/doc/usr_10.txt', '/usr/share/vim/vim90/doc/usr_03.txt', '/usr/share/vim/vim90/doc/usr_05.txt'],
 'code': ['/usr/lib/python3.11/argparse.py', '/usr/lib/python3.11/textwrap.py', '/usr/lib/python3.11/fractions.py', '/usr/lib/python3.11/dataclasses.py',
          '/usr/lib/python3.11/heapq.py', '/usr/lib/python3.11/json/decoder.py', '/usr/include/stdio.h', '/usr/include/string.h'],
}
OFFS, CONT = (384, 1024, 1664, 2304), 256
items, jobs = [], []
for kind, paths in src.items():
    for p in paths:
        ids = tok.encode(open(p, encoding='utf-8', errors='replace').read())
        name = p.rsplit('/', 1)[-1].replace('.', '_')
        assert len(ids) >= OFFS[-1] + CONT + 1, (p, len(ids))
        for o in OFFS:
            iid = f'{kind}-{name}-{o}'
            items.append({'id': iid, 'kind': kind, 'prompt': ids[:o], 'cont': ids[o:o + CONT]})
            # q4-lite: rows positions from cont_offset score tokens cont_offset+1 ..; to score the same tokens as the main engine
            # (the token at position o predicted from ids[:o]) start one earlier
            jobs.append({'id': iid, 'full_ids': ids[:o + CONT], 'cont_offset': o - 1, 'rows': CONT})
json.dump({'config': 'natural-texts', 'items': items}, open('set.json', 'w'))
with open('jobs.jsonl', 'w') as f:
    for j in jobs: f.write(json.dumps(j) + '\n')
print(len(items), 'items', sum(len(i['cont']) for i in items), 'scored tokens')
