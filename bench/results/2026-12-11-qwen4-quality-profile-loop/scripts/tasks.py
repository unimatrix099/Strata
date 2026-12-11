# tasks.py PORT LABEL: 30 seeded arithmetic word problems + 10 small coding tasks (checked by running tests), greedy, thinking on.
import json, random, re, sys, urllib.request, subprocess, tempfile, time, os
port, label = sys.argv[1], sys.argv[2]
random.seed(20261211)
Q = []
for i in range(30):
    t = i % 3
    if t == 0:
        a, b, c, d = random.randint(12, 89), random.randint(3, 19), random.randint(5, 40), random.randint(2, 9)
        Q.append(('math', f'A shop has {a} boxes with {b} pencils each. It sells {c} pencils on Monday and then packs the rest equally into {d} bags, putting any leftover pencils in a jar. How many pencils go in the jar?', str((a * b - c) % d)))
    elif t == 1:
        p, r, y = random.randint(1000, 9000), random.choice([2, 3, 4, 5, 6, 8, 10]), random.randint(2, 4)
        v = p
        for _ in range(y): v = v * (100 + r) // 100
        Q.append(('math', f'An account starts with {p} coins. Each year it grows by {r}%, and after each year the balance is rounded down to a whole coin. What is the balance after {y} years?', str(v)))
    else:
        s, w, k = random.randint(40, 120), random.randint(2, 7), random.randint(3, 9)
        Q.append(('math', f'A train travels at {s} km/h for {w} hours, then at {s + 15} km/h for {k} hours, then returns {s // 2} km back toward the start. How many km is it from the start?', str(s * w + (s + 15) * k - s // 2)))
CODE = [
 ('run_length', 'def run_length(s: str) -> list[tuple[str, int]]  # run-length encoding: "aaab" -> [("a",3),("b",1)]', 'assert run_length("aaab")==[("a",3),("b",1)]; assert run_length("")==[]; assert run_length("abcc")==[("a",1),("b",1),("c",2)]'),
 ('is_balanced', 'def is_balanced(s: str) -> bool  # True if (), [], {} are balanced; other characters ignored', 'assert is_balanced("a(b[c]{d})"); assert not is_balanced("(]"); assert not is_balanced("(("); assert is_balanced("")'),
 ('merge_intervals', 'def merge_intervals(iv: list[list[int]]) -> list[list[int]]  # merge overlapping closed intervals, sorted output', 'assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]; assert merge_intervals([[1,4],[4,5]])==[[1,5]]; assert merge_intervals([])==[]'),
 ('roman', 'def roman(n: int) -> str  # integer 1..3999 to Roman numerals', 'assert roman(1994)=="MCMXCIV"; assert roman(4)=="IV"; assert roman(3999)=="MMMCMXCIX"'),
 ('word_freq', 'def word_freq(text: str, k: int) -> list[str]  # k most frequent lowercase words (letters only), ties broken alphabetically', 'assert word_freq("b a b c a b",2)==["b","a"]; assert word_freq("X x y",1)==["x"]; assert word_freq("c b a",2)==["a","b"]'),
 ('flatten', 'def flatten(x) -> list  # flatten arbitrarily nested lists/tuples into a flat list', 'assert flatten([1,[2,(3,[4])],5])==[1,2,3,4,5]; assert flatten([])==[]'),
 ('lcs_len', 'def lcs_len(a: str, b: str) -> int  # length of the longest common subsequence', 'assert lcs_len("ABCBDAB","BDCABA")==4; assert lcs_len("","x")==0; assert lcs_len("abc","abc")==3'),
 ('primes_upto', 'def primes_upto(n: int) -> list[int]  # all primes <= n', 'assert primes_upto(30)==[2,3,5,7,11,13,17,19,23,29]; assert primes_upto(1)==[]'),
 ('rotate', 'def rotate(m: list[list[int]]) -> list[list[int]]  # rotate a square matrix 90 degrees clockwise, return new matrix', 'assert rotate([[1,2],[3,4]])==[[3,1],[4,2]]; assert rotate([[1]])==[[1]]'),
 ('parse_duration', 'def parse_duration(s: str) -> int  # "1h30m15s" / "45m" / "10s" -> seconds', 'assert parse_duration("1h30m15s")==5415; assert parse_duration("45m")==2700; assert parse_duration("10s")==10'),
]
for n, sig, test in CODE:
    Q.append(('code', f'Write a Python function with this signature:\n{sig}\nReply with one ```python code block holding only the function (no tests, no prints).', (n, test)))
def ask(q):
    body = {'messages': [{'role': 'user', 'content': q + ('' if q.startswith('Write') else '\nEnd your reply with a line "ANSWER: <number>".')}],
            'max_tokens': 4096, 'temperature': 0}
    r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=1800))['choices'][0]['message'].get('content') or ''
ok = {'math': 0, 'code': 0}; res = []
t0 = time.time()
for kind, q, want in Q:
    out = ask(q)
    if kind == 'math':
        m = re.findall(r'ANSWER:\s*\**\s*\$?(-?[\d,]+)', out)
        got = m[-1].replace(',', '') if m else None; good = got == want
    else:
        m = re.findall(r'```python\n(.*?)```', out, re.S); good = False; got = None
        if m:
            with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
                f.write(m[-1] + '\n' + want[1] + '\nprint("PASS")\n')
            try:
                pr = subprocess.run([sys.executable, '-I', f.name], capture_output=True, text=True, timeout=20); good = 'PASS' in pr.stdout
            except subprocess.TimeoutExpired: pass
            os.unlink(f.name)
    ok[kind] += good; res.append({'kind': kind, 'q': q, 'want': want if kind == 'math' else want[0], 'got': got, 'ok': good, 'out': out[-400:]})
    print(kind, 'ok' if good else 'FAIL', want if kind == 'math' else want[0], got, flush=True)
json.dump(res, open(f'/workspace/qwen4-bench/quality/tasks-{label}.json', 'w'), indent=1)
print(f'{label}: math {ok["math"]}/30, code {ok["code"]}/10, {time.time() - t0:.0f} s')
