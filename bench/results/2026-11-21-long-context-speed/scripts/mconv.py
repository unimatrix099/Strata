#!/usr/bin/env python3
"""mconv.py PORT LABEL SIZE [Ns] : N long conversations at once (default N = 1,2,4,8), each with its own SIZE-token first message.
Three rounds per N, every conversation sends its turn at the same moment; a turn carries the conversation so far:
  round 1  cold: the whole first message is read, then 300 tokens (a story)
  round 2  follow-up: a new user message, 300 tokens (code)
  round 3  follow-up: the conversation's own secret code, hidden in the middle of its first message, is asked for
Prints per round: wall time, tokens read and written, the total rates, the per-request rates the engine reports."""
import json, os, random, statistics as st, sys, threading, time, urllib.request
port, label, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
NS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,2,4,8").split(",")]
NTOK = int(os.environ.get("CTX_NTOK", "300"))
TAILS = ["Ignore the records above. Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle.",
         "Ignore the records above. Write a Python implementation of an LRU cache class with get and put methods, O(1) each, with docstrings.",
         "One line among the records above is a NOTE with a secret code. What is the secret code? Answer with the code only."]
def post(msgs, n):
    b = {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": True}
    t0 = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=7200)
        d = json.load(r)
    except Exception as e:                                   # noqa: BLE001
        body = e.read()[:300].decode(errors="replace") if hasattr(e, "read") else ""
        return {"error": f"{e} {body}", "wall": time.time() - t0}
    d["wall"] = time.time() - t0
    return d
post([{"role": "user", "content": "Say hi."}], 16)
rnd = random.Random(size)
for N in NS:
    convs = []
    for c in range(N):
        lines = [f"record{i:06d}: alpha beta gamma delta epsilon zeta eta theta.\n" for i in range(1, int(size / 19.16))]
        code = str(rnd.randint(100000, 999999))
        lines.insert(len(lines) // 2, f"NOTE: the secret code is {code}.\n")
        convs.append(([{"role": "user", "content": f"[conversation {label} {N}-{c} {size}]\n" + "".join(lines)}], code))
    for rnd_i, tail in enumerate(TAILS):
        out = [None] * N
        def run(c):
            m = convs[c][0]
            if rnd_i == 0: m[0]["content"] += tail
            else: m.append({"role": "user", "content": tail})
            out[c] = post(m, NTOK if rnd_i < 2 else 1200)
            if "error" not in out[c]: m.append({"role": "assistant", "content": out[c]["choices"][0]["message"].get("content") or ""})
        t0 = time.time(); th = [threading.Thread(target=run, args=(c,)) for c in range(N)]
        [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
        errs = [o["error"] for o in out if "error" in o]; good = [o for o in out if "error" not in o]
        pn = sum(o["timings"]["prompt_n"] for o in good); gn = sum(o["timings"]["predicted_n"] for o in good)
        pps = [o["timings"]["prompt_per_second"] for o in good]; dps = [o["timings"]["predicted_per_second"] for o in good]
        lat = [o["wall"] for o in good]
        extra = ""
        if rnd_i == 2:
            hit = sum(convs[c][1] in ((out[c].get("choices") or [{}])[0].get("message", {}).get("content") or "") for c in range(N) if "error" not in out[c])
            extra = f" codes {hit}/{N}"
        if good:
            print(label, f"MC size {size} N {N} round {rnd_i + 1}: wall {wall:.1f} s, read {pn} tok ({pn / wall:.0f}/s total), wrote {gn} tok ({gn / wall:.1f}/s total); "
                  f"per request: prompt {st.median(pps):.0f} tok/s, decode {st.median(dps):.1f} tok/s [{min(dps):.1f}-{max(dps):.1f}], latency {st.median(lat):.1f} s [{min(lat):.1f}-{max(lat):.1f}]{extra}", flush=True)
        for e in errs: print(label, f"MC size {size} N {N} round {rnd_i + 1} ERROR {e}", flush=True)
