#!/usr/bin/env python3
"""pipe_serve.py PORT LABEL : the server test of the layer pipeline (plan item 1).
Long prompts (4K / 16K / 32K, twice each, fresh), a 3-turn conversation whose turns are long documents (prefix reuse on),
and two short decode prompts.  Greedy.  Writes LABEL.json (texts + timings) next to this file; compare two labels with --diff A B."""
import json, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == "--diff":
    a, b = (json.load(open(os.path.join(HERE, f"{x}.json"))) for x in sys.argv[2:4])
    bad = 0
    for k in a["text"]:
        same = a["text"][k] == b["text"].get(k)
        bad += not same
        print(f"{k:12s} {'IDENTICAL' if same else 'DIFFERENT'}  prompt {a['prompt_ms'][k]/1000:7.2f} s -> {b['prompt_ms'][k]/1000:7.2f} s"
              f" (x{a['prompt_ms'][k]/max(1e-9,b['prompt_ms'][k]):.2f})  decode {a['tps'][k]:6.1f} -> {b['tps'][k]:6.1f} tok/s")
    print("ALL IDENTICAL" if not bad else f"{bad} DIFFERENT"); sys.exit(1 if bad else 0)
port, label = sys.argv[1], sys.argv[2]
def post(messages, n, cache):
    b = {"messages": messages, "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": cache, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600)
    d = json.load(r)
    return d["choices"][0]["message"].get("content") or "", d["choices"][0]["message"].get("reasoning_content") or "", d["timings"]
out = {"text": {}, "prompt_ms": {}, "tps": {}, "prompt_n": {}}
def rec(k, msgs, n, cache):
    c, rc, t = post(msgs, n, cache)
    out["text"][k] = rc + "\n---\n" + c; out["prompt_ms"][k] = t["prompt_ms"]; out["tps"][k] = t["predicted_per_second"]; out["prompt_n"][k] = t["prompt_n"]
    print(label, k, "prompt_n", t["prompt_n"], "prompt %.2f s" % (t["prompt_ms"] / 1000), "decode %.1f tok/s" % t["predicted_per_second"], flush=True)
    return rc, c
post([{"role": "user", "content": "Say hi."}], 16, False)
for n in (4000, 16000, 32000):
    for rep in range(2):
        txt = "".join(f"record{i:06d}: alpha beta gamma delta epsilon zeta eta theta.\n" for i in range(1, n // 17))
        rec(f"pf{n//1000}k-{rep}", [{"role": "user", "content": f"[pf {n} {rep}]\n" + txt + "Summarize in one sentence."}], 48, False)
docs = [open(os.path.join(HERE, "../../../docs", f), encoding="utf-8").read() for f in ("DETAILS.md", "AMD_HIP.md", "MULTI_GPU.md")]
msgs = []
for i, (d, q) in enumerate(zip(docs, ("What are the three most important numbers in this document?", "How does this relate to the first document?", "Summarize all three documents in five bullet points."))):
    msgs.append({"role": "user", "content": "Document:\n" + d[:26000] + "\n\n" + q})
    rc, c = rec(f"turn{i+1}", msgs, 160, True)
    msgs.append({"role": "assistant", "content": c})
rec("decode-a", [{"role": "user", "content": "Write a Python implementation of an LRU cache class with get and put methods, with docstrings."}], 256, False)
rec("decode-b", [{"role": "user", "content": "Explain how a refrigerator works to a 12-year-old, in about 300 words."}], 256, False)
json.dump(out, open(os.path.join(HERE, f"{label}.json"), "w"), indent=1)
