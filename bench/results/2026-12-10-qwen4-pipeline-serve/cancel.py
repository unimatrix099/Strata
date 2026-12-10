#!/usr/bin/env python3
"""cancel.py PORT: a pipelined 32K prompt abandoned after 3 s (the client goes away), then the same requests as pipe_serve.py's conversation; the texts must equal single.json's."""
import json, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); port = sys.argv[1]
def post(messages, n, cache, timeout=3600):
    b = {"messages": messages, "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": cache, "chat_template_kwargs": {"enable_thinking": False}}
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=timeout))
    return (d["choices"][0]["message"].get("reasoning_content") or "") + "\n---\n" + (d["choices"][0]["message"].get("content") or ""), d["choices"][0]["message"].get("content") or ""
txt = "".join(f"record{i:06d}: alpha beta gamma delta epsilon zeta eta theta.\n" for i in range(1, 32000 // 17))
try:
    post([{"role": "user", "content": "[cancel]\n" + txt + "Summarize."}], 48, True, timeout=3)
    print("the long request finished before the timeout: no cancel tested"); sys.exit(2)
except Exception as e:
    print("long request abandoned:", type(e).__name__, flush=True)
time.sleep(8)
ref = json.load(open(os.path.join(HERE, "single.json")))["text"]
docs = [open(os.path.join(HERE, "../../../docs", f), encoding="utf-8").read() for f in ("DETAILS.md", "AMD_HIP.md", "MULTI_GPU.md")]
msgs, bad = [], 0
for i, (d, q) in enumerate(zip(docs, ("What are the three most important numbers in this document?", "How does this relate to the first document?", "Summarize all three documents in five bullet points."))):
    msgs.append({"role": "user", "content": "Document:\n" + d[:26000] + "\n\n" + q})
    full, c = post(msgs, 160, True)
    same = full == ref[f"turn{i+1}"]; bad += not same
    print(f"turn{i+1}", "IDENTICAL" if same else "DIFFERENT", flush=True)
    msgs.append({"role": "assistant", "content": c})
print("ALL IDENTICAL" if not bad else f"{bad} DIFFERENT"); sys.exit(1 if bad else 0)
