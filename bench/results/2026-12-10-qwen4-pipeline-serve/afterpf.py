#!/usr/bin/env python3
"""afterpf.py PORT LABEL: decode speed right after a long prompt (16K fresh, 384 tokens, greedy, thinking off) x 4"""
import json, sys, urllib.request
port, label = sys.argv[1], sys.argv[2]
for rep in range(4):
    txt = "".join(f"record{i:06d}: alpha beta gamma delta epsilon zeta eta theta.\n" for i in range(1, 16000 // 17))
    b = {"messages": [{"role": "user", "content": f"[after {rep}]\n" + txt + "Write a long story about one of these records."}], "max_tokens": 384, "temperature": 0, "seed": 1, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    t = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))["timings"]
    print(label, "prompt %.2f s" % (t["prompt_ms"] / 1000), "decode %d tokens %.1f tok/s" % (t["predicted_n"], t["predicted_per_second"]), flush=True)
