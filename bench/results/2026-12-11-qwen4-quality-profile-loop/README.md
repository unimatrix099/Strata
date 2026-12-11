# Qwen4-35B-A3B on the main engine: quality, a prompt bug, profile, research loop, Qwen3.8 check

2026-12-11, 2x RX 7900 XTX (PCIe 3.0 x8), branch merge-upstream-0.2.29, main engine built with `-DSTRATA_GEOMETRY=q4_lite` (build-hip-q4),
unsloth UD-Q4_K_M + Q8_0 MTP, layer split over both cards, `--pipeline-windows 2` (setup: ../2026-12-11-qwen4-main-engine-pipeline).

## Summary

1. **Bug found and fixed: the merged engine read every prompt longer than a few dozen tokens wrong, on Qwen4 and on Qwen3.8.**
   The gfx11 default `STRATA_PF_F16=2` sends the prompt's experts to `native_h11p_kernel`, which is wrong on the RX 7900 XTX at both compiled shapes
   (kernel test against FP64: relative RMS error 0.6-12 on every pair, the int8 kernels 0.009-0.015). The model answers "your message came through garbled".
   Fix in this commit: the gfx11 default is now `STRATA_PF_F16=1` (the other F16 kernel set, which passes every pair at both shapes).
   The production engine (prod-1121c) does not have the bug; it came with the 0.2.29 merge.
   **Every prompt-speed number measured on the merged engine before this fix is void**, and so is the earlier 161.6 tok/s decode
   (its prompts were misread; corrected: 149.5), and the merged-engine Qwen3.8 numbers of 2026-12-09.
2. **Quality: UD-Q4_K_M equals Balanced.** Perplexity on 16,384 teacher-forced tokens of fixed natural text 1.609 vs 1.600 (difference within noise),
   graded questions 40/40 vs 38/40. Compact is clearly worse (1.886).
3. **Speed after the research loop** (same bench.py protocol as every earlier row):

| Setup | Decode median tok/s | Prompts 4.5K / 18K / 36K tok/s |
|---|---|---|
| strata-q4-lite, Balanced, one card (today's way, 2026-12-09) | 122.2 | 2,249 / 2,152 / 1,939 |
| main engine, two cards, pipelined (prompt bug fixed, no other change) | 149.5 | 3,930 / 4,986 / 6,127 |
| **final config (config-final-6k.json)** | **191.9** | **3,958 / 6,033 / 6,778** |
| final with `--prefill 8192` | 195.0 | 3,950 / 5,402 / 6,420 |

   Final = the bug fix + `STRATA_ATTN_LANECELL=0` + `STRATA_Q4_OPT=1` + `--prefill 6144`: decode 1.57x today's, prompts 1.8x / 2.8x / 3.5x.
   Long context (drive.py, decode after the prompt): 32K 156 -> 208 tok/s, 131K 142 -> 190 tok/s (lane-cell switch alone).
4. **Qwen3.8 still works** on the rebuilt merged engine (prompts read correctly, 24/24 first tokens as the reference) at production speed:
   decode 103.9-108.3 vs prod-1121c 111.3, prompts 1,340 / 2,643 / 3,369 vs 1,378 / 2,667 / 3,266. Not installed.

## 1. Quality

Teacher-forced scoring (`scripts/build_corpus.py`, `scripts/analyze.py`): 16 fixed texts that no model under test wrote (GPL-3, LGPL-2.1, GFDL-1.3,
MPL-2.0, four vim user-manual chapters, six Python stdlib modules, two C headers), 4 windows each (prompt 384..2304 tokens, the next 256 tokens forced) =
16,384 scored tokens. Main engine: force_check.py `score --path prompt` (FP32 head, every window's logits); strata-q4-lite: `--jobs` (top-256 logits + lse).

| Pack | Perplexity (all) | code | prose | Top-1 = the text's token |
|---|---|---|---|---|
| UD-Q4_K_M, main engine, int8 KV | 1.6092 | 1.3061 | 1.9826 | 88.01 % |
| UD-Q4_K_M + STRATA_Q4_OPT=1 | 1.6036 | 1.3021 | 1.9749 | 87.98 % |
| Balanced, strata-q4-lite | 1.5996 | 1.3034 | 1.9631 | 87.93 % |
| Compact, strata-q4-lite | 1.8864 | 1.6708 | 2.1297 | 84.61 % |

Paired per item: Balanced - Q4_K_M = -0.0060 nats/token, 95 % CI [-0.0133, +0.0008] (no difference shown); Q4_OPT - Q4_K_M -0.0035 [-0.0068, -0.0003];
Compact +0.159 [+0.110, +0.215] worse. Same argmax Q4_K_M vs Balanced 95.8 %, vs Compact 88.9 %. (data/perplexity.txt)

Graded questions (`scripts/tasks.py`: 30 seeded arithmetic word problems with exact answers, 10 Python functions run against tests; greedy, through the server):
Q4_K_M with the bug 0/30 + 2/10 (the model said the prompt was garbled), fixed 30/30 + 10/10, final config 30/30 + 10/10; Balanced 30/30 + 8/10
(a wrong LCS recurrence; a signature copied without its colon). (data/tasks.txt)

## 2. The prompt bug

- Found by the graded questions; reproduced on the engine without the server (`scripts/garble.py`): 19 and 55-token prompts fine, 685 and 4,328 garbled;
  one card and two cards alike; the window path (`--short-read 100000`) fine.
- Bisect: `STRATA_GFX11_WMMA_DEFAULTS=0` fixes it; of the 8 switches only `STRATA_PF_F16=0` does. Default value is 2 = `native_h11p_kernel` (128-token pair
  FP16 WMMA). The kernel test (`hip_prefill_fused_iq`, this commit adds Qwen4's three pairs) fails it on every pair at Qwen4's shape and at
  Flash-Next's (IQ4_XS / IQ4_NL rel RMS 2.5, Q4_K / Q5_1 0.69, Qwen4 Q4_K / Q5_K 0.60, Q5_K / Q6_K 1.3, IQ4_XS / Q5_K 11.9); `STRATA_PF_F16=1` and the
  int8 kernels pass every pair (0.009-0.015, equal to the int8-rounded model).
- Prompt-path agreement with the window path (`scripts/ppcheck.py`, data/ppcheck.txt): Qwen4 old default 3/24 first tokens the same, fixed 20-21/24
  (the window path with only its KV precision changed scores 22/24: Qwen4 has many near-ties on these prompts); Qwen3.8 old default 8/24, fixed 24/24.
- Fix: include/strata/core/gfx11_extra.hpp, `STRATA_PF_F16` "2" -> "1" (gfx11_extra_test updated, passes; arch_defaults_test passes). The gfx1151 Windows
  table (arch_defaults.cpp) keeps 2: not testable here.
- Cost: prompts about 10 % slower than the broken kernel (Qwen4 6K: 4,414 -> 3,925 tok/s), 5 % faster than F16 off.

## 3. Profile (two cards, pipelined, fixed)

Decode (drive.py, 6 chat prompts x 384 tokens, STRATA_DECODE_TIMING): 11.5 ms per window, 2.1 tokens per window, about half of the speculative windows
rolled back; a serial one-token window is 18 ms. Kernel time per component (rocprofv3, data/decode-kernel-profile.txt): dense Q8 projections + shared
expert 28.8 %, routed experts 19.2 %, hyper-connections 15.7 %, attention 8.5 %, router 7.4 % (11 us per call: the generic top-10 router; the Qwen4
256 x 8 router is behind STRATA_Q4_OPT, off on the XTX), GDN 6.1 %, head 5.6 %.

Prompt (32K, STRATA_PREFILL_TIMING, data/prefill-profile-32k.txt): expert gate/up 24 %, hyper-connection down+silu 11 %, inject 11 %, attention 9 %,
GDN 8 % + recurrence 7.5 %. With fp16 KV the attention is 2.6x slower (948 vs 361 ms): the matrix-core prompt attention exists for int8 KV only.

## 4. Research loop

Harness: `scripts/drive.py` (the engine's serve protocol directly; decode 6 prompts x 384 tokens, fresh 4K / 16K / 32K prompts; outputs hashed),
one arm per run (`scripts/run.sh`, loop1-5.sh), data/loop-results.txt. Baseline twice: 175.9 / 178.5 decode, prompts 3.9K / 4.8K / 6.0K, outputs
identical between runs. Noise about 1.5 % decode, up to 5 % on the 32K prompt.

| # | Idea | Result | Kept |
|---|---|---|---|
| 1 | `STRATA_ATTN_LANECELL=0` (the gfx11 lane-cell decode attention off) | decode 176 -> 200.9 (+14 %), 32K 156 -> 208 (+33 %), 131K 142 -> 190 (+34 %); outputs identical; prompts unchanged | yes |
| 2 | prompt chunk size | 8192: 16K +11 %; 6144: 16K +21 %, 32K +9 %; 4096 / 3072 better at 16K+ but split the 4K prompt (-9 % / -25 %) | 6144 |
| 3 | `STRATA_Q4_OPT=1` (the Qwen4 router / plan paths, new opt-in on any AMD card) | +4 % on top of 1 (200.9 -> 208.8); not bitwise, perplexity slightly lower (above) | yes |
| 4 | `--kv fp16` | decode +9 % (short) to +30 % (131K), prompts -13 %; superseded by 1 (int8 + 1 is faster and keeps prompts) | no |
| 5 | layer split point 22 / 18 (auto = 20) | 174.9 / 174.0 | no |
| 6 | pipeline gate: HIT_MIN 0.35 / theta 0 / theta 0.2 / lazy chain | 168.7 / 204.5 / 203.7 (vs 200.9, within noise) / 177.5 | no |
| 7 | drafts: `--spec 2` / `4`, `--spec-min-p 0.5` / `0.85` | 169.4 / 174.9 (199.9 with 1), 171.2 / 176.0 | no |
| 8 | `STRATA_HIP_FAST_DEC=1` | 177.6, outputs identical (no effect on this model) | no |
| 9 | prompt kernels: CPU share off, F16 K-quant gate/up (`PF_F16_KQ=1`) | no change / decode -4 % | no |
| 10 | Qwen3.8's long-context settings off (KV prefetch, select-long, QSA rows, scores thread), attention merge v2 off | 175.8 / 165.0 / 174.3 | no |

Final config checked: bench.py (table above), graded questions 40/40, prompt-path agreement 20/24 (data/ppcheck.txt), the sanity answer.

## 5. Qwen3.8 regression (merged engine rebuilt with this commit, Swift IQ3_S, its production settings)

| | Decode | Prompts 4.5K / 18K / 36K | Prompts read correctly |
|---|---|---|---|
| prod-1121c, installed (2026-12-09) | 111.3 | 1,378 / 2,667 / 3,266 | yes (garble.py) |
| merged engine, old default | 136.4 | 1,382 / 2,792 / 3,571 | **no** (8/24) |
| merged engine, new default | 103.9 | 1,340 / 2,643 / 3,369 | yes (24/24) |
| same + ATTN_LANECELL=0 | 108.3 | 1,338 / 2,646 / 3,363 | yes |

The old default's faster decode came from misread prompts (shorter answers). The lane-cell switch is neutral for Qwen3.8 (within noise), so it is set
in the Qwen4 config only, not as a default.

## Not done / open

- Not installed, main not merged (owner's decision). The Qwen4 server path still needs a config by hand (config-final-6k.json).
- Concurrency and multi-turn not measured on this setup.
- `native_h11p_kernel` itself is not fixed, only no longer the default on gfx11; not reported upstream yet.
- The fast prompt attention exists for int8 KV only; an fp16-KV version would allow fp16 KV without the prompt cost (not needed after idea 1).
