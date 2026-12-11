# Qwen4-35B-A3B on 2x RX 7900 XTX: everything researched and tested (2026-12-09 .. 2026-12-11)

Branch `merge-upstream-0.2.29` of the fork (upstream Niko1221/Strata 0.2.29+62 merged). Machine: 2x RX 7900 XTX (gfx1100, 24 GB each),
PCIe 3.0 x8, card 0 drives the display. Nothing here is installed or merged into `main`: that is the owner's decision.
Every number comes from a results folder under `bench/results/` (linked per section), with its scripts and raw data.

## Outcome in one table

Same benchmark for every row (`bench.py`: decode = 8 chat prompts x 2, 384 tokens, greedy, thinking on; prompts of 4.5K x 2, 18K, 36K tokens).

| Setup | Decode median tok/s | Prompts 4.5K / 18K / 36K tok/s | Prompts read correctly |
|---|---|---|---|
| Qwen3.8 Flash-Next Swift IQ3_S, production engine prod-1121c, 2 cards | 111.3 | 1,378 / 2,667 / 3,266 | yes |
| Qwen4 Balanced, `strata-q4-lite`, 1 card (the way Qwen4 runs today) | 122.2 | 2,249 / 2,152 / 1,939 | yes |
| Qwen4 UD-Q4_K_M, main engine, 2 cards, pipelined windows, gfx11 defaults | (161.6) | (4,437 / 5,602 / 6,898) | **no** - void |
| same, prompt bug fixed | 149.5 | 3,930 / 4,986 / 6,127 | yes |
| **same + research-loop settings (final)** | **191.9** | **3,958 / 6,033 / 6,778** | yes |

Final = main engine built with `-DSTRATA_GEOMETRY=q4_lite`, UD-Q4_K_M + Q8_0 MTP, layer split over both cards, `--pipeline-windows 2`,
`--spec 3 --spec-min-p 0.7 --kv int8 --prefill 6144`, env `STRATA_ATTN_LANECELL=0 STRATA_Q4_OPT=1` (plus `STRATA_PF_F16=1`, now the default).
Config: `bench/results/2026-12-11-qwen4-quality-profile-loop/config-final-6k.json`. Quality equals the Balanced pack (section 7).

## 1. Qwen4 on this machine, first look (2026-12-09)

`bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next`

- Qwen4's published `.strata` packs run on a separate program, `strata-q4-lite` (one card per process). Balanced 122.2 tok/s, Compact 161.2 tok/s
  (Compact's quality is lower, section 7).
- Profile of a q4-lite decode round: per-layer fixed cost dominates (hc 26 %, GDN 18 %, routed experts 20 %); Q4_GRAPH, ONE_STREAM, RDNA23 forced:
  no lever.
- Upstream bug found: `STRATA_HIP_FAST_DEC=1` (gfx11 default) makes Qwen3.8 Swift IQ3_S decode noise on gfx1100; set it to 0 in the Qwen3.8 config.
- The merged-engine Qwen3.8 rows of that day (120.3 tok/s, prompts 1,359 / 2,806 / 3,562) were measured with the prompt bug of section 6: void.

## 2. Two cards for q4-lite (2026-12-10)

`bench/results/2026-12-10-qwen4-two-card-summary` (plan: `docs/QWEN4_TWO_GPU_PLAN.md`), items in `2026-12-10-qwen4-*`.

| Item | Result |
|---|---|
| Replicas (one model per card) | 109 -> 201-242 tok/s total at 2+ requests; one request unchanged |
| Prompt pipeline in the server (card 0 layers 0-21, card 1 the rest) | prompts 1.35-1.76x, tokens identical, decode unchanged; built (`--pipe-front 0 --pipe-split 22`) |
| Replicas x batch slots | 1.27x at 8 requests (gate 1.5x): missed |
| Fewer kernels per decode round | ~400 fewer launches, 0 % gain: stopped |
| Plain layer-split decode in q4-lite | 57 vs 95 tok/s: host-launch bound, stopped |

## 3. Options for faster single-answer decode (2026-12-10)

`docs/QWEN4_TWO_GPU_DECODE_OPTIONS.md`, `bench/results/2026-12-10-qwen4-decode-window-cost`

- Other engines (llama.cpp layer/tensor split, vLLM TP/EP, KTransformers, PEARL/AMUSD/SwiftSpec, PipeInfer): splitting one answer over two cards
  does not make it faster when the model fits on one card; only speculation pipelined over the cards does.
- Verify-window cost on one XTX: 1 row 9.6 ms, 3 rows 14.7 ms, 8 rows 22.5 ms.
- DFlash2 block drafter: projected 1.0-1.9x, NVIDIA-only kernels; the owner put this direction aside.

## 4. Experts split over the cards (2026-12-10)

`bench/results/2026-12-10-qwen4-expert-split`: routed experts are ~15 % of a pass; a cross-card round trip costs 67-94 us, 40 per token
(2.7-3.8 ms) against at most 0.7-1.1 ms saved. A 9.6 ms pass would become 11.5-12.5 ms. Not built.

## 5. Why Qwen3.8 decodes as fast as Qwen4, and the port (2026-12-11)

`bench/results/2026-12-11-qwen38-vs-qwen4-decode`, `bench/results/2026-12-11-qwen4-main-engine-pipeline`

- Qwen3.8 costs about twice as much per verify round; it keeps up through `--pipeline-windows 2` (card 0 starts the next window on a guess while
  card 1 verifies the current one) and confidence-gated drafts (`--spec-min-p 0.7`).
- The main engine already supports the Qwen4 shape (`-DSTRATA_GEOMETRY=q4_lite`, from Unsloth's GGUF): no engine change was needed.
  Qwen3.8's `draft_vocab.bin` is reused (the two vocabularies are identical, 248,320 ids).
- Measured then: 1 card 126.8, 2 cards serial 81.7, 2 cards pipelined 161.6 tok/s. **These were measured with the prompt bug (section 6);
  re-measured: 149.5 before tuning, 191.9 after.**

## 6. Bug: the merged engine misreads prompts on gfx11 (found and fixed 2026-12-11)

`bench/results/2026-12-11-qwen4-quality-profile-loop`, section 2

- Symptom: any prompt past a few dozen tokens is misread; the model answers "your message came through garbled". Qwen4 and Qwen3.8 alike,
  one card or two. A short sanity question passes, which is why the earlier runs did not catch it. The production engine prod-1121c is not affected.
- Cause: the gfx11 default `STRATA_PF_F16=2` sends the prompt's experts to `native_h11p_kernel`. The kernel test `hip_prefill_fused_iq` fails
  it on every format pair at both compiled shapes (relative RMS 0.6-12 against FP64; the int8 kernels 0.009-0.015).
- Fix (commit 17aad4366): gfx11 discrete default `STRATA_PF_F16=1` (the `moe_f16_kq` / `native_f16_kernel` set): passes every pair at both shapes,
  prompts read correctly; about 10 % slower prompts than the broken kernel, 5 % faster than F16 off. The test now includes Qwen4's three pairs.
- Prompt-path agreement with the decode-window path (24 prompts, 32 greedy tokens): Qwen4 old default 3/24 first tokens equal, fixed 20/24;
  Qwen3.8 old default 8/24, fixed 24/24. (A KV-precision change alone gives Qwen4 22/24: Qwen4 has many near-ties on these prompts.)
- Not done: `native_h11p_kernel` itself is not fixed; not reported upstream.

## 7. Quality

Teacher-forced scoring: 16 fixed natural texts nobody under test wrote (licences, vim manual, Python stdlib, C headers), 64 windows, 16,384 tokens.

| Pack | Perplexity | Top-1 = the text | Graded questions (30 maths + 10 code with tests) |
|---|---|---|---|
| UD-Q4_K_M, main engine | 1.609 | 88.0 % | 40/40 (final config) |
| UD-Q4_K_M + STRATA_Q4_OPT=1 | 1.604 | 88.0 % | |
| Balanced, q4-lite | 1.600 | 87.9 % | 38/40 |
| Compact, q4-lite | 1.886 | 84.6 % | |

Balanced minus Q4_K_M: -0.006 nats/token, 95 % CI [-0.013, +0.001]: no difference shown. Q4_K_M and Balanced pick the same token 95.8 %.

## 8. Profile of the two-card setup (bug fixed)

- Decode: 11.5 ms per pipelined round, 2.1 tokens per round, about half of the guessed windows rolled back; a serial one-token window is 18 ms.
  Kernel time: dense Q8 projections + shared expert 29 %, routed experts 19 %, hyper-connections 16 %, attention 8.5 %, router 7.4 % (11 us a call),
  GDN 6 %, head 6 %.
- Prompt (32K): expert gate/up 24 %, hc down+silu 11 %, hc inject 11 %, attention 9 % (2.6x more with fp16 KV: the matrix-core prompt
  attention exists for int8 KV only), GDN 15 %.

## 9. Research loop (2026-12-11)

`bench/results/2026-12-11-qwen4-quality-profile-loop`, section 4; harness `scripts/drive.py`, data `data/loop-results.txt`.

| # | Idea | Result | Kept |
|---|---|---|---|
| 1 | `STRATA_ATTN_LANECELL=0` | decode +14 % (short), +33 % (32K), +34 % (131K); outputs identical | yes |
| 2 | prompt chunk 6144 (was 12288) | 18K +21 %, 36K +11 % (bench.py) | yes |
| 3 | `STRATA_Q4_OPT=1` (Qwen4 router/plan paths; new opt-in on any AMD card) | +4 %, perplexity slightly lower | yes |
| 4 | `--kv fp16` | decode +9..30 %, prompts -13 %; superseded by 1 | no |
| 5 | layer split 22 / 18 | -2 % | no |
| 6 | pipeline gate (HIT_MIN, theta 0 / 0.2, lazy chain) | within noise or worse | no |
| 7 | drafts (`--spec` 2/4, `--spec-min-p` 0.5/0.85) | worse | no |
| 8 | `STRATA_HIP_FAST_DEC=1` | no effect | no |
| 9 | prompt kernels (CPU share off, F16 K-quant gate/up) | no gain | no |
| 10 | Qwen3.8 long-context settings off, attention merge v2 off | worse | no |

Long context with the final settings' main lever (drive.py): decode after a 32K prompt 156 -> 208 tok/s, after 131K 142 -> 190 tok/s.

## 10. Qwen3.8 regression on the merged engine (with the fix)

| | Decode | Prompts 4.5K / 18K / 36K |
|---|---|---|
| prod-1121c (installed) | 111.3 | 1,378 / 2,667 / 3,266 |
| merged engine, fixed default | 103.9 | 1,340 / 2,643 / 3,369 |
| same + ATTN_LANECELL=0 | 108.3 | 1,338 / 2,646 / 3,363 |

Prompts read correctly (24/24). Keep `STRATA_HIP_FAST_DEC=0` in the Qwen3.8 config (section 1).

## Tests run

- Kernel test `hip_prefill_fused_iq` at both shapes: default (int8) and `STRATA_PF_F16=1` pass; `=2` fails every pair.
- `gfx11_extra_test`, `arch_defaults_test`: pass.
- Prompt correctness: `garble.py` (4 prompt lengths), `ppcheck.py` (24 prompts against the window path) for Qwen4 and Qwen3.8.
- Quality: teacher-forced perplexity (4 packs/settings), graded questions (3 Qwen4 configs + Balanced).
- Speed: bench.py on every final row; drive.py for each research arm; long-context decode at 32K / 131K.

## Open before a production install

- Concurrency and long multi-turn sessions on the two-card Qwen4 setup; the server's own Qwen4 setup path (the config is hand-written).
- Models come from Hugging Face, which is reachable only outside the sandbox (`/workspace/qwen4-bench/get-qwen4-gguf.sh`).
