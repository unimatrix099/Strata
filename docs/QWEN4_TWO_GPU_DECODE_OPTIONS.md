# Qwen4-35B-A3B: faster token generation with two cards — options

> Outcome of this investigation (what was built, measured and kept): [QWEN4_TWO_GPU_RESULTS.md](QWEN4_TWO_GPU_RESULTS.md).

2026-12-10. Investigation only; nothing here is built. Machine: 2× RX 7900 XTX, PCIe 3.0 x8, Balanced pack on `strata-q4-lite`.
Sources: measurements on this machine (marked **measured**), the engine source, and other engines' docs, pull requests, model cards and papers
(marked **claimed**: their numbers, not checked here; arxiv.org was unreachable, papers were read through the Hugging Face mirror, some only as search snippets).

## Summary

1. Splitting one answer across two cards does not make it faster, here or in any engine found. The second card helps one answer only through speculation, and only with a drafter that needs token ids alone. The Qwen4 drafters that exist (MTP, DFlash2) both need the target model's hidden states, so they cannot run ahead on the other card.
2. The largest lever found is on one card: the DFlash2 block drafter (7 drafts per pass) with a wider verify window. Upstream has it for NVIDIA only; the AMD build has stubs. Wide windows are cheap on the XTX (measured below). Projected 1.0× (chat prose) to 1.5–1.9× (code, maths), if the acceptance its model card claims holds here.
3. With that drafter in place, the second card can add a pipelined second window (estimate: 15–25% at best, on text where whole blocks are accepted).
4. For several requests at once, replicas remain the answer (205–242 tok/s total, already measured).

## Measured on this machine

Verify-window cost on one XTX (`--bench-window`, `STRATA_Q4_GRAPH=1 STRATA_Q4_ONE_STREAM=1`, 4K prompt, 12 windows each; script `/workspace/qwen4-bench/gen2/win.sh`):

| Rows in window | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| ms per window | 9.6 | 13.0 | 14.7 | 19.2 | 17.4 | 19.2 | 22.5 | 29.7 | 46.3 |

- About 7.7 ms is fixed; each extra row costs about 1.9 ms up to 8 rows. (4 rows costing more than 5 is repeatable and not explained.)
- Today: window of 3 (1 sure token + 2 MTP drafts), MTP 3.5 ms per round, acceptance 0.66 / 0.45 → 2.11 tokens per 18.2 ms ≈ 116–122 tok/s.
- So speed is set by tokens accepted per round. 8 rows all accepted would be 355 tok/s.
- Earlier results that still hold: layer-split decode over both cards 57 against 95 tok/s; MTP with 3 drafts gives no gain (third draft accepted 25%).

## What other engines do

| Engine / work | What it does with several cards | One answer faster when the model fits on one card? |
|---|---|---|
| llama.cpp `--split-mode layer` | Contiguous layers per card | No (claimed: within 1% of one card) |
| llama.cpp `--split-mode tensor` (PR #19378) | Splits weights, 2 all-reduces per layer | No for this model class: Qwen3.5-35B-A3B 141 against 206 tok/s on 2× RTX 4090, PCIe 4.0 x16 (claimed); helps dense unquantised models (1.6×) |
| vLLM tensor parallel | Same idea | No: Qwen3-Coder-30B-A3B 168 → 164 tok/s over PCIe (claimed, snippet) |
| vLLM / SGLang / DeepSeek-V3 expert parallel | Experts spread over cards, all-to-all per layer, InfiniBand/NVLink | Throughput at large batch only |
| KTransformers expert deferral | Low-score experts added one layer later so two devices overlap | Up to 1.45× when experts sit on the CPU (claimed); changes the output; here one layer is ~0.2 ms, less than a round trip to the other card |
| Fiddler, MoE-Infinity, HOBBIT, pre-gated MoE | Expert offload, caching, prefetch | Only when the model does not fit |
| llama.cpp / ExLlamaV3 draft-device options | Place the drafter on another card | Placement only; draft and verify still alternate |
| PEARL, AMUSD, SwiftSpec, DSI, "Speculative speculative decoding" | Drafter runs ahead on its own card while the target verifies | 1.3–2× over ordinary speculative decoding (claimed), all with a separate small draft model that needs only token ids; SwiftSpec and SGLang's roadmap say drafters fed by target hidden states are not supported |
| PipeInfer, Speculative Pipeline Decoding | Target cut into layer stages, several tokens in flight | PipeInfer 1.5–2.15× over pipeline-split speculative runs on clusters (claimed); the two-stage form has no wall-clock result and needs a trained predictor |
| LayerSkip, Kangaroo, SWIFT, CLaSp | Early layers of the model as its own drafter | 1.3–1.7× over plain decode (claimed); MTP already gives 1.28× here; LayerSkip needs fine-tuning |
| SGLang / llama.cpp DFlash2 for Qwen4 | Block drafter, 7 drafts in one pass, verify 8 rows | Yes, on one card (next section) |

No small Qwen4 model exists on Hugging Face (only 35B-A3B), so there is no token-only draft model to run ahead on the second card.

## Option A — DFlash2 drafter on AMD (one card)

- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`, 790 MB, Apache-2.0, 5 layers, reads target layers 19/23/27/31/35. GGUF conversions exist for llama.cpp (`--spec-type draft-dflash2`).
- In this engine: `q4_dflash2_bw.cu` and the 16-node tree are NVIDIA-only (tensor-core kernels); the HIP build fails `--draft-model` at load. No DFlash2 pack is published in `strata-engine/Qwen4-35B-A3B-Strata`.
- Claimed tokens per verify round (model card, SGLang, 8-row window, greedy): MT-Bench 3.0, HumanEval 4.9, MBPP 4.8, MATH 5.4, GSM8K 5.8, pooled 4.66.
- Claimed on one Intel Arc B70 with llama.cpp: 4 drafts beat 7 because each extra row brings other experts in; code 1.43×, maths 1.77×, prose 0.87×, agentic 1.06× against plain decode.
- Projection with this machine's window costs, 8 rows, drafter assumed 3 ms: 3.0 tokens → 118 tok/s; 4.66 → 183; 4.9 → 192; 5.8 → 227. Today 116–122.
- Risk: prose may gain nothing; the drafter's cost on the XTX is a guess; the port is a large job (drafter kernels without tensor cores, taps, pack conversion).

Gate before any port: measure acceptance and speed on this machine with mainline llama.cpp (HIP build), the Qwen4 GGUF and the DFlash2 GGUF, on our own prompts (code, agent, chat). Go only if tokens per round ≥ 3.5 on the prompts that matter. Cost: ~21 GB download, a llama.cpp build, no engine work.

## Option B — second card on top of A: pipelined second block

- Upstream's NVIDIA path already chains a second DFlash2 block from the first block's drafts.
- Card 0 runs layers [0,22) of window k+1 (the chained block) while card 1 runs layers [22,40) of window k. The front/back split, state formats and second engine exist from the prompt pipeline (`q4_pipe.hpp`); each card gets its own launch thread, which avoids the one-thread limit of the split-decode test.
- Pays only when window k is fully accepted; otherwise window k+1 is thrown away and the front card's K/V rolled back.
- Estimate, not measured: 15–25% on code and maths, about nothing on prose. Decide after A, from the measured share of fully accepted blocks.

## Option C — second card verifies alternative branches

- Card 0 verifies a window that starts with the runner-up draft, so a wrong first draft still yields tokens.
- Needs both cards at the same state after every round (re-run or ship K/V and recurrent state each ~20 ms).
- Upstream keeps its own 16-node tree off by default even on NVIDIA. Estimate ≤ 10%. Not recommended.

## Not worth pursuing here

- Tensor or expert parallelism for one answer: measured slower elsewhere on a link 4× faster than ours, and 57 against 95 tok/s here.
- Expert deferral across cards: changes the output and the per-layer round trip costs more than the layer.
- Early-exit self-drafting: needs a trained head, and competes with an MTP head that already exists.
- MTP run-ahead on card 0: MTP needs the hidden state of the last accepted token; drafts made without it are the third and fourth in the chain (25% accepted and lower).

## Also seen (one card, small)

- Suffix-lookup drafts (`--lookup`) are off by default on the XTX and the server does not pass the flag for Qwen4. Useful for output that repeats the prompt (code edits). Not measured.

## Sources

- llama.cpp: docs/multi-gpu.md, PR #19378, docs/speculative.md — github.com/ggml-org/llama.cpp
- vLLM expert-parallel deployment doc; SGLang issue #27462 and PR #12586
- DeepSeek-V3 (2412.19437), PipeInfer (2407.11798), DSI (2405.14105), SwiftSpec (2506.11309), PEARL (2408.11850), Speculative speculative decoding (2603.03251), Speculative Pipeline Decoding (2605.30852), LayerSkip (2404.16710), Kangaroo (2404.18911), SWIFT (2410.06916), CLaSp (2505.24196) — read via huggingface.co/papers
- AMUSD: github.com/BradMcDanel/AMUSD; KTransformers: kvcache-ai.github.io/ktransformers
- Model cards: huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2, huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF
