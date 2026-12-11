# Why Qwen3.8 Flash-Next decodes as fast as Qwen4-35B-A3B on this machine

2026-12-11, 2x RX 7900 XTX, merged engine (branch merge-upstream-0.2.29). Same bench as 2026-12-09 (bench.py decode: 8 prompts x 2, 384 tokens, greedy).
`run38.sh LABEL PORT PIPELINE_WINDOWS` runs Qwen3.8; `rounds.py ENGINE_LOG` turns the engine's per-request lines into rounds
(rounds = tokens - accepted drafts).

## Result

Qwen3.8 is not faster per pass: one verify round costs it about twice what it costs Qwen4. It reaches the same tok/s because its engine
runs two verify windows at once, one on each card (`--pipeline-windows 2`). `strata-q4-lite` has no such mode.

| | Qwen3.8 Flash-Next IQ3_S, one window at a time | Qwen3.8, two windows pipelined (as configured) | Qwen4 Balanced, one card |
|---|---|---|---|
| Cards | 2 (layers 0-25 / 26-47) | 2 | 1 |
| Layers, hidden width | 48, 2560 | | 40, 2048 |
| Decode median tok/s | 67.6 | 100.0 (120.3 on 12-09) | 122 |
| ms per round | 33.6 | 21.1 (16.4 on 12-09) | about 18.2 (14.7 window + 3.5 drafter) |
| Tokens per round | 2.28 | 2.16 (2.10) | 2.11 |
| Drafts accepted / offered | 84 % | 86 % | 66 % first, 45 % second |
| Drafts offered per round | 1.52 | 1.35 | 2 (fixed) |

- Tokens per round are the same for both models (2.1-2.3).
- Qwen3.8 offers a draft only when the drafter is confident (`--spec-min-p 0.7`), so most windows are accepted whole. That is what lets the
  first card start the next window on a guess (docs/MULTI_GPU.md, "Pipeline windows"). Pipelining gives it 1.5-1.8x here.
- The 12-09 and 12-11 runs of the same config differ (120 against 100 tok/s median); the pipelined numbers vary from run to run.

## What it means for Qwen4

The same pipeline on Qwen4 would be: card 0 runs the first layers of the next window while card 1 finishes this one.
Projection (not measured): a round of 18.2 ms becomes about 11 ms when the guess holds; with the guess right in 50-70 % of rounds, 1.2-1.4x
(about 145-170 tok/s). Two things are not known and decide it:
- the cost of a plain two-card split in q4-lite with one launch thread per card (the one-thread test gave 57 against 95 tok/s);
- how often a whole Qwen4 window plus the guessed next token is right when drafts are offered only above a confidence level.
