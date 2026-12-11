# Qwen4-35B-A3B on the main engine with pipelined decode windows over two cards

> **Correction (same day, ../2026-12-11-qwen4-quality-profile-loop):** these runs used the gfx11 default `STRATA_PF_F16=2`, which reads every prompt
> longer than a few dozen tokens wrong. The prompt speeds below are void and the decode numbers were measured on misread prompts.
> Re-measured with the fix: decode 149.5 tok/s, prompts 3,930 / 4,986 / 6,127; after the research loop 191.9 tok/s, 3,958 / 6,033 / 6,778.

2026-12-11, 2x RX 7900 XTX (PCIe 3.0 x8), branch merge-upstream-0.2.29. Same benchmark as every earlier Qwen4/Qwen3.8 row
(bench.py: decode 8 prompts x 2, 384 tokens, greedy, thinking on; prompts 4.5K x2, 18K, 36K).

## What runs

- Engine: the main `strata` program (the one that runs Qwen3.8 Flash-Next), built for AMD with the Qwen4 shape:
  `cmake -S engine -B build-hip-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGPU_TARGETS=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd -DHIP_PLATFORM=amd
  -DCMAKE_PREFIX_PATH=/opt/rocm -DSTRATA_AMD_COMMUNITY_TUNING=ON`. No code change.
- Model: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M (2 shards) + MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (get-qwen4-gguf.sh, SHA-256 checked),
  converted per docs/QWEN4_35B.md (convert.sh: trunk view, pack, MTP runtime). Not the Balanced `.strata` pack.
- Drafter vocabulary subset: Qwen3.8's `mtp/rt/draft_vocab.bin` copied into `mtp-rt/` (the two vocabularies are identical, 248,320 of 248,320 ids).
- Settings: Qwen3.8 production config with the Qwen4 files (runq4.sh): layer split auto (card 0 layers 0-19, card 1 20-39 + head),
  `--spec 3 --spec-min-p 0.7 --kv int8 --pipeline-windows 2`, env as Qwen3.8 (incl. STRATA_HIP_FAST_DEC=0). config-pipe-262k.json is the full config.

## Results

| Setup | Decode median (mean) tok/s | ms / round | tokens / round |
|---|---|---|---|
| main engine, one card, no drafter | 86.5 | | |
| main engine, two cards, no drafter | 55.9 | | |
| main engine, two cards, drafter, one window at a time | 81.7 (82.8) | 24.8 | 2.04 |
| main engine, one card, drafter | 120.9 (122.4) | 16.1 | 1.96 |
| main engine, one card, drafter + vocab subset | 126.8 (128.0) | 15.3 | 1.95 |
| main engine, two cards, pipelined, drafter | 143.0 (147.9) | 13.3 | 1.94 |
| **main engine, two cards, pipelined, drafter + vocab subset** | **161.7 / 161.6 / 161.3 (164.4-164.9)**, three runs | 11.9 | 1.92 |
| same, drafter forced onto card 0 (STRATA_MTP_STAGE0=1) | 141.4 | 13.8 | 1.92 |
| reference: strata-q4-lite, Balanced pack, one card (2026-12-09) | 122.2 (128.0) | about 18 | 2.11 |

Prompts, pipelined config at 262K context (pipe-262k): 4.5K 4,437 tok/s, 18K 5,602, 36K 6,898 - against Balanced on strata-q4-lite
2,249 / 2,152 / 1,939 and its two-card prompt pipeline 1.35-1.76x of that. All experts resident at 262K.

Pipeline statistics (best config): 3,217 windows, 3,052 launched on a guess, 1,288 used, 1,764 rolled back, 147 below the gate.

## Not checked

- Quality: UD-Q4_K_M is a different 4-bit quantisation from Balanced (Balanced picks the original's next token 96.8 % of the time, per its card);
  Q4_K_M was not scored. Every run gave the same correct answer to the sanity question; no further quality test.
- Token identity of the pipelined loop vs its serial loop (the engine documents it as identical up to CPU rounding) was not compared here.
- Several concurrent requests, long multi-turn sessions, and the server's Qwen4 setup path (configs here are hand-written).
