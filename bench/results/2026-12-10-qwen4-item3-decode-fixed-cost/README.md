# Item 3: decode on one card, fixed cost per layer - stopped at the probe (2026-12-10)

Plan: `docs/QWEN4_TWO_GPU_PLAN.md`, item 3. Card 1, Balanced, MTP `--spec 2`, greedy.

## Probe

1. **Empty-kernel cost in a captured graph** (`emptyk.hip`, card 1): 2.85 us per kernel for chains of 500-2000
   empty or tiny kernels (3.4 us at 100).
2. **Kernels per verify round** (`rocprofv3 --kernel-trace`, 512-token prompt, 200 tokens, last 2.35 s = the drafted
   decode, 103 rounds): 1,969 kernels per round (verify window plus drafter). Top counts per round: fwht128 331,
   k_s8f_split 365, hc_norm 90, hc_down_act 87, hc_mix 87, hc_inject 84, router 40, GDN 30 x 5 kinds. The
   hyper-connection read runs as its unfused chain here. 1,969 x 2.85 us = 5.6 ms of a 18.5-19 ms round (29 %), under
   the plan's one-third line already.
3. **Direct test: fewer kernels, same work.** The engine has a fused hyper-connection read for 1-16 rows (the
   RDNA2/3 path, `hc_read_fused_f_rdna23`), gated to the RX 7900 XT and 6700 XT. A test switch lets the 7900 XTX use it
   (`STRATA_RDNA23=1 STRATA_RDNA23_XTX=1`, off by default; HIP reports the XTX with 48 compute units). The fused read
   is then taken for the 3-row windows (checked with a debug print, since removed):

   | `lru.ids`, 400 tokens | MTP decode | verify per round | plain decode | tokens |
   |---|---|---|---|---|
   | stock | 122.43 tok/s | 15.0 ms | 92.63 | reference |
   | RDNA23 + XTX switch | 122.36 | 15.0 ms | 92.67 | identical |
   | same + STRATA_RDNA23_EXACT=1 | 122.06 | 15.1 ms | 92.88 | identical |

   About 400 fewer kernels per round and no change: on this card the kernels queue ahead of the GPU in eager mode,
   so the launch count is not what limits decode; the time is the kernels' own work.

## Decision

Stopped (gate: fewer kernels must give at least +3 % per step). Fusing more of the chain (GDN, router + shared
expert) removes launches, which this test shows are already hidden. A gain would need less work per layer (memory
traffic of the trunk weights per round), which is outside this plan.

Kept: `STRATA_GRAPH_NODES=1` (prints the node count of a captured verify window; diagnostic). The XTX test switch was
used for this measurement only (commit 1f94369d8) and removed again afterwards: it touched
`engine/include/strata/core/rdna23_opt.hpp`, which the main `strata` engine (Qwen3.8) also uses, and it gave nothing.
