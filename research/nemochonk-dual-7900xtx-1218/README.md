# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on 2x RX 7900 XTX

2026-12-18. Branch `nemochonk-amd-2gpu` = RubenTorney `feat/nemochonk-nano-95b` at 545158e5b (upstream PR #10138)
+ carrotciallo's HIP build commit (upstream PR #10173) + the commits described here.

## Status (2026-12-19)

Production runs commit 93b8d896e (`bin/strata-nemochonk-1219-1617`, soak-tested) through `harness/nemochonk.sh`:
peer mode, MTP on, `--mtp-head-rows 131072`, `--dense-q8 1`, `--chunk 1024`, ctx 131072, port 8080.

| Real text, 2 cards | 18 Dec first install | 19 Dec installed |
|---|---|---|
| Generation, greedy / sampled | 97 / 94 tok/s | 105.3 / 100.0 tok/s |
| Prompts, 5-27K tokens | ~1,550-1,650 tok/s | ~2,100-2,200 tok/s |
| Prompt, ~100K tokens | ~1,200 tok/s | 1,932 tok/s |
| Prompt, 244K tokens (`CTX=262144`) | 954 tok/s | 1,649 tok/s |

Sections below are in the order the work was done: first install (18 Dec), kernel investigation for generation
(18 Dec evening), long prompts, the generation kernel audit and its second pass, the soak test (19 Dec).

Open: one unexplained hang (see "Soak test and install"); the server does not start on boot; the second card's
memory clock drops under bursty load and can only be pinned from the host; `--dense-bits 6` (+12% generation,
measurable precision loss) is built and off.

## Box and model

- 2x RX 7900 XTX 24 GB (gfx1100, PCIe 3.0 x8 each), Ryzen 9 5950X, 125 GiB DDR4, ROCm 7.15 (TheRock).
  HIP device 0 drives the monitors; device 1 is free.
- Model file: `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `...-MXFP4.gguf` (59.9 GB): original MXFP4 experts,
  BF16 dense weights, MTP head embedded.

## Build

    source rocm-env.sh
    cmake -S engine/src/nemochonk -B build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DNEMOCHONK_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=$ROCM_PATH
    ninja -C build-nc strata-nemochonk nc_unit_test && ./build-nc/nc_unit_test     # ALL UNIT TESTS: PASS

## Review of the two PR branches

Read before running: the engine is a standalone binary (14K lines at the HIP PR, 28K at the engine PR head).
No process spawning, no outbound network, no dlopen. It listens only where `--host/--port` say (default 127.0.0.1).
It writes `--dump-taps` files when asked and an expert profile `<model>.eprof` next to the model (`--expert-profile off` stops that).

## Changes on this branch

1. **The engine PR head did not build with HIP** (the HIP PR is 114 commits behind it). Fixed: a stub for the CUDA
   virtual-memory API (`--elastic` reports unsupported), the IQ lookup tables for device code.
2. **Wrong output on HIP at the PR head: zero expert output in prompts.** The 64-token grouped MXFP4 expert kernels
   are WMMA code with empty bodies on HIP, but the engine chose them whenever a device reports sm >= 80, and a
   7900 XTX reports sm_110. Every VRAM expert of a prompt chunk of 32+ tokens contributed zero. `nc_unit_test`
   showed it (cos = 0.0). HIP now keeps the SIMT grouped kernels. On a 3.2K-token prompt: 266 -> 656 tok/s on one
   card, and the summary became faithful to the document.
3. `nc_unit_test` prints the name of a failing suite.
4. `--peer-reserve-gb F`: VRAM kept free on the peer card. The display card needs room for the desktop
   (with the default 0.375 GiB it sat at 99.7% VRAM).
5. `--dense-q8 1`: BF16 dense GGUF weights are re-quantized to Q8_0 at load (see below). Default off.

## Measurements

Real text through the HTTP server (`harness/bench.py`): 4 generation prompts x 256 tokens, greedy and sampled
(temp 1.0), reasoning off; prompts are fresh documentation text of about 1K / 5K / 20K tokens.

| Configuration | Greedy tok/s | Sampled tok/s | Prompt tok/s (5K-20K) |
|---|---:|---:|---:|
| 1 card (engine `--bench`, synthetic) | 39 | - | 520-750 |
| 2 cards, pipeline (`--gpus 2`), synthetic | 43 | - | 1,260-1,290 |
| 2 cards, peer (`--gpu-ids 1 --peer-device 0`) | 56.2 | 56.8 | 1,600-1,650 |
| peer + MTP | 72.1 | 68.8 | 1,470-1,570 |
| pipeline + MTP | 56.7 | 54.8 | 1,110-1,160 |
| **peer + MTP + `--dense-q8 1`** | **101.7** | **96.6** | 1,570-1,630 |
| production script (ctx 131072, peer reserve 1.5 GiB) | 97.3 | 94.2 | 1,530-1,580 |
| peer + `--dense-q8 1`, no MTP (quick bench) | 83.5 | - | 1,370-1,730 |
| peer, Unsloth UD-Q4_K_XL file, no MTP (quick bench) | 83.5 | - | 1,310-1,720 |

No effect (peer + MTP, quick bench, 71-73 tok/s each): `--peer-direct 1`, `--mtp-depth 2`, `--lookup 3`,
`--cpu-threads 8/16`.

For scale: llama.cpp (Unsloth prebuilt b13171-mix-8dc11a8, ROCm, experts in RAM + 16 GB GPU cache, untuned) gave
18-26 tok/s on the same file.

### Why `--dense-q8`

`results/profile-peer-bf16-400tok.txt`: in peer mode the token time (17.6 ms) is all GPU kernel time on the main
card, and 58% of it is the BF16 dense GEMV. That kernel already runs at 500-800 GB/s, i.e. at the card's memory
bandwidth: about 5 GB of dense weights are read per token. The LM head is another 10%, the experts 15%.
Fewer bytes is the only lever, and the engine already has a path for K-quant dense weights (int8 weights, int8
activation image). `--dense-q8` puts the BF16 dense weights of an MXFP4 file on that path; the experts are untouched.
It also frees 3.6 GiB on the main card (37% instead of 30% of the experts fit there).

### Correctness and quality

- Greedy, raw prompts, 64 tokens, against llama.cpp (`harness/greedy-cmp.py`): BF16 dense: 4 of 6 identical, the
  other two differ after 290 and 128 characters. With `--dense-q8`: 1 of 6 identical, others diverge earlier
  (Q8_0 is a different precision, so greedy text is not expected to match).
- `harness/quality.py` (30 short questions): 29/30 with BF16 dense and with `--dense-q8`.
- `harness/quality2.py` (150 generated arithmetic problems): 100/150 with both (the same categories missed).
- MTP on/off changes greedy text late (after 400-900 characters) on 3 of 4 prompts: near-tie tokens.

These are small checks. No perplexity or KL measurement was made for `--dense-q8`.

## Production

`harness/nemochonk.sh start|stop|status` (installed as /workspace/strata-prod/nemochonk/nemochonk.sh): port 8080,
peer mode with the display card as the peer, MTP on, `--dense-q8 1`, ctx 131072, sampling defaults from the model
card (temp 1.0, top_p 1.0, min_p 0.005), reasoning effort high unless the request sets it.

### Unsloth UD-Q4_K_XL

Unsloth's file (53.4 GB) also keeps MXFP4 experts and ships the dense weights quantized (5.18 GiB on the card against
5.58 GiB with `--dense-q8`). Same speed as `--dense-q8` on the ggml-org file (83.5 tok/s without MTP), 29/30 on
`quality.py`. It has no embedded MTP head (a separate MTP file exists, not tested), so the ggml-org file with
`--dense-q8` stays the production choice.

### Profile with `--dense-q8` (no MTP)

`results/profile-peer-q8-400tok.txt`: 11.4 ms of kernel time per token over both cards: Q8 dense GEMV 4.3 ms,
experts 2.6 ms (both cards), LM head 1.0 ms, about 1,000 small launches per token for the rest.

## Not done / open (as of 18 Dec; see Status for the current list)

- Fusing the small per-layer kernels: partly done (18 Dec evening), ~2-3 us per kernel removed.
- HIP versions of the 64-token grouped expert kernels: done 19 Dec ("Long prompts").
- Unsloth UD-Q8_K_XL and the separate Unsloth MTP file: not measured.
- Vision (`--mmproj`) not tested here. `--elastic` cannot work on HIP.
- Server path only handles one request at a time.

## Kernel investigation (autoresearch run, 2026-12-18 evening)

Question: where does a decoded token's time go with `--dense-q8`, and what can the kernels still give?
Raw results: `results/autoresearch-kernels/`. Harness: `harness/exp.sh`, `genbench.py`, `klcheck.py`, `harness/micro/`.

### Findings

- **The large kernels are at the card's memory bandwidth.** Per token on the main card (no MTP, 11.2 ms):
  Q8 dense GEMV 4.3 ms, LM head 1.0 ms, experts about 1.3 ms. In the engine they move 780-890 GB/s (a 7900 XTX
  has about 960 GB/s). The same GEMV on a matrix that stays in the card's cache runs 3x faster
  (`NC_BENCH_GEMV=1 nc_unit_test`), so arithmetic is not the limit: each token reads about 3.5 GB of weights that
  cannot be cached.
- **MXFP4 expert kernels: bandwidth-bound too.** Two other nibble decodes (a float table, `v_perm_b32`) were
  bit-identical and not faster (`harness/micro/expert.cpp`): each additional expert costs 4 us for 3.3 MB.
- **A kernel launch costs about 3.3 us on HIP**, however small the kernel (`harness/micro/launch.cpp`). The main
  card runs 886 launches per token; about a third of them are kernels of 1.5-6 us.
- **The peer card is 85% idle**, but a token's layers are sequential, so its bandwidth cannot be used for the
  dense weights without a round trip per layer that costs what it saves.
- Text is not reproducible across server starts even with greedy decoding (which experts sit on which device
  depends on timing), so changes were checked with unit tests and logits, not with text hashes.
- Logits, BF16 dense against `--dense-q8` on 6 prompts (`klcheck.py`): mean KL 0.0020, top-1 6/6. Two BF16 runs
  against each other: mean KL 0.0059. The Q8 dense weights are inside the engine's own run-to-run noise.

### Experiments

Generation, greedy, 4 prompts, peer mode, `--dense-q8 1` unless noted (`genbench.py`: mean tok/s of the second pass).

| # | Change | Result | Verdict |
|---|---|---|---|
| 0 | baseline | no MTP 88.2, MTP 103.3 (106.5 at 400 tokens) | - |
| 1 | `--mtp-depth 4` / `5` / `--mtp-adaptive 0` | 106.5 / 98.0 / 100.0 | within noise or worse; default kept |
| 2 | `--mtp-head-rows 131072` (drafts choose among the first half of the vocabulary) | 106.5 -> 108.6, acceptance unchanged (51%) | kept: exact, +2% |
| 2b | `--mtp-head-rows 65536` / `32768` | 108.0 (48%) / 102.6 (45%) | acceptance drops |
| 3 | fused stream write + read launch (72 fewer launches per token) | no MTP 88.3 -> 89.4 | kept: bit-identical, +1.2% |
| 4 | MXFP4 expert kernel decode variants (micro-benchmark) | no change | discarded |
| 5 | `--dense-bits 6` (dense weights as Q6_K) | no MTP 89.4 -> 99.3 | opt-in only: see below |

Full real-text bench (`bench.py`, ctx 65536, MTP on):

| Configuration | Greedy | Sampled | quality.py | quality2.py | Logit KL vs BF16 |
|---|---:|---:|---:|---:|---:|
| `--dense-q8 1` (before this run) | 101.7 | 96.6 | 29/30 | 100/150 | 0.0020 |
| + fused launch + `--mtp-head-rows 131072` | 103.8 | 100.4 | 29/30 | - | same weights |
| `--dense-bits 6` + both | 116.0 | 109.1 | 29/30 | 100/150 | 0.0246 (top-1 5/6) |

`--dense-bits 6` is a real trade: 12% more speed for a logit KL twelve times that of Q8 (one of six prompts at
0.11, one top-1 change). The small task checks do not see it. The encoder is plain round-to-nearest; ggml's
error-searching Q6_K encoder would do somewhat better.

### What is left

- More launch fusions of the same kind (GDP conv + recurrence + norm: 64 launches; MoE memset / adds / norm:
  about 60; ReLU into the GEMV: 32). Measured value: about 2 us per removed launch, so about 0.3 ms (3%) for all.
- Fewer bytes is the only large lever: a proper Q6_K/Q5_K encoder with a real perplexity measurement, or a
  smaller LM head for the verify pass (not exact).

## Long prompts (19 Dec)

Question: why do prompts slow down with length (1,600 tok/s at 5-27K, 1,208 at 125K, 954 at 244K), and why is the
base rate below Qwen 3.8's on the same cards.

### Profile

`NC_PREFILL_TIMING=1` prints per 1,024-token chunk how long each stage takes (it syncs the stream at stage ends, so
totals are about 50% above an untimed run and the second card's clocks drop; use it for attribution only).
`rocprofv3 --kernel-trace` on a one-shot run (`harness/prof-pp.sh`, `profsum.py`) gives undistorted kernel time.

- The DSA indexer scores every earlier key for every new token and then selects the top 2,048: 34 ms per chunk at
  the start, 809 ms at 240K. This is the whole slowdown with length. About 60% scoring, 40% selection.
- The grouped MXFP4 expert kernels were 48% of the main card's kernel time and 100% of the peer's.
- The MTP block ran in full over every prompt token (60-110 ms per chunk) although only its K / V / indexer-key
  cache entries are kept.
- Three kernels that run on tensor cores on Nvidia (indexer scores, both grouped expert stages) had empty bodies
  on HIP, so the SIMT fallbacks ran.

### Changes (all on by default on a gfx11 build; each has an env switch for A/B)

| Change | Switch | Effect |
|---|---|---|
| `nc_wmma_hip.hpp`: nvcuda::wmma BF16 fragments on `v_wmma_f32_16x16x16_bf16`, enabling the sm_80 indexer score kernel | `NC_HIP_WMMA=0` | 125K: 1,168 -> 1,211 |
| `k_dsa_sample_topk`: cut-off from every 16th score, one pass collects ~2x topk candidates, exact select among them, full radix select as fallback | `NC_IDX_SAMPLE=0` | 125K: 1,211 -> 1,292 |
| MTP block with no output wanted only appends its caches | `NC_MTP_KVONLY=0` | 125K: 1,292 -> 1,377 |
| `k_mxfp4_w1/w2_g11_grouped`: one wave per 32 weight rows x up to 64 tokens, weights decoded straight into the matrix operand, whole 64-byte lines loaded into registers | `NC_G11_EXPERTS=0` | 125K: 1,377 -> 1,854 |
| second stage writes a scratch row per task, `k_w2_gather` sums per token (no float atomics) | `NC_W2_GATHER=0` | neutral here; kept, costs 126 MB per card |

The expert kernel needed two attempts. The first register-only version made stage 1 2.4x faster and left stage 2
unchanged: this model's experts are 768 -> 4,096 -> 768, so stage 2 reads 32 weight rows exactly 2,048 bytes apart
(and activation rows 8,192 apart) and the lanes' lines evict each other. Loading a full line per lane at once took
stage 2 from 6.0 to 1.6 ms per 200 experts (`NC_BENCH_EXPERT=<dev> nc_unit_test`).

### Result (real text, peer mode, MTP on, `--dense-q8 1`)

| Prompt | Before | After |
|---|---|---|
| 5-27K tokens, ctx 131072 | ~1,600 tok/s | ~2,100-2,180 tok/s |
| 125K tokens, ctx 131072 | 1,208 tok/s (103 s) | 1,903 tok/s (65 s) |
| 125K tokens, ctx 262144 | 1,168 tok/s | 1,854 tok/s |
| 244K tokens, ctx 262144 | 954 tok/s (255 s) | 1,649 tok/s (148 s) |

Generation is unchanged (102 / 97 tok/s). A fact hidden in the middle of the text was recalled in every run.

### Checks

- `nc_unit_test`: all pass. New: sampled top-k against the scores themselves (random and 99%-ties rows), grouped
  matrix kernels against SIMT (cos 1.0), gather stage against the atomic stage (identical).
- Last-token logits, old kernels vs new, 4 prompts of 400-20K tokens (`harness/klcheck2.py`): top-1 the same on
  4/4, mean KL 0.0047 against 0.0015 for old vs old. On the one prompt above noise, three old and three new runs
  gave old-old 0.002-0.008, new-new 0.006-0.019, old-new 0.001-0.027: the new path is inside run-to-run variation,
  which may itself be somewhat larger now (three runs each, not enough to say).
- `quality.py`: 29/30, as before.
- One 125K request hung (no answer in an hour) in an A/B run with `NC_IDX_SAMPLE=0`; the same configuration
  completed on the next start. Not reproduced, cause unknown.

### Left

- After the change the main card is ~70% busy during prompts: dense GEMMs (hipBLASLt) 35% of its kernel time, the
  top-k attention `k_mqa_attn_mqa16` 13% (its tensor-core version uses another API and is still off on HIP), experts 21%.
- The peer card runs the same expert kernels 2.4x slower than the main card because its clocks drop on bursty load
  (mclk 772 vs 1,249 MHz); `power_dpm_force_performance_level=high` on the host would fix that, sysfs is read-only here.
- Prompt chunks are not pipelined across the two cards.

## Generation kernels: audit (19 Dec)

Question: is token generation running generic kernels on the 7900 XTX, and can custom ones do better.

Kernel trace of 200 generated tokens (`harness/prof-gen.sh`, `profsum2.py`), main card, no MTP, 9.5 ms of kernel
time per token (11.25 ms wall untraced = 88.9 tok/s):

| Part | ms/token | Launches | State |
|---|---|---|---|
| Dense Q8_0 GEMV (`k_kquant_gemv`) | 4.3 | 171 | native `v_dot4_i32_iu8` (sudot4); ~820 GB/s cold, 2,390 GB/s when the matrix fits the cache: memory-bound |
| LM head (same kernel) | 0.96 | 1 | 890 GB/s: memory-bound |
| MXFP4 experts, 1 token (`k_mxfp4_w1/w2_*_batched`) | 0.97 | 56 | 370-550 GB/s; portable nibble decode on HIP (CUDA has a `prmt.b32` table decode) |
| Stream read/write + norm, router, attention, GDP, copies | ~3.3 | ~650 | hand-written, small |

With MTP on: 8.5 ms/token, 650 launches, experts 1.2 ms (grouped kernels, 2-4 tokens).

Tried, all measured end to end with `genbench.py` (baseline 88.9 no MTP, 107.0 MTP, +-0.5):

| Attempt | Result |
|---|---|
| Matrix-instruction (WMMA) expert kernels at 1-8 tokens (`NC_BENCH_EXPERT`, `NC_BX_G/NC_BX_C`) | 2.4x slower than SIMT at 1 token, still slower at 8. Agrees with public results (llama.cpp #27952, bitsandbytes #2145): WMMA pays from batch ~8 up |
| MXFP4 decode with `v_perm_b32` + `v_dot2_f32_bf16`, no conversions (`harness/g11-mxfp4-dot.patch`) | correct (unit tests), kernel time unchanged, 88.7 / 106.5 tok/s: no gain, not kept |
| Issuing a lane's four weight loads before the first product | -1.2% no MTP: not kept |
| `ROC_ACTIVE_WAIT_TIMEOUT` 200 / 2000, `HIP_FORCE_DEV_KERNARG=0`, `DEBUG_CLR_BATCH_CPU_SYNC_SIZE`, `GPU_MAX_HW_QUEUES=8` | no change (`GPU_FLUSH_ON_EXECUTION=1`: 3x slower) |
| hipGraph for kernel chains (`harness/graph.cpp`) | works on ROCm 7.15; 3.4 us per kernel in a graph vs 3.7 eager at 60 kernels: the cost is per kernel on the card, not host launch time |

Reading: 5.3 of 11.25 ms per token are weight reads at 85-93% of the card's bandwidth; most of the rest is
650-890 kernels per token at ~3 us each plus experts whose time does not follow their arithmetic. Custom arithmetic
does not move generation; fewer bytes (`--dense-bits 6`, +12%) or fewer kernels (fusion, ~2-3 us each) do.

## Generation kernels: second pass, per-kernel (19 Dec)

The audit above was not convincing on one point: experts read at 370-550 GB/s while the dense kernel was called
memory-bound. This pass measures each top kernel on its own.

**Ceiling.** `harness/bw.cpp` (a kernel that only reads a 2 GB buffer): 918-935 GB/s on both cards, any load width.
**Dense Q8_0 GEMV.** `NC_BENCH_COLD=<dev> nc_unit_test` cycles through pools of matrices larger than the 96 MB cache at
every shape generation uses: time = ~3.3 us + bytes / 896 GB/s for all eight shapes (2.5 MB to 856 MB). That is 96% of
the read-only ceiling; the low GB/s of small matrices is the fixed per-kernel cost.
**Experts.** `harness/benchx1.sh` (five cold experts a call, per-kernel time from a trace, repeatable to 2%): stage 1
12.9 us, stage 2 21.0 us for 7.9 MB each. With the arithmetic removed stage 2 still took 17.3 us: its lanes read 16
bytes each from four different 64-byte lines, four lanes to a line, one line after the other. With a lane owning
whole lines (four loads issued together) the read-only time is 12.0 us (the ceiling) and the full kernel 16.2 us;
with the `v_perm_b32` + `v_dot2_f32_bf16` decode on top, 14.2 us (stage 1: 11.7 us). The decode alone had done
nothing because the kernel was waiting on its reads.

| Change | Kernel time | Generation (no MTP / MTP) |
|---|---|---|
| baseline | stage 1 12.9 us, stage 2 21.0 us | 88.9 / 107.0 tok/s |
| whole-line reads in stage 2 (batched + grouped) + table decode with paired BF16 dot | 11.7 us, 14.2 us | 90.0 / 108.5 tok/s |

Kept (unit tests pass, `quality.py` 29/30, full bench 105.9 / 97.5 tok/s, 60K-token recall OK). Not bit-identical to
the previous kernels: the paired dot rounds differently.

Tried and not kept in this pass:

| Attempt | Result |
|---|---|
| Router top-k in one wave, registers only (llama.cpp `topk_moe` pattern) | bit-identical, 21.5 us vs 9.8: this model needs a sigmoid for all 512 experts |
| Router top-k, keys by 256 threads then selection in one wave (1 barrier instead of 20) | bit-identical, 8.8 us vs 9.8: not worth the code |
| Stream kernel with one barrier and no load after it | bit-identical, 7.6 us vs 7.8 |
| Router gate held as BF16 (all 36 F32 linears are BF16-exact) | kernel 12.9 -> 8.2 us, generation unchanged (89.9 / 108.0) |

Per-kernel table: `harness/ktable.py <trace dir> <tokens>`.

## Soak test and install (19 Dec)

Reason: during the indexer A/B (`results/ab128-indexer.txt`) one 125K-token request with `NC_IDX_SAMPLE=0` never
returned (client gave up after an hour); the same configuration completed on the next start. Not reproduced since,
cause unknown, nothing was captured from the stuck process (no debugger in the container).

`harness/soak.sh` starts the candidate binary with the production arguments on port 8090 and runs `harness/soak.py`:
64 requests back to back (short generations and prompts of ~5K, ~25K, ~60K and ~100K tokens, greedy and sampled,
reasoning on and off), each with a deadline of about four times its expected time, each long prompt carrying a
hidden code that must come back. On a timeout it stops, leaves the server up and records thread states and GPU use.

Result on 93b8d896e (`results/soak-93b8d896e.txt`): 64/64 good in 1,014 s, no timeout. Prompts 1,870-2,190 tok/s
from 4K to 119K tokens, generation 72-123 tok/s, slowest request 63.3 s (119K-token prompt).

Two faults of the first attempt were in the script, not the engine: a 124K-token target came out above the 131K
context on dense text (the server answered 400, correctly), and a reasoning request was given 64 tokens.

Installed after the pass. Rollback: `ln -sfn strata-nemochonk-1218-1941 bin/current`, then `nemochonk.sh stop`
and `start`.

## Tools added on 19 Dec

| Tool | What it measures |
|---|---|
| `NC_PREFILL_TIMING=1` (engine env) | per prompt chunk, time by stage (attribution only: it syncs the stream) |
| `harness/prof-pp.sh`, `profsum.py` | kernel trace of one real-text prompt, time by kernel and card |
| `harness/prof-gen.sh`, `ktable.py` | kernel trace of N generated tokens, per-kernel table |
| `harness/longctx.py` | one long real-text prompt with a hidden code: prompt speed, generation after it, recall |
| `harness/klcheck2.py`, `klpair.py` | last-token logits, old vs new prompt kernels, with run-to-run noise |
| `NC_BENCH_COLD=<dev> nc_unit_test` | dense Q8_0 GEMV on cold weights at every shape generation uses |
| `NC_BENCH_EXPERT=<dev>`, `NC_BENCH_EXPERT1=<dev>`, `harness/benchx.sh`, `benchx1.sh` | grouped and single-token expert kernels |
| `harness/bw.cpp` | read-only VRAM bandwidth of a card |
| `harness/graph.cpp` | eager launches vs a captured hipGraph for chains of tiny kernels |
| `harness/warm.cpp` | background load that keeps a card's clocks up (used to show the peer's clock drop) |
| `harness/soak.sh`, `soak.py` | the soak test above |

## Unsloth quants: UD-Q4_K_XL and UD-Q3_K_XL (19 Dec)

Source: https://unsloth.ai/docs/models/mistral-5-nemochonk and the file headers (`harness/unsloth/gguf_hdr.py`
reads a GGUF header locally or over HTTP range requests).

| File | Experts | Dense | Head / embedding |
|---|---|---|---|
| ggml-org MXFP4 (ours) | MXFP4 (original) | BF16, Q8_0 at load with `--dense-q8` | same as dense |
| UD-Q8_K_XL 58.0 GB | MXFP4 | BF16 | BF16 |
| UD-Q4_K_XL 53.4 GB | MXFP4 | Q8_0 | Q8_0 |
| UD-Q3_K_XL 49.9 GB | 43 tensors MXFP4; 13 `ffn_down_exps` IQ3_S / IQ3_XXS (blocks 3-8, 25-37) | Q6_K (GDP k / v, shared-expert and dense FFN) + Q8_0 (q, output, gate, latent up / down, indexer) | head Q5_K, embedding Q6_K |
| UD-IQ3_XXS 41.4 GB, UD-Q2_K_XL 38.3 GB | mostly / all IQ2-IQ3, Q2_K, Q3_K | Q6_K + Q8_0 | Q5_K |

No UD file carries the MTP head (separate `mtp-...-Q8_0.gguf`, 3.5 GB, downloaded, not used).

Precision, against the original weights (BF16 dense, MXFP4 experts). "ours" = `--logits-batch` (new engine option:
full next-token logits every 64 tokens of 16 texts: code, technical, prose, maths, de / fr / ro / es / zh / ja; 355
records) compared with `harness/unsloth/klcmp.cpp`. "llama" = `llama-perplexity --kl-divergence` of Unsloth's
llama.cpp build on the same text.

| Configuration | Tool | Mean KL | Same top token |
|---|---|---|---|
| original twice (noise) | ours | 0.0008 | 98.9% |
| `--dense-q8 1` (production) | ours | 0.0014 | 99.7% |
| UD-Q4_K_XL | ours | 0.0013 | 98.9% |
| `--dense-bits 6` | ours | 0.0043 | 96.6% |
| UD-Q4_K_XL | llama | 0.0023 | 97.7% |
| UD-Q3_K_XL | llama | 0.0102 | 95.6% |
| Unsloth's published: UD-Q4_K_XL / UD-Q3_K_XL | theirs | 0.0016 / 0.0081 | 98.3% / 96.3% |

(The earlier 6-prompt `klcheck.py` figure for `--dense-bits 6`, 0.025, was a small-sample overestimate.)

Speed (generation, `genbench.py`):

| Configuration | Engine | tok/s |
|---|---|---|
| production (MXFP4 + Q8 dense), MTP / no MTP | ours | 108.5 / 90.0 |
| `--dense-bits 6`, MTP / no MTP | ours | 117.3 / 101.5 |
| UD-Q4_K_XL, no MTP | Unsloth llama.cpp b13171-mix-8dc11a8 | 28.6 |
| UD-Q3_K_XL, no MTP | Unsloth llama.cpp b13171-mix-8dc11a8 | 30.6 |

Findings:

- UD-Q4_K_XL is production's configuration in another container: same formats, same precision, same speed in our
  engine (18 Dec), and no embedded MTP head. Nothing to gain.
- UD-Q3_K_XL does not load in our engine: "unsupported GGUF expert quant pair (MXFP4_BLK, IQ3_S)". 13 layers have an
  MXFP4 first matrix and an IQ3 second one; the engine has an MXFP4 path (BF16 activations) and a K-/I-quant path
  (int8 activation images), not a layer that mixes them.
- Not worth adding: its dense part is about the size of `--dense-bits 6` (3.0 GB + a 0.55 GB head against 3.1 + 0.66),
  generation is bound by those bytes, and the 3-bit matrices are 4% of the expert bytes; expected speed is that of
  `--dense-bits 6` within a percent or two. Its loss is 4.4x UD-Q4_K_XL's on llama's tool; `--dense-bits 6` is 3.3x
  on ours, with a similar top-token drop (2-3 points). So it would be no faster and no more precise than the
  option already built.
- Unsloth's llama.cpp build runs these files at 28-31 tok/s here (experts in RAM with a 16 GB GPU cache, the
  settings of `harness/llama-ref.sh`), 3.5x below our engine.
- Worth borrowing later: Unsloth's choice of which dense tensors stay at 8 bits (table above). Our 6-bit option
  requantises every dense tensor by round-to-nearest without calibration. The GDP input projections are stacked
  into one matrix here, so a per-tensor mix needs the stack split or a mixed-row format.
