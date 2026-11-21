# This fork: Strata on two AMD RX 7900 XTX

This is [unimatrix099/Strata](https://github.com/unimatrix099/Strata), a fork of
[Niko1221/Strata](https://github.com/Niko1221/Strata) used in production on one PC: two AMD RX 7900 XTX (24 GB
each, PCIe 3.0 x8, one of them drives the desktop), a Ryzen 9 5950X, ROCm 7.9, the IQ3_XXS model with a 128K
context. `main` is upstream's `main` plus the changes below; everything else in the repository is upstream's.

Every number here was measured on that PC. The full record, with every try and the dead ends, is in
[docs/RESEARCH_2X_7900XTX.md](docs/RESEARCH_2X_7900XTX.md).

## What the fork adds

**30 Oct 2026: upstream 0.2.8 merged** (branch `merge-upstream-0.2.8`, 3,208 upstream commits since the 08 Oct base).
Upstream now has its own overlapped hand-off on a layer split (`STRATA_SPLIT_OVERLAP=1`, opt-in, measured by its author
on 2x RX 7900 XTX: 53 -> 70.1 tok/s, same tokens) and a switch for the drafter's stream priority on HIP
(`STRATA_MTP_HIP_PRIO=1`), so the fork's asynchronous commit, early launch and ROCm priority rows below were **dropped
in the merge** and the production config sets those two switches instead. Kept: the 96-block copy kernel, the gathered
combine, `STRATA_HIP_POST_SPLIT`, `STRATA_HIP_FRONT_FUSE` and the `STRATA_MTP_TOP2` diagnostic, re-applied onto
upstream's restructured kernels (the expert kernels' bodies are written against `VBlock` again). The merge's build,
exactness, speed and quality checks are in [The merge of upstream 0.2.8](#the-merge-of-upstream-028-30-oct).

| change | commit | measured |
|---|---|---|
| a split's commits do not wait (asynchronous commit on a two-GPU layer split) | `7b61b67` | +3.4% decode |
| card 2's window graph launched early, from a worker thread (`STRATA_SPLIT_EARLY_LAUNCH=0` turns it off) | `0419d49`, `a1d9116` | +29% decode without the pipeline, ~0 with it |
| upstream's `--pipeline-windows 2` raises card 2's `go` before its launch (without it a pipelined window timed out with the early launch) | `ef8af0c` | needed for the pipeline |
| the CPU's expert rows, the GPU's and the combine in one kernel (bit-exact; `STRATA_COMBINE_GATHER=0` turns it off) | `c45a551` | ~+0.5% |
| the pipelined draft chain's stream at the highest priority on ROCm too (before, it could share a hardware queue with card 2's windows) | `3e1b02c` | half the engine starts were ~10% slower (81-82 instead of 89-91 tok/s); now 6 of 6 fast |
| setup: on several cards the `"parallel"` note gives the measured trade-off | `bc94d9d` | - |
| HIP: the PCIe share's copy kernel launched with 96 blocks instead of 384 (a 384 x 256 launch - 48 CUs x 8 - costs 14-16 us on gfx1100 even when there is nothing to copy, which is nearly always; bit-exact, CUDA unchanged) | (this commit) | +3-5% decode (exact text), +6% over eight prompts |
| `STRATA_HIP_POST_SPLIT=1` (HIP, opt-in; on in the production config): each layer's post() - wait A and the plan's copy, then wait B, the PCIe share, wait C and the combine - as two persistent launches around the three expert kernels (12 kernels -> 5 per layer; bit-exact: the same kernel bodies run as virtual blocks) | (this commit) | +2-4% decode (exact text), +3.5% over eight prompts |
| `STRATA_HIP_FRONT_FUSE=1` (opt-in; on in the production config; needs the split): the front of each layer's FFN half fused - the top-10 and the doorbell in one launch, the shared expert on QFUSE's q8_1 bytes (no own quantize) and without its gate, which one launch then applies together with post()'s head (15 kernels -> 11 per layer; bit-exact) | (this commit) | +2.5% decode (exact text), +2.7% over eight prompts (six rounds) |
| `STRATA_MTP_TOP2=1`: a diagnostic, how often the drafter's second choice is the token a pipelined window missed (off by default) | `1ad25e4` | - |

Kept in the fork's docs: [docs/RESEARCH_2X_7900XTX.md](docs/RESEARCH_2X_7900XTX.md) (the history), the desktop-card
note in [docs/AMD_HIP.md](docs/AMD_HIP.md), the two-card sections in [docs/MULTI_GPU.md](docs/MULTI_GPU.md) and
[docs/BATCHING.md](docs/BATCHING.md), and the raw measurements with their scripts in `bench/results/2026-10-0*-*7900xtx`
and `autoresearch/`.

Dropped when the fork was rebased onto upstream's new `main` (08 Oct), because upstream had built the same thing:
the batch groups without pad rows, the server's pipeline groups and slot choice, their review fixes, and the
`STRATA_QFUSE` fix for batch windows (upstream #1139). Upstream's versions measured the same here (below).

## The production setup

**Since 11 Oct the production model is Swift 1.5 IQ3_S** (UkisAI's fine-tune of Qwen3.8-Flash-Next that thinks
shorter; installed by hand, setup does not list it): `run-swift-iq3_s.sh` with `strata-swift-iq3_s-tuned.json` - the
same tuning as below with Swift's files (the per-layer embedding table is in its shard 1). On 79 known-answer items it
scored 78 against IQ3_XXS's 75 and finished the hard ones 32% sooner (37% fewer tokens); it decodes ~4-8% and reads
prompts above 2K 16-25% slower than IQ3_XXS (bench/results/2026-10-10-iq3s-vs-iq3xxs-7900xtx). IQ3_XXS was deleted on 12 Oct to free
77 GB; back to it: `./setup.sh --setup --family qwen --model IQ3_XXS --data-dir <data>` (a 76 GB download), then the
config below.
Since 12 Oct its context is **262,144 tokens** (the model's maximum): needles 9/9 and facts 2/2 at 128K-240K, a coherent
~3,000-word report after 240K, prompts read at ~2,800-3,000 tok/s (240K: the first token after 85 s);
[bench/results/2026-10-12-262k-swift-iq3s](bench/results/2026-10-12-262k-swift-iq3s/README.md).

`strata-iq3_xxs.json` (made by `setup.py`, then tuned):

- `--gpus 1,0`: the card without the desktop runs the first stage; `--vram-reserve-mib 700 --vram-reserve-later-mib
  3072`: the desktop card keeps 3 GB free (with less, the driver moves ~20 GB of Strata's memory to system RAM and
  decoding drops to 15 tok/s - docs/AMD_HIP.md);
  since 20 Nov the later reserve is 2048 (the desktop held 0.6 GB; 1.5 GB stay free; back to 3072 for a GPU-heavy
  desktop), with `--prefill 12288`, `STRATA_PREFILL_EQUAL=1`, `STRATA_SPLIT_MTP_BATCH=1`, `STRATA_SPLIT_RING=144`:
  prompts 4.5K +9%, 18K +22%, 36K +27%, decode unchanged
  ([bench/results/2026-11-20-autoresearch-prompt-speed](bench/results/2026-11-20-autoresearch-prompt-speed/README.md));
- since 21 Nov, for long contexts: `STRATA_SCORES_THREAD=1` and `STRATA_KV_PREFETCH=1` (prompt reading: 128K +10%,
  240K +20%, a 240K prompt as fast as a 128K one), `STRATA_QSA_ROWS=1` and `STRATA_SELECT_LONG=1` (decode past 65K
  cells: the window at 240K 19.0 -> 18.2 ms; needs `engine/strata-prod-1121b`, which gives the long decode select its
  kernels on HIP); all bit-exact at the kernel level
  ([bench/results/2026-11-21-long-context-speed](bench/results/2026-11-21-long-context-speed/README.md));
- since 21 Nov (second round): `STRATA_SELECT_LONG_AT=32768` (the fused long-context select from 32K cells on;
  measured even at 32K, ahead from 48K). Not set, measured: `--conversation-cache-mib 40960 --conversation-cache-slots 8`
  for more than four 128K or two 240K conversations in turn (up to 40 GB of RAM).
- `--pipeline-windows 2 --spec 3 --spec-min-p 0.7`, `"draft_vocab": "en"`;
- `--ple-io ram` (since 09 Oct, evening): the 28.8 GB per-layer embedding table in RAM instead of read from the SSD a
  few rows per token - prompts 4K +22-29%, 32K +9-10%, exact; 15 s to load on a cold start; `ulimit -l` unlimited lets
  the engine lock it;
- `--conversation-cache-mib 16384 --conversation-cache-slots 4` (since 09 Oct): up to four conversations parked in
  RAM, so switching between long ones takes ~1 s instead of re-reading them (~55 s at 64K);
- `"env": {"STRATA_PIPELINE_DEBUG": "1", "STRATA_PIPELINE_THETA": "0.1", "STRATA_QFUSE": "1", "STRATA_PF_FUSED": "1",
  "STRATA_HIP_WMMA": "1", "STRATA_PREFILL_CPU_SHARE": "1", "STRATA_PA_FAST": "1"}` (the pipeline's gate is read only with the debug switch; `STRATA_PF_FUSED` = upstream's
  fused prompt path and `STRATA_HIP_WMMA` = its prompt attention on the matrix cores, both since 09 Oct: prompts read
  ~2-3x faster at 16K-121K, the first token at 118K after 36 s instead of 101-108; both round differently from the
  default path, checked with the long-context suite; `STRATA_PREFILL_CPU_SHARE=1` = the CPU computes a short chunk's
  non-resident experts: 1K-token reads +13-16%, the first token after 1.7 s instead of 2.0; `STRATA_PA_FAST=1` = the
  prompt attention with single FP16 q and p, +2-3.5% more on long prompts).
- since 10 Oct also `"STRATA_HIP_POST_SPLIT": "1"` and `"STRATA_HIP_FRONT_FUSE": "1"` (the FFN half of each layer as 11
  kernels instead of 23, bit-exact: decode +3.5% and +2.7%), and the engine's PCIe copy kernel at 96 blocks (+6%).
- since 10 Oct, late, `"STRATA_PREFILL_CPU_SHARE_MAX": "2048"`: the CPU share on prompt chunks below 2,048 tokens only (it was 3,072): 1K / 2K prompts keep +14.5% / +7.7%, 4K +1.5% (autoresearch/explore-261010-cpu).
- since 12 Nov (the merge of upstream 0.2.8 installed) also `"STRATA_MTP_HIP_PRIO": "1"` (the draft stream at the highest priority on gfx1100, upstream's version of the fork's ROCm priority change). Upstream's `STRATA_SPLIT_OVERLAP=1` is not set: it is a no-op beside `--pipeline-windows 2` (the engine says so at start); it only replaces the fork's hand-over in the non-pipelined mode.

The engine is `engine/strata`, built from `main` (below); production runs its copy `engine/strata-prod-1112` (the 0.2.8 merge, installed 12 Nov; the 12 Oct engine kept beside it as `strata-1012` and `strata-prod-1010`). Measured on 08 Oct with the build of `main`:

| | tok/s |
|---|---|
| one conversation, story + code (greedy, 512 tokens) | 89.5 (exact-text settings) |
| one conversation, eight prompts | 105-108 (installed config) |
| several at once, `"parallel": 8`, total at 1 / 2 / 4 / 8 requests | 71.1 / 89.3 / 133.5 / 179.6 |
| prompt reading, 4.7K tokens | ~1,100 |

Final config validated (09 Oct, evening; [the folder's "final production config" section](bench/results/2026-10-09-long-context-7900xtx/README.md)):
prompt reading 1,171 / 2,153 / 2,726 / 3,362 / 3,459 tok/s at 4K / 16K / 32K / 64K / 118K (2-3x the default path),
the first token at 118K after 35 s; recall, reasoning, long answers, 4 x 64K at once and the conversation cache all
right; decode unchanged.

Long context (09 Oct, [bench/results/2026-10-09-long-context-7900xtx](bench/results/2026-10-09-long-context-7900xtx/README.md)):
recall at 8K-127K 12 of 12, reasoning over facts spread through 34K-119K 3 of 3, ~3K-token answers after 122K of
prompt coherent at 92 tok/s, 9K-16K generated tokens coherent, a 96K-token conversation recalled - no garbage or
drift up to the 128K limit; prompt reading ~1,100-1,200 tok/s, first token after 108 s at 121K (a speed table by
prompt and output size: the folder's "Speed summary"). Several 64K conversations at once (`"parallel"` 2 and 4): every conversation right and kept apart, but slower in
all than one at a time (16.7 tok/s in all for 4). Switching between three 64K conversations: 50-58 s per follow-up without upstream's conversation cache,
0.7-1.3 s with `--conversation-cache-mib 16384 --conversation-cache-slots 4` (the same answers; 1.5-2.4 GB of RAM per
parked conversation).

## Docker (AMD)

One command: `./docker/install.sh` - it detects the GPUs (architecture, which card drives the desktop), the device
groups, the RAM (it picks the model) and an existing `Strata-data` folder, writes `.env`, builds the image, starts it
and waits until the API answers. The image runs the production setup (Swift 1.5 IQ3_S, every tuned setting as an env
var): [docs/DOCKER_ROCM.md](docs/DOCKER_ROCM.md). The detection and its `.env` were checked on this PC (identical to the
production config); the image itself has not been built here (no Docker in this environment). Its ROCm: setup.py's
pinned ROCm 7 by default. Measured here against ROCm 7.9: 10.1 not recommended (GPU memory faults with the
conversation cache, no speed gain), 7.14.1 stable but prompts ~40% slower.

## What was done 10-11 Oct (summary)

All on this PC (2x RX 7900 XTX, Ryzen 9 5950X, 128 GB). Every engine change kept the text the same as before (exact-text
runs) and passed the server smoke test.

**Decode speed (10 Oct)** - details: [autoresearch/explore-261009-ceilings/mega/README.md](autoresearch/explore-261009-ceilings/mega/README.md)

| change | gain |
|---|---|
| the PCIe copy kernel at 96 blocks instead of 384 (a 384-block launch cost 14-16 us per layer even with nothing to copy) | +6% |
| post()'s small kernels as two persistent launches around the expert kernels (`STRATA_HIP_POST_SPLIT`) | +3.5% |
| the expert pick, the CPU hand-off and the shared expert's small steps fused (`STRATA_HIP_FRONT_FUSE`) | +2.7% |

Decode over eight prompts ~106 -> ~119 tok/s (IQ3_XXS); each layer's FFN half 23 -> 11 kernels. Measured and dropped:
the expert kernels inside one persistent launch (2x slower), graph branches (-26..-30%), a first-draft rule for the
drafter, the window launch on its own thread (-2.8%).

**The CPU side (10 Oct)** - [autoresearch/explore-261010-cpu](autoresearch/explore-261010-cpu/README.md): the CPU is no
longer the bottleneck (0.2 CPU experts per layer per window: 4 layers in 5 need none); the pool's defaults are best.
Kept: the prompt CPU share on chunks below 2,048 tokens only (4K prompts +1.5%, 1-2K unchanged).

**Three models compared (10 Oct)** - [bench/results/2026-10-10-iq3s-vs-iq3xxs-7900xtx](bench/results/2026-10-10-iq3s-vs-iq3xxs-7900xtx/README.md),
the same engine and tuning, 79 known-answer items:

| | IQ3_XXS | IQ3_S | Swift 1.5 IQ3_S |
|---|---|---|---|
| items right | 75 | 76 | **78** |
| tokens on the hard set | 119,926 | -21% | **-37%** |
| time on the hard set | 839 s | 700 s | **570 s** |
| decode | - | -4% | ~-8% |
| prompts above 2K | - | -16..-25% | -16..-25% |

**11 Oct**
- Production switched to **Swift 1.5 IQ3_S** (`run-swift-iq3_s.sh`, smoke 7/7); IQ3_XXS kept (`run-iq3_xxs.sh`) - deleted on 12 Oct (77 GB freed).
- The original IQ3_S deleted (64 -> 117 GB free; IQ3_XXS's shared shard 2 untouched).
- `setup.py` installs Swift 1.5 IQ3_S (the repository pin moved to the commit that added it; its other files unchanged).
- **One-command Docker install**: `./docker/install.sh` - [docs/DOCKER_ROCM.md](docs/DOCKER_ROCM.md); the `.env` it
  writes on this PC is identical to the production config; the image itself not yet built (no Docker here).
- Docs: README's Docker pointer, FORK.md, MODELS / DETAILS / AI_SETUP (Swift IQ3_S); `.env` ignored by git.

**Claude Code on the local model (11 Oct)**: three headless sessions (bug fix, new functions with tests, a CLI with
tests) all correct in 22-60 s; the system prompt (~26,700 tokens) is cached across turns and sessions. `tools/strata-claude.sh`
sets it up per session; the server's `fit_max_tokens` and `tool_call_recovery` are on in production:
[docs/CLAUDE_CODE.md](docs/CLAUDE_CODE.md).

**Incidents:** setup without `--data-dir` moved the data folder into the repository (its default, the folder above,
is not writable here): the files were moved back and one corrupted partial download deleted; the production config
now runs an identical engine copy (`engine/strata-prod-1010`) so setup cannot overwrite the running binary.

**Open:** the first `./docker/install.sh` on the host; the host-only settings (`performance` governor,
`ulimit -l unlimited`); option C (one-chunk prompts split across both cards) not started.

## Improvements and speeds (summary, 10 Oct)

All on this PC (2x RX 7900 XTX, Ryzen 9 5950X, 128 GB, PCIe 3.0 x8, ROCm 7.9), IQ3_XXS, the production config.

**Writing answers (decode)**

| stage | speed |
|---|---|
| first install (05 Oct, the desktop card spilling memory) | 15 tok/s |
| upstream as it was (06 Oct) | 58 tok/s (story + code) |
| the fork before 10 Oct | ~97 tok/s story + code; ~106 over eight prompts |
| **now (10 Oct)** | **~119 tok/s over eight prompts** (exact-text runs: code 120, story 97) |
| 8 conversations at once (measured 07 Oct, before the 10 Oct changes) | ~185 tok/s in total (from 71) |

The 10 Oct changes (HIP only, each bit-exact - the same text - and switchable):

| change | gain |
|---|---|
| the PCIe copy kernel at 96 blocks instead of 384 (a 384-block launch cost 14-16 us per layer even when empty) | +6% |
| post()'s small kernels as two persistent launches around the expert kernels (`STRATA_HIP_POST_SPLIT`) | +3.5% |
| the expert pick, the CPU hand-off and the shared expert's small steps merged (`STRATA_HIP_FRONT_FUSE`) | +2.7% |

Each layer's FFN half is now 11 GPU kernels instead of 23. Earlier decode gains (05-08 Oct): the cards' asynchronous
hand-over (asynchronous commit, early launch) +36%; upstream's two-window pipeline, tuned, ~+8% then +3% (with the
English draft vocabulary); the drafter's stream priority (no more slow engine starts).

**Reading prompts**

| prompt | before | now | first token |
|---|---|---|---|
| 1K | 500 tok/s | ~600 tok/s | 2.0 -> 1.7 s |
| 4K | 915 tok/s | ~1,470 tok/s | 4.6 -> ~3 s |
| 32K | 1,100 tok/s | ~3,000 tok/s | 25 -> ~12 s |
| 118K | 1,120 tok/s | ~3,460 tok/s | 105 -> ~36 s |

From five of upstream's opt-in switches, adopted after quality checks (`STRATA_PF_FUSED`, `STRATA_HIP_WMMA`,
`STRATA_PA_FAST`, `STRATA_PREFILL_CPU_SHARE`, `STRATA_QFUSE`), and the 28.8 GB per-layer embedding table in RAM
(`--ple-io ram`). The 10 Oct changes are decode only.

**Quality**: no garbage or drift up to 128K (needles, facts, ~3K-token answers after 122K, 16K-token outputs, a 96K
conversation, 4 x 64K at once, the conversation cache 9 of 9); every engine change of 10 Oct gave the same text in the
exact-protocol runs and passed the server smoke 7 of 7.

**Measured, not kept** (no gain here): ROCm 10.1 (crashes) and 7.14.1 (prompts 40% slower); the shared expert on a
graph branch (-30%); draft-gate tweaks; smaller prompt chunks; a later layer split; device-side expert fetching; the
second draft branch; the expert kernels inside one persistent launch (2x slower).

Details: [autoresearch/explore-261009-ceilings/mega/README.md](autoresearch/explore-261009-ceilings/mega/README.md)
(option B, 10 Oct), [docs/RESEARCH_2X_7900XTX.md](docs/RESEARCH_2X_7900XTX.md), the long-context results in
[bench/results/2026-10-09-long-context-7900xtx](bench/results/2026-10-09-long-context-7900xtx/README.md).

## What was tested (summary, 09 Oct)

All on this PC (2x RX 7900 XTX, IQ3_XXS); the details are in the linked folders and in
[docs/RESEARCH_2X_7900XTX.md](docs/RESEARCH_2X_7900XTX.md).

**Speed, one conversation**

| test | result |
|---|---|
| upstream as it was (06 Oct) -> production `main` | 58.0 -> ~97 tok/s (story + code); 105-108 tok/s over eight prompts |
| the asynchronous commit + early launch (two cards, no pipeline: upstream's default) | 54.8 -> 74.5 tok/s, +36% |
| pipeline tuning (gate 0.1, `--spec 3 --spec-min-p 0.7`, English draft vocabulary) | ~+8%, then +3% |
| the drafter's stream priority on ROCm | before: about every other engine start ~10% slower (81-82 instead of 89-91 tok/s); after: 6 of 6 starts fast |
| tried, no gain | later layer split, upstream's gfx1151 switches, a resident head kernel, `HIP_FORCE_DEV_KERNARG`, the VRAM reserve (installed config), the second branch for the bonus token |

**Correctness of the code changes**

| test | result |
|---|---|
| exact-text runs, every change on and off | the same text in every combination |
| after the rebase onto upstream (393 commits) | the same text and speed as before |
| server smoke (facts, 4.5K prompt, Anthropic API, a cancelled stream, two turns, sampled) | 7 of 7, repeatedly |
| `tools/batch_test.py` (4 conversations against their solo runs) | as upstream: the known small drift in 2 of 4, with and without the fork's changes |
| bugs found | `STRATA_QFUSE` with `"parallel"` slots gave garbage text (upstream fixed it, #1139); half the pipelined engine starts slow (fixed here) |

**Long context, one conversation, to 128K** ([bench/results/2026-10-09-long-context-7900xtx](bench/results/2026-10-09-long-context-7900xtx/README.md))

| test | result |
|---|---|
| a code word at 8K / 32K / 64K / 127K, depths 10 / 50 / 90% | 12 of 12 found |
| facts spread through 34K / 63K / 119K, combined | 3 of 3 |
| ~3,000-token reports after 32K / 67K / 122K of prompt | coherent to the end, 101 / 95 / 92 tok/s |
| 9K-16K generated tokens (a story and a program, greedy and sampled) | no drift or garbage (the two flags were false alarms, read) |
| a conversation grown to 96K over four turns | all four codenames recalled; each turn read only its new part |
| prompt reading | 1,100-1,200 tok/s to 121K; the first token after 27 s at 32K, 51 s at 64K, 108 s at 121K |
| stability | no engine error, no GTT spill |

**Several conversations at once**

| test | result |
|---|---|
| short prompts, `"parallel": 8` | 71 / 89 / 133 / 180 tok/s in all at 1 / 2 / 4 / 8; the 8th answer after ~5 s instead of 51 s |
| 2 and 4 conversations of 64K each | all right and kept apart, no garbage; slower in all than one at a time (16.7 tok/s for 4) |
| one wrong sum (8128 for 8228) | the model's arithmetic without thinking, the same alone; with thinking on always right |

**Switching between long conversations**

| test | result |
|---|---|
| three 64K conversations, nine alternating follow-ups | without the conversation cache 50-58 s per switch; with it 0.7-1.3 s, the same answers (9 of 9) |
| its cost | 1.5-2.4 GB of RAM per parked 64K conversation |

**Not tested:** contexts above 128K, more than 4 long conversations at once, other languages than English, images.

**Use:** `"parallel"` for short-context agents; long contexts one at a time, with the conversation cache for switching
(on in the production config).

Ceilings (09 Oct, [autoresearch/explore-261009-ceilings](autoresearch/explore-261009-ceilings/README.md)): VRAM 917 GB/s
per card, PCIe 7.1 GB/s, RAM 45 GB/s; decode runs at ~17-30% of its bandwidth roofline (~938 kernels per window per
card: the launch gaps equal the bandwidth floor), prompt reading at a third of the practical compute ceiling;
`STRATA_PF_FUSED=1` read a 32K prompt +45% faster (not bit-identical, quality to check before production).

## History

| date | what | result |
|---|---|---|
| 05 Oct | installed on the two cards; the desktop card's memory spill found and fixed (`--gpus 1,0`, 3 GB reserve) | decode 15 -> 56-68 tok/s |
| 05 Oct | decode on the split: asynchronous commit, early launch | 55.0 -> 72.2 tok/s |
| 05-06 Oct | several conversations at once: pipelined batch groups, server groups | 8 at once 70.9 -> 151 tok/s |
| 06 Oct | expert parallelism, card-to-card experts, spin-waiting, kernel merging: measured, not kept | - |
| 06-07 Oct | ported onto upstream's rewritten `main`; upstream's `--pipeline-windows 2` | 92.7 tok/s; 8 at once 185.8 |
| 07 Oct | the pipeline tuned (gate 0.1, `--spec 3 --spec-min-p 0.7`), the English draft vocabulary | 96.8 tok/s |
| 07 Oct | card 2 profiled, `STRATA_QFUSE`, upstream's gfx1151 switches, layer split, VRAM reserve per card, online research | small or no gains |
| 07 Oct | a second branch for the drafter's second choice, built to a lossless rescue (branch `bonus-branch`) | no gain on this PC |
| 08 Oct | rebased onto upstream's `main` (393 new commits); duplicates of upstream's own work dropped | same text, same speed |
| 08 Oct | the drafter's stream priority on ROCm (found while preparing `pr/two-gpu-split`) | no more slow engine starts |
| 09 Oct | long-context quality and speed up to 128K | no garbage or drift; recall and reasoning all right |
| 09 Oct | the hardware ceilings and the roofline for decode and prompt reading; prompt-path switches measured | `STRATA_PF_FUSED=1` +45% on prompts (not exact) |
| 09 Oct | `STRATA_PF_FUSED=1` in production after the full quality suite | prompts 1.8-2.3x faster at 16K-121K |
| 09 Oct | `STRATA_HIP_WMMA=1` in production after a quality check | +20% more on prompts; 118K read at 3,368 tok/s |
| 09 Oct | `STRATA_PREFILL_CPU_SHARE=1` in production after a short-prompt check | 1K reads +13-16% (agent turns) |
| 09 Oct | `STRATA_PA_FAST=1` in production after a check; a 64K resident KV measured (nothing) | long prompts +2-3.5% |
| 09 Oct | `--ple-io ram` in production (the PLE table in RAM; exact) | 4K prompts +22-29%, 32K +9-10% |
| 10 Oct | option B (a persistent layer kernel) investigated; a kernel trace found the PCIe copy kernel's 384-block launch costing 12-15 us in every layer for nothing: 96 blocks on HIP | decode +6% (eight prompts, 19 of 24 faster), same text |
| 10 Oct | option B step 1: a persistent post() built (the kernel bodies as virtual blocks, bit-exact); the experts run slower inside it (42 against 20 us), so the head and tail are persistent and the experts stay kernels: `STRATA_HIP_POST_SPLIT=1` | decode +3.5% (eight prompts, 16 of 24 faster), same text; smoke 7/7 |
| 10 Oct | option B step 2: the FFN half's front fused (`STRATA_HIP_FRONT_FUSE=1`) | decode +2.7% (six rounds, 31 of 48 faster), same text; smoke 7/7 |
| 10 Oct | CPU side investigated: pool placement and task count (defaults best), the window launch on its own thread (-2.8%, dropped), the prompt CPU share's limit 3,072 -> 2,048 | 4K prompts +1.5%, 1-2K unchanged; decode: the CPU is not the bottleneck (0.2 CPU experts per layer) |
| 10-11 Oct | IQ3_S and Swift 1.5 IQ3_S compared with IQ3_XXS (speed, 79 known-answer items); production switched to Swift 1.5 IQ3_S | 78 / 76 / 75 of 79; Swift 37% fewer tokens on hard problems; smoke 7/7 |
| 30 Oct | upstream 0.2.8 merged (branch `merge-upstream-0.2.8`); the hand-over rows dropped for upstream's `STRATA_SPLIT_OVERLAP=1` and `STRATA_MTP_HIP_PRIO=1` | builds; same text as upstream (not as the 12 Oct engine: upstream's change); decode parity (110.8 vs 111.9 tok/s); smoke 7/7; known answers 79/79 (old 77/79) |
| 12 Nov | the merge installed: `main` fast-forwarded and pushed, `engine/strata-prod-1112`, `STRATA_MTP_HIP_PRIO=1` in the production config | started 12 Nov (the GPU back): `smoke.py` on the production config 7/7, 0 engine errors, decode 110-117 tok/s, 4.9K prompt 1279 tok/s; serving on 8080 |
| 20 Nov | upstream 0.2.17 (engine 0.1.63, 3,351 commits since 0.2.8; layout move `src/` -> `engine/src/`, `serve/`, `data/`, `tools/` -> `terminal/`) merged (branch `merge-upstream-0.2.17`, 13 conflicts), `main` fast-forwarded and pushed, installed as `engine/strata-prod-1120`; production config and `run-swift-iq3_s.sh` now use `terminal/serve/server.py` and the `terminal/` data paths (backups `.before-0.2.17`) | against the 12 Nov engine, two interleaved rounds: prompts 4K 1,142 -> 1,200 tok/s, 16K 2,205 -> 2,260; greedy decode median 109-116 -> 114-119; plain upstream without the fork's patches decodes 3-8% slower (106 tok/s), so the fork's changes still pay; sanity 12/12, known answers 62/63 math + 16/16 code, `smoke.py` 7/7, 0 engine errors, decode 104-120, 4.9K prompt 1330 tok/s ([bench/results/2026-11-20-merge-upstream-0.2.17](bench/results/2026-11-20-merge-upstream-0.2.17)) |
| 20 Nov | autoresearch loop on the installed 0.2.17 engine (37 fresh-server runs, no code change): five settings into the production config - `STRATA_SPLIT_MTP_BATCH=1`, `--vram-reserve-later-mib 2048`, `--prefill 12288` + `STRATA_PREFILL_EQUAL=1`, `STRATA_SPLIT_RING=144` (backup `.before-ar1120`) | prompts 4.5K 1,278 -> 1,385, 18K 2,115 -> 2,610, 36K 2,537 -> 3,232 tok/s (+9 / +22 / +27%), 112K at 3,634; decode unchanged (116); needles to 112K 12/12 ([bench/results/2026-11-20-autoresearch-prompt-speed](bench/results/2026-11-20-autoresearch-prompt-speed/README.md)) |
| 21 Nov | production release from `main` (fa698dde1): fork `main` = upstream 0.2.17 merge + the 20 Nov autoresearch reports + the Strata-HotRod audit/comparison (`bench/results/2026-11-21-hotrod-comparison`; HotRod d7f9dc4 is 15-20% slower on decode, 1.7-2x slower on prompts here and only pipelines greedy requests). No engine source change since 20 Nov: fresh build from `main` (`cmake -S engine`, gfx1100, Release, `STRATA_AMD_COMMUNITY_TUNING=ON`) installed as `engine/strata-prod-1121` (+ `engine/strata`), production config exe -> prod-1121 (backup in `/workspace/Strata-archive-20261121/config-backups`); old logs, config backups and `strata-1012` / `strata-prod-1010` archived there too | smoke 7/7, 0 engine error lines; greedy decode 116.6 tok/s, prompts 1384 (4.5K) / 3273 (36K) tok/s, GTT 24 / 18 MB; rollback: exe -> `strata-prod-1120` |
| 21 Nov | autoresearch loop on why speed falls with the context window (about 40 fresh-server runs): the QSA selection (scores + pick over one pooled key per 4 tokens) and the K/V staging grow with depth; `STRATA_SCORES_THREAD=1`, `STRATA_KV_PREFETCH=1`, `STRATA_QSA_ROWS=1` and `STRATA_SELECT_LONG=1` into the production config; new HIP kernels behind `STRATA_SELECT_LONG` (a thread-per-block decode scorer, upstream's split pick compiled for HIP), bitwise against the reference kernels (82 cases); `engine/strata-prod-1121b` installed, smoke 7/7, needles 9/9 to 236K ([bench/results/2026-11-21-long-context-speed](bench/results/2026-11-21-long-context-speed/README.md)) | prompts 128K +10%, 240K +20% (3,405 -> 4,085 tok/s); decode window at 240K -4% |
| 21 Nov | second round of that loop: the scorer and the pick of the long-context decode select fused (`qsa_block_select_long`, HIP), at most 48 scorer thread blocks, pick chunks of 1,024 blocks: scores + pick 0.57 / 0.62 -> 0.48 / 0.53 ms a window at 240K, 0.45 / 0.49 -> 0.37 / 0.41 at 128K, bitwise the same scores and ids; installed as `engine/strata-prod-1121c` with `STRATA_SELECT_LONG_AT=32768`. Several long conversations at once (1 / 2 / 4 / 8 at 128K and 240K): the time adds up, nothing more, while the conversation cache holds them all (2.9 GB each at 128K, 4.8 GB at 240K); batch slots are slower at this length. `bench/results/2026-11-21-long-context-speed` |

## The merge of upstream 0.2.8 (30 Oct)

- **Branch** `merge-upstream-0.2.8` = `main` + `upstream/main` 870aedd9 (tag v0.2.8, 29 Oct). 18 files conflicted; the
  conflicted engine files were taken from upstream and the fork's kept commits (`d0c8d6c`, `c45a551`, `e320b78`,
  `3c8980f`, `a332ef8`, `1ad25e4`) re-applied onto them. Docs and setup.py are upstream's; README keeps the fork's banner.
- **Dropped:** `7b61b67` (asynchronous commit), `0419d49` + `a1d9116` + `ef8af0c` (early launch, `STRATA_SPLIT_EARLY_LAUNCH`,
  `STRATA_SPLIT_COMMIT_SYNC`), `3e1b02c` (ROCm draft priority; upstream's `STRATA_MTP_HIP_PRIO=1`), `0b8e74e`'s
  `STRATA_PL_LAUNCH_TIMING` diagnostic, the setup notes `bc94d9d` / `022e068`.
- **Production switches added:** `STRATA_SPLIT_OVERLAP=1`, `STRATA_MTP_HIP_PRIO=1` (docker/rocm.env.example,
  docker/install.sh, the server config).
- **Also new upstream for this PC:** HIP builds default to 16-row batch windows (`STRATA_WINDOW_MAX_T`), the QFUSE
  fused q8_1 producers now divide as the separate quantiser does (#3948: `STRATA_QFUSE=1` text can differ from the
  10-12 Oct engine's by about one code per million), an opt-in exact long-prompt scorer on gfx1100
  (`STRATA_SCORES_THREAD=1`), the measured PCIe share refinement on HIP, two GPU queues at start.
- **Checks (30 Oct, the GPU back; [bench/results/2026-10-30-merge-upstream-0.2.8](bench/results/2026-10-30-merge-upstream-0.2.8/README.md)):**
  the HIP build needed three fixes (`5f80203`: upstream's `__shared__ alignas(16)` on ROCm 7.9, upstream's grouped
  lambda's new flag, the TOP2 select's place). **Exact against upstream:** the merged engine and pure upstream
  870aedd9 write the same text, with the fork's switches on or off. **Not the same text as the 12 Oct engine**, even at
  the same resident expert set (checked by matching the VRAM reserve): that is upstream's own numeric change
  (`STRATA_DEFAULTS=026`, `STRATA_COMMIT_BATCH=0`, `STRATA_FUSE_HITS=0` do not take it back). **Speed: parity**
  (8 prompts x 3 reps, two alternating rounds: 110.8 against 111.9 tok/s median, round-to-round spread ±5%).
  `smoke.py` 7/7; `batch_test.py` 4/4 identical with the exact flags (3/4 without, the known drift); the 79-item
  known-answer suite **79/79** (the installed engine 77/79 the same day) with 7% fewer tokens. The merged engine's
  automatic cache is 4 slots smaller (its binary is 53 instead of 26 MB, ~10 MiB less free VRAM at sizing).
- **Installed (12 Nov):** the branch merged into `main` (fast-forward) and pushed; `build-hip/strata` copied to
  `engine/strata` and `engine/strata-prod-1112`, the production config pointed at the copy with `STRATA_MTP_HIP_PRIO=1`
  added to its env. Started the same day once the GPU was back: `smoke.py` on the production config (port 8091, the
  7 checks) 7/7 with 0 engine error lines, decode 110-117 tok/s, the 4.9K-token prompt at 1279 tok/s; the production
  server on 8080 runs `strata-prod-1112` with the switch in its environment and answers.

## Bringing in upstream's changes

`main` follows upstream by **merging** (not rebasing): the fork's history stays as it is, and a merge shows exactly
what came in.

```
git remote add upstream https://github.com/Niko1221/Strata.git    # once
git fetch upstream
git checkout main
git merge upstream/main          # conflicts are usually in src/core/verify.cpp and src/program/generate.cpp
```

Before pushing, check on the PC:

1. Build: `python autoresearch/explore-261007-tg/bld.py strata` (the build directory `build-hip`; that script runs
   the setup's ninja), and the setup tests: `python tools/test_setup_parallel.py`.
2. Exactness: `bench/results/2026-10-05-split-decode-7900xtx/bench.py --label X --exe build-hip/strata --env
   STRATA_IQ_MT_MIN=1 --arg=--pcie-frac --arg=0 --arg=--adapt-every --arg=0` - the same text (`shas`) as the
   installed engine, and with `--env STRATA_SPLIT_EARLY_LAUNCH=0`. (Pipelined and serial windows write different
   texts on this PC; that is upstream's behaviour, not a fault.)
3. Speed: `autoresearch/explore-261007-tg/bench_many.py --label X --exe build-hip/strata` against the installed
   engine, alternating, several runs (compare `summ.py`'s ms per window: a change in which experts sit where
   changes the text and the tokens per window).
4. Server: `bench/results/2026-10-05-split-decode-7900xtx/smoke.py [CONFIG] [PORT]` (7 checks; the production config
   `strata-swift-iq3_s-tuned.json` as the argument, port 8091 by default) and `tools/batch_test.py --exe
   build-hip/strata --config strata-iq3_xxs.json --batch 4 --n 4 --extra "--layer-split 26"`.
5. Install: copy `build-hip/strata` to `engine/strata` (keep the old one beside it).

If upstream builds something this fork has, prefer upstream's version and drop the fork's (as on 08 Oct): fewer
differences, easier merges.

## Branches

- `main`: production (this page).
- `pr/two-gpu-split`: upstream's `main` plus only the measured improvements (the hand-over changes, the drafter's
  priority, setup's note, a doc section), for a pull request to upstream; two cards without the pipeline 54.8 ->
  74.5 tok/s (+36%) on its base.
- `pr/amd-split-handover`, `pr/amd-copy-combine`, `pr/amd-ffn-fusion` (on the second): the proposal for upstream in
  three pull requests, every new default HIP-only; `pr/amd-decode-speed`: the three together. Measured against
  upstream 7695859a in bench/results/2026-10-12-split-branches (two cards without pipelined windows: A about +50%;
  one card: B +3.2%, C with its switches +5.6%; two cards pipelined: C with its switches +9.0%). Not opened upstream yet.
- `bonus-branch`: the second-branch experiment (`STRATA_BONUS_BRANCH=1`), lossless, no gain; kept for reference.
- `amd-7900xtx-port`, `split-decode-speed`, `multi-agent-batch`, `hip-rocm79-alignas-fix`: earlier stages of the
  work, superseded by `main`; `old-main-2026-10-04`: the fork's `main` before 08 Oct (an old copy of upstream).
