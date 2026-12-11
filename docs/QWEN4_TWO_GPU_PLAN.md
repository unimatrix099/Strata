# Plan: faster Qwen4-35B-A3B on two RX 7900 XTX

Written 2026-12-10 for an agent that will build it. Read all of it before starting.
Everything marked "measured" was run on this machine; everything marked "estimate" was not.

## Status (2026-12-10, built)

Item 0 done (near-ties). Item 1 passed and is in the engine and the server (off by default). Item 2 missed its gate
(1.27x). Items 3 and 4 stopped at their probes. Results and the numbers for the production decision:
`bench/results/2026-12-10-qwen4-two-card-summary/README.md`.

## 1. Goal and rules

**Goal:** make Qwen4-35B-A3B (Balanced pack) faster on this machine by using both cards, without changing its answers.

**Rules**

1. **Accuracy first.** The reference is the single-card `strata-q4-lite` run of the same pack. A change is accepted
   only if its generated tokens are identical to the reference on the test prompts (section 3). A change that
   cannot be identical needs a quality measurement and the owner's OK before it is merged.
2. **Measure before building.** Every work item below starts with a probe and a go/no-go number. If the probe
   misses the number, write the result down and stop that item.
3. **Nothing changes by default.** New behaviour sits behind a flag or config key until it has passed its gate.
4. **Write down every attempt**, including the ones that failed, in `bench/results/<date>-<topic>/README.md`.
5. Commit as `unimatrix099 <unimatrix099@github.com>`. Push with `git push fork <branch>`; in this worktree
   `origin` is upstream and must not be pushed to. Do not merge into `main` and do not install into production
   (`/workspace/Strata`): **the owner decides that after seeing the results** (decision of 2026-12-10). Work
   on the branch only, and end with the results report described in section 6 so that decision can be made.

## 2. Machine, code, build

- 2x RX 7900 XTX (gfx1100, 24 GB each), PCIe 3.0 x8, no direct link between the cards. Ryzen 9 5950X, 125 GB RAM,
  ROCm 7.9. **Card 0 drives the display**: it has about 3 GB less free memory. Run it with
  `--vram-reserve-mib 3072`; put the full-model process on card 1.
- Worktree `/workspace/merge0229`, branch `merge-upstream-0.2.29` (fork `unimatrix099/Strata`).
- Engine sources: `engine/src/q4lite/`. Build:
  `PATH=/workspace/hotrod-audit/bin:/workspace/Strata/.venv/bin:$PATH /workspace/Strata/.venv/lib/python3.11/site-packages/cmake/data/bin/cmake --build build-q4lite-hip -j 24`
  (binary `build-q4lite-hip/strata-q4-lite`).
- Model files: `/workspace/Strata/Strata-data/models/qwen4-35b-a3b/` (Balanced 22.6 GB, PLE-Q4, MTP).
  Tokenizer: `/workspace/Strata/Strata-data/packs/qwen4-35b-a3b-balanced/tokenizer`.
- Server: `cd terminal && /workspace/Strata/.venv/bin/python serve/server.py --engine strata --config X.json --port P`.
  Example configs: `bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/qwen4-balanced*.json`.
- **Disk:** 279 GB free on /workspace since 2026-12-10 (the owner cleared space). Do not delete
  `/workspace/Avalon/avalon-models` or anything else of the owner's without asking.
- **Hugging Face is flaky from this machine:** on 2026-12-10 one of two requests failed to connect and the next
  one worked. Make large downloads resumable (`curl -C -` or `hf download`), retry on failure, and check the
  file against the repository's `SHA256SUMS.txt` before using it.
- **New `-v3` packs upstream** (seen 2026-12-10 in `strata-engine/Qwen4-35B-A3B-Strata`): Balanced-v3 24.87 GB,
  Compact-v3 15.26 GB. Not examined. All numbers in this plan are for the original Balanced pack (22.64 GB); keep
  using it as the baseline. Read the model card before touching v3; Balanced-v3 does not fit one card, so it
  belongs with item 4.
- Stop engines by PID. `pkill -f` kills your own shell here.
- The PLE table is not locked in RAM in this container (RLIMIT_MEMLOCK); the engine says so at start. Ignore it.

## 3. Baseline and how to measure

Single card (card 1), Balanced, MTP `--spec 2`, 1024-token prompt chunks, greedy, second (warm) run:

| | measured |
|---|---|
| Prompt 4K / 16K / 32K | 1.68 s / 7.31 s / 15.67 s (2,436 / 2,240 / 2,042 tok/s) |
| Decode with MTP | 104-122 tok/s (text dependent: acceptance 0.66-0.80 at step 1) |
| Decode plain | 90-94 tok/s |
| Two replicas, 2 or more requests | about 200-210 tok/s in total |

**Harness:** `bench/results/2026-12-10-qwen4-two-card-prompt-pipeline/run.sh` (`run.sh ref N`, `run.sh pipe N SPLIT`).
Prompts: `/workspace/qwen4-bench/pipe/p{4096,16384,32000}.ids` (repo docs, tokenized). If they are gone, rebuild
them with `terminal/tools/strata_tokenizer.py` (`Tokenizer.from_hf(..., pre="qwen35")`, venv python).
Concurrency: `bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/conc.py PORT LABEL C`.

**Protocol:** two runs in one process, report the second; at least two repetitions of each number; a difference
under 3 % is noise. Always print and diff the generated token ids against the reference.

## 4. What is already known (do not redo)

Details: `bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/README.md` and
`bench/results/2026-12-10-qwen4-two-card-prompt-pipeline/README.md`.

- **Prompt pipeline works (measured).** Card 0 runs layers [0, 22) of each chunk, card 1 the rest plus the drafter;
  state is handed over; card 1 decodes alone. 4K 1.27 s (1.33x), 16K 4.33 s (1.69x), 32K 8.45 s (1.86x), decode
  unchanged, tokens identical. It exists only as a two-process test harness (`--pipe-part a|b`).
- **Split 22 and 1024-token chunks are the best** of those tried (18/20/22/24; 512/1024/2048).
- **Single-stream decode gains nothing from a second card (measured inputs, computed result).** Decode is a chain.
  Decoding through the layer split: 53 tok/s plain against 89. Checking the drafter's second choice on the other
  card: at most +10 % before sync cost, net about zero. Draft depth 3: 81 tok/s against 104 at depth 2.
- **Expert parallelism across cards is not worth building (estimate):** experts are 20 % of a verify round and
  each layer would need two cross-card syncs.
- **Existing switches do not speed up decode (measured, single runs):** `STRATA_Q4_GRAPH=1`, `ONE_STREAM`,
  `STRATA_RDNA23=1` forced on: all within +0..5 %.
- **Batch slots on one card (measured, engine self-test `--par-test`, no MTP):** 4 slots 189 tok/s in total,
  8 slots 205, against 94 for one plain stream. But 1 of 8 prompts (4 slots) and 4 of 8 (8 slots) gave tokens
  different from the lone run.
- **Stock MTP differs from stock plain greedy** on `p4096.ids` from token 290 (plain 15756, MTP 364). On the
  short prompt `/workspace/qwen4-bench/lru.ids` they are identical.
- `STRATA_HIP_FAST_DEC` concerns Qwen3.8 only; ignore it here.

## 5. Work items, in order

### Item 0 - Pin down the reference (do this first, small)

The two divergences above mean "identical tokens" needs a precise reference before anything else is judged.

1. Reproduce: stock binary, `--ids-file p4096.ids --gen 400 --mtp ... --spec 2`; the run prints
   `DIFFERENT (first difference at token 290 ...)`.
2. Find out which it is: a near-tie in the logits (print the top-2 logit gap of the plain run at that token; a gap
   near float noise means two valid greedy paths) or a real error in the verify window / commit.
3. Do the same for the `--par-test` differences (`bench/results/2026-12-10-qwen4-two-card-prompt-pipeline/par-test-prompts8.txt`, `--parallel 4|8`).
4. **Outcome A, near-ties:** define the reference per mode (MTP run against MTP run, batch against batch) and
   add a logit-gap tolerance check to the harness so ties are reported, not failed. **Outcome B, real error:**
   write it up with a minimal reproduction; fix it if small, otherwise report upstream and keep the affected mode
   out of the later items.

Gate: a written answer for both divergences. No speed work depends on fixing them, only on knowing them.

### Item 1 - Prompt pipeline in the server (the main gain: prompts 1.3-1.9x)

Turn the harness into something the server uses. Code already there: `Q4Engine::forward_part`,
`export_state` / `import_state` (with per-chunk K/V), `set_pipe_source` in `q4_engine.cu`;
`Mixers::export_layers` / `import_layers` in `q4_mixers_fn.cu`; harness block in `q4_main.cpp` (search `pipe_part`).

**1a. Probe: one process or two?** Audit `engine/src/q4lite` for process-wide state that would stop two engines
on two devices in one process (known suspects: `attn_set_kv_format` / `attn_global_init`, `moe_init` per device,
`bw_pf_map`, static scratch in the kernels files, `static const bool` env switches keyed on the first device).
- If the list is short and fixable: one process, a second "front" engine object on card 0 driven by its own thread,
  streams passed in pinned host memory.
- Otherwise: keep two processes (the server already starts one engine per card for replicas, see
  `start_replicas` in `terminal/serve/server.py` and `serve/replicas.py`) and replace the fifo with shared memory.
- Gate: the chosen form reproduces the harness numbers within 3 % and identical tokens.

**1b. Front engine loads only layers [0, L).** Today both processes load the whole pack. Skip the trunk tensors
and experts of layers >= L on card 0 (placement order hook already exists: search `pipe_part == "a"` in
`q4_main.cpp`). Gate: card 0 uses about half the memory, all of its experts on the card, same speed.

**1c. Serve path.** Read `q4_serve.hpp` first: how a request's prompt is fed (`forward` in chunks), prefix
reuse, cancel, checkpoints. Then:
- Use the pipeline only when the new part of the prompt is long enough. Measure the break-even (expected between
  1 and 2 chunks; 4K already gives 1.33x) and set the threshold from the measurement.
- Cancel during a prompt must leave both engines in a known state (simplest: mark the front engine out of sync).

**1d. Later turns of a conversation.** After a reply card 1 holds the full state; card 0 is behind by the
generated tokens. Do NOT replay them on card 0: decode windows and prompt chunks use different arithmetic, so
the result would not be bit-identical. Instead send the state back: `export_state(0, L, what=2)` (38-55 MiB,
measured) plus the K/V cells of the generated range only (`what=1, pos_from=<end of last prompt>`) from card 1 to
card 0, then pipeline the new tokens. If the front engine is out of sync (prefix changed, cancel, another
conversation), either send the whole state of layers [0, L) (about 0.2 GiB at 16K, 0.4 at 32K) or read that prompt
on card 1 alone. Gate: a 3-turn conversation with long turns gives identical tokens to the single-card server
and each long turn is at least 1.3x faster.

**1e. Tests.** Add a test that runs `ref` and `pipe` on the three prompts and fails on any token difference, plus
the multi-turn case. Keep fp16 K/V only; refuse other `--kv` formats in pipeline mode with a clear message.

Acceptance for item 1: server config key (off by default) turns the pipeline on; 4K / 16K / 32K prompts through
the server within 5 % of 1.27 / 4.33 / 8.45 s; decode within noise of the single card; identical tokens;
multi-turn gate passed.

### Item 2 - More requests at once (target: about 350-400 tok/s in total at 8 requests)

Today two replicas stop at about 210 tok/s because the server removes `--parallel` for Qwen4.

1. **Why it is removed:** `terminal/strata_control/qwen4_family.py` `strata_parallel_ready()` asks the *installed*
   engine for `parallel` (`engine_has`), not the `exe` of the config. The built binary reports `parallel=1`
   (`strata-q4-lite --features`). Find the clean way to make the server ask the config's engine, or the
   documented switch (`STRATA_BUILD_FLAG_READY`). Do not just force the flag through.
2. **Correctness first:** item 0 decides whether the batch differences are near-ties. If they are real, stop here.
3. Measure replicas x slots with `conc.py` at 1, 2, 4, 8, 16 requests, slots 2, 4 and 8 per card. Note that slots
   run without MTP (MTP is slot 0 only), so a single request may get slower: measure it and, if so, look for the
   existing rule that keeps MTP for a lone request.
4. Memory: card 0 already has little room (1,143 of 10,240 experts in RAM with one slot); each slot needs K/V and
   state (652 MiB arena for 4 slots, 1,019 for 8, measured). Check the experts-on-card share per configuration.

Gate: at 8 requests at least 1.5x the 210 tok/s of today, a single request not slower than 5 %, tokens per item 0.
Pipeline mode (item 1) and replica mode use the second card differently; make them an explicit either/or config
choice. Switching between them at run time is out of scope.

### Item 3 - Decode on one card: fixed cost per layer (target: at least +10 % decode)

This is not a two-card item, but it is the only route to faster single-stream decode. A verify round of 3 rows
takes 15.6 ms over 40 layers (about 390 us per layer); expert reads are a small part, the rest is per-layer fixed
cost (hyper-connection reads 26 %, GDN 18 %, router and shared expert 12 %, attention 10 % in the profiled run).

1. **Probe:** count the kernels per layer in the verify-window graph (`spec_launch` path in `q4_engine.cu`) and
   measure the cost of an empty kernel in a captured graph on this card. If (kernels x empty cost) explains less
   than a third of the 15.6 ms, stop: the time is real work.
2. If it does: fuse the hyper-connection read chain for N = 2..4 rows first (the N = 1 fused kernel and the
   NVIDIA / RDNA23 fused variants in `q4_hc.cu` show the pattern; note `rdna23_exact` excludes the fused read for
   N >= 2 because its arithmetic differs, so a new kernel must keep the unfused order of operations).
3. Then GDN (`q4_gdn.cu`) and router + shared expert.

Gate per step: identical tokens, at least +3 % decode each, +10 % in total, or stop.

### Item 4 - Ultra pack across both cards (accuracy, not speed) 

Ultra (28.1 GB; picks the original's next token 97.6 % against 96.8 % for Balanced, the pack's own numbers) does
not fit one card. With the layer split from item 1 it would fit two, but then decode also crosses the split.

1. **Disk: cleared 2026-12-10** (279 GB free). Download `Qwen4-35B-A3B-Ultra.strata` (28.08 GB) from
   `strata-engine/Qwen4-35B-A3B-Strata` only after the probe in step 2 passes; check it against `SHA256SUMS.txt`.
   The repository now also lists `-v3` packs (Balanced-v3 24.87 GB, Compact-v3 15.26 GB): not examined; read the
   model card before choosing, since Balanced-v3 would not fit one card either.
2. **Probe with Balanced first (no download):** decode through the split in one process on the graph path, one
   hop per verify round (the harness measured 53 tok/s against 89, but that was the eager path, a fifo and one
   hop per token). Gate: split decode at least 85 % of single-card decode. If not, stop: Ultra would run with
   part of its experts in RAM instead, which the stock engine already does.

### Not planned

Expert parallelism across cards, second-choice verification on the other card, a larger model as drafter on
the other card (needs over 97 % agreement to pay, estimate), draft depth above 2, the GGUF `strata` engine with
`q4_lite` geometry (needs about 50 GB of disk; superseded by item 1 for prompts).

## 6. Order and expected result

| Order | Item | Gain if it passes | Size |
|---|---|---|---|
| 1 | 0 Reference | none; unblocks the gates | small |
| 2 | 1 Prompt pipeline in the server | prompts 1.3-1.9x (measured in the harness) | large |
| 3 | 2 Replicas x slots | about 1.5-1.9x total tok/s at 4+ requests (estimate from one-card self-test) | medium |
| 4 | 3 Decode fixed cost | +10 % or more single-stream decode (unknown until the probe) | medium to large |
| 5 | 4 Ultra on two cards | accuracy; disk cleared | medium |

Report after each item: the numbers against section 3, the token comparison, what was tried and dropped.

**Final report for the production decision.** When the items are done or stopped at their gates, write one
summary in `bench/results/<date>-qwen4-two-card-summary/README.md`: per item, before and after numbers on the
section 3 protocol, whether tokens are identical to the reference (and if not, exactly where and why), the flag
or config key that turns it on, and anything that would change behaviour of the Qwen3.8 production setup. The
owner reads that and then decides on merging into `main` and installing. Do neither before.
