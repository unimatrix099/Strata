# Qwen4-35B-A3B on two RX 7900 XTX: results for the production decision (2026-12-10)

Plan: `docs/QWEN4_TWO_GPU_PLAN.md`. Branch `merge-upstream-0.2.29` of the fork. Nothing is merged into `main` and
nothing is installed; that is the owner's decision. Balanced pack, MTP `--spec 2`, greedy, card 1 as the main card,
card 0 (the display card) as the second.

## In one table

| item | result | tokens | turn it on | details |
|---|---|---|---|---|
| 0 reference | both known differences are near-ties (gap 0.0003-0.10 logits, the other path's token is 2nd or 3rd) | n/a | `STRATA_DIVERGE_PROBE=1` (diagnostic) | `../2026-12-10-qwen4-two-card-item0-reference/` |
| 1 prompt pipeline in the server | **passed**: prompts 1.34-1.40x (4K), 1.66-1.69x (16K), 1.73-1.76x (32K), 1.60-1.63x for long later turns; decode unchanged | identical (11/11 server requests, 3/3 engine prompts, cancel case) | engine args `--pipe-front 0 --pipe-split 22` (`--pipe-min 2048` default) | `../2026-12-10-qwen4-pipeline-serve/` |
| 2 replicas x slots | **missed the gate** (1.27x at 8 requests, 1.5x asked; lone request -22 % at 4 slots). 2 slots per card: +14 % at 4-16 requests, lone -3 % | batch: valid but not byte-identical to a lone run (near-ties, item 0) | `"parallel": 2` in a replica config (now reaches the dev engine) | `../2026-12-10-qwen4-replicas-slots/` |
| 3 one-card decode fixed cost | **stopped at the probe**: ~400 fewer kernels per round gave 0 % | identical | nothing | `../2026-12-10-qwen4-item3-decode-fixed-cost/` |
| 4 Ultra across both cards | **stopped at the probe**: decode through the split 57 vs 95 tok/s (60 %, gate 85 %); host-launch bound. Ultra not downloaded | identical | nothing | `../2026-12-10-qwen4-item4-split-decode/` |

## Before and after (section 3 protocol)

| | before (card 1 alone) | after (pipeline on) |
|---|---|---|
| prompt 4K / 16K / 32K, engine | 1.68 / 7.32 / 15.69 s | 1.24 / 4.28 / 8.34 s |
| prompt 4K / 16K / 32K, server (chat template: 4,487 / 17,902 / 35,781 tokens) | 1.91 / 7.96 / 16.40 s | 1.36 / 4.72 / 9.33 s |
| conversation turn of ~8K new tokens after 8-16K | 4.08-4.17 s | 2.55-2.56 s |
| decode with MTP (bench.py, 8 prompts x 2, median) | 121.6 / 121.6 tok/s | 122.1 / 121.6 tok/s |
| decode right after a 16K prompt (4 requests) | 98.9-107.3 tok/s | 98.7-107.2 tok/s |
| decode per request in the mixed server test (`pipe_serve.py`, single samples) | see note | 1-6 % lower in both runs |
| prompts under 2,048 new tokens | unchanged (read by card 1 alone) | |

**Open point on decode.** The two controlled decode measurements above show no difference. In the mixed server test
(long prompts, a conversation, short prompts; one sample per request) the pipeline server's decode was 1-6 % lower
on most rows in both runs (for example turn 1: 119.8-120.8 against 112.6 tok/s twice; short prompt b: 109.6-109.9
against 102.8-104.7), including requests that do not use the pipeline. Not resolved: it may be a small real cost
(card 1 sharing the machine with a busy card 0: power, heat, memory) or the order of requests. Worth a longer
measurement before a production install.

## What the pipeline costs and where it does not apply

- Card 0 holds a second copy of the model's first 22 layers (15.8 GiB of experts on the card, 2.4 GiB pinned RAM) and
  is busy during long prompts. The display keeps the 3 GiB reserve.
- One request at a time (no `--parallel`); pictures, the Loop and DFlash2 read their prompt on card 1 alone.
- Pipeline and replicas use card 0 differently: a config chooses one.

## Effect on the Qwen3.8 production setup

None in behaviour. The changes are in `engine/src/q4lite/` (the Qwen4 engine only), in the Qwen4 parts of the server
(`terminal/serve/qwen4_kind.py`, `terminal/strata_control/qwen4_family.py`: new flags passed only when a config names
them and the engine says pipe=1 / parallel=1), and in benchmark folders. A temporary test switch in a header the
main engine shares (`rdna23_opt.hpp`) was removed again; that file is as before.

## Checks

- Python: `terminal/tests` on this branch against the commit before the work (both run here, same environment;
  failures that also fail before are environment ones: no `textual`, Windows-only code, this machine's AMD sysfs):
  before 78 failed / 5,657 passed / 30 import errors, after 78 / 5,660 / 30, the same failing tests (the list
  diff is empty). `tools/check --only py-serve`: 2,803 passed, 1 failed (`test_telemetry_adl`, AMD sysfs on this
  machine; code not touched). New test: `terminal/tests/terminal/test_qwen4_pipe_flags.py` (3 tests, pass).
- Token check of the final binary (`../2026-12-10-qwen4-pipeline-serve/check.sh`, `final-check.txt`): engine 4K / 16K /
  32K identical; server 11 / 11 identical; prompts 1.35-1.39x, 1.66-1.68x, 1.72-1.74x, later turns 1.60-1.62x.
