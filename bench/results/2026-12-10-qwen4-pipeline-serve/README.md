# Item 1: the prompt pipeline in the engine and the server (2026-12-10)

Plan: `docs/QWEN4_TWO_GPU_PLAN.md`, item 1. Balanced pack, MTP `--spec 2`, greedy, 1024-token chunks, card 1 runs the
model and decodes, card 0 (the display card) runs layers [0, 22) of prompt chunks.

## How to turn it on

Engine flags (off when absent): `--pipe-front 0 --pipe-split 22`, optional `--pipe-min 2048` (a prompt whose new part
is shorter is read by card 1 alone) and `--pipe-front-reserve-mib 3072` (memory kept free on card 0). In a server config
put them in `args`; the server passes them only when the configured engine reports `pipe=1` in `--features`
(`terminal/serve/qwen4_kind.py`, `qwen4_family.STRATA_PIPE_FLAGS`), and drops them with its usual line otherwise.
fp16 K/V, one slot (no `--parallel`) and no Loop only; the engine refuses the other combinations at start.

## What was built

- **1a, one process (passed).** Two engines on two cards in one process. Audit of process-wide state: the only blocker
  was the rope table pointer in `q4_attn.cu` (one pointer for the process; now one per card; the kernel library under it
  was already per card). Other globals are per-card arrays, mutexes, counters or environment switches that are the same
  for both cards. `q4_pipe.hpp` runs the front engine on its own thread; the bytes go through an anonymous pipe in the
  format of the two-process harness, so `Q4Engine::set_pipe_source` is unchanged.
- **1b, front loads only its layers: not done.** The front loads the whole trunk and puts experts in layer order
  (layers [0, 22) first): 9,093 experts on card 0 (15.8 GiB), 1,147 in pinned RAM (2.4 GiB), all of its own layers on
  the card. Loading less would save RAM and start time, not speed; left for later.
- **1c, serve path.** `q4_serve.hpp`: a prompt whose new part has at least `--pipe-min` tokens goes through the front;
  the chunk loop is unchanged. Cancel mid-prompt: the front is stopped, the pipe closed, and nothing resident is reused
  (card 1 never took over the state of layers [0, 22)).
- **1d, later turns.** When the new part starts mid-conversation and card 0 is behind (card 1 decoded the last answer),
  card 1 sends the state of layers [0, 22) at that position plus only the K/V cells card 0 lacks
  (`export_state(0, 22, ..., 3, front_pos)`); card 0 sets its position (`Q4Engine::set_sequence`) and imports it. Card 0
  never reads generated tokens again. If card 0 holds another conversation, all K/V of [0, start) is sent.
- **Cancel (tested, `cancel.py`):** a pipelined 32K prompt abandoned by its client after 3 s; the server cancelled it
  mid-prompt (0 tokens after 4 s). The 3-turn conversation sent next was identical to the card-1-alone run.
- **1e, tests.** `check.sh` (engine ref vs one-process pipeline on 4K / 16K / 32K, then the server test; exit 1 on any
  difference); `terminal/tests/terminal/test_qwen4_pipe_flags.py` (flags passed only to an engine with pipe=1).

## Results

**Engine, one process** (`--pipe-part one`, second of two runs; `../2026-12-10-qwen4-two-card-prompt-pipeline/one-*.txt`):

| prompt | card 1 alone | two processes (harness) | one process | tokens |
|---|---|---|---|---|
| 4K | 1.68 s | 1.27 s | 1.24 s | identical |
| 16K | 7.32 s | 4.33 s | 4.28 s | identical |
| 32K | 15.69 s | 8.45 s | 8.34 s | identical |

**Server** (`pipe_serve.py`, `single.json` / `pipe.json`): every one of the 11 requests identical.

| request | card 1 alone | pipeline | |
|---|---|---|---|
| 4K prompt (4,487 tokens), 2 runs | 1.96 / 1.91 s | 1.46 / 1.36 s | 1.34-1.40x |
| 16K prompt (17,902), 2 runs | 7.98 / 7.96 s | 4.80 / 4.72 s | 1.66-1.69x |
| 32K prompt (35,781), 2 runs | 16.36 / 16.40 s | 9.45 / 9.33 s | 1.73-1.76x |
| turn 1 (8,016 tokens, fresh) | 5.15 s | 2.43 s | 2.12x (first long prompt after start) |
| turn 2 (8,195 new tokens after 8.2K, state sent back) | 4.08 s | 2.55 s | 1.60x |
| turn 3 (8,113 new tokens after 16.5K, state sent back) | 4.17 s | 2.56 s | 1.63x |

The server's prompt times are about 0.1-1 s above the harness: they include the chat template's longer prompt
(4,487 rather than 4,096 tokens etc.), the server's own work and the drafter's read.

**Decode is unchanged** (`bench.py decode`, 8 prompts x 2, 384 tokens, medians): card 1 alone 121.6 / 121.6 tok/s,
pipeline on 122.1 / 121.6. Right after a pipelined 16K prompt (`afterpf.py`, 4 requests, 384 tokens): 107.3 / 98.9 /
106.8 / 101.5 alone, 107.2 / 98.7 / 106.6 / 101.3 with the pipeline (prompts 7.9-8.1 s against 4.7-4.9 s).

**Break-even** (engine, prompt time, card 1 alone / pipeline): 1,024 tokens 0.373 / 0.486 s; 1,536 0.613 / 0.620;
2,048 0.792 / 0.75 (1.05x); 3,072 1.24 / 1.01 (1.23x). Hence `--pipe-min 2048` by default.

## Limits

- One request at a time (no `--parallel`); with `--parallel` use the second card for replicas instead (item 2).
- Pictures, the Loop and DFlash2 requests read their prompt on card 1 alone.
- Card 0 needs about 16 GiB free for all experts of layers [0, 22) on the card; with less, more of them are read from
  RAM and the gain shrinks (not measured).
